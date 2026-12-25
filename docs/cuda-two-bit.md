# Packed two-bit CUDA handoff for Kana

Base d2cd84f7af7a5c736ccf84887df949c04562588b. Windows Release x64,
MSVC 19.51, RTX 5080 16,303 MiB, driver 621.14. Uses Aether's existing
CUDA Driver API and original embedded PTX. No toolkit, external inference
runtime, model download or third-party kernel required.

## Layout and dispatch

* AQ2_0 in src/quant/formats.cpp uses groups of 32. Each 12-byte block
  has FP16 scale and minimum followed by eight bytes of symbols, low pair
  first. Reconstruction is min + scale * symbol. The old warp GEMV for
  the private expert tag remains intact. The new CTA kernel also supports
  standalone dequantization and logical tails. Dense AQ2 manifest linear
  projections ending in _proj.weight and the output head stay packed on
  upload instead of expanding to BF16. This can change rounding. Embeddings
  retain the previous path.
* The existing include/aether/quant/trellis.hpp and src/quant/trellis.cpp
  expose a vector experiment. path_bits contains one byte per symbol.
  All four initial costs are zero, so the initial state cannot be assumed
  zero. The encoder now exposes the chosen initial state. Old paths alone
  are insufficient. No previous packed Trellis tensor ABI existed here.
* pack_fwht256 runs the same encoder on 256 values, padding the last input
  block with zeros before the transform. Bytes 0-3 are little-endian FP32
  scale, 4 is the initial state, 5-7 are zero, 8-71 hold low-pair-first
  symbols. State advances as ((state << 1) XOR symbol) AND 3. After two
  symbols only the previous two symbols matter. Threads independently
  reconstruct the perturbed levels, then invert the normalized FWHT with
  five warp shuffles and three shared-memory stages. All lanes participate
  before discarding padding. A blockwise encoding is distinct from running
  the original transform once across a longer vector.
* CudaBackend::launch_two_bit accepts disjoint device ranges with byte
  capacities, row-major complete physical blocks and logical dimensions.
  Omit x for dequantization. GEMV accumulates directly from registers,
  with 1 KiB shared scratch per CTA and no global expanded matrix. Synchronize
  the backend stream before consuming output and order any other-stream
  uploads first. launch_projection accepts AQ2_0 via QuantFormat and
  FWHT256 via the private kFwht256 packed tag. Both require a TwoBitBuffers
  argument carrying the actual logical rows and columns, exact packed
  tensor bytes, output capacity and input capacity in bytes. The runner
  obtains these from upload and runtime allocations. External callers must
  supply truthful sizes. The entire batch is checked before its first
  launch, including overlap and pointer overflow. Prefill repeats GEMV per
  token. This is a backend interface for caller-packed Trellis buffers.
  No Trellis GGUF type, exporter, model loader or quality claim is implied.

## Reproduction

Use an isolated build directory and local source paths. Monitor game launches,
host RAM and free VRAM throughout. Stop at 65% RAM, on game detection or
under 6,000 MiB free VRAM. Run one command at a time.

```powershell
cmake -S . -B ../build-seaslug -DAETHER_BUILD_CLI=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON "-DAETHER_GTEST_SOURCE_DIR=$gtest" "-DAETHER_LIBWEBP_SOURCE_DIR=$webp" -DAETHER_WITH_WEBP=ON
cmake --build ../build-seaslug --config Release -j 2 -- /nodeReuse:false
$env:AETHER_SKIP_GPU_TESTS='1'
ctest --test-dir ../build-seaslug -C Release -j 1 --output-on-failure
Remove-Item Env:AETHER_SKIP_GPU_TESTS
../build-seaslug/Release/test_cuda_two_bit.exe --gtest_repeat=10
../build-seaslug/Release/test_cuda_moe_streaming.exe '--gtest_filter=CudaMoeStreamingTest.Packed*'
$env:AETHER_TWO_BIT_BENCH='1'
../build-seaslug/Release/test_cuda_two_bit.exe
Remove-Item Env:AETHER_TWO_BIT_BENCH
```

## Capacity estimate for an Apache-2.0 candidate

No compatible 24B-30B source checkpoint with verified license identified
in the local inventory checked. These are architecture scenarios only.
Decimal GB, assuming aligned rows and all parameters packed.

| Layout | Bits/weight | 24B weights | 30B weights |
| --- | ---: | ---: | ---: |
| AQ2_0 | 3 | 9.000 | 11.250 |
| FWHT256 | 2.25 | 6.750 | 8.4375 |

Exact per-matrix bytes are rows times ceil(cols/32) times 12 or rows
times ceil(cols/256) times 72. Add nonpacked tensors, metadata, allocator
rounding and context costs. For batch one, 40 layers, 8 KV heads of
width 128, 4096 tokens, K and V require 335,544,320 elements. Aether's
Q8 cache uses 34 bytes per 32 elements (356,515,840 bytes). FP32 uses
1,342,177,280 bytes. Assuming another 512 MiB for workspace and context
(an illustrative allowance), 24B Trellis reaches 7.643 GB with Q8 or
8.629 GB with FP32. Just 300M tied embedding parameters retained in BF16
instead of Trellis add 0.516 GB, pushing even Q8 over 8 GB. At 30B the
Q8 scenario already reaches 9.331 GB. Neither format supports a general
6-8 GB residency claim. MoE offload can reduce residency while introducing
transfer costs. No end-to-end residency, throughput, model quality or
license validation was measured.


## Measured results

The CPU CTest pass with local WebP enabled had 68 passes, 40 skips,
two disabled and zero failures. An earlier WebP-off run failed the WebP
vision test. The first CUDA test run exposed intermittent sentinel values
after a default-stream upload. Explicit default-stream synchronization
before the nonblocking launch resolved this across ten consecutive suite
iterations. All six Packed* MoE tests passed, including synthetic AQ2
attention, head and experts (five tokens, max decode error 2.98023e-7
against CPU, plus batched prefill). No real checkpoint was involved.

The matrix test uses mt19937 seed 401, zero, constant and alternating
extreme rows plus bounded random rows. Short tests used 11 rows and
1, 31, 32, 33, 255, 256, 257, 777 and 4096 columns. Output canaries,
invalid ranges, all four initial states and two-token projection dispatch
are covered. AQ2 references use dequantize_row and matvec_quantized_cpu
with zero-padded x. Trellis references use the original Viterbi result's
reconstructed values and CpuBackend::matvec. Errors measure CUDA agreement
with quantized CPU reconstruction, not loss against original weights.

| Format | Rows x cols | Dequant MAE / cosine | GEMV MAE | GEMV cosine | GEMV max absolute |
| --- | --- | --- | ---: | ---: | ---: |
| AQ2_0 | 4096 x 4096 | 0 / 1 | 1.695938408374786e-5 | 0.9999999999993927 | 0.000335693359375 |
| AQ2_0 | 2048 x 8192 | 0 / 1 | 3.515009302645922e-5 | 0.9999999999988287 | 0.00029754638671875 |
| FWHT256 | 4096 x 4096 | 0 / 1 | 9.288720320910215e-6 | 0.999999999999813 | 0.00006103515625 |
| FWHT256 | 2048 x 8192 | 0 / 1 | 1.870252890512347e-5 | 0.9999999999996294 | 0.000118255615234375 |

Packed GEMV via launch_two_bit, 20 warmups, stream synchronization,
200 repetitions between timing-enabled CUDA events on that stream,
end event synchronized. One timed series per case, resident buffers reused.
Logical bytes = packed matrix including headers + 4*(cols+rows), counting
x once and y once. Effective decimal GB/s can reflect cache reuse and
does not measure DRAM traffic. Effective GFLOP/s counts 2*rows*cols,
excluding decode and FWHT work. No transfers or packing in the timed region.

| Format | Rows x cols | Bytes | Mean us | GB/s | GFLOP/s |
| --- | --- | ---: | ---: | ---: | ---: |
| AQ2_0 | 4096 x 4096 | 6324224 | 35.06352 | 180.365 | 956.961 |
| AQ2_0 | 2048 x 8192 | 6332416 | 36.85472 | 171.821 | 910.451 |
| FWHT256 | 4096 x 4096 | 4751360 | 102.95296 | 46.151 | 325.920 |
| FWHT256 | 2048 x 8192 | 4759552 | 108.00784 | 44.067 | 310.667 |

An external local Python watchdog polled process names and paths for game
matches, psutil RAM usage and nvidia-smi free memory during builds and
tests, with a second check around each guarded command. Sampling and
game matching are heuristic. Peak sampled host RAM was 60.4% and minimum
free VRAM 13,313 MiB in the continuous log through testing. No game match
or guard stop occurred. After test exit no test process remained, GPU
utilization was 0%, and 14,002 MiB was free (1,978 MiB used compared
with 1,973 MiB at initial inspection).

## Prefill bounds regression after 8ee3e968

Release CPU CTest with GPU skips recorded 69 passes, 42 skips, two
disabled and zero failures. On RTX 5080 all four two-bit tests and seven
Packed* MoE tests passed. A second two-bit run with the large cases enabled
reproduced the MAE and cosine table above. The synthetic AQ2 model rejected
a 16 x 64 output head (384 bytes against 768 required), a 64 x 32 head
with the same byte count as the expected 32 x 64, and a reshaped attention
matrix at runner creation. The valid model passed decode, forward_sequence
and verify_draft. Its maximum decode error was 2.98023e-7.

Both formats also rejected short capacities and equal-byte wrong shapes
at projection dispatch. A nine-token sentinel test checks that no earlier
output changes on a short final token. FWHT256 remains caller-packed, so
these are backend tests, with no FWHT model loader coverage. The guard
sampled at most 58.7% host RAM and at least 13,331 MiB free VRAM through
testing, with no game match. After exit no test process remained and the
GPU reported 14,030 MiB free at 0% utilization.
