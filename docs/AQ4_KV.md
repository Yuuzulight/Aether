# Rotated AQ4_0 KV on RTX 5080

Base d2cd84f7af7a5c736ccf84887df949c04562588b, verified clean against local origin/main.
Use `--kv-quant aq4_0` for CPU or CUDA. The existing CLI already parsed it.
Previously the CUDA engine passed only an AQ8 boolean, so AQ4 requests took the
uncompressed F32 route. That route remains the default. F16 below is a dedicated
half-storage comparison in the low-level CUDA API. AQ8 retains its 34-byte
groups, existing kernels and aligned-head requirement. No weight format changes.

## Contract

For each key and value head separately, zero-pad the last group to 32 and apply
the normalized Walsh-Hadamard transform from src/quant/trellis.cpp (declaration
in include/aether/quant/trellis.hpp). Each group stores a binary16 scale
min(max(abs(Hx))/7, 65504), then 16 bytes. Divide by the rounded scale, round
to nearest even, clamp to [-7,7] and bias by 8. A zero scale encodes all zeros.
Lane i is the low nibble and i+16 the high nibble. Inputs are ordinary finite
activations. Half underflow can zero a group and saturation loses dynamic range.

CPU decodes with the same orthogonal involution. CUDA rotates Q in registers,
computes causal online softmax against packed K and inverse rotates the weighted
sum of decoded V. The reader recomputes QK per output group, trading speed for
bounded register use. It requires no full decoded cache or score allocation.
AQ4 bypasses F32 graph capture like AQ8. The store grid supports up to 65,535
groups per token. Low-level callers must allocate the stated capacity and
validate write positions as the model runner does.

## Reproduction

Windows x64, VS 18 2026, CMake 4.4.4, Release. Run each command serially under
a host, game and GPU watchdog. Build dependencies include the existing GoogleTest
test framework. The runtime uses Aether code and the CUDA driver.

```powershell
cmake -S . -B build -DAETHER_WITH_WEBP=OFF -DAETHER_BUILD_CLI=OFF
cmake --build build --config Release -j 2
$env:AETHER_SKIP_GPU_TESTS='1'
ctest --test-dir build -C Release -R '^(QuantTest|CpuOpsTest|RotatedKV.Cpu)' --output-on-failure -j 1
$env:AETHER_SKIP_GPU_TESTS='0'
build/Release/test_rotated_kv.exe
build/Release/test_transformer.exe --gtest_filter=TransformerTest.RotatedCudaCache
```

## Measurement

One synthetic layer, 4 query heads, 2 KV heads, dimension 64, 32,768 slots.
Identical mt19937 seed 183 inputs in [-1,1], first K head zero. Each iteration
writes both caches and computes causal attention for 64 prompt rows followed
by 16 single-row decode steps. One warmup then 30 repetitions, wall clock
with stream synchronization per phase, no transfer or setup in timing.
These rates are attention-only token rows/s. They do not predict model
generation throughput, long-context performance, perplexity or task quality.

| Storage | K+V bytes | Scale overhead included | Driver free-memory drop | Prefill rows/s | Decode rows/s |
|---|---:|---:|---:|---:|---:|
| F16 | 16,777,216 | 0 | 20,971,520 | 1,008,880.24802 | 19,309.6789766 |
| AQ8_0 | 8,912,896 | 524,288 | 12,582,912 | 1,577,909.27022 | 40,058.0842221 |
| AQ4_0 | 4,718,592 | 524,288 | 8,388,608 | 880,814.753647 | 16,579.5091084 |

Each cache allocation also had a 16-byte test guard. cuMemGetInfo reported
15,712,911,360 bytes free before each pair. Deltas include driver allocation
granularity and possible desktop activity. They exclude preallocated test
inputs, output and scores. The AQ4 runner omits score scratch. Actual
allocation savings depend on context size and padded head widths. Logical
AQ4 savings were 71.875% against F16 and 47.06% against AQ8. Both phases
were slower in this short run. No profiler or clock locking was used.

| Attention outputs, all 20,480 floats | MAE | Cosine |
|---|---:|---:|
| AQ4 vs F16 | 0.0104404816937298 | 0.995186573653768 |
| AQ4 vs AQ8 | 0.0103928268656981 | 0.995232589747895 |
| AQ8 vs F16 | 0.000381087740726993 | 0.999993481391347 |
| AQ4 vs CPU rotated reference | 1.77350482410965e-08 | 0.999999999999972 |
| AQ8 vs CPU from device bytes | 1.43778283057117e-08 | 0.999999999999976 |
| F16 vs CPU half reference | 1.49084905198826e-08 | 0.999999999999978 |

## Evidence and limits

RotatedKV.Device directly launches kv_store_rotated and gqa_rotated via the
driver, with no CPU fallback. Successful synchronization, exact packed K and V
readback, untouched suffix sentinels and CPU causal-attention comparisons
verify execution for dimensions 1, 31, 33, 64, 97 and 129. AQ8 uses
kv_store_q8_0_batch and gqa_attention_kv_q8_0. F16 uses the half branch of
the new kernels. TransformerTest.RotatedCudaCache also forced CUDA through
InferenceEngine on a two-layer synthetic Qwen3 safetensors model, verified
2,304 cache bytes and compared five-token forward logits to CPU at 1e-4.
No external model, GGUF runtime parity, long-context quality, or production
workload was tested. Timing is sensitive to launch overhead and desktop load.

The external tool183 guard was copied outside the tree with immediate
process-tree termination on stop and a shortened VRAM sampling interval
for final runs. Host stop at 65%, hard ceiling 68%, game process checks,
free VRAM above 12,000 MiB to launch and at least 2,200 MiB during execution.
These are sampled safeguards. The final kernel run peaked at 51.754% RAM
and sampled at least 13,035 MiB free on the RTX 5080.

The focused CPU run passed 9/9. The full CPU run initially failed the WebP
decoder test with WebP disabled. Reconfigure the same build with
`-DAETHER_WITH_WEBP=ON -DAETHER_LIBWEBP_SOURCE_DIR=<local-v1.4.0-source>`,
rebuild and run CTest without the regex and with GPU tests disabled.
That run had 68 passes, 40 skips, two disabled and zero failures.
No KV dependency was added. The GPU measurements above used the WebP-off
build. Driver 621.14. Peak sampled host usage across stages was 55.37%
rounded up. Final GPU check showed 2,694 MiB used, 13,286 MiB free and
no remaining worker test process. Local guard logs and raw outputs are in
`%TEMP%/aq4tautog` (finalgpu.out, engine.out, webcpu.out and matching .ram files).
