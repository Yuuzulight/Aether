# CUDA projection experiments on RTX 5080

The default remains FP32 activation decode and eight-token prefill. Both experiments
are opt-in. The driver loads the extra PTX on first use.

- Set `AETHER_CUDA_PREFILL_BATCH=32` or `64` before loading a dense model.
  Each block covers eight output rows. Its warps share a 32-column activation
  tile and accumulate in the same lane order as b8. A partial row block keeps
  all warps at both barriers. Smaller batches, token tails and other formats
  use the existing b8 dispatcher (including matvec for one token). Wider
  batches increase scratch memory, especially attention scores at long contexts.
  Hybrid, MoE and Engram sequence execution still uses the token path.
- Set `AETHER_CUDA_DP4A=1` to try **lossy** decode for AQ4_0 / GGUF Q4_0,
  Q4_K and Q6_K at widths of at least 128. Each projection packs FP32
  activations into signed bytes with one FP32 absmax/127 scale per 32 values.
  Each warp computes a row using four products per lane, correcting weight
  offsets with the sum of activation bytes. This also affects single-token
  tails and the final logits projection. Leave this unset for exact baseline
  behavior.

## Reproduction

Run from the root with WebP enabled. Local validation used MSVC Release,
libwebp v1.4.0 and Qwen3-1.7B-Q4_K_M.gguf
(SHA256 `7aa8e994cda456b0abe4a1104a90da34538a006c8f41ae33513735a483be1ae5`).

```powershell
cmake -S . -B build -DAETHER_WITH_WEBP=ON
cmake --build build --config Release -j 3
ctest --test-dir build -C Release --output-on-failure
build/Release/test_cuda_backend.exe
build/Release/test_cuda_backend.exe --gtest_also_run_disabled_tests --gtest_filter=*ProjectionTiming
python scripts/compare_cuda_projections.py build/Release/aether-cli.exe D:/models/qwen3/Qwen3-1.7B-Q4_K_M.gguf --cpu
```

The timing test is disabled in ordinary CTest. It alternates old and new
launches on the same resident 4096 by 4096 weights and inputs. Each number
is the median of nine groups of 50 projections in microseconds, including
host submission, activation conversion and synchronization per group.
Allocation, JIT and host transfers are outside the timed groups.

The model script rotates four settings in fresh processes over five rounds
with token IDs 1 through 97, context 256, greedy sampling and 32 generated
tokens. It reports medians from CLI generation metrics after separate
forward comparisons. These are same-binary comparisons against the original
kernel paths. GPU clocks and other desktop activity were uncontrolled.
No llama-server comparison was performed.

## Measured results

Release CTest passed 65/65 enabled tests. The three CUDA backend tests passed
explicitly, as did the separately selected timing test. No GPU skips.

| Format | Decode old / DP4A (us) | b32 repeated b8 / tiled (us) | b64 repeated b8 / tiled (us) | Decode max absolute change |
| --- | ---: | ---: | ---: | ---: |
| AQ4_0 | 22.642 / 28.558 | 517.296 / 416.782 | 1031.400 / 819.836 | 0.189782 |
| Q4_K | 25.662 / 30.770 | 453.224 / 467.274 | 971.882 / 833.836 | 0.088757 |
| Q6_K | 25.958 / 30.108 | 371.984 / 365.080 | 721.396 / 717.192 | 0.105343 |

Both tiles matched repeated b8 bit for bit. DP4A changed all 4096 outputs
for each format and ran slower with packing included. Q4_K b32 also regressed
in this microbenchmark.

The smaller correctness cases compare against CPU GGUF dequantization,
FP32 FMA with the GPU reduction tree, and an independent double sum.
The original kernels matched the CPU tree bitwise. The tiled paths matched
that tree and differed from the double sum by less than 0.000001.
DP4A matched both references exactly for bounded integer fixtures with unit
scales. On random FP32 decode inputs the maximum absolute errors were
0.021749 against the original CPU dot and 0.000000606 against the CPU dot
after emulating activation packing. General exact DP4A parity is unmet.

| Model mode | Prefill ms | Prefill tok/s | Decode ms | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| b8 baseline | 180.601 | 537.097 | 359.747 | 88.951 |
| b32 | 160.895 | 602.879 | 362.759 | 88.213 |
| b64 | 135.192 | 717.499 | 386.937 | 82.701 |
| b8 with DP4A | 183.293 | 529.208 | 463.976 | 68.969 |

All 20 runs generated the same 32 greedy token IDs on this prompt.
Both tiled settings reproduced all 151936 baseline GPU logits byte for byte.
CPU forward differed from baseline GPU on 150232 logits (maximum absolute
difference 0.000036717). DP4A changed all 151936 GPU logits (maximum
absolute difference 0.771494). Matching token IDs on one prompt does
not establish equivalent model quality.
