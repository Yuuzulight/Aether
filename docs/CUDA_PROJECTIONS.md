# CUDA projection experiments on RTX 5080

The default remains FP32 activation decode and eight-token prefill. Both experiments
are opt-in. The driver loads the optional tile and DP4A module on first use.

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

The timing and profiling tests are disabled in ordinary CTest. The timing test alternates old and new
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

## Initial measured results at 78dde83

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

## Follow-up Q4_K profiling

The exact candidate loads three 32-bit scale words per 256 weights and four
packed quant bytes per lane. It unrolls eight subblocks, reuses each byte
twice and preserves FP32 dequantization, FMA order and warp reduction.
The legacy path handles weights that lack four-byte alignment.

For the model A/B, save the Release CLI built at 78dde83 as
`build/before78.exe` before rebuilding the current checkout. Use the same
model and build settings as above.

```powershell
build/Release/test_cuda_backend.exe --gtest_also_run_disabled_tests
build/Release/test_cuda_backend.exe --gtest_also_run_disabled_tests --gtest_filter=*ProjectionProfile
python scripts/compare_cuda_projections.py build/Release/aether-cli.exe D:/models/qwen3/Qwen3-1.7B-Q4_K_M.gguf --cpu --baseline-cli build/before78.exe --rounds 6
```

ProjectionProfile rotates six launch sequences over twelve measured groups
of 90 projections after warmup. Each number includes CPU submission and
one stream synchronization per group. These are elapsed microseconds per
projection, not CUDA event durations. In particular, standalone pack time
need not add linearly to dot time. The shared-input experiment repeats the
same weight matrix three times per pack, an optimistic proxy for Q/K/V.
The runner can also reuse one input for gate/up. It overwrites that address
between groups, so caching by pointer alone would be incorrect.

For b32, the profile reports the raw tile separately from production
dispatch. Each comparison alternates against four b8 launches. The raw
tile stages 32 activation rows with two block barriers per 32 columns.
This trades fewer global reads for synchronization and a larger register
footprint. No hardware counters were collected to attribute stalls.

### RTX 5080 follow-up results

Medians of 11 profile runs (five exploratory runs before changing dispatch,
the all-tests run, then five confirmation runs). Dimensions are rows by
columns. The b32 columns compare four b8 launches with the forced tile.

| Q4_K | Pack | Old exact | Unrolled exact | Pack + dot | Shared thirds | Dot only | Four b8 | Raw b32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024x2048 | 14.13 | 14.52 | 13.62 | 33.75 | 19.80 | 13.49 | 89.10 | 60.77 |
| 2048x2048 | 14.32 | 15.27 | 16.56 | 32.36 | 19.87 | 15.56 | 142.22 | 125.06 |
| 6144x2048 | 14.77 | 18.39 | 17.76 | 28.64 | 22.54 | 17.56 | 324.83 | 340.12 |
| 2048x6144 | 14.23 | 23.61 | 18.75 | 32.40 | 23.49 | 18.21 | 382.34 | 424.89 |
| 4096x4096 | 14.19 | 26.10 | 23.64 | 37.46 | 24.14 | 19.41 | 452.95 | 477.11 |

Production uses the unrolled exact kernel for aligned Q4_K matrices with
at least 12,582,912 weights. At that size and above, a 32-token tile falls
back to repeated b8. The 64-token kernel remains available. On the three
large shapes in table order, repeated b8 won 9, 10 and 7 of 11 runs.
Unrolled decode won 6, 10 and 6. The first and third decode wins were
sensitive to desktop load, with slower unrolled medians in the confirmation
set. This threshold is a heuristic based on the sampled shapes. No other
GPU was tested. Sharing one activation pack across three projections still
trailed the selected exact kernels on median, so reuse remains benchmark-only.

The model results below use six rotated rounds per mode. Throughput and
duration are separate medians. The new default decode median rose 2.3%,
while default prefill declined 3.5%. The small changes are within the
observed run-to-run variation. The b32 setting gained 9.0% prefill throughput.

| Build and setting | Prefill ms | Prefill tok/s | Decode ms | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| 78dde83 b8 | 192.95 | 502.74 | 420.03 | 76.46 |
| Updated b8 | 200.75 | 484.89 | 409.29 | 78.20 |
| 78dde83 b32 | 175.51 | 552.67 | 420.56 | 76.12 |
| Updated b32 | 161.08 | 602.39 | 399.46 | 80.11 |
| Updated b64 | 144.66 | 670.79 | 398.63 | 80.30 |
| Updated b8 with DP4A | 204.79 | 473.75 | 520.99 | 61.43 |

Release CTest passed all 65 enabled tests in 8.62 seconds. Both disabled
benchmarks ran explicitly along with the three CUDA tests, passing 5/5
without skips. The 6144x2048 dispatch test matched both the original PTX
and CPU FP32 reduction bitwise. Its approximate decode maximum absolute
difference was 0.056979 from the exact GPU and 0.000002645 from the CPU
with packed inputs. All 36 model runs returned the same 32 greedy IDs.
Every exact GPU setting matched all 151936 baseline logits byte for byte.
The CPU and approximate comparisons retained the differences reported above.
