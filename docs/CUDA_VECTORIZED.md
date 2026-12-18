# Exact CUDA decode verification for v1.2b

The reference is commit `4b6b84bbfa1e9ddb5364eb5d8ba9cc86a325c341`. Both builds use the same graph-enabled harness in [CUDA_GRAPHS.md](CUDA_GRAPHS.md). Run the following in an x64 Visual Studio developer PowerShell. In a separate clean checkout of the reference, use `$name = 'base'` and build only the core with `--target aether_core`. Copy the linked base executable into the candidate build directory.

```powershell
$name = 'after'
$env:CL='/MP1'
$env:CMAKE_BUILD_PARALLEL_LEVEL='2'
cmake -S . -B build
cmake --build build --config Release --parallel 2
cl /EHsc /std:c++20 /MD /O2 /arch:AVX2 /Iinclude /DGRAPH_STATS scripts/cuda_decode.cpp build/Release/aether_core.lib build/_deps/libwebp-build/Release/libwebpdecoder.lib ws2_32.lib /Fobuild/bench.obj "/Febuild/$name.exe"
$env:AETHER_SKIP_GPU_TESTS='0'
$env:AETHER_TEST_QWEN3_Q4_K_M='D:/models/qwen3/Qwen3-1.7B-Q4_K_M.gguf'
ctest --test-dir build -C Release -j 1 --output-on-failure
build/Release/test_cuda_backend.exe
build/Release/test_cuda_moe_streaming.exe
$env:AETHER_TEST_QWEN3_Q4_K_M='D:/models/qwen3/Qwen3-14B-Q4_K_M.gguf'
build/Release/test_cuda_backend.exe --gtest_filter=CudaBackendTest.Qwen3GroupedGraphMatchesEager
foreach ($size in '1.7','14') {
  foreach ($name in 'base','after') {
    nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
    & "build/$name.exe" "D:/models/qwen3/Qwen3-${size}B-Q4_K_M.gguf" "build/$name-$size.bin" | Tee-Object "build/$name-$size.log"
    if ($LASTEXITCODE) { throw 'Decode failed' }
  }
  fc.exe /b "build/base-$size.bin" "build/after-$size.bin"
  if ($LASTEXITCODE) { throw 'Logit mismatch' }
  $ids = Get-Content "build/base-$size.log","build/after-$size.log" | Where-Object { $_ -match ' ids ' } | ForEach-Object { ($_ -split ' ids ')[1] }
  if ($ids.Count -ne 8 -or ($ids | Sort-Object -Unique | Measure-Object).Count -ne 1) { throw 'ID mismatch' }
}
```

## Dispatch and experiments

Aligned Q4_K projections below 4096 input columns use one 16-byte header load. Each lane keeps its four coalesced payload bytes and computes scales locally. This applies to single, QKV and Gate+Up projections. Wider matrices and single matrices aligned to four bytes only use the existing unrolled scalar metadata reads. Groups require 16-byte alignment for all matrices. Odd and two-byte views use byte-safe single projections with per-subblock scale and minimum broadcasts. AQ4_0 loads six blocks as 27 words, with byte loads for leading and trailing blocks and odd pointers. Every path preserves the original eight-warp row mapping, sequential FP32 FMAs per lane and reduction tree. No activation packing was added.

On the shared RTX 5080 the first Q4_K implementation used one payload word per lane and shuffled both payload and decoded scales. Warm medians fell from 174.231 to 167.135 tok/s on 1.7B and 33.8812 to 29.9549 on 14B. Restoring byte payload loads alone still measured 176.930 to 171.253 and 33.810 to 30.5503 in reverse order. With local scale decode, 1.7B improved across three pairs. The 14B results varied from 33.9708 to 34.3928, 52.557 to 33.4435 and 34.5811 to 33.3813. The middle baseline ranged from 32.5762 to 60.3006 within three samples. This motivated retaining scalar headers for wide matrices. The cutoff separates the tested hidden widths and is not a measured crossover.

A rejected two-block AQ4_0 prototype slowed the 13824 x 5120 synthetic case. Six blocks reduced the median from 86.75 to 72.51 and 81.87 to 67.31 microseconds in two short exploratory comparisons with baseline, with mixed or slower results at smaller sizes. These were alternating resident-buffer launches with constant weights, nine timed rounds of 35 launches per path. The real Q4_K_M runs do not establish AQ4_0 model throughput.

## Final RTX 5080 results

Windows, MSVC 19.51 Release, CMake 4.4.4, game and Discord active. Each process had 9989 to 10071 MiB free before launch. Qwen3 Q4_K_M, context 128, F32 KV, initial token 9707, full logits readback and greedy host selection. Four sequences of 33 tokens, resetting KV between sequences. Warm samples exclude run zero and position zero.

| Size | Fresh base tok/s | Final tok/s | Median change | Final capture ms | QKV / Gate+Up |
|---|---|---|---|---|---|
| 1.7B | 204.347, 199.897, 210.740 | 223.138, 221.827, 218.980 | 204.347 to 221.827 (+8.55%) | 5.549 | 14 / 28 |
| 14B | 38.0841, 36.0737, 37.1776 | 40.9949, 40.0874, 40.2166 | 37.1776 to 40.2166 (+8.17%) | 7.4207 | 20 / 40 |

Each process captured once and replayed 132 times. Each model matched across 20,055,552 bytes of run-zero logits and all 132 greedy IDs. The SHA-256 hashes match the earlier graph report. The 14B wide projection path retained scalar headers, so shared-load variation could account for its entire observed improvement. These are short samples on a shared GPU.

Release CTest passed 72/72 enabled tests in 17.19 s, zero skipped, ProjectionProfile and ProjectionTiming disabled. Explicit CUDA backend passed 5/5 in 3.786 s, streaming 14/14 in 4.260 s and 14B grouped graph 1/1 in 20.601 s. Both models matched eager logits at six graph positions. Exact projection tests matched the ordered FP32 reference bytewise at weight offsets 0, 1, 2 and 4. The new tail cases had zero changed outputs and maximum absolute error 5.69e-7 against a double accumulator.
