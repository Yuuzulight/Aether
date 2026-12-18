# Aether v1.2a CUDA decode verification for Nova

Tested 2026-12-18 on Windows, RTX 5080 driver 621.14, MSVC 19.51 Release, CMake 4.4.4. The exact branch `feat/v1.2a-cuda-graphs` was created at `a71a79dd219b3580a1280fdd4eeda791355408b4` before edits. The baseline executable was linked before changing core or headers.

## Matched final pair

Both Qwen3 GGUF Q4_K_M models used context 128, F32 KV, default exact projections, single-token runner, initial ID 9707, greedy host argmax and full logits readback. Each process ran four sequences of 33 positions with KV reset between sequences. Run zero recorded every logits vector. The table reports positions 1 through 32 of each subsequent run, excluding the first token and all dump I/O. Capture time measures host capture through instantiation only. It excludes first replay and any deferred upload.

| Model | Base warm tok/s | Final warm tok/s | Median change | Capture ms | QKV / Gate+Up nodes |
|---|---|---|---|---|---|
| 1.7B | 104.727, 106.710, 101.556 | 231.487, 233.137, 223.222 | 104.727 to 231.487 (+121.0%) | 4.1405 | 14 / 28 |
| 14B | 40.0715, 39.9066, 40.4438 | 45.6394, 44.8468, 45.3395 | 40.0715 to 45.3395 (+13.1%) | 4.6783 | 20 / 40 |

Each graph instantiated once and launched 132 times. Both models matched byte for byte over 33 x 151,936 FP32 logits (20,055,552 bytes each). All four sequences of 33 greedy IDs matched within and across builds for each model. SHA-256 for each matching pair follows.

- 1.7B `f1eb0f9d3edd74c9a2f3c86e13d16025ea89855e4ad205166024e0e9e7b7b9d4`
- 14B `d179922fa855c9bf60a68b47d59ef642d618e69e4f82e614ba0c6d9c000a963a`

Run-zero first-token elapsed time including one file write was 14.00 to 11.26 ms for 1.7B and 28.34 to 29.59 ms for 14B. The 14B increase of 1.25 ms falls within the observed capture cost. No warm median regressed. The machine was shared with a running game during the final pair. An earlier pair before the default-stream ordering fix measured 145.214 to 290.909 and 50.7762 to 56.4648 tok/s. Both baselines also slowed markedly between pairs. Absolute rates and relative gains are workload dependent. These measurements combine graph and projection changes and cover short decode only.

## Correctness and limits

The embedding is refreshed outside capture. An ordered device position word selects the rotary row, KV destination and attention prefix length. Reset and rollback retain stable buffers. Disabling graphs releases the executable. Missing optional symbols or scratch, capture failure and pre-submission failure permit eager execution. A failed synchronization after submission disables the graph and propagates the error because input may already be overwritten. Cancellation is checked before submission, with no mid-replay interruption.

MoE, Engram, hybrid, Q8 KV, DP4A, nonstandard positions and embedding-only calls bypass replay. Only aligned Q4_K groups with complete blocks and row tiles use a shared launch. Mixed groups retain separate projections. Driver removal and injected device faults were not exercised.

Release CTest passed 71/71 enabled tests in 7.20 s, zero skipped, two disabled profiling tests (ProjectionProfile and ProjectionTiming). Explicit CUDA backend passed 4/4 in 1.632 s including CPU kernel parity and grouped graph parity. MoE streaming passed 14/14 in 1.877 s including dense reuse, rollback, cancellation and eager bypass. Separate 14B grouped parity passed 1/1 in 5.214 s.

An initial standalone QuantizedProjections run and one of six isolated repeats saw nonfinite output for Q4_K 6144x2048 batch 32. The pageable NaN initialization could race the nonblocking projection stream. Explicitly completing default-stream uploads before projection and before host-quantized token decode preserved parity and passed 20/20 isolated repeats. The race diagnosis is inferred from ordering and retesting.

## Reproduction

The 71-test result above predates the split into 70 general tests and one external-model test. Run `scripts/run_gpu_validation_1_1.ps1 -ModelPath <model.gguf>` to run the general suite and benchmarks. For Qwen3 Q4_K_M, the script also requires `test_cuda_qwen3.exe` to pass and saves its output in `parity.log`. It checks GGUF architecture and file type independently of the filename. BF16 reports this parity check as inapplicable.

Run from a VS x64 developer PowerShell. Use the same harness source in both trees. Compile the baseline without /DGRAPH_STATS and with /Febuild/base.exe. Use each tree's own headers and libraries. Keep baseline and final outputs separate.

```powershell
cmake -S . -B build
cmake --build build --config Release --parallel 2
$env:AETHER_SKIP_GPU_TESTS='0'
$env:AETHER_TEST_QWEN3_Q4_K_M='D:/models/qwen3/Qwen3-1.7B-Q4_K_M.gguf'
ctest --test-dir build -C Release -j 1 --output-on-failure
build/Release/test_cuda_backend.exe
build/Release/test_cuda_qwen3.exe
build/Release/test_cuda_moe_streaming.exe
build/Release/test_cuda_backend.exe --gtest_filter=CudaBackendTest.QuantizedProjections --gtest_repeat=20
$env:AETHER_TEST_QWEN3_Q4_K_M='D:/models/qwen3/Qwen3-14B-Q4_K_M.gguf'
build/Release/test_cuda_qwen3.exe
cl /EHsc /std:c++20 /MD /O2 /arch:AVX2 /Iinclude /DGRAPH_STATS scripts/cuda_decode.cpp build/Release/aether_core.lib build/_deps/libwebp-build/Release/libwebpdecoder.lib ws2_32.lib /Fobuild/bench.obj /Febuild/after.exe
foreach ($name in 'base','after') {
  foreach ($size in '1.7','14') {
    & "build/$name.exe" "D:/models/qwen3/Qwen3-${size}B-Q4_K_M.gguf" "build/$name-$size.bin" | Tee-Object "build/$name-$size.log"
  }
}
foreach ($size in '1.7','14') {
  Get-FileHash "build/*-$size.bin"
  Compare-Object (Get-Content "build/base-$size.log" | ForEach-Object { ($_ -split ' ids ')[1] }) (Get-Content "build/after-$size.log" -TotalCount 4 | ForEach-Object { ($_ -split ' ids ')[1] })
}
```
