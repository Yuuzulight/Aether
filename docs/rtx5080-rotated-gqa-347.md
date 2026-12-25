# RTX 5080 rotated AQ4 GQA (item 347)

Baseline 90dfadd94340a4d2bb62f335e922025722e199d5, Release x64, CUDA driver PTX JIT on RTX 5080 (sm_120). The new entry handles AQ4 head dimension 256 in both prefill and decode. Other shapes and F16 retain generic attention.

Each warp rotates its eight query blocks once per output group and keeps eight coefficients per lane. The unrolled loop uses constant offsets into 18-byte blocks, uniform half scales and two half-warps accessing the same 16 packed bytes. Consecutive blocks lack guaranteed 4-byte alignment. We preserve the eight ordered FMAs, descending XOR butterfly and sequential online softmax. Combining split-K partial softmax states would change rounding. The same 16 query heads times eight groups give only 128 one-warp blocks per decode launch. CUDA function attributes in the optimized module showed 36 to 40 registers/thread, zero local bytes in both, and identical occupancy API limits of 24 active blocks/SM. These limits do not measure achieved occupancy.

## Matched observations

Local evidence in D:/rtx347p uses a private copy of the item 346 harness. The untouched core and optimized core each link to run.cpp and a separately instrumented version with driver.cpp and streamer.cpp. The optimized profiler additionally queries function attributes at module load. Model D:/models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf, AQ4_0 KV (6635520 bytes), context 1152, eight rows, 10 GiB VRAM budget, 256 MiB expert RAM, 6 GiB process working-set maximum, two threads, AETHER_MOE_RESERVE_CHECKPOINT=1. For N consecutive IDs starting at 1000+N, generate five greedy samples (four decode forwards), then replay with 17 copies of 2123 appended (+). Count only uncached prefill tokens. Decode includes sampling and logit capture.

The table uses adjacent uninstrumented runs (optimized then baseline) after the optimized profile. Each profile followed an initial uninstrumented run of the same variant. The baseline profile preceded development and the optimized profile followed CTests. An earlier post-profile baseline (baseprior/, firstpair.txt) gave 4.19234 / 9.11572 at 33, 20.6992 / 4.91183 at 257 and 24.338 / 8.98503 at 1025 (prefill / decode). This variability prompted the adjacent rerun. Cache state, WDDM scheduling and paging can affect these single observations. CUDA event brackets include queue stalls and instrumentation overhead. Host sync can overlap device work.

| N | Prefill tok/s base / opt | Ratio | Decode steps/s base / opt | Ratio | GQA ms/step base / opt | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 33 | 13.7187 / 13.6833 | 0.997 | 18.8366 / 18.5873 | 0.987 | 1.25424 / 0.560272 | 2.239 |
| 33+ | 24.5599 / 24.4836 | 0.997 | 20.5591 / 21.3203 | 1.037 | 1.8432 / 0.737256 | 2.5 |
| 257 | 30.8319 / 29.0214 | 0.941 | 11.1566 / 10.6346 | 0.953 | 7.856336 / 2.999832 | 2.619 |
| 257+ | 19.713 / 19.9558 | 1.012 | 14.1119 / 14.7629 | 1.046 | 8.555616 / 3.151872 | 2.714 |
| 1025 | 29.8311 / 31.7843 | 1.065 | 9.8981 / 12.7106 | 1.284 | 28.723944 / 11.373704 | 2.525 |
| 1025+ | 16.7175 / 21.31 | 1.275 | 9.37852 / 13.2266 | 1.410 | 29.136976 / 11.645824 | 2.502 |

## Correctness and dispatch

Run python D:/rtx347p/compare.py to verify all 30 raw rows (248320 finite FP32 values each, before EOS suppression) and 30 sampled IDs across both variants with and without profiling. It checks exact file sizes, byte equality, token lists, full prefix hits on each extension and dispatch counts. See parity.txt for SHA-256 hashes and IDs, base/ and opt/ for logs, binary buffers, trace.txt, kernels.csv and phases.txt. Each decode phase recorded 40 generic launches on baseline and 40 gqa_rotated_aq4_256 launches on optimized. At 1025 tokens prefill recorded 1290 launches per variant.

The original test raced the query upload (see follow-up below). Its early failures cannot establish a rounding difference from unrolling the reduction. The shipped kernel retains the original reduction loop. The regression compares all stored lanes of a 255-wide query with the corresponding lanes of the zero-extended 256-wide query, using identical packed KV and scale. The discarded prototype is in unrolled/ and is excluded from these results.

Full Release build with two jobs and serial CTest passed all 120 enabled tests, including RotatedKV.Device and RotatedKV.EngineBenchmark with Qwen3-14B-Q4_K_M.gguf. ProjectionProfile and ProjectionTiming were disabled. See release.log and ctest.log.

## Default assessment

Keep checkpoint reservation opt-in. Exact 33, 257 and 1025 prefix hits demonstrate reuse for this 10 GiB workload. Item 346 saw zero hits without reservation. The reserve reduces space for expert slots and is best effort. An unlimited budget bypasses the subtraction, an insufficient remainder can leave no checkpoint room, and later LoRA staging can consume headroom. Allocation rechecks actual usage. This comparison does not establish safety or throughput for other budgets, adapters or workloads.

## Remaining costs

At 1025, host synchronization timing fell from 30.736 to 13.589 ms/step and uncovered trace time from 76.110 to 61.626 ms/step. No launches or explicit syncs were removed. Event gaps include observer overhead and cannot isolate host launch latency. Q4_K unrolled matvec and SwiGLU were unchanged at 11.828352 and 5.422376 ms/step respectively in the optimized trace. They accounted for 2560 and 1440 launches over four steps. Further fusion would require separate numerical validation, particularly after the reduction mismatch. No projection or SwiGLU changes are included.

The local guard sampled RAM every 250 ms with a 72% start ceiling and 85% abort threshold. Peak observed usage was 77.41%.

## Independent review follow-up on b4a14494

Kana's suite and both repeats failed at query head 4, as did the prior executable and a new Visual Studio 18 Release build with the same dependencies. The test reused dq for a packed 255-wide query. The pageable host-to-device copy can return after staging, while the consumer runs on a nonblocking stream that has no implicit ordering with that copy. Synchronizing only after the kernel is too late. The fix waits for context completion immediately after the test upload. No production code, dispatch threshold, dimensions, comparison length or tolerance changed.

Local evidence under D:/fix347p includes repro.log, sync1-3.log (three passes with the barrier), revert1-3.log (three failures at head 4 after removing only the barrier), diag.log (synchronized input readback matched, zero output differences), release.log, five.log (five consecutive passes) and ctest.log (120/120 enabled, two disabled). The rebuild used two jobs and tests ran serially. This isolates the missing ordering in the fixture. The precise DMA timing was not traced.

The rerun uses the original 90dfadd9 fixed.exe and profile.exe copied from D:/rtx347p/base, and newly linked optimized executables. Run order was baseline profile, optimized profile, optimized uninstrumented, baseline uninstrumented. Settings and event timing limitations above apply. The baseline profile followed the model-backed test and had a slower initial load.

The new compare.py checked all 30 raw FP32 rows and 30 greedy IDs byte for byte across profiled and uninstrumented variants, including full 33/257/1025 prefix hits. See parity.txt for hashes, IDs and rates. At 1025, 40 launches per variant gave 28.64883975 ms/step for gqa_rotated and 11.37656 for gqa_rotated_aq4_256 (2.518x versus 2.525x previously). Prefill rose from 30.9061 to 31.5229 tokens/s and decode from 9.50647 to 12.5465 steps/s. Short-prompt decode fell from 18.8263 to 12.7316 at 33 and from 10.8711 to 7.66495 at 257. These are single observations with substantial run-order variability. Peak sampled RAM was 76.27% and the GPU returned to P8 at 0%.
