# RTX 5080 host RAM, item 376

Local evidence is in D:/ram376. The baseline is Yuuzulight/Aether origin/main e7ebdd7e22009b8de62217576608f8eb074b6218. The candidate imports tokenizer arrays by reference and drops the engine-owned metadata copies after import. Two opt-ins enable Windows buffered positional reads directly into staging and a two-slot pool without GPU-to-RAM eviction copies. Both remain off by default. Tests exercise the tokenizer after release, mapping moves and invalid offsets, exact staged GPU replay and shrinking to a single slot.

## Method

Qwen3.6-35B-A3B-UD-Q4_K_M.gguf (22,134,528,992 bytes), CUDA sm_120, AQ4_0 KV (6,635,520 bytes), context 1152, 10 GiB VRAM budget, 256 MiB expert RAM budget, two threads, eight prefill rows, checkpoint reservation enabled. Both builds have the previous harness's 6 GiB Windows hard working-set maximum. Uncapped behavior is unknown. Each prompt starts at ID 1000+N and contains N consecutive IDs. A plus sign denotes appending 17 copies of 2123 with an exact N-token prefix hit. Each call samples five greedy tokens, with four timed decode forwards. Rates use uncached prefill tokens and decode steps per second including capture and sampling. Aggregates divide 1,366 tokens or 24 steps by summed phase times.

Run order was base, build and serial CTests, opt, reverse (baseline), repeat (candidate), thirdopt (candidate), thirdbase (baseline). System and file caches were neither cleared nor controlled. All model runs were serial. Each heavy command checked available physical memory before launch (72% ceiling) and every 250 ms during execution (abort above 85%). The guard peaked at 81.925% during the suite. Release passed 120/120 enabled CTests, with ProjectionProfile and ProjectionTiming disabled. See release.log, ctest.log and ram.log.

mon.h samples Windows GetProcessMemoryInfo with extended counters and GlobalMemoryStatusEx every 50 ms. The load phase ends after engine creation, prefill ends at the first logits callback, and decode ends on generate return. Steady is the median across decode samples. Samples can miss transients. PeakWorkingSetSize and PeakPagefileUsage are Windows high-water counters across the process, including setup and teardown. PrivateUsage measures commit, which can include driver commitments. Private WS measures resident private pages. Total WS includes mapped and shared pages. Their difference cannot identify individual GGUF pages. Windows can trim private pages as the baseline hits its cap. System usage includes unrelated processes. Units are MiB except percentages, with RAM percentage differences in percentage points. Negative savings denote increases.

## Results

Across three pairs the candidate saved 2,442 to 2,482 MiB of peak system RAM (10.0 to 10.1% of baseline used memory) and about 55% of peak process WS. Load peak private WS fell about 34 MiB. Peak private commit increased 160.48 MiB, decreased 65.42 MiB, then increased 34.03 MiB. There is no reliable private commit saving. Median decode private WS increased in every pair as mapped-page pressure declined. The combined comparison cannot isolate the effect of each change. No VRAM budget reduction, system-wide cache flush or forced trimming was used.

All six runs matched 30/30 raw rows and 30/30 token IDs against the first baseline. Every prompt's three-run median and all three aggregate rates improved for both phases. One of 36 individual phase comparisons regressed (pair 2, 33+ decode, 12.95 to 12.00 steps/s). In pair 3 with order reversed that case improved from 13.70 to 19.44. A strict guarantee of no slowdown on every run is unproven. Keep the new streaming behavior opt-in. No sustained decode or generalization to other workloads is claimed. After teardown nvidia-smi reported P8 with 2,298 MiB used and 10% device utilization on the shared desktop, with no benchmark process left.

| Prompt | Median prefill baseline | Candidate | Median decode baseline | Candidate |
|---|---:|---:|---:|---:|
| 33 | 3.085 | 8.165 | 7.589 | 15.126 |
| 33+ | 13.348 | 21.916 | 12.947 | 14.705 |
| 257 | 16.850 | 26.939 | 3.867 | 9.238 |
| 257+ | 10.322 | 18.619 | 6.967 | 12.801 |
| 1025 | 21.731 | 29.588 | 9.845 | 12.690 |
| 1025+ | 14.742 | 21.888 | 10.286 | 14.190 |
| Aggregate | 17.715 | 27.206 | 7.588 | 13.239 |

## Pair 1

| Metric | base | opt | Saved | Saved % |
|---|---:|---:|---:|---:|
| Peak PrivateUsage | 11468.73 | 11629.22 | -160.48 | -1.40 |
| Peak private WS | 239.31 | 277.68 | -38.37 | -16.03 |
| Peak WS | 6144.00 | 2747.60 | 3396.41 | 55.28 |
| Peak system used | 24403.88 | 21961.91 | 2441.96 | 10.01 |
| Peak RAM % | 74.68 | 67.21 | 7.47 | 10.01 |
| PeakPagefileUsage | 11475.16 | 11633.66 | -158.50 | -1.38 |
| PeakWorkingSetSize | 6144.01 | 2752.39 | 3391.62 | 55.20 |
| Load peak PrivateUsage | 11326.26 | 11484.68 | -158.41 | -1.40 |
| Load peak private WS | 236.95 | 202.55 | 34.40 | 14.52 |
| Load peak WS | 2706.56 | 2672.17 | 34.39 | 1.27 |
| Load peak system used | 20963.77 | 20759.35 | 204.41 | 0.98 |
| Load peak RAM % | 64.15 | 63.53 | 0.63 | 0.98 |
| Prefill peak PrivateUsage | 11463.50 | 11622.09 | -158.59 | -1.38 |
| Prefill peak private WS | 239.31 | 272.98 | -33.67 | -14.07 |
| Prefill peak WS | 6144.00 | 2742.90 | 3401.11 | 55.36 |
| Prefill peak system used | 24403.88 | 21961.91 | 2441.96 | 10.01 |
| Prefill peak RAM % | 74.68 | 67.21 | 7.47 | 10.01 |
| Decode peak PrivateUsage | 11468.73 | 11629.22 | -160.48 | -1.40 |
| Decode peak private WS | 120.79 | 277.68 | -156.89 | -129.89 |
| Decode peak WS | 6144.00 | 2747.60 | 3396.41 | 55.28 |
| Decode peak system used | 24372.00 | 21923.25 | 2448.76 | 10.05 |
| Decode peak RAM % | 74.58 | 67.09 | 7.49 | 10.05 |
| Decode median PrivateUsage | 11428.84 | 11587.32 | -158.48 | -1.39 |
| Decode median private WS | 92.44 | 239.68 | -147.24 | -159.28 |
| Decode median WS | 6143.96 | 2709.60 | 3434.36 | 55.90 |
| Decode median system used | 24332.69 | 21857.24 | 2475.45 | 10.17 |
| Decode median RAM % | 74.46 | 66.89 | 7.58 | 10.17 |

| Prompt | Prefill base | Prefill candidate | Decode base | Decode candidate |
|---|---:|---:|---:|---:|
| 33 | 1.81756 | 6.1746 | 4.1516 | 11.8367 |
| 33+ | 5.33407 | 15.6193 | 5.40291 | 14.7048 |
| 257 | 9.62552 | 23.2013 | 3.16722 | 6.32728 |
| 257+ | 7.01949 | 17.3039 | 5.32071 | 12.8006 |
| 1025 | 20.8388 | 29.588 | 9.84482 | 12.5449 |
| 1025+ | 14.6874 | 22.5525 | 10.2861 | 13.3928 |
| Aggregate | 13.550 | 25.349 | 5.317 | 11.049 |


## Pair 2

| Metric | reverse | repeat | Saved | Saved % |
|---|---:|---:|---:|---:|
| Peak PrivateUsage | 11507.09 | 11441.66 | 65.42 | 0.57 |
| Peak private WS | 239.16 | 277.38 | -38.21 | -15.98 |
| Peak WS | 6144.00 | 2746.83 | 3397.17 | 55.29 |
| Peak system used | 24479.21 | 21997.71 | 2481.50 | 10.14 |
| Peak RAM % | 74.91 | 67.32 | 7.59 | 10.14 |
| PeakPagefileUsage | 11507.14 | 11448.13 | 59.01 | 0.51 |
| PeakWorkingSetSize | 6144.01 | 2751.59 | 3392.42 | 55.22 |
| Load peak PrivateUsage | 11358.46 | 11299.03 | 59.43 | 0.52 |
| Load peak private WS | 236.94 | 202.30 | 34.64 | 14.62 |
| Load peak WS | 2706.09 | 2671.46 | 34.63 | 1.28 |
| Load peak system used | 20680.34 | 20544.28 | 136.06 | 0.66 |
| Load peak RAM % | 63.29 | 62.87 | 0.42 | 0.66 |
| Prefill peak PrivateUsage | 11495.45 | 11436.43 | 59.02 | 0.51 |
| Prefill peak private WS | 239.16 | 272.72 | -33.56 | -14.03 |
| Prefill peak WS | 6144.00 | 2742.18 | 3401.82 | 55.37 |
| Prefill peak system used | 24475.60 | 21997.71 | 2477.89 | 10.12 |
| Prefill peak RAM % | 74.90 | 67.32 | 7.58 | 10.12 |
| Decode peak PrivateUsage | 11507.09 | 11441.66 | 65.42 | 0.57 |
| Decode peak private WS | 121.43 | 277.38 | -155.95 | -128.43 |
| Decode peak WS | 6144.00 | 2746.83 | 3397.17 | 55.29 |
| Decode peak system used | 24479.21 | 21910.84 | 2568.37 | 10.49 |
| Decode peak RAM % | 74.91 | 67.05 | 7.86 | 10.49 |
| Decode median PrivateUsage | 11463.36 | 11402.34 | 61.02 | 0.53 |
| Decode median private WS | 97.50 | 240.04 | -142.54 | -146.20 |
| Decode median WS | 6143.95 | 2709.49 | 3434.46 | 55.90 |
| Decode median system used | 24272.26 | 21772.43 | 2499.83 | 10.30 |
| Decode median RAM % | 74.28 | 66.63 | 7.65 | 10.30 |

| Prompt | Prefill base | Prefill candidate | Decode base | Decode candidate |
|---|---:|---:|---:|---:|
| 33 | 3.08454 | 10.1673 | 7.58871 | 18.2147 |
| 33+ | 13.3478 | 26.266 | 12.9469 | 11.9971 |
| 257 | 16.9418 | 29.7938 | 4.24559 | 10.1214 |
| 257+ | 10.3218 | 21.6231 | 6.96654 | 14.3787 |
| 1025 | 21.7312 | 29.5686 | 9.97494 | 13.6191 |
| 1025+ | 14.7419 | 21.841 | 10.109 | 14.1903 |
| Aggregate | 17.715 | 28.021 | 7.621 | 13.319 |


## Pair 3

| Metric | thirdbase | thirdopt | Saved | Saved % |
|---|---:|---:|---:|---:|
| Peak PrivateUsage | 11711.43 | 11745.45 | -34.03 | -0.29 |
| Peak private WS | 239.16 | 277.69 | -38.53 | -16.11 |
| Peak WS | 6144.00 | 2747.14 | 3396.86 | 55.29 |
| Peak system used | 24385.82 | 21923.81 | 2462.00 | 10.10 |
| Peak RAM % | 74.63 | 67.09 | 7.53 | 10.10 |
| PeakPagefileUsage | 11717.86 | 11751.88 | -34.03 | -0.29 |
| PeakWorkingSetSize | 6144.01 | 2751.94 | 3392.07 | 55.21 |
| Load peak PrivateUsage | 11569.03 | 11602.75 | -33.73 | -0.29 |
| Load peak private WS | 236.86 | 202.58 | 34.27 | 14.47 |
| Load peak WS | 2706.01 | 2671.74 | 34.27 | 1.27 |
| Load peak system used | 20669.51 | 20750.39 | -80.88 | -0.39 |
| Load peak RAM % | 63.25 | 63.50 | -0.25 | -0.39 |
| Prefill peak PrivateUsage | 11706.20 | 11740.23 | -34.03 | -0.29 |
| Prefill peak private WS | 239.16 | 273.05 | -33.89 | -14.17 |
| Prefill peak WS | 6144.00 | 2742.50 | 3401.50 | 55.36 |
| Prefill peak system used | 24385.82 | 21923.81 | 2462.00 | 10.10 |
| Prefill peak RAM % | 74.63 | 67.09 | 7.53 | 10.10 |
| Decode peak PrivateUsage | 11711.43 | 11745.45 | -34.03 | -0.29 |
| Decode peak private WS | 120.80 | 277.69 | -156.89 | -129.88 |
| Decode peak WS | 6144.00 | 2747.14 | 3396.86 | 55.29 |
| Decode peak system used | 24262.91 | 21868.52 | 2394.39 | 9.87 |
| Decode peak RAM % | 74.25 | 66.92 | 7.33 | 9.87 |
| Decode median PrivateUsage | 11672.59 | 11707.67 | -35.08 | -0.30 |
| Decode median private WS | 93.18 | 241.56 | -148.38 | -159.24 |
| Decode median WS | 6143.95 | 2711.01 | 3432.93 | 55.88 |
| Decode median system used | 24100.90 | 21809.43 | 2291.47 | 9.51 |
| Decode median RAM % | 73.75 | 66.74 | 7.01 | 9.51 |

| Prompt | Prefill base | Prefill candidate | Decode base | Decode candidate |
|---|---:|---:|---:|---:|
| 33 | 3.08793 | 8.16522 | 7.7425 | 15.1262 |
| 33+ | 13.5112 | 21.9164 | 13.6962 | 19.4445 |
| 257 | 16.8499 | 26.9386 | 3.86661 | 9.23839 |
| 257+ | 11.1093 | 18.6185 | 7.57623 | 12.7899 |
| 1025 | 21.8563 | 30.0037 | 9.53667 | 12.6901 |
| 1025+ | 14.7826 | 21.888 | 10.7496 | 14.2008 |
| Aggregate | 17.792 | 27.206 | 7.588 | 13.239 |


## Allocation evidence and limits

The GGUF contains 256 routed experts per layer (expert.py). The candidate reports 4,145,152 requested pinned bytes from two 2,039,808-byte slots and 65,536 bytes of router scratch. The baseline uses the same projection geometry and an eight-slot maximum under this budget. Its calculated request is 16,384,000 bytes. Savings are 11.67 MiB (74.7%). This accounts for streamer requests only. Driver allocation granularity and other internal pinned buffers are unknown. Logical RAM tier occupancy at prompt boundaries was zero, despite the baseline's 12,659 device-to-host evictions and 36 RAM hits. Staging only skipped those evictions. Logical backing bytes rose from 32,735,363,072 to 32,804,200,448. The candidate counted 17,201 successful positional stages. These counters do not measure disk traffic or physical duplication. The duplicate-weight counter is a constant invariant.

Windows CacheBytes rose from 1,612 to 2,701 MiB and 1,606 to 2,698 MiB across the first two candidate runs, while combined standby fell from 14,331 to 13,305 MiB and 14,446 to 13,260 MiB. Baseline standby changed from 13,616 to 14,505 MiB and 14,447 to 14,444 MiB. These are system-wide before/after snapshots (*-standby.csv). Buffered reads still populate Windows cache. Standby is included in available memory. Do not add cache or standby deltas to private usage or infer model-specific reclamation.

## Local reproduction

Use Windows x64, Visual Studio 18 2026 Build Tools, CMake, Python and psutil. In the commands below, use the baseline source for the first build and harness link. Switch to the candidate source before all.ps1. The baseline executable is statically linked. The candidate harness additionally prints pinned allocation and positional stage counters after each generation. The GPU cores were built from their respective sources. all.ps1 runs the candidate build, relink, suite and first candidate run. run.ps1 sets the common workload flags. All scripts, logs, raw binaries and executable files are local in D:/ram376.

~~~powershell
$d='D:/ram376'
python $d/guard.py cmake -S . -B $d/b -G 'Visual Studio 18 2026' -A x64 '-DAETHER_GTEST_SOURCE_DIR=D:/GitHub Projects/Aether/build/_deps/googletest-src' '-DAETHER_LIBWEBP_SOURCE_DIR=D:/GitHub Projects/Aether/build/_deps/libwebp-src'
python $d/guard.py cmake --build $d/b --config Release --target aether_core -j 2
python $d/guard.py $d/make.cmd /Fe:base.exe
powershell -ExecutionPolicy Bypass -File $d/run.ps1 base base
# Switch source to candidate
powershell -ExecutionPolicy Bypass -File $d/all.ps1
powershell -ExecutionPolicy Bypass -File $d/run.ps1 reverse base
$env:AETHER_MOE_STAGING_ONLY='1'
$env:AETHER_MOE_PREAD='1'
powershell -ExecutionPolicy Bypass -File $d/run.ps1 repeat opt
powershell -ExecutionPolicy Bypass -File $d/run.ps1 thirdopt opt
$env:AETHER_MOE_STAGING_ONLY=$null
$env:AETHER_MOE_PREAD=$null
powershell -ExecutionPolicy Bypass -File $d/run.ps1 thirdbase base
python $d/compare.py base opt reverse repeat thirdopt thirdbase
python $d/summary.py
~~~

Stop after any nonzero exit. The archived guard records are in ram.log. compare.py checks row counts, byte lengths, exact bytes before EOS suppression, generated IDs and prefix hits. The harness rejects nonfinite logits. Each file contains five rows of 248,320 FP32 values. See parity.txt for hashes and IDs. The *.mem columns are phase (3 load, 1 prefill, 2 decode, 0 other), PrivateUsage, PeakPagefileUsage, private WS, WS, PeakWorkingSetSize, used and total physical bytes.
