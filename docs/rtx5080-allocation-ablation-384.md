# RTX 5080 allocation-only ablation, item 384

The baseline is 8aac48835296417e3d067336c907ca54104249f6. The [prior report](rtx5080-private-commit-382.md) describes the earlier experimental revision 8d789a4. The current variant keeps grouped GPU expert allocations under AETHER_MOE_STAGING_ONLY=1. It restores independent completion events, waits and separate gate and up projections from the baseline. A partial allocation group is discarded on event creation failure. A live shrink can still evict extra entries when it crosses a group.

## Design

The earlier six-case runs tested grouped allocation plus shared fences, then both plus joint projection. Neither combination consistently improved prefill and decode. This follow-up selected allocation alone before collecting new timing data. The CUDA allocation probe had attributed 8,047 MiB of private commit to the device slot allocations with the GGUF already closed. That result motivated retaining the allocation change while restoring the execution path. The prior variants were measured at different times. Differences across sets do not isolate a causal effect of either scheduling change.

The new runs are A1, B1, B2, A2 in that order. A is the unchanged Release executable from D:/pc382, SHA-256 089EE223D15187B8F5872B073C4C9C09E7F95C6A32A5605F1D80EA8BA60F9A35. B links the revised Release library. Both use the same opt.cpp harness on RTX 5080 sm_120, Qwen3.6-35B-A3B-UD-Q4_K_M.gguf, context 1152, AQ4 KV, two CPU threads, 6 GiB maximum working set, 10 GiB VRAM and 256 MiB expert RAM. Both set AETHER_MOE_PREAD=1 and AETHER_MOE_STAGING_ONLY=1. No runs were discarded.

Each process uses prompts of 33, 257 and 1025 consecutive IDs starting at 1000 + length. Each plus case appends 17 copies of ID 2123. Five greedy samples per case give four timed decode forwards. Rates are 2,681 prefill tokens or 24 decode steps divided by total seconds for that phase, including sampling and capture in decode. A short decode phase is sensitive to outliers. File caches and desktop activity were uncontrolled.

## Measurements

Memory is in MiB except RAM %. Commit, private WS and system use are maxima of 50 ms samples. PeakPagefileUsage and peak WS are Windows high-water counters. System use includes unrelated applications.

| Run | Private commit | PeakPagefileUsage | Peak WS | Private WS | System used | RAM % | Prefill tok/s | Decode steps/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a1 | 11729.0938 | 11735.5195 | 2751.2188 | 276.5078 | 19601.0039 | 59.9827 | 32.0567 | 16.4611 |
| b1 | 11333.9453 | 11340.3750 | 2739.7617 | 265.0391 | 19636.8633 | 60.0925 | 34.0387 | 17.8255 |
| b2 | 11302.9961 | 11309.4570 | 2739.3945 | 265.1484 | 20146.3281 | 61.6515 | 33.4023 | 16.8648 |
| a2 | 11393.1484 | 11396.7266 | 2750.9023 | 278.6953 | 21010.6797 | 64.2966 | 30.2678 | 15.0040 |

All four processes matched 30/30 raw float logit rows and 30/30 greedy token IDs byte for byte. Each case had zero prefix hits. The comparison covered 248,320 floats per row before masking.

| Variant vs its original baseline | Forward prefill | Forward decode | Reverse prefill | Reverse decode |
|---|---:|---:|---:|---:|
| Groups and shared fences, prior | -0.83% | -6.95% | -0.85% | +3.07% |
| Groups, shared fences and joint projections, prior | -1.57% | +5.82% | -1.41% | -4.75% |
| Groups alone, current | +6.18% | +8.29% | +10.36% | +12.40% |

Current per-case prefill tok/s and decode steps/s follow in actual run order.

| Case | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 33 | 23.0031 / 26.4761 | 23.4517 / 25.5451 | 23.3269 / 26.346 | 9.67816 / 19.2611 |
| 33+ | 39.4293 / 21.1026 | 42.612 / 23.7385 | 42.3672 / 26.4832 | 37.8515 / 23.9113 |
| 257 | 30.5305 / 11.2447 | 37.8132 / 14.8588 | 36.9025 / 15.0482 | 28.5079 / 10.6605 |
| 257+ | 34.1722 / 16.8167 | 34.4641 / 17.7971 | 35.7338 / 19.9214 | 32.8892 / 14.4641 |
| 1025 | 30.9277 / 15.2528 | 33.7133 / 14.4448 | 33.1513 / 13.2156 | 30.031 / 13.2946 |
| 1025+ | 33.235 / 15.295 | 33.5776 / 15.9727 | 32.4429 / 11.3979 | 32.1924 / 14.707 |

## Decision and limits

Keep grouped allocations opt-in. Sampled private commit fell by 395.15 and 90.15 MiB and peak WS by 11.46 and 11.51 MiB. Pooled decode improved by 10.40% using elapsed times. All twelve prefill comparisons improved. Four of twelve decode comparisons slowed, including both 1025 cases in the reverse pair. The 1025+ reverse case fell from 14.707 to 11.398 steps/s. Strict per-case non-regression remains unmet.

System RAM changed by +35.86 and -864.35 MiB. A2 began at higher RAM usage than B2 and had an unusually slow first prefill. The original baseline itself varied by 335.95 MiB in peak private commit. Two pairs cannot establish repeatability or an isolated decode speedup from allocation grouping. No further trials were selected.

## Verification

Local evidence lives in D:/pc384. See run.py, guardmana26.py, opt.cpp, mon.h, qualify.py, cases.py, results.txt, run.log, individual .log and .mem files, and raw .bin files. The previous pairs remain in D:/pc382. The CUDA Release build used two jobs. Serial CTest passed 120/120 enabled without skips, using D:/models/qwen3/Qwen3-1.7B-Q4_K_M.gguf for RotatedKV.EngineBenchmark. ProjectionProfile and ProjectionTiming were disabled.

Fresh physical RAM checks ranged from 47.99% to 52.74% before stages. The 50 ms guard peaked at 64.30% below the 85% abort threshold. The RTX 5080 was idle at P8 before work. No competing compute job was observed during preflight checks. The final check showed P8, 2,826 MiB used, 3% utilization and no remaining job processes. Desktop load varied and Discord responsiveness was not instrumented.
