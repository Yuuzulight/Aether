# RTX 5080 private commit and MoE decode

Base Yuuzulight/Aether 8aac48835296417e3d067336c907ca54104249f6. Local raw evidence and harnesses are in D:/pc382. Windows WDDM, RTX 5080 sm_120, driver 621.14. This change applies only with AETHER_MOE_STAGING_ONLY=1.

## Where the commit went

D:/mana26on.log recorded 11,674.301 MiB of sampled private commit and 2,680.535 MiB peak working set. Neither represents the size of a second host copy of the model. In a separate baseline process, probe.cpp opened and closed the same GGUF, created a CUDA context and pinned buffer, then allocated 3,974 device slots of 2,039,808 bytes each without copying any weights. GetProcessMemoryInfo observations from measure.log follow in MiB.

| Cumulative stage | Private commit | Working set |
|---|---:|---:|
| Start | 0.684 | 4.965 |
| GGUF mapped and parsed | 69.129 | 38.160 |
| GGUF closed | 0.949 | 5.324 |
| CUDA context | 337.328 | 124.543 |
| Pinned 4,145,152 bytes | 341.336 | 128.559 |
| 1,000 device slots | 2394.688 | 131.879 |
| 2,000 | 4410.184 | 134.781 |
| 3,000 | 6425.625 | 137.750 |
| 3,974 | 8388.625 | 140.484 |
| Plus 7,948 untimed CUDA events | 8393.414 | 145.230 |
| Released events and buffers | 572.918 | 125.949 |
| Destroyed context | 267.465 | 34.344 |

The expert allocations alone added 8,047.289 MiB of process commit and 11.926 MiB of WS. This isolates CUDA/driver commitments even with the file closed. Allocation granularity and driver bookkeeping cannot be separated here. The GGUF mapping spans 22,134,528,992 file bytes. Parser-only measurements include that mapping and metadata, excluding tokenizer import. Working set includes shared and file pages. No per-page attribution is implied.

The separate instrumented candidate load (details.cpp, diagnostic header copies exposing counters, detailrun.log) reported 10,736,809,728 bytes of tracked GPU allocation, including 8,106,196,992 expert bytes, 6,635,520 AQ4 KV bytes and 2,804,992 runtime scratch bytes. The balance includes non-expert weights, recurrent state and RoPE. Checkpoint reserve and live checkpoint were zero. The streamer reports two pinned slots and 64 router rows, zero host expert cache, zero duplicate expert bytes and zero D2H evictions. These counters do not exclude internal driver allocations or transient copies. The probe and model are separate processes, so their peaks cannot be added.

## Change and safety

The earlier D:/rtx346/phases.txt profile showed substantial host gaps. The change removes a redundant ready event per device slot and a record per upload. The compute stream waits on the pinned slot's completion event until host reuse establishes completion. Reuse checks the destination still references that event under the cache lock. Both streams drain before shrink. Consumption fences remain in place. The ordinary host cache keeps independent fences because its slots also receive D2H copies.

Aligned device slots use groups of up to 32, bounded at 64 MiB, with a separate minimum slot and single-slot fallback. Shrinking across an allocation discards that group's cache entries and rebuilds the short tail. This can cause additional misses after live resize. The CUDA streaming test checks raw replay at 12, 5, 1 and 8 slots with changing pinned capacity.

## Comparison

D:/pc382/runs.py guards each stage with a fresh 72% RAM ceiling and a 50 ms monitor that kills the process tree at 85%. Both Release builds used two jobs. The same opt.cpp harness linked each revision separately. Both used AETHER_MOE_PREAD=1 and AETHER_MOE_STAGING_ONLY=1, Qwen3.6-35B-A3B-UD-Q4_K_M.gguf, 10 GiB VRAM, 256 MiB expert RAM, two CPU threads, context 1152 and a 6 GiB working-set limit. Each process generated five greedy tokens for each of 33, 257 and 1025 consecutive IDs starting at 1000 + length and again with 17 copies of 2123 appended. There were no prefix hits. Decode rate uses 24 actual forward steps divided by summed decode time, excluding prefill and including sampling and logit capture. System RAM includes other desktop applications. The 50 ms sampler can miss transients. Private commit uses sampled PrivateUsage, with PeakPagefileUsage and PeakWorkingSetSize also reported.

The first candidate grouped allocations and shared fences. In order A1, B1, B2, A2, sampled private commit decreased by 402.1172 and 502.6602 MiB, while decode changed by -6.95% and +3.07% (-2.05% pooled). See first.diff and pairs.py. This mixed result motivated a second change to reduce kernel launch count. The final candidate combines contiguous Q4_K gate and up matrices only for single-row decode with enough temporary output space and at most 512 rows per projection. The two outputs are consumed by SwiGLU before the down projection reuses that row. All 40 layers have the matching pair of 2048 by 512 Q4_K matrices (shapecheck.log). The source path saves one launch per eligible routed expert. This is not a measured kernel timeline.

The final suite ran with AETHER_KV_BENCH_GGUF=D:/models/qwen3/Qwen3-1.7B-Q4_K_M.gguf for RotatedKV.EngineBenchmark. Release CTest passed 120/120 enabled with no skips. ProjectionProfile and ProjectionTiming were disabled. See tests.log. The initial suite had skipped EngineBenchmark before this model was supplied.

A is the unchanged baseline. B is the final candidate. Run order is shown below. All memory columns are MiB except RAM %. Peak private WS is the maximum sampled private resident size. WS peak is the Windows high-water value. Rates use tokens or steps per second.

| Run | Private commit | PeakPagefileUsage | WS peak | Peak private WS | System used | RAM % | Prefill | Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a3 | 11539.1562 | 11545.5781 | 2750.6094 | 276.4180 | 21120.0664 | 64.6314 | 31.0087 | 15.1407 |
| b3 | 11286.6680 | 11293.0859 | 2736.9062 | 262.6992 | 20666.2773 | 63.2427 | 30.5209 | 16.0212 |
| b4 | 11325.1797 | 11331.6406 | 2737.1094 | 262.8906 | 20431.6211 | 62.5246 | 31.9575 | 17.0491 |
| a4 | 11733.0234 | 11739.4453 | 2750.6562 | 276.4648 | 19912.5273 | 60.9361 | 32.4158 | 17.8987 |

qualify.py compared each 248,320-float logit row before masking, plus greedy IDs and prefix hit counts. All four runs matched byte for byte across 30/30 rows and 30/30 IDs. Sampled private commit fell by 252.49 and 407.84 MiB. Peak WS fell by 13.70 and 13.55 MiB. System use changed by -453.79 and +519.09 MiB. Decode changed by +5.82% and -4.75% (+0.70% pooled). Prefill fell by 1.57% and 1.41%. The short comparison fails a strict no-regression requirement.

## Contiguous decode check

A separate follow-up used the same 33-token input with 31 greedy outputs for 30 consecutive decode forwards per process. long.cpp changes only the loop bounds and generation length. The baseline linked the existing Release library in D:/bMana26 from the clean D:/mana26check checkout at the same 8aac4883 revision. See long.py and longstats.py. This check measures a single short-context trajectory and is reported separately.

| Run | Private commit | PeakPagefileUsage | WS peak | Peak private WS | System used | RAM % | Prefill | Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a5 | 11337.7734 | 11337.7891 | 2722.8711 | 248.2969 | 19242.0586 | 58.8843 | 22.5468 | 22.6451 |
| b5 | 11247.8438 | 11268.5312 | 2709.4297 | 225.4102 | 19226.5117 | 58.8367 | 23.3565 | 28.6684 |
| b6 | 11247.1055 | 11267.7969 | 2708.5938 | 226.0703 | 19301.7031 | 59.0668 | 24.2919 | 26.2486 |
| a6 | 11733.4844 | 11754.1719 | 2722.5078 | 239.8320 | 19309.9766 | 59.0921 | 23.6175 | 25.4063 |

All 31/31 raw rows and IDs matched in each process. Consecutive decode improved by 26.60% and 3.32% (+14.44% pooled by elapsed time), with 89.93 and 486.38 MiB less sampled private commit and 13.44 and 13.91 MiB less peak WS. The generated sequence alternates IDs 279 and 82. This repetitive, cache-friendly case is a narrow positive result. Two pairs with uncontrolled filesystem caches and desktop load are insufficient for a confidence interval or a general speed claim. The system RAM differences of 15.55 and 8.27 MiB are small enough to be noise. Keep the change opt-in pending broader latency and prefill qualification.
