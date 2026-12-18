# CUDA routed expert streaming, v1.2e

Base `ee18fb9ac0ebe4a393d78ecdb8a37f93542b8f58`. Run `git log -1 --format=%H -- docs/MOE_AQ2_PREFETCH.md` on the feature branch to identify the measured commit.

## Scope and ordering

Safetensors manifests can select AQ2_0 independently for routed gate, up and down. Each group of 32 weights uses two half values (scale and minimum) and eight bytes of two-bit codes. The CPU copies these bytes unchanged into pinned staging. The CUDA warp reads each group directly and reconstructs each lane's weight in registers. The private tag is internal to Aether. This does not add a GGUF format or support AQ2 for dense and shared weights.

For single-token decode with an attached scheduler, the streamer requests next-layer candidates after routing and the first demand submission, before shared and routed compute. The worker skips busy staging buffers, active-layer weights and slots with pending DMA or readers. Demand may still wait for staging. A transfer-stream fence protects the previous reader and a compute-stream wait targets only the consumed slot's ready event. The cache lock covers the last reader's event submission. Each new routing decision cancels stale queued work. Work already admitted can finish and remains subject to the same fences and eviction rules.

A prefetch hit counts the first consumption of a speculatively loaded slab. Each other unique expert consumption per forward call counts as a miss, including ordinary resident reuse. Unused counts predictions evicted before consumption. Submitted counts speculative H2D submissions. Skipped includes resident and pressure skips. Completed counts retired queue entries, including cancellation. Byte counters describe successful H2D submissions, with payload grouped by format and alignment padding separate.

## Reproduction

Windows, Visual Studio 18 2026, RTX 5080, driver 621.14. FFXIV, Discord and Mnimi were active. Run sequentially.

```powershell
cmake -S . -B build
cmake --build build --config Release --parallel 2
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
build\Release\test_cuda_moe_streaming.exe
ctest --test-dir build -C Release -j 1 --output-on-failure
```

## Synthetic measurements

Five tokens, two layers, top two of eight, hidden 64, intermediate 128, one device slot. All 20 demand uploads per case included the two-byte or four-byte block headers and 64-byte slab alignment (zero extra padding for these shapes). The counters exclude router traffic, D2H and PCIe framing.

| Routed weights | Bytes per upload | Submitted H2D bytes | Max absolute decode logit error vs dequantized CPU |
|---|---:|---:|---:|
| AQ4 | 13,824 | 276,480 | 2.98023e-7 |
| AQ2 | 9,216 | 184,320 | 3.57628e-7 |
| AQ2 with AQ4 up | 10,752 | 215,040 | 2.53320e-7 |

AQ2 saved 92,160 bytes (33.33%). Mixed payload comprised 122,880 AQ2 bytes and 92,160 AQ4 bytes. The separate 9 by 96 dyadic matvec matched CPU exactly. End-to-end decode and prefill use a 1e-3 absolute tolerance.

The timing fixture alternates layers for eight single-slot iterations. Each iteration queues 32 independent 1024 by 1024 F32 matvecs, optionally predicts the next expert via the public API, then executes routed demand and drains both streams. Each AQ2 upload is 1,179,648 bytes. Both modes start with one deliberately wrong prediction and one demand miss outside timing. The counters below include that setup. A separate two-slot check trains the real scheduler and verifies a hit.

| Mode | Wall ms | Compute interval ms | H2D interval ms | Intersection ms | Intersections | Hits / misses / unused | Submitted / skipped predictions |
|---|---:|---:|---:|---:|---:|---|---|
| Off | 14.0212 | 10.1769 | 0.574720 | 0 | 0/8 | 0 / 9 / 1 | 1 / 0 |
| On | 10.4127 | 5.96589 | 0.529536 | 0.222400 | 4/8 | 8 / 1 / 1 | 9 / 0 |

CUDA events bracket each async copy and the independent kernel sequence. Intersection sums the shared time between these event intervals, which can include launch gaps and GPU scheduling delays. It does not establish continuous simultaneous engine activity. Hits alone say nothing about overlap.

Three additional runs with `--gtest_filter=*PrefetchOrderingAndOverlap --gtest_repeat=3` yielded off/on wall times of 7.210/9.093, 7.786/12.868 and 10.304/9.817 ms. On had 3, 1 and 5 intersecting intervals, off had zero throughout. No consistent wall-time gain or real-model throughput claim follows from these short synthetic runs.

The focused executable passed 21/21 in 6.950 s. Release serial CTest passed all 78 enabled tests in 11.85 s with zero skips and zero failures. The two disabled tests were CudaBackendTest.ProjectionProfile and CudaBackendTest.ProjectionTiming. External GGUF executables are outside CTest and were not run.
