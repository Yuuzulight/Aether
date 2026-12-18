# CUDA routed expert streaming, v1.2e

Base `ee18fb9ac0ebe4a393d78ecdb8a37f93542b8f58`. The initial measurements were made at `db4632ba6c78f8f49ef9a0e6383127646e71f6b6`. Run `git log -1 --format=%H -- docs/MOE_AQ2_PREFETCH.md` on this branch to identify the evidence follow-up.

## Scope and ordering

Safetensors manifests can select AQ2_0 independently for routed gate, up and down. Each group of 32 weights uses two half values (scale and minimum) and eight bytes of two-bit codes. The CPU copies these bytes unchanged into pinned staging. The CUDA warp reads each group directly and reconstructs each lane's weight in registers. The private tag is internal to Aether. This does not add a GGUF format or support AQ2 for dense and shared weights.

For single-token decode with an attached scheduler, the streamer requests next-layer candidates after routing and the first demand submission, before shared and routed compute. The worker skips busy staging buffers, active-layer weights and slots with pending DMA or readers. Demand may still wait for staging. A transfer-stream fence protects the previous reader and a compute-stream wait targets only the consumed slot's ready event. The cache lock covers the last reader's event submission. Each new routing decision cancels stale queued work. Work already admitted can finish and remains subject to the same fences and eviction rules.

A prefetch hit counts the first consumption of a speculatively loaded slab. Each other unique expert consumption per forward call counts as a miss, including ordinary resident reuse. Unused counts predictions evicted before consumption. Submitted counts speculative H2D submissions. Skipped includes resident and pressure skips. Completed counts retired queue entries, including cancellation. Byte counters describe successful H2D submissions, with payload grouped by format and alignment padding separate.

## Byte accounting

| Per 32 weights | Codes | FP16 metadata | Total | Effective bits per weight |
|---|---:|---:|---:|---:|
| AQ2_0 | 8 B | 4 B scale and minimum | 12 B | 3 |
| AQ4_0 | 16 B | 2 B scale | 18 B | 4.5 |

AQ2 uses four low-to-high two-bit codes per byte and reconstructs `minimum + scale * code`. AQ4 pairs columns i and i+16 in the low and high nibbles and reconstructs `scale * (code - 8)`. The 2? ratio applies to codes alone. The mandatory AQ2 minimum and both scales give 18/12 = 1.5? for actual bytes. Across 15,360 blocks the AQ2 total is 122,880 code bytes plus 61,440 metadata bytes. AQ4 uses 245,760 plus 30,720.

Both dimensions of an all-AQ2/AQ4 routed expert must be multiples of 32 because the down projection reverses the dimensions. Each matrix therefore contains a multiple of 32 blocks, so its length is a multiple of 384 or 576 bytes respectively. Both satisfy 64-byte alignment. The single H2D request copies the occupied slab length even when the device allocation reserves space for a larger expert. There is no removable H2D padding, extra header or host expansion here. Reaching 2? for equal transfers would require different encoding or less data. The follow-up removes a redundant transfer-stream wait only when the speculative worker has already confirmed reader completion under the cache lock.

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

## Evidence follow-up

The production CUDA matvec was applied to every basis vector of a 17 by 96 matrix for each format. All 1,632 isolated F32 weight bit patterns per format matched CPU dequantization. The 96-column AQ4 case uses the ordinary packed matvec. These results cover the tested finite values and shapes.

For a final nontrivial input, CPU replay of 32 lane-local fused multiply-add accumulators and shuffle sums at offsets 16, 8, 4, 2 and 1 matched all 17 GPU dot products bit for bit in each format. The ordinary CPU F32 dot uses four accumulators and a different summation order. Its maximum absolute difference was 9.53674e-7 in both cases. This isolates a rounding difference with identical weights. It does not attribute every end-to-end logit difference to a specific operation. The original decode errors and submitted bytes above reproduced unchanged, with no tolerance changes.

The one-slot test now blocks cache admission while canceling a duplicate request with invalid IDs mixed in. Only one valid request was accepted. After draining, H2D stayed at 11 and all requests retired. A retry raised H2D to 12. Demand for the other layer evicted that unused prediction, raising unused from one to two and H2D to 13. All 1,024 output elements matched the expected SwiGLU result within the existing 1e-5 threshold. The earlier wrong-expert case checks a zero-weight prediction against a nonzero routed expert. Cancellation does not revoke already submitted DMA.

| Mode | Wall ms | Compute ms | H2D ms | Intersection ms | Intersections | Hits / misses / unused | Submitted / skipped |
|---|---:|---:|---:|---:|---:|---|---|
| Off | 18.9579 | 11.3742 | 0.553312 | 0 | 0/8 | 0 / 9 / 1 | 1 / 0 |
| On | 7.8553 | 4.63466 | 0.506752 | 0.372384 | 8/8 | 8 / 1 / 1 | 9 / 0 |

These counters include the deliberately wrong setup prediction before the eight timed iterations and exclude the later cancellation test. Three repeats gave off/on wall times of 16.0659/19.8963, 24.5782/16.4713 and 14.9152/8.5255 ms. Off had no overlap. On intersected 4, 5 and 7 intervals for 0.488256, 0.566976 and 0.826720 ms respectively. On hit/miss/unused counts were 7/2/1, 8/1/1 and 8/1/1. Off stayed at 0/9/1. Scheduling was variable under concurrent desktop load.

Release focused tests passed 22/22 in 9.005 s. Serial Release CTest passed 79/79 enabled in 15.57 s, zero skipped, with the same two profiling tests disabled.
