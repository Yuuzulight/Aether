# CUDA MoE prefill options

Set these environment variables before loading the model. These options are independent.

| Variable | Default | Opt-in behavior |
| --- | --- | --- |
| `AETHER_MOE_PREAD` | Disabled | `1` reads GGUF expert projections directly into an existing host staging slot on Linux or Windows. Windows uses buffered synchronous reads at explicit offsets. |
| `AETHER_MOE_STAGING_ONLY` | Disabled | `1` skips copying evicted experts back to RAM and limits pinned expert staging to two slots (one with a smaller budget). Repeated misses may increase backing reads. |
| `AETHER_MOE_PREFILL_ROWS` | 8 | `16`, `32` or `64` groups more prompt rows on the Qwen 3.5 hybrid MoE path, including compatible Qwen 3.6 models. Use `full` for an entire multi-token CUDA MoE prompt. Other values select 8. |
| `AETHER_MOE_REUSE_RANK` | Disabled | `1` credits repeated expert use during multi-token prompt processing. |

The reader borrows the mapped file descriptor or handle for the lifetime of the expert views. Keep the model file intact and its mapping alive. Short reads are completed in a loop. On a read failure or unsupported platform, the original copy path rewrites all three projections. No additional staging slot is allocated.

Each expert is staged at most once per layer per window on demand. A 64-row window can share one load across eight tiles when their routes overlap. Wider windows increase scratch memory before the remaining expert budget is calculated. Projection launches retain eight-row tiles and routed results accumulate in the original per-tile expert order, including a partial final tile. The priority bonus is capped at three cache capacities in demand ticks. A fresh prompt ignores old bonuses. By default single-token decode, speculative prefetch and verification use ordinary eviction. Resident weights and recency persist across prompts.

These options do not set resource limits. Keep the existing launcher guards, workload exclusion, memory limits, gameplay protection and cancellation policy in place.

## Experimental full prompt mode

`AETHER_MOE_PREFILL_ROWS=full` keeps eight rows of permanent scratch. Longer prompts borrow space from the expert cache for one aligned allocation sized to the supplied prompt or uncached suffix. Routed outputs alone need four bytes times prompt length times top-k times hidden width. The runner checks the configured context against kernel index limits and rejects a prompt that cannot fit alongside one expert.

The runner drains prefetch before shrinking the cache and fences compute before releasing scratch. It restores the permanent pointers and expert budget on success or failure. Regrown slots start empty. A subsequent prompt repeats the same transition. When reuse ranking is enabled, only the final 64 rows contribute to the full-window reuse bonus, avoiding saturation on long prompts. Layers share one ranking origin and the final eight rows receive extra weight. Decode touches replace prompt scores with ordinary recency. Full-mode decode drops evictions to backing storage to keep pinned slots available for demand reads.

The router reuses 64 pinned rows. Each layer groups all assignments before submitting demand loads and suppresses next-layer speculation. With at least two pinned and two device slots the copy stream can stage the next expert while the compute stream reads the current one. Full mode drops device victims to backing storage to avoid extra return traffic. A single slot uses serial submission. The driver API issues `cuMemcpyHtoDAsync_v2`. Host reuse waits for DMA completion, readers wait for readiness and device overwrites wait for consumption.

The standalone CPU suite (`-DAETHER_MOE_CPU_TESTS_ONLY=ON`) checks scheduling and synthetic replay. The CUDA streaming suite checks repeated wide prompts, decode, budget failure and scratch recovery. Compare default and full logits, greedy IDs, per-layer demand transfers, memory peaks and copy/compute timelines with one and two slots, including partial tails and prefix reuse.

## Evidence and limits

The archived recovery run used an RTX 5080, Qwen3.6 35B A3B Q4_K_M, 8192 MiB GPU budget, one staging slot, positional reads and 32 rows. With ranking off versus prefill-only ranking, median time to first token fell from 115.57 to 85.15 seconds cold and from 112.39 to 81.95 seconds with a changed suffix. The experimental cross-phase ranking policy reached 76.62 seconds warm but changed decode eviction. It is excluded. Steady decode differences were small. The archive does not establish a universal best batch width or isolate the benefit of positional reads.

All 66 requests in complete comparison blocks matched greedy IDs and full-logit hashes by input. The interrupted block was excluded. These results predate integration cleanup. The standalone CPU tests cover tile order, tails, ranking transitions, victim selection, mapping moves and platform fallback. Linux is required to test successful positional reads. No model is required for these tests.
