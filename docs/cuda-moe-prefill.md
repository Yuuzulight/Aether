# CUDA MoE prefill options

Set these environment variables before loading the model. All three are independent.

| Variable | Default | Opt-in behavior |
| --- | --- | --- |
| `AETHER_MOE_PREAD` | Disabled | `1` reads GGUF expert projections directly into an existing host staging slot on Linux. |
| `AETHER_MOE_PREFILL_ROWS` | 8 | `16`, `32` or `64` groups more prompt rows on the Qwen 3.5 hybrid MoE path, including compatible Qwen 3.6 models. Other values select 8. |
| `AETHER_MOE_REUSE_RANK` | Disabled | `1` credits repeated expert use during multi-token prompt processing. |

The reader borrows the mapped file descriptor for the lifetime of the expert views. Keep the model file intact and its mapping alive. Short reads are completed in a loop. On a read failure or unsupported platform, the original copy path rewrites all three projections. No additional staging slot is allocated.

Each expert is staged at most once per layer per window on demand. A 64-row window can share one load across eight tiles when their routes overlap. Wider windows increase scratch memory before the remaining expert budget is calculated. Projection launches retain eight-row tiles and routed results accumulate in the original per-tile expert order, including a partial final tile. The priority bonus is capped at three cache capacities in demand ticks. A fresh prompt ignores old bonuses. Single-token decode, speculative prefetch and verification use ordinary eviction. Resident weights and recency persist across prompts.

These options do not set resource limits. Keep the existing launcher guards, workload exclusion, memory limits, gameplay protection and cancellation policy in place.

## Evidence and limits

The archived recovery run used an RTX 5080, Qwen3.6 35B A3B Q4_K_M, 8192 MiB GPU budget, one staging slot, positional reads and 32 rows. With ranking off versus prefill-only ranking, median time to first token fell from 115.57 to 85.15 seconds cold and from 112.39 to 81.95 seconds with a changed suffix. The experimental cross-phase ranking policy reached 76.62 seconds warm but changed decode eviction. It is excluded. Steady decode differences were small. The archive does not establish a universal best batch width or isolate the benefit of positional reads.

All 66 requests in complete comparison blocks matched greedy IDs and full-logit hashes by input. The interrupted block was excluded. These results predate integration cleanup. The standalone CPU tests cover tile order, tails, ranking transitions, victim selection, mapping moves and platform fallback. Linux is required to test successful positional reads. No model is required for these tests.
