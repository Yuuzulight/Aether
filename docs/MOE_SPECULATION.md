# CUDA MoE speculative verification

Use `generate` or `serve` with `--speculative --speculative-draft 4` for greedy N-gram verification. Temperature must be zero and repeat penalty one. Constrained generation, recurrent Qwen3.5, Engram and shifted multimodal positions remain excluded. The draft length is bounded by remaining generation and context space, available history and the CUDA prefill capacity (8 by default).

Each CUDA MoE draft runs as one grouped batch. The existing prefix logits score the first draft token. Each draft row returns the next distribution, including the bonus distribution. Verification stages routed outputs and accumulates them in serial top-k order. It uses decode reductions for projections and unquantized attention. After rejection the runner keeps the matched prefix, then processes the correction. Full acceptance uses the bonus token.

By default all selected experts contribute. A positive `--speculative-expert-cap B` explicitly opts into approximation. Each layer keeps all resident routed experts and the B highest total routed weights among unique offloaded experts, breaking ties by lower ID. Dropped contributions are zero without renormalization. The shared branch always runs when present. The cap never applies to prompt prefill or ordinary decoding. Approximation can change generated tokens and retained KV state. Zero disables the cap and `--speculative-exact` overrides it in either argument order. The corresponding EngineOptions fields are `speculative_expert_cap` and `speculative_exact`.

In generate JSON, `verification_h2d` and `verification_bytes_h2d` count actual expert uploads issued during verification. `verification_dropped_experts` sums unique omissions across layers and batches. `verification_serial_h2d_estimate` replays uncapped row-order routing with a layer-local LRU cache initialized from selected resident experts. It ignores cross-layer eviction and predictive prefetch. Later routes may already reflect approximation. `verification_h2d_saved_estimate` subtracts measured verification copies from that estimate.

## Synthetic reproduction

After a Release build, run these sequentially with the default prefill capacity.

```powershell
build/Release/test_cuda_moe_streaming.exe --gtest_filter=CudaMoeStreamingTest.VerifyDraft:CudaMoeStreamingTest.EngineSpeculativeGreedy:CudaMoeStreamingTest.SlabMixed
python tests/check_moe_spec_cli.py build/Release/aether-cli.exe
```

The CLI check uses the temporary checkpoint written by VerifyDraft. On an RTX 5080, the two-layer F32 fixture with top-2 routing, one device slot, identical prefix, no predictive scheduler and eight repeated draft tokens measured 32 serial expert copies (3,145,728 bytes) versus 4 grouped copies (393,216 bytes). All logit rows matched exactly. The 87.5% reduction reflects high route reuse in this synthetic workload. Real checkpoint traffic, throughput and approximate-mode quality remain unmeasured.
