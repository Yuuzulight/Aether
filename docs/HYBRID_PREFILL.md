# Qwen3.5 CUDA prefill and hybrid prefix reuse

The CUDA runner batches up to eight rows for projections, gated attention, causal GQA and dense FFN. Partial RoPE uses the original per-position kernel. Convolution and DeltaNet updates still run one row at a time on the same stream inside each layer. No fused parallel recurrence is claimed.

Generation pins one prompt per engine. Its KV rows remain in place while suffixes append. The checkpoint holds each layer's recurrent matrix and convolution history plus the final prompt logits for exact repeats. CPU uses copies of RecurrentDeltaLayerState. CUDA uses one device allocation subject to the runner VRAM budget and skips caching on allocation failure. A shorter or divergent prefix replaces the entry on a successful cold prefill. Suffixes do not promote or accumulate. Errors, forward-only calls, Engram changes and multimodal generation invalidate the key. No reuse with Engram or CPU requests beyond the configured context.

## Reproduction

Use x64 VS developer PowerShell in separate clean trees at 832f02f5cc134192ee2fa141daddf5f9e675ee70 and the candidate. Copy scripts/hybrid_prefill.cpp from the candidate into the baseline scripts directory. Run each build to completion before the next build or GPU command.

```powershell
$env:CL='/MP1'
$env:CMAKE_BUILD_PARALLEL_LEVEL='2'
cmake -S . -B build
cmake --build build --config Release --parallel 2
cl /EHsc /std:c++20 /MD /O2 /arch:AVX2 /Iinclude scripts/hybrid_prefill.cpp build/Release/aether_core.lib build/_deps/libwebp-build/Release/libwebpdecoder.lib ws2_32.lib /Fobuild/bench.obj /Febuild/prefill.exe
$env:AETHER_SKIP_GPU_TESTS='0'
$env:AETHER_TEST_QWEN3_Q4_K_M='D:/models/qwen3/Qwen3-1.7B-Q4_K_M.gguf'
$env:AETHER_TEST_QWEN35_Q4_K_M='D:/models/q4/qwen3.5-9b.Q4_K_M.gguf'
# Candidate only
ctest --test-dir build -C Release -j 1 --output-on-failure
# Both builds, one at a time
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
build/prefill.exe $env:AETHER_TEST_QWEN35_Q4_K_M
```

The harness loads once, uses context 128 and requests three greedy tokens. Round r starts with IDs 1000+r through 1064+r, then appends either 2007 through 2013 or 2011 through 2021 to the original prompt. Discard round zero. Cold throughput uses engine prefill time including candidate snapshot creation. First-token time spans entry to generate through the first callback, including reset or restore and sampling. No model load or tokenization time. FFXIV and Discord were active, so these short RTX 5080 measurements include variable contention.

## Results

Qwen3.5-9B Q4_K_M, 5,780,090,624 bytes. Free VRAM immediately before baseline, candidate and candidate repeat was 9869, 9871 and 9872 MiB. GPU utilization sampled at those points was 28%, 29% and 28%.

| Metric | 832f02f median | Candidate median | Candidate repeat median |
|---|---:|---:|---:|
| Cold 65 tokens, tokens/s | 55.68 | 130.76 | 150.82 |
| 65+7 first token, ms | 1306.03 | 59.92 | 57.00 |
| 65+11 first token, ms | 1367.45 | 110.38 | 97.61 |
| Measured suffix hits | 0/6 | 6/6 | 6/6 |
| Tokens reused per hit | 0 | 65 | 65 |

All cold requests reported zero hits. Both final runs matched the baseline's generated IDs on all 12 requests each, including warmup. One earlier development run diverged on round 2 at 76 tokens. This did not recur on immediate replay. The final version waits for staged host uploads before nonblocking hybrid compute and tests that case explicitly. The original cause was not isolated.

Release CTest passed 73/73 enabled cases in 20.62 s, zero skipped. ProjectionProfile and ProjectionTiming were disabled. Real CUDA prefill at 7, 8, 9 and 17 tokens recorded 248, 248, 248 and 496 batched projection launches respectively. Maximum absolute logit difference versus serial execution was zero at each length and after the next fixed decode token. Warm generation matched cold logits exactly with a 9-token checkpoint and divergent suffixes, and twice across three output rows for the 65+11 regression. The synthetic fixture also covers CPU caching, disabled caching, replacement, cancellation and forward invalidation. These tests cover default floating-point KV and short prompts. Quantized KV and long-context performance were not separately qualified.
