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
# Candidate only, no model environment variables required
ctest --test-dir build -C Release -j 1 --output-on-failure
# Standalone parity checks (the validator sets these variables automatically)
$env:AETHER_TEST_QWEN3_Q4_K_M='D:/models/qwen3/Qwen3-1.7B-Q4_K_M.gguf'
$env:AETHER_TEST_QWEN35_Q4_K_M='D:/models/q4/qwen3.5-9b.Q4_K_M.gguf'
build/Release/test_cuda_qwen3.exe
build/Release/test_cuda_qwen35.exe
# Alternatively run scripts/run_gpu_validation_1_1.ps1 -ModelPath <GGUF> per model.
# GGUF architecture and file type select the external Q4_K_M test. BF16 runs
# the general suite and generation workload without a Q4_K_M fixture.
# Both builds, one at a time
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
build/prefill.exe $env:AETHER_TEST_QWEN35_Q4_K_M
```

The harness loads once, uses context 128 and requests three greedy tokens. Round r starts with IDs 1000+r through 1064+r, then appends either 2007 through 2013 or 2011 through 2021 to the original prompt. Discard round zero. Cold throughput uses engine prefill time including candidate snapshot creation. In the corrected build, prefill starts at generation entry before cache lookup, reset or restore. Engine TTFT uses the same start through first token emission, including sampling. The harness prints both `engine_ms` and the independent `first_ms` callback time, which also includes decoding the token to text. No model load or tokenization time. FFXIV and Discord were active, so these short RTX 5080 measurements include variable contention.

## Original results at f09e833

The original callback timings already included restoration. The original engine prefill timer omitted setup and restoration, so the cold rates below use the old interval.

Qwen3.5-9B Q4_K_M, 5,780,090,624 bytes. Free VRAM immediately before baseline, candidate and candidate repeat was 9869, 9871 and 9872 MiB. GPU utilization sampled at those points was 28%, 29% and 28%.

| Metric | 832f02f median | Candidate median | Candidate repeat median |
|---|---:|---:|---:|
| Cold 65 tokens, tokens/s | 55.68 | 130.76 | 150.82 |
| 65+7 first token, ms | 1306.03 | 59.92 | 57.00 |
| 65+11 first token, ms | 1367.45 | 110.38 | 97.61 |
| Measured suffix hits | 0/6 | 6/6 | 6/6 |
| Tokens reused per hit | 0 | 65 | 65 |

All cold requests reported zero hits. Both final runs matched the baseline's generated IDs on all 12 requests each, including warmup. One earlier development run diverged on round 2 at 76 tokens. This did not recur on immediate replay. The final version waits for staged host uploads before nonblocking hybrid compute and tests that case explicitly. The original cause was not isolated.

Release CTest passed 73/73 enabled cases in 20.62 s, zero skipped. ProjectionProfile and ProjectionTiming were disabled. Real CUDA prefill at 7, 8, 9 and 17 tokens recorded 248, 248, 248 and 496 batched projection launches respectively. Maximum absolute logit difference versus serial execution was zero at each length and after the next fixed decode token. Warm generation matched cold logits exactly with a 9-token checkpoint and divergent suffixes, and twice across three output rows for the 65+11 regression. The synthetic fixture also covers CPU caching, disabled caching, replacement, cancellation and forward invalidation. This original run covered floating-point KV and short prompts.

## Validation after the timing correction

The standalone Qwen3.5-9B Q4_K_M test passed in 37.312 s. For both F32 and AQ8_0 KV the maximum absolute logit error against serial execution was zero at lengths 7, 8, 9 and 17 and after the next fixed token. Batched projection counts were 248, 248, 248 and 496 in each format. At each of 7, 8 and 9 tokens the test pins a prompt, then alternates two distinct suffixes of the same length as that prompt. Exact repeats and extensions reported the full pinned length as hits. All three logit rows matched cold execution exactly. Both formats also passed the 65+11 regression. Long contexts remain untested.

An initial validation failed the separate 67-token Engram fixture with a maximum error of 0.00057742. The nonblocking projection stream could consume staged feature uploads before completion. Waiting for those uploads preserved the original 0.0001 tolerance and passed 20 consecutive serial repetitions in 10.63 s.

Release CTest passed 71/71 enabled tests in 7.47 s, zero skipped, with the same two profiling tests disabled. Each clean PowerShell validation used only `-ModelPath`, passed 71 enabled tests and matched the model's first generated ID sequence in all 12 runs.

| Model | CTest seconds | External parity | Requested modes beyond b8 |
|---|---:|---|---|
| Qwen3-1.7B Q4_K_M | 11.35 | Graph vs eager, 2.922 s | b32 and b64 partial, DP4A dispatched |
| Qwen3-1.7B BF16 | 10.68 | Q4_K_M tests inapplicable | b32, b64 and DP4A unsupported |
| Qwen3.5-9B Q4_K_M | 7.69 | Hybrid, 37.312 s | b32 and b64 unsupported, DP4A dispatched |

Corrected RTX 5080 harness run, 10,233 MiB free and 41% utilization before launch. Medians exclude round zero. Cold throughput was 117.273 tokens/s. All six measured suffixes reused 65 tokens. Across all 12 requests the callback followed engine TTFT by at most 0.016 ms at logged precision. GPU contention varied between runs, so these timings do not isolate the cost of restoration.

| Prompt | Hits per request | Engine TTFT (ms) | Callback (ms) |
|---|---:|---:|---:|
| 65 | 0 | 554.462 | 554.467 |
| 65+7 | 65 | 67.888 | 67.892 |
| 65+11 | 65 | 122.779 | 122.784 |
