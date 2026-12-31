# Aether (Runelle 1.1.0 Rewrite — Built on Runelle 1.2 Toolchain)

A standalone, zero-leak, fail-closed rewrite of the Aether local LLM inference engine in **Runelle** (reporting CLI version `1.1.0`), linked with the **Runelle 1.2** portable C11 stdlib/runtime modules (`sys64`, `gpu`, `png`, `runtime-stage4-sys64.c`, `runtime-stage4-cuda.c`) and a minimal portable C11 host bridge (`runtime/aether_host_bridge.c`, `-std=c11 -O2 -Wall -Wextra -Werror`, POSIX `-pthread` + Win32).

## Architecture

| Module | Purpose |
| --- | --- |
| `runtime/aether_host_bridge.c` | Zero-copy read-only `mmap`/`pread` table with 64-bit offsets, portable POSIX `pthread` / Win32 thread pool (`--threads N`, auto CPU cores when `0`), parallel row-tiled matvec & 4-token batched prefill GEMM (`aether_gemm_mmap`, `aether_linear_batch_f32`), IEEE-754 `f32`/`f16`/`bf16` conversion, fused `F32`/`F16`/`BF16`/`AQ8_0`/`AQ4_0`/`AQ4_1`/`AQ2_0`/`AQ6_0`/`AQ5_0`/`AQ3_0`/`TRELLIS2`/`Q4_K`/`Q6_K` dot-product & matvec kernels, LoRA linear helper, Vision preprocessing & ViT math helpers (Base64, BMP/PPM/PGM decode, bilinear resize, patch extraction, 2D pos interp, 2D RoPE, LayerNorm, GELU, attention), FWHT incoherence transform, FIPS 180-4 SHA-256, hardware probe, monotonic ns clock, and loopback-safe TCP sockets. |
| `src/util.runelle` | Stage-4 extern ABI declarations (`<= 8` `Int` args), 64-bit unsigned offset helpers, IEEE-754 scalar helpers, constant-time string compare, strict numeric parsers, zero-leak buffer helpers. |
| `src/json_raw.runelle` | Strict RFC 8259 JSON parser, DOM, and validator (`depth <= 64`). |
| `src/gguf.runelle` | Fail-closed GGUF v2/v3 parser (all 13 metadata types including `GT_F64` to `f32` bits and vision mean/std float arrays, array nesting `<= 8`, `general.alignment` power-of-2 check, `Q4_K` type 12 & `Q6_K` type 14 support, duplicate/overflow/overlap rejection, zero-copy tensor reads, streaming SHA-256). |
| `src/safetensors.runelle` | Fail-closed Safetensors parser (header length `<= 64 MiB`, JSON depth `<= 64`, dtype/shape/`data_offsets` overflow & overlap checks, zero-copy tensor reads, streaming SHA-256). |
| `src/quant.runelle` | Quantization format registry & compiler emitting `weights.aq` + `aether_quant.json` with per-tensor `max_abs`, `rmse`, `cosine_sim`, compression ratio, and SHA-256. Includes `Q4_K` (144 B / 256w), `Q6_K` (210 B / 256w), and FWHT + 2-bit trellis-refined quantization (`trellis2`), plus `sys64` kernel wrappers (`q4_k_dot`, `q6_k_dot`, `q8_0_dot`, `q4_0_dot`, `aq2_0_dot`, `f32_rmsnorm`, `f32_softmax`). |
| `src/memory_tiers.runelle` | `ThreeTierPagedTable` enforcing strict single-tier VRAM / Host RAM / NVMe residency, live `resize_budget`, prefix caching, positional KV paging, and self-verifier (`tier_verify_invariant`). |
| `src/schedulers.runelle` | All 5 expert placement/prefetch schedulers (`static`, `lru`, `lfu`, `cost_aware`, `predictive` Markov co-activation prefetch without modifying top-k routing) plus `eval-schedulers` JSON report. |
| `src/tokenizer.runelle` | BPE encode/decode from GGUF metadata (`tokenizer.ggml.tokens` / `tokenizer.ggml.merges`) or vocab vectors with deterministic byte-level fallback. |
| `src/cuda_runner.runelle` | `CudaModelRunner` wrapping Runelle `1.2` `stdlib/stage4/gpu.runelle` + `runtime-stage4-cuda.c` (`init`, `load_ptx`, `launch_q8_matvec`, `launch_rmsnorm`, `launch_softmax`, CUDA graphs, `ipc_export`). Supports `--device auto|cpu|cuda` with automatic CPU fallback on `auto` and a clean error on `cuda` when no GPU is present. |
| `src/lora.runelle` | Fail-closed GGUF LoRA adapter loader (`adapter.type == "lora"`, finite `adapter.lora.alpha` in `[0, 1e9]`, `F32`/`F16`/`BF16`, shape & finite checks, unknown/unpaired rejection) applying `y += (alpha/r) * B(A(x))` across `output`, `attn_q/k/v/output`, `ffn_gate/up/down`, and `deltanet_qkv`. |
| `src/vision.runelle` | Multimodal vision encoder: Base64 + `data:image/...;base64,...` decoder (rejects remote URLs), BMP/PPM/PGM decode via host bridge + PNG decode via Runelle `stdlib/stage4/png.runelle`, bilinear resize + patch extraction + linear projector (GGUF/Safetensors) and ViT encoder path (2D pos interp, 2D RoPE, GELU, spatial merge). |
| `src/transformer.runelle` | Dense Llama-style Transformer with GQA, RoPE, SwiGLU, `Q4_K`/`Q6_K` support, batched prefill (`aether_gemm_mmap` for dense F32-KV models), LoRA application on projections, Top-K MoE (wired to scheduler telemetry), GatedDeltaNet hybrid recurrent state with snapshot rollback, and F32 or `AQ8_0` KV cache with rollback. Supports both GGUF and Safetensors layouts. |
| `src/sampler.runelle` | Temperature / top-k / top-p / min-p / repeat-penalty sampling, finite-state JSON grammar prefix mask, and lossless N-gram speculative decode with KV rollback. |
| `src/gpu_kernels.runelle` | Standalone Runelle `@gpu` kernel module with 6 kernels (`aether_matvec_f32`, `aether_q8_matvec_f32`, `aether_rmsnorm_f32`, `aether_silu_mul_f32`, `aether_rope_f32`, `aether_softmax_f32`) plus built-in `q8_matvec_f32`, `rmsnorm_f32`, `fwht256_f32` declarations. |
| `src/server.runelle` | Fail-closed OpenAI-compatible HTTP/1.1 + SSE server (loopback default, refuses non-loopback without `--api-key`/`AETHER_API_KEY`, header cap `<= 64 KiB`, body cap `<= 32 MiB`, rejects `Transfer-Encoding`, constant-time Bearer/`X-API-Key` auth) with LoRA, Vision, multimodal `image_url`, and dynamic model load/unload endpoints. |
| `src/main.runelle` | CLI supporting `devices`, `eval-schedulers`, `inspect`, `verify`, `quantize`, `forward`, `generate`, `vision`, `bench-kernels`, `serve`, `--version`, and `--help`, plus `--threads`, `--device`, `--lora`, `--vision-model`, `--image`, `--logits-out`, and `--vision-out`. |

## Build & Verification

```bash
cd runelle
./build.sh --check                                           # Runelle static checks + runelle-pkg resolve
./build.sh                                                   # Build target/aether (338,600 bytes)
./build.sh --test                                            # Build & run target/aether_unit_test (48/48 pass)
./build.sh --cross-check                                     # Codegen check: linux-x64, win64, linux-arm64, darwin-arm64
./build.sh --gpu-check                                       # Compile PTX (sm_80, sm_120) + SPIR-V 1.0 (+ spirv-val)
node --test --test-timeout=30000 tests/aether_e2e.test.mjs   # 10/10 E2E tests pass
python3 tests/parity_test.py                                 # Differential Python parity checks
node tests/bench.mjs                                         # 7-trial paired 1T vs MT benchmark
```

## CLI & HTTP/1.1 + SSE Usage

```bash
./target/aether devices --device auto --threads 0 --json
./target/aether eval-schedulers --json
./target/aether inspect model.gguf --json
./target/aether verify model.gguf --json
./target/aether quantize --model model.gguf --out ./out_q4k --format q4_k --json
./target/aether forward --model model.gguf --tokens 1,2,3 --threads 0 --device auto --lora adapter.gguf --logits-out logits.f32 --kv-quant aq8_0 --json
./target/aether generate --model model.gguf --prompt "hello" --max-tokens 16 --speculative --json
./target/aether vision --vision-model mmproj.gguf --image image.png --vision-out features.f32 --json
./target/aether serve --model model.gguf --lora adapter.gguf --vision-model mmproj.gguf --model-id local --host 127.0.0.1 --port 8080
```

HTTP Endpoints:
- `GET /health` (unauthenticated liveness check)
- `GET /props` (includes `vision_loaded`, `lora_loaded`, `lora_adapters`, `device`, `threads`)
- `GET /lora-adapters`
- `GET /v1/models`
- `POST /tokenize`
- `POST /v1/chat/completions` (supports `stream: true` SSE, `response_format: {"type":"json_object"}`, and multimodal `image_url` data URIs)
- `POST /aether/vision`
- `POST /aether/load` (fail-closed model swap)
- `POST /aether/unload`
- `GET /aether/telemetry`
- `POST /aether/budget` (live `resize_budget` with `{ "vram_mb", "ram_mb", "nvme_mb" }`)

## GPU Kernel Status

`src/gpu_kernels.runelle` (6 `@gpu` kernels) compiles cleanly with both Runelle `1.2` GPU backends:
- **PTX 8.0 (`sm_80` and `sm_120`)** via `runellec-ptx` — ready for `sm_80` / `sm_120` deployment (48 KiB each). Note: `ptxas` is not installed in the CPU-only build VM, so assembly verification is skipped automatically when `ptxas` is absent.
- **SPIR-V 1.0** via `runellec-spirv` — validated clean with `spirv-val` (78 KiB).

Runtime CPU fallback runs automatically under `--device auto` when no CUDA driver (`libcuda.so.1` / `nvcuda.dll`) is present; `--device cuda` exits cleanly with an error when no CUDA device is available.

## Verification Matrix

| Check | Result |
| --- | --- |
| `./build.sh --check` | PASS (16/16 `.runelle` files + `runelle-pkg resolve`) |
| `./build.sh` | PASS (`target/aether`, 10,691 lines, 327,165 B Runelle, binary **338,600 B**) |
| C11 runtimes + `aether_host_bridge.c` (`-std=c11 -O2 -Wall -Wextra -Werror`) | PASS (0 warnings, 0 symbol collisions) |
| `./build.sh --test` | PASS (`target/aether_unit_test` 334,504 B, `passed=48 failed=0`) |
| `./build.sh --cross-check` | PASS (4/4: `linux-x64` 321K, `win64` 505K, `linux-arm64` 526K, `darwin-arm64` 450K) |
| `./build.sh --gpu-check` | PASS (PTX `sm_80` 48K, `sm_120` 48K, SPIR-V 1.0 78K `spirv-val` clean) |
| `tests/aether_e2e.test.mjs` | PASS (10/10 tests in 512 ms) |
| `tests/parity_test.py` | PASS (all differential parity checks, see table below) |

## Differential Numerical Parity (`tests/parity_test.py`)

Verified against an independent pure-Python reference using raw IEEE-754 LE `f32` logits (`--logits-out`) and vision features (`--vision-out`):

| Case | Error | Status |
| --- | --- | --- |
| F32 1-token forward | `max_abs = 8.04e-08` | PASS (`< 1e-4`) |
| F32 batched 5-token prefill | `max_abs = 1.42e-07` | PASS (`< 1e-4`) |
| F32 + LoRA (`F32`/`F16`/`BF16`) | `max_abs = 1.46e-07` | PASS (`< 1e-4`) |
| Mixed 2L (`F32`/`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`) | `deq_max_abs = 3.28e-07`, `rmse_vs_f32 = 0.027571` | PASS |
| Per-format `Q8_0` | `deq_max_abs = 4.90e-07`, `rmse_vs_f32 = 0.002916` | PASS |
| Per-format `Q4_0` | `deq_max_abs = 5.40e-07`, `rmse_vs_f32 = 0.043061` | PASS |
| Per-format `Q4_K` | `deq_max_abs = 5.00e-07`, `rmse_vs_f32 = 0.040681` | PASS |
| Per-format `Q6_K` | `deq_max_abs = 3.40e-07`, `rmse_vs_f32 = 0.010203` | PASS |
| Vision projector (`ppm` / `png` / `bmp`) | `max_abs = 4.00e-08` (all 3 formats) | PASS (`< 1e-4`) |

## 7-Trial Paired Benchmark (1-Thread vs Multi-Thread)

Measured on Linux `x86_64` (4 CPU cores, `--threads 1` vs `--threads 0` = 4 threads):

| Metric | Min | Median | Mean | Max |
| --- | ---: | ---: | ---: | ---: |
| Binary size (`target/aether`) | — | **338,600 B** | — | — |
| Cold `devices --json` (ms) | 5.133 | **5.354** | 5.367 | 5.560 |
| Tiny 2L/64d prefill 8-tok cold (ms) | 6.511 | **7.604** | 7.530 | 8.842 |
| Tiny 2L/64d decode 16-tok (tok/s) | 4,000.00 | **5,333.33** | 4,761.90 | 5,333.33 |
| Peak RSS (`generate` 2L/64d) | — | **9,472 KB** | — | — |

`1024x1024` matvec (`10` iters/trial, 7 paired trials, median GFLOP/s):

| Format | 1-Thread Median | 4-Thread Median | 4-Thread Max | Median Speedup |
| --- | ---: | ---: | ---: | ---: |
| `F32` | 1.279 | **3.363** | 3.823 | **2.629x** |
| `AQ8_0` | 1.474 | **4.485** | 4.653 | **3.043x** |
| `AQ4_0` | 1.540 | **4.174** | 4.746 | **2.710x** |
| `AQ2_0` | 1.603 | **4.799** | 4.985 | **2.994x** |
| `Q4_K` | 1.651 | **4.721** | 5.049 | **2.859x** |
| `Q6_K` | 0.973 | **3.121** | 3.395 | **3.208x** |

Quantization accuracy vs `F32` (`1024x1024` matrix):
- `AQ8_0`: `max_abs = 0.018183`, `rmse = 0.005235`
- `AQ4_0`: `max_abs = 0.364810`, `rmse = 0.094499`
- `AQ2_0`: `max_abs = 1.422602`, `rmse = 0.404188`
- `Q4_K`: `max_abs = 0.320444`, `rmse = 0.081317`
- `Q6_K`: `max_abs = 0.065149`, `rmse = 0.019419`

5-Scheduler comparison (16 experts, 4 VRAM slots, 6 RAM slots, 272-access shifted co-activation trace, `routing_unchanged: true`):

| Policy | VRAM Hits | RAM Hits | NVMe Misses | Evictions | Prefetches | Hit Rate | Eff. Latency (us) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static` | 44 | 126 | 102 | 0 | 0 | 0.1618 | 38,530 |
| `lfu` | 146 | 114 | 12 | 138 | 0 | 0.5368 | 9,700 |
| `lru` | 205 | 53 | 14 | 81 | 0 | 0.7537 | 7,890 |
| `cost_aware` | 220 | 39 | 13 | 65 | 0 | 0.8088 | 7,015 |
| `predictive` | 219 | 41 | 12 | 123 | 52 | 0.8051 | **6,780** |
