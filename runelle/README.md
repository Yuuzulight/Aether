# Aether (Runelle 1.1.0 Rewrite)

A standalone, zero-leak, fail-closed rewrite of the Aether local LLM inference engine in **Runelle 1.1.0** backed by a minimal portable C11 host bridge (`runtime/aether_host_bridge.c`, `-std=c11 -O2 -Wall -Wextra -Werror`, POSIX + Win32).

## Architecture

| Module | Purpose |
| --- | --- |
| `runtime/aether_host_bridge.c` | Zero-copy read-only `mmap`/`pread` table with 64-bit offsets, IEEE-754 `f32`/`f16`/`bf16` conversion, fused `F32`/`F16`/`BF16`/`AQ8_0`/`AQ4_0`/`AQ4_1`/`AQ2_0`/`AQ6_0`/`AQ5_0`/`AQ3_0`/`TRELLIS2` dot-product & matvec kernels, FWHT incoherence transform, RMSNorm/RoPE/SiLU/softmax/GQA/Q8_0-KV/GatedDeltaNet math, sampler, FIPS 180-4 SHA-256, hardware probe (`sysconf`, `/proc/meminfo`, `libcuda.so.1`/`nvcuda.dll`), monotonic ns clock, and non-blocking loopback-safe TCP sockets. |
| `src/util.runelle` | Stage-4 extern ABI declarations (`<= 8` `Int` args), 64-bit unsigned offset helpers, IEEE-754 scalar helpers, constant-time string compare, strict numeric parsers, zero-leak buffer helpers. |
| `src/json_raw.runelle` | Strict RFC 8259 JSON parser, DOM, and validator (`depth <= 64`). |
| `src/gguf.runelle` | Fail-closed GGUF v2/v3 parser (all 13 metadata types, array nesting `<= 8`, `general.alignment` power-of-2 check, duplicate tensor rejection, overflow & overlap checks, zero-copy tensor slice reads, streaming SHA-256). |
| `src/safetensors.runelle` | Fail-closed Safetensors parser (header length `<= 64 MiB`, JSON depth `<= 64`, dtype/shape/`data_offsets` overflow & overlap checks, zero-copy tensor reads, streaming SHA-256). |
| `src/quant.runelle` | Quantization format registry & compiler emitting `weights.aq` + `aether_quant.json` with per-tensor `max_abs`, `rmse`, `cosine_sim`, compression ratio, and SHA-256. Includes FWHT + 2-bit trellis-refined quantization (`trellis2`). |
| `src/memory_tiers.runelle` | `ThreeTierPagedTable` enforcing strict single-tier VRAM / Host RAM / NVMe residency, live `resize_budget`, prefix caching, positional KV paging, and self-verifier (`tier_verify_invariant`). |
| `src/schedulers.runelle` | All 5 expert placement/prefetch schedulers (`static`, `lru`, `lfu`, `cost_aware`, `predictive` Markov co-activation prefetch without modifying top-k routing) plus `eval-schedulers` JSON report. |
| `src/tokenizer.runelle` | BPE encode/decode from GGUF metadata (`tokenizer.ggml.tokens` / `tokenizer.ggml.merges`) or vocab vectors with deterministic byte-level fallback. |
| `src/transformer.runelle` | Dense Llama-style Transformer with GQA, RoPE, SwiGLU, Top-K MoE (wired to scheduler telemetry), GatedDeltaNet hybrid recurrent state with snapshot rollback, and F32 or `AQ8_0` KV cache with rollback. Supports both GGUF and Safetensors layouts. |
| `src/sampler.runelle` | Temperature / top-k / top-p / min-p / repeat-penalty sampling, finite-state JSON grammar prefix mask, and lossless N-gram speculative decode with KV rollback. |
| `src/gpu_kernels.runelle` | Standalone Runelle `1.1.0` `@gpu` kernel module (`aether_matvec_f32`, `aether_rmsnorm_f32`, `aether_silu_mul_f32` plus built-in `q8_matvec_f32`, `rmsnorm_f32`, `fwht256_f32` declarations). |
| `src/server.runelle` | Fail-closed OpenAI-compatible HTTP/1.1 + SSE server (loopback default, refuses non-loopback without `--api-key`/`AETHER_API_KEY`, header cap `<= 64 KiB`, body cap `<= 32 MiB`, rejects `Transfer-Encoding`, constant-time Bearer/`X-API-Key` auth). |
| `src/main.runelle` | CLI matching `aether-cli` subcommands (`devices`, `eval-schedulers`, `inspect`, `verify`, `quantize`, `forward`, `generate`, `bench-kernels`, `serve`, `--version`, `--help`). |

## Build & Verification

```bash
cd runelle
./build.sh --check          # Runelle static checks + runelle-pkg resolve
./build.sh                  # Build target/aether (193,544 bytes)
./build.sh --test           # Build & run target/aether_unit_test (34/34 pass)
./build.sh --cross-check    # Codegen check: linux-x64, win64, linux-arm64, darwin-arm64
./build.sh --gpu-check      # Compile PTX (sm_80, sm_120) + SPIR-V 1.0 (+ spirv-val)
node --test --test-timeout=30000 tests/aether_e2e.test.mjs   # 9/9 E2E tests pass
node tests/bench.mjs                                         # 7-trial benchmark
```

## CLI & HTTP/1.1 + SSE Usage

```bash
./target/aether devices --json
./target/aether eval-schedulers --json
./target/aether inspect model.gguf --json
./target/aether verify model.gguf --json
./target/aether quantize --model model.gguf --out ./out_aq4 --format aq4_0 --json
./target/aether forward --model model.gguf --tokens 1,2,3 --kv-quant aq8_0 --json
./target/aether generate --model model.gguf --prompt "hello" --max-tokens 16 --speculative --json
./target/aether serve --model model.gguf --model-id local --host 127.0.0.1 --port 8080
```

HTTP Endpoints:
- `GET /health` (unauthenticated liveness check)
- `GET /props`
- `GET /v1/models`
- `POST /tokenize`
- `POST /v1/chat/completions` (supports `stream: true` SSE and `response_format: {"type":"json_object"}`)
- `GET /aether/telemetry`
- `POST /aether/budget` (live `resize_budget` with `{ "vram_mb", "ram_mb", "nvme_mb" }`)

## GPU Kernel Status

`src/gpu_kernels.runelle` compiles cleanly with both Runelle `1.1.0` GPU backends:
- **PTX 8.0 (`sm_80` and `sm_120`)** via `runellec-ptx` — ready for RTX 5080 (`sm_120`) deployment (27 KiB each). Note: `ptxas` is not installed in the CPU-only build VM, so assembly verification is skipped automatically when `ptxas` is absent.
- **SPIR-V 1.0** via `runellec-spirv --local-size 64` — validated clean with `spirv-val` (41 KiB).

Runtime CPU fallback runs automatically when no CUDA driver (`libcuda.so.1` / `nvcuda.dll`) is present.

## Verification Matrix

| Check | Result |
| --- | --- |
| `./build.sh --check` | PASS (13/13 `.runelle` files + `runelle-pkg resolve`) |
| `./build.sh` | PASS (`target/aether`, 193,544 bytes) |
| `aether_host_bridge.c` (`-std=c11 -O2 -Wall -Wextra -Werror`) | PASS (0 warnings) |
| `./build.sh --test` | PASS (`passed=34 failed=0`, includes 1,200-iter leak stress loop) |
| `./build.sh --cross-check` | PASS (4/4: `linux-x64` 197K, `win64` 304K, `linux-arm64` 314K, `darwin-arm64` 269K) |
| `./build.sh --gpu-check` | PASS (PTX `sm_80` 27K, `sm_120` 27K, SPIR-V 1.0 41K `spirv-val` clean) |
| `tests/aether_e2e.test.mjs` | PASS (9/9 tests in 433 ms) |

## 7-Trial Benchmark

Measured on Linux `x86_64` (4 cores, 16 GiB RAM, single-threaded CPU fallback):

| Metric | Min | Median | Mean | Max |
| --- | ---: | ---: | ---: | ---: |
| Binary size (`target/aether`) | — | **193,544 B** | — | — |
| Cold `devices --json` (ms) | 4.333 | **4.819** | 5.001 | 6.549 |
| `512x512` matvec `F32` (GFLOP/s) | 1.184 | **1.307** | 1.293 | 1.347 |
| `512x512` matvec `AQ8_0` (GFLOP/s) | 1.151 | **1.232** | 1.224 | 1.290 |
| `512x512` matvec `AQ4_0` (GFLOP/s) | 1.332 | **1.428** | 1.444 | 1.544 |
| `512x512` matvec `AQ2_0` (GFLOP/s) | 1.293 | **1.532** | 1.506 | 1.612 |
| Tiny 2L/64d prefill 8-tok cold (ms) | 5.527 | **6.439** | 6.630 | 7.875 |
| Tiny 2L/64d decode 16-tok (tok/s) | 4,000 | **4,000** | 4,571 | 5,333 |
| Peak RSS (`generate` 2L/64d) | — | **9,472 KB** | — | — |

Quantization accuracy vs `F32` (`512x512` matrix):
- `AQ8_0`: `max_abs = 0.012397`, `rmse = 0.003356`
- `AQ4_0`: `max_abs = 0.215828`, `rmse = 0.064871`
- `AQ2_0`: `max_abs = 1.039683`, `rmse = 0.289439`

5-Scheduler comparison (16 experts, 4 VRAM slots, 6 RAM slots, 272-access shifted co-activation trace, `routing_unchanged: true`):

| Policy | VRAM Hits | RAM Hits | NVMe Misses | Evictions | Prefetches | Hit Rate | Eff. Latency (us) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static` | 44 | 126 | 102 | 0 | 0 | 0.1618 | 38,530 |
| `lfu` | 146 | 114 | 12 | 138 | 0 | 0.5368 | 9,700 |
| `lru` | 205 | 53 | 14 | 81 | 0 | 0.7537 | 7,890 |
| `cost_aware` | 220 | 39 | 13 | 65 | 0 | 0.8088 | 7,015 |
| `predictive` | 219 | 41 | 12 | 123 | 52 | 0.8051 | **6,780** |
