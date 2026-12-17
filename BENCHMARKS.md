# Aether Benchmarks & Validation

## Policy on Results

1. **Zero fabricated results:** Every number reported in this file comes directly from an executed command on real hardware or an explicit trace simulator, reproducible via `python/aether_tools/` and `scripts/`.
2. **Strict category separation:**
   - `[MEASURED]` — Real hardware measurements collected on local hardware.
   - `[SIMULATED TRACE]` — Deterministic scheduler trace replay (not live hardware timing).
   - `[PENDING HARDWARE]` — Implemented code paths awaiting target OS/GPU hardware or unreleased model weights.

---

## Hardware & Software Profile (Windows Desktop Baseline)

- **OS:** Windows 11 x86-64
- **CPU:** AMD Ryzen 7 5800X (8 cores), 32 GiB system RAM (`34,265,092,096` bytes reported by `aether-cli devices`)
- **GPU:** NVIDIA GeForce RTX 5080 (Blackwell `sm_120`, 16,303 MiB total VRAM)
- **Toolchain:** CMake + MSVC 19.51 Release (`/O2 /arch:AVX2`), CUDA execution via `nvcuda.dll` + PTX 7.5 JIT (no CUDA Toolkit `nvcc` required)
- **PyTorch Parity Environment:** `torch 2.12.1+cpu`, `transformers 5.12.1`
- **Reference Server Baseline:** `llama.cpp` (`llama-server` `-ngl 99 -c 2048`)

---

## Automated Validation Summary `[MEASURED]`

| Suite | Command | Latest Result |
| :--- | :--- | :--- |
| C++ Unit, Format, CUDA, MoE Streaming, Engram, Memory, Scheduler, Quant, Backends, Vision & Reliability | `ctest --test-dir build -C Release --output-on-failure` | **56 / 56 passed** (`3.30 s`) |
| Core Python Parity, Engram (`arXiv:2601.07372`), RoPE Scaling & HTTP/SSE Server API | `python -m pytest tests/python/ -v` *(no model env vars)* | **11 / 11 core passed** (`13.78 s`, `15` env-gated real-model tests skipped) |
| Full Real-Model Python Parity (`Qwen3` / `Qwen3.5` / `mmproj` / `Prefix` / `Constrained`) | `pytest tests/python/ -v` *(v1.0.0 env-gated sweep)* | **25 / 25 passed** (`183.91 s`) |

---

## Numerical Parity & Compression `[MEASURED]`

### 1. Full-Precision / BF16 Logit & Token Parity

| Target | Weight DType | Backend / Ref | Logit Cosine Sim | Max Abs Diff | Top-1 Agreement | Greedy Tokens |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Synthetic `Qwen3ForCausalLM` (2L, GQA, QK-Norm) | `F32` | Aether CPU vs PyTorch | `> 0.99999` | `< 1e-4` | Exact | 8 / 8 exact |
| Synthetic `Qwen3ForCausalLM` (2L, GQA, QK-Norm) | `BF16` | Aether CPU vs PyTorch | `> 0.9999` | `< 1e-2` | Exact | 8 / 8 exact |
| Synthetic `LlamaForCausalLM` (2L, untied head) | `F32` | Aether CPU vs PyTorch | `> 0.99999` | `< 1e-4` | Exact | 6 / 6 exact |
| Real `Qwen3-1.7B` (28L, `151,936` vocab) | `BF16` | Aether CPU vs PyTorch | `0.999978` | `0.139435` | Exact (`12095`) | 6 / 6 exact |
| Real `Qwen3-1.7B` (28L, `151,936` vocab) | `BF16` | Aether CUDA (`sm_120`) vs CPU | `1.0000000` | `0.000017` | Exact (`12095`) | 32 / 32 exact |

### 2. Aether Quantization (`AQ8_0` & `AQ4_0`) on Real `Qwen3-1.7B` `[MEASURED]`

| Format | Compiled Bytes | Orig Bytes (`BF16`) | Avg Bits/Weight | Logit Cosine vs `BF16` | MAE vs `BF16` | Top-1 vs `BF16` | CPU vs CUDA Cosine (`Max Diff`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `AQ8_0` | `2,158,839,808` | `4,063,479,808` | `8.5005` | `0.999966` | `0.05499` | Exact (`358`) | `1.0000000` (`1.3e-5`) |
| `AQ4_0` | `1,143,031,808` | `4,063,479,808` | `4.5007` | `0.994113` | `0.56966` | Exact (`358`) | `1.0000000` (`1.2e-5`) |

---

## Cross-Engine Multi-Workload & Long-Context Benchmarks (`Qwen3-1.7B`) `[MEASURED]`

Reproducible command (`python/aether_tools/benchmark_suite.py`):
- Workloads (7 interactive prompts, `--max-tokens 48 --temp 0.0 --ctx 2048` over streaming SSE): `conversation`, `summarization`, `translation`, `math`, `coding`, `tool_calling`, `structured_json`.
- Long-context stability test (`1,544` prompt tokens, `32` generated tokens on GPU engines).
- Baseline GPU desktop state prior to benchmark runs (`nvidia-smi`): `6,078 MiB` used / `16,303 MiB` total (`119.18 W`).

### GPU HTTP/SSE Server Comparison (RTX 5080, `--ctx 2048`) `[MEASURED]`

| Engine & Format | Cold Ready (`ms`) | Avg Prefill (`tok/s`) | Avg Decode (`tok/s`) | Avg TTFT (`ms`) | Aether Alloc VRAM | `nvidia-smi` Used (`MiB`) | Power (`W`) | Long-Ctx (`1,544` tok) Prefill / Decode (`tok/s`) | Long-Ctx TTFT (`ms`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Aether CUDA (`BF16`)** | `2,712.5` | `80.53` | `80.05` | `402.4` | `4,535,152,128` B (`4.22` GiB) | `10,570` | `178.30` | `60.85` / `46.90` | `25,402.7` |
| **Aether CUDA (`AQ8_0`)** | `1,538.8` | `93.98` | `90.86` | `349.9` | `2,630,512,128` B (`2.45` GiB) | `8,856` | `183.15` | `65.77` / `50.63` | `23,505.3` |
| **Aether CUDA (`AQ4_0`)** | `1,523.2` | `92.12` | `88.58` | `357.8` | `1,614,704,128` B (`1.50` GiB) | `8,101` | `178.64` | `68.61` / `49.92` | `22,533.4` |
| `llama-server` (`BF16.gguf`, `-ngl 99`) | `5,882.5` | `1,456.25` | `130.09` | `80.8` | N/A | `9,960` | `231.18` | `11,529.01` / `117.94` | `177.4` |
| `llama-server` (`Q4_K_M.gguf`, `-ngl 99`) | `1,879.4` | `1,730.55` | `270.77` | `45.9` | N/A | `7,614` | `228.29` | `13,770.35` / `238.66` | `135.6` |

### CPU Spot Check (Ryzen 7 5800X, 8 threads, `--ctx 256 --max-tokens 16`) `[MEASURED]`

| Engine & Format | Prefill (`tok/s`) | Decode (`tok/s`) | TTFT (`ms`) | Mapped Model Bytes | KV State RAM Bytes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Aether CPU (`BF16`)** | `6.71` | `7.46` | `3,131.1` | `4,063,515,592` | `58,720,256` |
| **Aether CPU (`AQ8_0`)** | `6.18` | `7.48` | `3,399.3` | `2,158,874,758` | `58,720,256` |
| **Aether CPU (`AQ4_0`)** | `6.75` | `7.21` | `3,113.3` | `1,143,066,308` | `58,720,256` |

### Engineering Takeaways from Baseline Comparison
- **Startup & Cold Readiness:** Aether's direct `mmap` + driver PTX JIT loads `Qwen3-1.7B` in `1.52 s` (`AQ4_0`) / `1.54 s` (`AQ8_0`) / `2.71 s` (`BF16`), outperforming `llama-server` (`1.88 s` `Q4_K_M`, `5.88 s` `BF16`).
- **Numerical & Output Equivalence:** Across all 7 workloads, greedy `Aether CUDA BF16` and `Aether CUDA AQ8_0` match `llama-server BF16` output cleanly.
- **Bottleneck Identified (v0.1 baseline vs v1.0.0):** The v0.1 baseline ran prompt processing token-by-token through `forward_token` (`~61–94 tok/s`), whereas `llama.cpp` uses batched cuBLAS/GEMM prompt processing (`1,456–13,770 tok/s`). In v1.0.0 below, 8-token batched PTX prefill raised RTX 5080 prefill to `526.4–694.6 tok/s` (`~6.5x` over v0.1) and decode to `132.5–136.1 tok/s`; further headroom remains via shared-memory tiled GEMMs and warp-level `dp4a` MMVQ kernels.

---

## Aether v1.0.0 RTX 5080 Validation (Batched Prefill, Direct GGUF, `AQ8_0` KV, Speculative & Vulkan) `[MEASURED]`

Reproducible command: `powershell -ExecutionPolicy Bypass -File scripts/run_gpu_validation_1_0.ps1 -ModelPath <model> -Ctx 512 -MaxTokens 64` (17-token prompt, greedy `--temp 0.0`, RTX 5080 `sm_120`).

### 1. Direct GGUF (`Qwen3-1.7B-Q4_K_M.gguf`, `1,282,439,136` B file) `[MEASURED]`

| Configuration | Device | Prefill (`tok/s`) | Decode (`tok/s`) | TTFT (`ms`) | VRAM Allocated (`B`) | Greedy Output Parity | Spec Accepted / Drafted |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| CPU Reference (`F32 KV`) | `Aether CPU Reference Backend` | `3.87` | `3.28` | `4,391.9` | `0` | Baseline (`[576,14311,1265,2924,279,2701,5424,1447]`) | `0 / 0` |
| CUDA (`F32 KV`, batched b8) | `NVIDIA GeForce RTX 5080 (sm_120)` | `694.63` | `136.10` | `24.6` | `1,396,043,264` | **64 / 64 exact match vs CPU** | `0 / 0` |
| CUDA (`AQ8_0 KV`, batched b8) | `NVIDIA GeForce RTX 5080 (sm_120)` | `585.83` | `121.44` | `29.2` | `1,309,797,888` | **8 / 8 prefix match vs CPU** | `0 / 0` |
| CUDA (`AQ8_0 KV`, `--speculative`) | `NVIDIA GeForce RTX 5080 (sm_120)` | `653.32` | `93.45` | `26.2` | `1,309,797,888` | **64 / 64 exact match vs CUDA `AQ8_0`** | `20 / 40` |

### 2. Hugging Face `BF16` (`Qwen3-1.7B-hf`, `4,063,515,592` B mapped) `[MEASURED]`

| Configuration | Device | Prefill (`tok/s`) | Decode (`tok/s`) | TTFT (`ms`) | VRAM Allocated (`B`) | Greedy Output Parity | Spec Accepted / Drafted |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| CPU Reference (`F32 KV`) | `Aether CPU Reference Backend` | `7.51` | `7.87` | `2,263.1` | `0` | Baseline (`[576,14311,1265,387,304,279,1352,315]`) | `0 / 0` |
| CUDA (`F32 KV`, batched b8) | `NVIDIA GeForce RTX 5080 (sm_120)` | `526.42` | `132.51` | `32.4` | `4,183,035,392` | **64 / 64 exact match vs CPU** | `0 / 0` |
| CUDA (`AQ8_0 KV`, batched b8) | `NVIDIA GeForce RTX 5080 (sm_120)` | `568.25` | `133.73` | `30.1` | `4,096,790,016` | Exact up to tok #7 (`1352` -> `1707`) | `0 / 0` |
| CUDA (`AQ8_0 KV`, `--speculative`) | `NVIDIA GeForce RTX 5080 (sm_120)` | `565.00` | `113.04` | `30.2` | `4,096,790,016` | **64 / 64 exact match vs CUDA `AQ8_0`** | `6 / 17` |

- **KV Cache VRAM Reduction (`AQ8_0` vs `F32` at `--ctx 512`):** `86,245,376` B (`82.25` MiB) saved on both `Q4_K_M.gguf` (`1,396,043,264` B -> `1,309,797,888` B) and `BF16` (`4,183,035,392` B -> `4,096,790,016` B).
- **Multi-Turn KV Prefix Cache (`Qwen3-1.7B-Q4_K_M.gguf`, `--device cuda --ctx 512`, Turn-2 `prompt_n=73`, `cache_n=53` reused):** Turn-2 TTFT dropped from `134.68 ms` (`--no-prefix-cache`) to `41.53 ms` (**3.24x speedup**) with exact greedy token & text equality.
- **Vulkan Compute (`vkCreateComputePipelines` + Queue Dispatch):** `NVIDIA GeForce RTX 5080` (`16,979,591,168` B device-local memory) enumerated cleanly; clean-room SPIR-V 1.0 push-constant shaders (`kSpvAddInplaceF32`, `kSpvSwigluF32`) compiled and passed `BackendFactoryTest.EnumeratesCpuAndHostAcceleratorsCleanly` (`0.36 s`).

### 3. Broader GGUF Quantization Types (`Qwen3-1.7B`, `--ctx 128`, 8-token greedy CUDA on-load `Q8_0` transcode) `[MEASURED]`

| GGUF Preset | Tested Tensor (`row 0`) | Max Dequant Error vs. `gguf.quants` | CUDA Decode (`tok/s`) | CPU vs. CUDA Greedy Match (2 tok) |
| :--- | :--- | ---: | ---: | :--- |
| `Q4_1` | `token_embd.weight` (`Q4_1`) | `9.31e-10` | `47.90` | **Exact match** |
| `Q5_0` | `token_embd.weight` (`Q5_0`) | `9.31e-10` | `75.86` | **Exact match** |
| `Q5_1` | `token_embd.weight` (`Q5_1`) | `9.31e-10` | `45.17` | **Exact match** |
| `Q2_K` | `token_embd.weight` (`Q2_K`) | `9.31e-10` | `54.27` | **Exact match** |
| `Q3_K_M` | `token_embd.weight` (`Q3_K`) | `9.31e-10` | `39.90` | **Exact match** |
| `Q5_K_M` | `token_embd.weight` (`Q5_K`) | `9.31e-10` | `42.82` | **Exact match** |
| `IQ4_NL` | `token_embd.weight` (`IQ4_NL`) | `7.45e-09` | `43.47` | **Exact match** |
| `IQ4_XS` | `token_embd.weight` (`IQ4_XS`) | `7.45e-09` | `43.52` | **Exact match** |

- **Constrained JSON / Schema / Tool-Call Decoding (`Qwen3-1.7B-Q4_K_M.gguf`, `151,936` vocab on RTX 5080 CUDA):** Unconstrained baseline `17.58 ms/tok` vs `response_format={"type":"json_schema"}` `17.60 ms/tok` = **`0.03 ms/tok` overhead**; valid `json_object`, typed `json_schema` (`{'city': 'Tokyo', 'days': 3, 'units': 'celsius'}`), and required `tool_choice` (`get_weather({'city': 'Osaka', 'unit': 'celsius'})`).

### 4. Native `qwen35` Hybrid Architecture & Full `mmproj` Vision Execution (RTX 5080) `[MEASURED]`

Clean-room CPU + CUDA PTX 7.5 JIT (`sm_120`) execution of `qwen35` hybrid GGUFs (3:1 Gated DeltaNet + gated GQA + partial RoPE / 3D M-RoPE) and GGUF CLIP/ViT + `qwen3vl_merger` multimodal projection, benchmarked offline against `llama.cpp` (`-ngl 99`, `--ctx 512`, `--temp 0`):

| Model / Workload | Prompt / Gen Tokens | Aether Prefill (`tok/s`) | Aether TTFT (`ms`) | Aether Decode (`tok/s`) | Aether VRAM (`bytes`) | Reference `llama.cpp` (`prefill` / `decode tok/s`) | Greedy Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `qwen3.5-2b.Q4_K_M.gguf` | `5` / `64` | `119.14` | `42.18` | `108.38` | `1,298,482,816` | `138.50` / `247.75` | **64 / 64 exact match** |
| `Qwen3.5-4B-Q4_K_M.gguf` | `5` / `64` | `76.45` | `65.63` | `71.35` | `2,974,478,848` | `158.27` / `137.25` | **64 / 64 exact match** |
| `Qwen3.5-4B-Q4_K_M.gguf` + `mmproj-Qwen3.5-4B-BF16.gguf` (`256x256` PNG -> `64` vision tokens) | `89` / `32` max (`--ctx 256`) | `78.96` | `1,127.55` *(ViT + prefill)* | `73.44` | `2,957,505,024` | `llama-mtmd-cli` output match | **Exact (`" red square"`)** |

### v1.1 validation on RTX 5080 (sm_120), 2026-12-18

Run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_gpu_validation_1_1.ps1 -ModelPath <GGUF>` from the repository root. The Release build passed 69/69 enabled CTests in 10.67 s with zero skips. ProjectionProfile and ProjectionTiming are disabled microbenchmarks. The script saves logs and JSON under `benchmarks_out/gpu_1_1_*`.

**Real Qwen3-1.7B-Q4_K_M.gguf** (1,282,439,136 B). Medians of three fresh processes per setting in rotating order, IDs 1 through 97, context 256, 32 greedy tokens, seed 42. All 12 runs returned identical generated IDs. The v1.0 table uses a different workload.

| Requested setting | Prefill tok/s | Decode tok/s | Projection launches per process (b8 / b32 / b64 / DP4A) |
| --- | ---: | ---: | ---: |
| b8 default | 579.90 | 81.09 | 2352 / 0 / 0 / 0 |
| b32 partial | 749.83 | 80.30 | 840 / 378 / 0 / 0 |
| b64 partial | 900.73 | 80.43 | 280 / 126 / 196 / 0 |
| b8 with opt-in DP4A | 518.58 | 62.93 | 2352 / 0 / 0 / 6304 |

The validator reports `requested_mode` separately from `coverage`. Zero launches of the requested kernel means `unsupported`. A tiled run with b8 fallback is `partial`. Otherwise `dispatched` confirms the requested kernel ran. The b8 column counts batched projections of 2 to 8 tokens. DP4A counts successful dot launches across the process. For b64 the prompt includes a 32-token remainder before the final singleton, so large Q4_K projections still use b8 for part of the prompt.

As a fallback check, Qwen3-1.7B-BF16.gguf issued 2,352 b8 launches and zero b32, b64 or DP4A launches per process. The validator marked all three optimized requests `unsupported` even when throughput increased.

Against b8 on Q4_K_M, the b64 setting improved median prefill 55.3% with 0.8% lower median decode. The short run cannot resolve small differences. A separate `python scripts/compare_cuda_projections.py build/Release/aether-cli.exe <GGUF> --rounds 1` check found byte-identical final logits for b32 and b64 versus b8. M3 DP4A changed all 151,936 logits (maximum absolute difference 0.771494) and reduced median decode throughput 22.4%. Matching IDs on one prompt does not establish accuracy parity.

**Synthetic CUDA fixtures** in ChunkedMoe and ChunkedEngram, eight copies of ID 5. Each row times one host call sequence. Serial runs first, then grouped after a continuation and KV reset on the same runner. Warm state and serial per-token logits affect timing.

| Fixture | Serial tok/s | Grouped tok/s | Serial to grouped H2D uploads | H2D bytes | D2H evictions | VRAM hits / lookups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One-slot MoE | 504.63 | 1,722.95 | 32 to 4 | 3,145,728 to 393,216 | 31 to 4 | 0/32 to 0/4 (both 0%) |
| Dense + standalone Engram | 906.84 | 7,213.71 | N/A | N/A | N/A | N/A |

MoE streamer counter deltas count logical expert uploads, without CUDA bus profiling. Lookups sum VRAM hits, RAM hits and backing misses (0+28+4 and 0+2+2). Grouping reduced requests without increasing the hit rate. These fixtures also checked 67-token chunking and continuation parity. No real MoE or trained Engram throughput was measured.

### 5. Standalone Engram (`arXiv:2601.07372`) & CUDA Dynamic MoE Expert Streaming (RTX 5080) `[MEASURED]`

Verified on synthetic parity benchmarks on RTX 5080 (`sm_120`):

- **Standalone Engram (`test_engram` + `test_engram_parity.py`):**
  - **PyTorch Reference Parity (`Qwen3` 2-layer synthetic checkpoint + `ShortConv` + RMSNorm sqrt-gate):** Max absolute logit error **`< 1e-4`** on CPU (`CpuBackend`) and **`< 1e-3`** on RTX 5080 CUDA (`CudaBackend`).
  - **Tiered Table Placement:** Static N-gram tables reside in `SystemRam` / NVMe via `ThreeTierPagedTable` background I/O worker (`table_vram_bytes == 0`), deterministically prefetched from input token IDs before Layer 0.
- **CUDA Dynamic MoE Expert Streaming (`CudaMoeStreamingTest.TightVramBudgetStreamsExpertsMatchesCpuAndResizesLive`):**
  - **Workload:** 2-layer, 8-expert (`top-2` + shared expert) MoE Safetensors checkpoint streamed under a tight `256 KiB` expert VRAM cap (`<= 2` of `16` experts resident simultaneously) and compacted mid-session down to `1` resident expert via live `resize_moe_budget`.
  - **Correctness & Residency Invariants:** Max absolute logit diff vs CPU `HybridTransformerModel` **`< 1e-3`**, **`duplicate_weight_bytes == 0`**, active `h2d_transfers` & `d2h_evictions` verified under eviction pressure.

---

## MoE Expert Scheduler Trace Evaluation (`eval-schedulers`) `[SIMULATED TRACE]`

Deterministic multi-phase access trace (`5,120` accesses across `16` layers x `64` experts; capacities `64` VRAM slots / `192` RAM slots):

| Scheduler Policy | VRAM Hit Rate | Combined (VRAM+RAM) Hit Rate | VRAM Hits | RAM Hits | NVMe Misses |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `StaticLayerPlacement` | `6.25%` | `25.00%` | `320` | `960` | `3,840` |
| `LRU` | `40.18%` | `77.07%` | `2,057` | `1,889` | `1,174` |
| `CostAwareAdaptive` | `43.13%` | `77.29%` | `2,208` | `1,749` | `1,163` |
| `LFU-Decay` | `54.88%` | `77.30%` | `2,810` | `1,148` | `1,162` |
| `PredictiveCoActivation` | **`67.60%`** | **`77.52%`** | `3,461` | `508` | `1,151` |

---

## Pending Target-Hardware Validations `[PENDING HARDWARE]`

The following platform backends and large-model checkpoints await target hardware execution:
- **Apple Silicon Mac (24 GB Unified Memory / Metal):** Run `bash scripts/smoke_test_macos.sh` on macOS to verify Objective-C++ `MetalBackend` (`F32`/`BF16`/`F16`/`AQ8_0`/`AQ4_0`) compilation and unified-memory execution.
- **AMD ROCm HIP GPUs:** `HipBackend` dynamically probes `amdhip64` / `libamdhip64.so` and memory/module APIs (`-DAETHER_ENABLE_HIP=ON`); kernel execution awaits a ROCm GPU host.
- **`Qwen4-35B-A3B` Full-Weight Benchmarks vs. `LookAtMyQuant`:** Architecture specs, auto-detected Safetensors MoE execution, adaptive schedulers, and 3-tier paging parity are verified on CPU; end-to-end 35B weight benchmarks await local checkpoint availability.
