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
| C++ Unit, Format, CUDA, MoE, Memory, Scheduler, Quant, Backends & Reliability | `ctest --test-dir build -C Release --output-on-failure` | **31 / 31 passed** (`1.76 s`) |
| Python Parity, Real Qwen3, GGUF Inspect & HTTP/SSE Server API | `pytest tests/python/ -v` | **8 / 8 passed** (`65.87 s`) |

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
- **Bottleneck Identified:** Aether currently runs prompt processing token-by-token through `forward_token` (`~61–94 tok/s`), whereas `llama.cpp` uses batched cuBLAS/GEMM prompt processing (`1,456–13,770 tok/s`). Similarly, `AQ4_0` decode uses per-block dequantization inside PTX rather than warp-coalesced `dp4a`/shared-memory tiling (`88.6 tok/s` vs `270.8 tok/s`). Adding batched GEMM prefill and warp-level `dp4a` MMVQ kernels is the clear highest-leverage kernel optimization path.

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

## Pending Target-Hardware Validations `[PENDING GPU RUN]`

The following v1.0.0 additions and platform backends await hardware execution (run `powershell -ExecutionPolicy Bypass -File scripts/run_gpu_validation_1_0.ps1 -ModelPath <model>` once your GPU is free):
- **Aether v1.0.0 CUDA Batching, Direct `.gguf` (`Q4_K`/`Q6_K`), & `Q8_0` KV Cache:** Batched 8-token prefill GEMMs (`cuda_ptx_batch.hpp`), direct GGUF CUDA inference, and quantized KV attention (`gqa_attention_kv_q8_0`) are compiled and verified at the PTX entrypoint/CPU level (`AETHER_SKIP_GPU_TESTS=1`); hardware RTX 5080 throughput & parity numbers are `[PENDING GPU RUN]`.
- **Vulkan SPIR-V Compute Shaders:** Structural SPIR-V 1.0 validation passes on CPU (`SpirvModulesPassStructuralValidation`); live Vulkan compute queue execution for `add_inplace` and `swiglu` is `[PENDING GPU RUN]`.
- **Apple Silicon Mac (24 GB Unified Memory / Metal):** Run `bash scripts/smoke_test_macos.sh` on macOS to verify Objective-C++ `MetalBackend` (`F32`/`BF16`/`F16`) compilation and unified-memory execution.
- **AMD ROCm HIP GPUs:** `HipBackend` dynamically probes `amdhip64` / `libamdhip64.so` and memory/module APIs (`-DAETHER_ENABLE_HIP=ON`); kernel execution awaits a ROCm GPU host.
- **`Qwen4-35B-A3B` Full-Weight Benchmarks vs. `LookAtMyQuant`:** Architecture specs, auto-detected Safetensors MoE execution, adaptive schedulers, and 3-tier paging parity are verified on CPU; end-to-end 35B weight benchmarks await local checkpoint availability.
