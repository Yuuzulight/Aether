# Project Aether — Phase 0 Research & Audit Report

## 1. Audit of Mana (`Yuuzulight/Mana`)

Inspected directly from Mana's latest source tree (commit `dbbc0fa3` on `project_aether_inference_engine` worktree):

### 1.1 Current Inference Architecture
Mana runs local LLM inference primarily via a persistent `llama-server` child process managed by `node-bot/ai/llama-server-runtime.js` and its modular helpers under `node-bot/ai/llama/`:
- `model-discovery.js`: resolves `llama-server` binaries, profiles (`default`, `fast`, `quality`, `coding`, `background`), vision `mmproj` files, and dynamic LoRA adapters (`companion`, `assistant`).
- `server-config.js`: computes VRAM swap guards, speculative decoding flags (`ngram-simple`, `ngram-mod`, `ngram-map-k`, `draft-simple`, `draft-eagle3`), KV cache quantization (`-ctk`/`-ctv`), host prompt cache caps (`--cache-ram`), and prefix reuse (`--cache-reuse`).
- `server-startup.js`: reserves resources through `resource-coordinator.js`, spawns `llama-server`, polls `/health`, adopts existing servers via `/props`.
- `lifecycle.js`: manages idle shutdown, vision `mmproj` idle unload, gaming model swap (`setGaming`), context resizing (`withContextSize`), and turn cancellation.
- `completions.js`, `tool-calls.js`, `sampler-presets.js`: builds OpenAI-compatible chat completions, streams SSE chunks to TTS sentence chunkers, strips/extracts `<think>` reasoning blocks, repairs malformed JSON/XML tool calls (`<function=...><parameter=...>`), and applies per-task sampler presets (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `dry_*`, `xtc_*`).
- `local-llama-runtime.js`: legacy one-shot `llama-cli` fallback when `llama-server` is unavailable.

### 1.2 HTTP & Runtime Contract Consumed by Mana
Aether Phase 7 must preserve compatibility with these endpoints and fields:
- `GET /health`
- `GET /props` (`model_path`, `default_generation_settings.n_ctx`)
- `POST /tokenize` (`{ content }` -> `{ tokens }`)
- `POST /v1/chat/completions` (streaming SSE & non-streaming JSON, `messages`, multimodal `image_url`, `tools`, JSON Schema `response_format`, `thinking_budget_tokens`, `chat_template_kwargs.enable_thinking`, `timings.cache_n` & `timings.prompt_n`)
- `GET` / `POST /lora-adapters` (hot-switching `companion` / `assistant` scales)

### 1.3 Operational Bottlenecks Observed in Mana
1. **Whole-Process Restarts on State Transitions:** Switching model profiles, dropping vision `mmproj` after idle timeout, resizing context for self-work (`withContextSize`), or swapping to a lightweight gaming model (`setGaming`) currently kills and respawns the entire `llama-server` process.
2. **VRAM / RAM Duplication & Unified Memory Pitfall:**
   - Using `mmap` with full GPU offload caused `llama-server` to map ~5 GB into process working set on a 32 GB Windows box (driving system RAM from 79% to 95%+), forcing Mana to default to `--load-mode none` / `--no-mmap` and forfeit warm OS page-cache switches.
   - Enabling `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` on the RTX 5080 host left ~5 GB of system RAM committed to no process after server stop (4 of 4 runs), forcing it off by default.
   - Uncapped host prompt cache (`8 GiB` default) grew working set from 0.9 GB to 4.6 GB over a session, requiring `--cache-ram 1024` (and `256` while gaming).
3. **Multi-Workload Co-Residency Budgets (`node-bot/utils/exact-vram-quant-profiler.js` & `resource-coordinator.js`):**
   - Mana shares a 16 GB GPU (`RTX 5080`, 16,303 MiB) concurrently with TTS (~3.0 GB), STT (~1.0 GB), Embedder (~0.65 GB), Live2D desktop renderer (~1.8–6.6 GB during gaming), optional vision `mmproj` (~0.64 GB), and KV cache (~0.3–2.0 GB).
   - `resource-coordinator.js` enforces atomic leases over `ramMb`, `vramMb`, and `cpu` with interactive chat priority over background self-work.

**Design Implication for Aether:** Aether should support **live, zero-restart VRAM budget reconfiguration**, explicit separation of hot VRAM residency vs. bounded RAM/NVMe streaming (avoiding OS page-cache bloat and unattributed driver allocations), prefix KV pinning for Mana's stable system/tool prompts, and dynamic attachment/detachment of vision projectors and LoRA adapters.

---

## 2. Target Architecture Verification: `Qwen4-35B-A3B`

Verified from official Hugging Face model specifications (`model_type: "qwen4_moe"`, `Qwen4MoeForConditionalGeneration`, Apache 2.0):

| Parameter / Component | Verified Specification |
| :--- | :--- |
| **Modalities** | Native Multimodal (Text, Image, Video -> Text) |
| **Total Backbone Parameters** | ~35B core language model (~56B–57B total file footprint including extra tables) |
| **Active Parameters / Token** | ~3.0B – 3.8B |
| **Layers (`num_hidden_layers`)** | 40 |
| **Hidden Size (`hidden_size`)** | 2,048 |
| **Vocabulary Size** | 248,320 (padded) |
| **Native Context Window** | 1,048,576 tokens (1M) |
| **Hybrid Layer Pattern** | 10 repetitions of `[3 × (Gated DeltaNet → MoE) + 1 × (Qwen Sparse Attention → MoE)]` |
| **Routed Experts** | 256 routed experts per layer, top-8 active + 1 shared expert (`moe_intermediate_size = 512`) |
| **Per-Layer N-gram Embeddings (PLE)** | ~20.5B parameters |
| **Multi-Token Prediction (MTP)** | ~2B speculative decoding head |

**Design Implication for Aether:**
1. The engine **cannot assume every layer is standard softmax GQA**. Layer execution and per-sequence state must be polymorphic (`KvCacheState` for softmax/sparse attention, `RecurrentDeltaState` for Gated DeltaNet).
2. In addition to routed MoE experts, the ~20.5B PLE table is sparse per token and dwarfs a 16 GB VRAM budget alongside Mana's audio/UI stack. Therefore, Aether's 3-tier `PagedTensorTable` must stream **both** MoE experts and large sparse embedding/PLE tables.

*(Phase 1 validates first on dense GQA + QK-Norm models such as `Qwen3-1.7B` and synthetic `Qwen3ForCausalLM` / `LlamaForCausalLM` checkpoints before implementing DeltaNet/QSA/MoE in Phase 3.)*

---

## 3. Baseline Reference Audit

### 3.1 `ShinMegamiBoson/lookatmyquant` (MIT License)
- **Role in Aether:** Research reference and benchmark baseline only (zero code copied or wrapped).
- **Verified Techniques:**
  - Sensitivity-driven quantization compiler optimizing per-layer/per-row precision using Fisher information, Kullback–Leibler (KL) divergence loss against uncompressed outputs, trellis codes, and recovery distillation.
  - Runtimes for Apple Silicon (MLX / Swift) and NVIDIA CUDA.
  - Published `Qwen4-35B-A3B-LookAtMyQuant` checkpoints demonstrating two deployment modes relevant to Aether:
    - GPU-resident dense/full-table tiers (~11.4–14.7 GB) targeting 16 GB GPUs.
    - Flash/disk-split streaming tiers (e.g., `3.5-17.1GB`: ~3.5 GB hot resident memory + ~17.1 GB cold weights streamed from NVMe via `mmap`/`pread`, with switchable `stock` vs `fast` router modes).

### 3.2 `ggml-org/llama.cpp` (MIT License)
- **Role in Aether:** Research reference, baseline GGUF format producer, and benchmark comparison target.
- **Verified Techniques:** Single-file GGUF metadata/tensor container, blockwise K-quants & importance-matrix (`imatrix`) I-quants, speculative n-gram/draft decoding, prompt cache reuse, and OpenAI-compatible `llama-server`.

---

## 4. Literature Review (Grounding All Future Algorithmic Work)

Aether will not claim algorithmic novelty without literature grounding and empirical ablation:

1. **MoE Offloading & Adaptive Caching:**
   - *Mixtral-Offloading* (`arXiv:2312.17238`): Mixed-precision quantization + LRU expert caching across VRAM and CPU RAM.
   - *Pre-gated MoE* (`arXiv:2308.12066`): Decoupling next-layer routing estimation to overlap H2D expert transfers with current-layer computation (note: default Aether mode must preserve exact routing; predictive prefetching only speculates, never alters final routing unless explicitly opted in).
   - *MoE-Infinity* (`arXiv:2401.14361`): Request-level sparse activation tracing for personal/single-user expert caching and prefetching.
   - *AdapMoE* (`arXiv:2408.11589`): Sensitivity-aware adaptive expert management on constrained hardware.
   - *HOBBIT* (`arXiv:2411.01433`): Mixed-precision expert offloading substituting lower-precision experts on cache misses to reduce transfer latency.
   - *Fiddler* (`arXiv:2402.07033`): Deciding dynamically whether to transfer cold experts to GPU vs compute sparse CPU activations directly depending on batch size and PCIe/RAM bandwidth.
2. **Post-Training Quantization & Compression:**
   - *QuIP#* (`arXiv:2402.04396`): Randomized Hadamard incoherence processing + $E_8$ lattice codebooks for 2-bit quantization.
   - *QTIP* (`arXiv:2406.11300`): Incoherence processing combined with Trellis Coded Quantization (TCQ) for linear-time high-dimensional vector quantization.
   - *GPTQ / AWQ / SmoothQuant / Fisher-weighted quantization*: Hessian- and activation-aware scale/bit allocation and outlier preservation.
3. **Attention, Positional Encoding & Speculative Decoding:**
   - *Grouped-Query Attention (GQA)* (`arXiv:2305.13245`), *RoPE* (`arXiv:2104.09864`), *YaRN* (`arXiv:2309.00071`), *QK-Norm* (per-head RMSNorm before RoPE, used in Qwen3), *Gated DeltaNet* (`arXiv:2412.06464`), and *Multi-Token Prediction (MTP)* / speculative verification (lossless rejection sampling preserving target distribution).

---

## 5. Technology Stack Evaluation

| Layer | Selected Choice | Rationale & Alternatives Evaluated |
| :--- | :--- | :--- |
| **Core Engine** | **C++20** | Direct memory-mapped I/O, deterministic RAII resource lifetimes, zero GC pauses, native ABI to CUDA/Metal/HIP/Vulkan, clean MSVC/GCC/Clang support. *Alternative considered:* Rust (rejected for direct CUDA/HIP kernel ergonomics and ecosystem friction, though C ABI boundary remains easy to add later). |
| **Build System** | **CMake (>= 3.20)** | Cross-platform support across Windows (MSVC/Visual Studio), Linux (GCC/Clang), and macOS (Apple Clang/Xcode). |
| **NVIDIA Backend** | **CUDA** | Direct access to tensor cores, asynchronous `cudaMemcpyAsync`, pinned memory (`cudaHostAlloc`), and Blackwell `sm_120` instructions. *(Note: host currently lacks `nvcc`; CUDA Toolkit >= 12.8 required for Phase 2.)* |
| **Apple / AMD** | **Metal** / **HIP & Vulkan** | Native unified-memory acceleration on Apple Silicon; HIP/Vulkan compute for AMD GPUs and APUs. |
| **Tooling & Calibration** | **Python 3 + PyTorch/NumPy/Safetensors** | Rapid reference validation, quantization calibration, and reproducible benchmarking without shipping Python in the C++ inference runtime. |
| **Testing** | **GoogleTest + pytest** | Unit/fuzz testing in C++ alongside automated tensor-level parity tests against PyTorch `transformers`. |

---

## 6. DeepSeek Engram Conditional Memory (`arXiv:2601.07372`) & Research Throughput Targets

Published in January 2026 (*"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*, `arXiv:2601.07372`), DeepSeek Engram introduces $O(1)$ static conditional memory alongside conditional compute (MoE):

1. **Structural Mechanism:**
   - **Tokenizer Canonicalization (`CompressedTokenizer`):** Collapses equivalent surface variants (case, whitespace markers, diacritics) into a denser canonical vocabulary space before hashing.
   - **Deterministic Multi-Head $N$-gram Hashing (`NgramHashMapping`):** Maps token suffixes (`2-gram`, `3-gram`, etc.) across multiple heads and prime-sized embedding tables using deterministic modulo hashing. Because table addresses depend **only** on input token IDs and never on hidden activations, lookups for all equipped layers can be prefetched asynchronously from host RAM or NVMe before Layer 0 runs.
   - **Context-Aware Gating & `ShortConv`:** Projects gathered embeddings to $K, V$, computes RMSNorm-aligned dot-product gate $\alpha = \sigma(\text{RMSNorm}(h) \cdot \text{RMSNorm}(k) / \sqrt{d})$ (with optional sign-preserving square root), modulates $V$, and fuses a depthwise causal `Conv1d` + SiLU branch residually back into the hidden state (`h + gated + conv_out`).
2. **Design Fit for Aether Standalone Engrams:**
   - Massive Engram tables can remain in **System RAM or NVMe** (`vram_table_bytes = 0`) via `ThreeTierPagedTable` + background I/O worker prefetching, reserving consumer VRAM (e.g., RTX 5080 16 GB) for active transformer weights, KV cache, and Mana's audio/desktop stack.
   - Standalone Engram packages (`engram_config.json`, `engram_weights.safetensors`, `engram_tables.bin`) hot-attach and detach without modifying base model weights (`--engram`, `POST /aether/engram`).
3. **Aspirational Performance Targets *(Research Goals — Not Verified Achieved Hardware Speeds)*:**
   - **Minimum target:** Exceed **3 tokens/s** when running large offloaded MoE/Engram models beyond VRAM capacity.
   - **Initial milestone:** **10 tokens/s** interactive local throughput.
   - **Long-term research target:** **100 tokens/s** via overlapped async I/O, predictive co-activation prefetching, and Engram offloading.
   - These remain research milestones for large out-of-VRAM models and are explicitly separated from measured RTX 5080 benchmarks in `BENCHMARKS.md`.
