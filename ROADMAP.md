# Project Aether Roadmap

This roadmap tracks concrete phases from research through production readiness. Each phase has verifiable exit criteria.

---

## Phase 0 — Research & Architecture (`Implemented`)
- [x] Audit `Yuuzulight/Mana` source code (runtime integration, lifecycle, resource coordination, VRAM budgeting, vision pipeline)
- [x] Verify `Qwen4-35B-A3B` architecture specifications and memory footprint breakdown
- [x] Audit `ShinMegamiBoson/lookatmyquant` and `ggml-org/llama.cpp` as research references/baselines
- [x] Complete prior-art literature review (MoE offloading, adaptive caching, quantization, hybrid attention)
- [x] Evaluate technology stack and establish repository documentation (`RESEARCH.md`, `ARCHITECTURE.md`, `BENCHMARKS.md`, `SECURITY.md`)

## Phase 1 — Correctness-First Reference Engine (`Implemented`)
- [x] C++20 CMake build system + offline-capable GoogleTest integration + cross-platform CI
- [x] Core primitives: overflow-checked `DType`/`TensorView`/`Tensor`, IEEE-754 F16/BF16 conversion, `ThreadPool`, FIPS 180-4 SHA-256
- [x] Safe loaders: depth-limited JSON parser, cross-platform mmap (`CreateFileW`/`mmap`), Safetensors (single + sharded), GGUF v2/v3 header & bounds validator
- [x] Hardware Abstraction Layer (`Backend`), `CpuBackend`, and `MemoryManager` / `PagedTensorTable` / `ExpertScheduler` interfaces
- [x] Hybrid-ready `SequenceState`, `DenseTransformerModel` (Llama / Qwen2 / Qwen3 with QK-Norm & split-half RoPE), `Sampler`, `BpeTokenizer`, `InferenceEngine`
- [x] `aether-cli` (`inspect`, `verify`, `forward --dump-layer-stats`, `generate`)
- [x] Automated parity validation against PyTorch (`Qwen3ForCausalLM` F32/BF16, `LlamaForCausalLM` F32) and real `Qwen3-1.7B` Safetensors checkpoint

## Phase 2 — CUDA Acceleration (`Planned`)
- **Prerequisite:** Install CUDA Toolkit >= 12.8 (`nvcc` with Blackwell `sm_120` support for RTX 5080).
- [ ] `CudaBackend` implementing `Backend` interface (CUDA streams, pinned host allocations, device memory pool)
- [ ] Custom CUDA kernels: RMSNorm, split-half RoPE, SwiGLU, Flash/Paged GQA attention, GEMV/GEMM (`F16`/`BF16`/`F32`)
- [ ] Strict differential parity gate against Phase 1 `CpuBackend` and PyTorch

## Phase 3 — MoE & Hybrid Attention (`Planned`)
- [ ] `RecurrentDeltaState` and `SparseIndexState` in `SequenceState`
- [ ] Gated DeltaNet recurrent linear attention & Qwen Sparse Attention (QSA) with indexer
- [ ] MoE router (top-k + shared expert) & expert dispatch kernels
- [ ] `Qwen4-35B-A3B` and `Qwen3.5` model adapters + Per-Layer N-gram Embedding (PLE) support + MTP speculative decoding

## Phase 4 — Heterogeneous Memory Management (`Planned`)
- [ ] Implement 3-tier `MemoryManager`: GPU VRAM / System RAM (pinned + pageable) / NVMe SSD
- [ ] Implement `DirectIoReader` (Windows Overlapped I/O `FILE_FLAG_NO_BUFFERING` / POSIX `pread` / `io_uring`)
- [ ] `PagedTensorTable` residency engine for routed experts and PLE tables with zero duplicate weight copies
- [ ] Asynchronous H2D/D2H streams overlapping transfer with compute

## Phase 5 — Adaptive Scheduling (`Planned`)
- [ ] Baseline schedulers: static layer placement, LRU, LFU
- [ ] Adaptive transfer-cost-aware eviction & online workload adaptation
- [ ] Predictive expert prefetching & co-activation tracking (strictly preserving default model routing)
- [ ] Head-to-head benchmark vs LRU/LFU/static baselines and `LookAtMyQuant`

## Phase 6 — Quantization Compiler (`Planned`)
- [ ] Groupwise/blockwise 8/6/5/4/3/2-bit quantization and fused dequant-matvec kernels
- [ ] Calibration-based sensitivity & Fisher-weighted mixed-precision allocation
- [ ] Quantized KV caches (`Q8_0`, `Q4_0`) with error evaluation
- [ ] Evaluate trellis/incoherence quantization (QuIP#/QTIP) against uniform/groupwise baselines
- [ ] Full quantized GGUF weight execution

## Phase 7 — Mana Integration (`Planned`)
- [ ] Embedded HTTP server (localhost-only default, auth for remote bind)
- [ ] OpenAI-compatible `/v1/chat/completions` (SSE streaming, tool calls, JSON schema structured outputs, `<think>` & reasoning budget controls)
- [ ] Mana endpoints: `/health`, `/props`, `/tokenize`, `/lora-adapters`, `/aether/budget`, `/aether/telemetry`
- [ ] Zero-restart VRAM budget resizing, vision encoder attach/detach, and optional Mana backend toggle

## Phase 8 — Cross-Platform Acceleration (`Planned`)
- [ ] Apple Metal backend (24 GB unified-memory Mac validation)
- [ ] AMD HIP/ROCm and Vulkan backends
- [ ] Unified-memory zero-copy residency policy (Apple Silicon / AMD APUs / GB10)

## Phase 9 — Production Readiness (`Planned`)
- [ ] Fuzzing & fault-injection test suite (corrupt weights, OOM recovery, cancellation races)
- [ ] Packaging, reproducible benchmark suite publication, and research paper/report
