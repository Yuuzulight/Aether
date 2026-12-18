# Project Aether Roadmap

This roadmap tracks every development milestone for Project Aether under Mashiron Labs, clearly distinguishing implemented & verified functionality from target-hardware validations.

---

## Phase 0 — Research & Architecture (`Implemented`)
- [x] Audit `Yuuzulight/Mana` source code (runtime integration, lifecycle, resource coordination, VRAM budgeting, vision pipeline)
- [x] Verify `Qwen4-35B-A3B` architecture specs, memory footprint breakdown, `LookAtMyQuant`, and `llama.cpp` references
- [x] Complete prior-art literature review (MoE offloading, adaptive caching, quantization, hybrid attention)
- [x] Establish repository documentation (`RESEARCH.md`, `ARCHITECTURE.md`, `BENCHMARKS.md`, `SECURITY.md`, `THIRD_PARTY_NOTICES.md`)

## Phase 1 — Correctness-First Reference Engine (`Implemented`)
- [x] C++20 CMake build system + offline-capable GoogleTest + CI workflows
- [x] Core primitives: overflow-checked `DType`/`TensorView`/`Tensor`, IEEE-754 F16/BF16 round-trip, `ThreadPool`, FIPS 180-4 SHA-256
- [x] Fail-closed loaders: depth-limited JSON parser, 64-bit `MmapFile`, Safetensors (single + sharded), GGUF v2/v3 validator
- [x] Hardware Abstraction Layer (`Backend`), `CpuBackend` (`F32`/`F16`/`BF16` zero-copy matvec, RMSNorm, RoPE, SwiGLU, GQA attention)
- [x] `DenseTransformerModel` (Llama / Qwen2 / Qwen3), `Sampler`, `BpeTokenizer`, `InferenceEngine`, `aether-cli` (`inspect`, `verify`, `forward`, `generate`)
- [x] Automated PyTorch parity suite (`Qwen3ForCausalLM` F32/BF16, `LlamaForCausalLM` F32, real `Qwen3-1.7B` BF16 `cos=0.999978`)

## Phase 2 — CUDA Acceleration (`Implemented`)
- [x] Zero-SDK CUDA Driver API dynamic loader (`nvcuda.dll` / `libcuda.so.1`) with PTX 7.5 JIT for Blackwell (`sm_120`)
- [x] `CudaBackend` and `CudaModelRunner` (`rms_norm`, `rope_inplace`, `matvec`, `swiglu`, `gqa_attention`, `add_inplace`, VRAM pool)
- [x] Exact differential parity verified against CPU (`Qwen3-1.7B` BF16 `cos=1.0000000`, `max_abs_diff=0.000017`)

## Phase 3 — MoE & Hybrid Attention (`Implemented`)
- [x] `RecurrentDeltaLayerState`, `SparseIndexLayerState`, and `QuantizedKvCacheLayerState` in `SequenceState`
- [x] Top-k MoE router & shared-expert execution (`MoeBlock`), `GatedDeltaNetBlock`, `QwenSparseAttentionBlock`, `PerLayerEmbeddingBlock`
- [x] Lossless greedy N-gram speculative verification (`NgramDrafter` + `SpeculativeVerifier`) & `qwen4_35b_a3b_spec()` hybrid `3:1` adapter
- [x] Python PyTorch numerical parity verification (`test_moe_hybrid_parity.py`)

## Phase 4 — Heterogeneous Memory Management (`Implemented`)
- [x] `OsDirectIoReader` (Windows Overlapped I/O / POSIX `pread`) bypassing duplicate OS page bloat cleanly
- [x] `ThreeTierPagedTable` across GPU VRAM, Pinned/Pageable System RAM, and NVMe storage with zero weight duplication (`duplicate_weight_bytes == 0`)
- [x] Unified-memory tier collapse mode (`unified_memory = true`) and async prefetch / live `resize_budget()`

## Phase 5 — Adaptive Scheduling (`Implemented`)
- [x] Baselines & adaptive policies: `StaticLayerPlacementScheduler`, `LruExpertScheduler`, `LfuExpertScheduler`, `CostAwareAdaptiveScheduler`, `PredictiveCoActivationScheduler`
- [x] Strict routing preservation by default + `aether-cli eval-schedulers [--json]` & automated trace evaluation (`67.60%` vs `6.25%` static VRAM hit rate `[SIMULATED TRACE]`)

## Phase 6 — Quantization (`Implemented`)
- [x] Six groupwise/blockwise bit widths (`AQ8_0`, `AQ6_0`, `AQ5_0`, `AQ4_0`/`AQ4_1`, `AQ3_0`, `AQ2_0`) with sparse F16 outlier residual overlay
- [x] FWHT incoherence transform & Trellis 2-bit quantizer (`trellis.hpp`), `QuantizedKvCacheLayerState`, independent GGUF (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`) dequantizers
- [x] `QuantizationCompiler` (`aether-cli quantize --model ... --out ...`), mixed-precision budget allocation, fused CPU & CUDA (`AQ8_0`/`AQ4_0`) kernels (`cos=0.999966` / `0.994113` vs BF16)

## Phase 7 — Mana Integration (`Implemented`)
- [x] Native C++20 WinSock2/POSIX HTTP/1.1 + SSE server (`aether-cli serve`)
- [x] Security defaults: `127.0.0.1` loopback bind, non-loopback binds rejected without `--api-key`, constant-time Bearer token auth, 64 KiB header / 32 MiB body limits
- [x] Endpoints: `/health`, `/props`, `/lora-adapters`, `/v1/models`, `/tokenize`, `/v1/chat/completions` (SSE + JSON, `<think>`, `<tool_call>`, `response_format`, disconnect cancellation, `timings`), `/aether/load`, `/aether/unload`, `/aether/budget`, `/aether/telemetry`
- [x] Optional drop-in Mana Node.js runtime adapter (`integrations/mana/aether-server-runtime.js`, `docs/MANA_INTEGRATION.md`) keeping Mana's existing repository untouched
- [x] `POST /aether/vision` & clean-room Base64/BMP/PPM vision patch encoder + OpenAI `image_url` support
- [x] `GET /props` `model_path` field & opt-in Mana worktree integration (`MANA_INFERENCE_ENGINE=aether`)

## Phase 8 — Cross-Platform Acceleration (`Implemented — Host Enumeration Verified; Target Execution Pending Target HW`)
- [x] `MetalBackend` Objective-C++ + `.metal` kernels (`F32`, `BF16`, `F16`, `AQ8_0`, `AQ4_0`, shared unified memory) & non-Apple stub *(runtime validation `[PENDING HARDWARE]` on macOS)*
- [x] `HipBackend` dynamic `amdhip64` loader (`hipMalloc`/`hipModule*` + `AETHER_ENABLE_HIP`) *(HSACO kernel execution `[PENDING HARDWARE]` on ROCm GPU)*
- [x] `VulkanBackend` dynamic Vulkan loader, compute queue init & verified clean-room SPIR-V 1.0 compute shaders (`add_inplace`, `swiglu`) — *Measured on RTX 5080 (see `BENCHMARKS.md`)*
- [x] Generic polymorphic `Backend` dispatch in `InferenceEngine` across CPU, CUDA, Metal, HIP, and Vulkan

## v1.0.0 Release Packaging (`Implemented — RTX 5080 Measured`)
- [x] Direct single-file `.gguf` execution on CPU (`Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`/`BF16`/`F16`/`F32`) & CUDA PTX 7.5 kernels — *Measured on RTX 5080 (see `BENCHMARKS.md`)*
- [x] Batched 8-token CUDA prefill GEMM kernels (`gemm_*_b8`) & Q8_0 quantized KV cache (`kv_store_q8_0_batch` / `gqa_attention_kv_q8_0`) — *Measured on RTX 5080 (see `BENCHMARKS.md`)*
- [x] Auto-detected Safetensors MoE execution + `--scheduler`, `--kv-quant`, `--speculative` CLI & telemetry wiring (`CPU Verified`; `Qwen4-35B-A3B` checkpoint `[PENDING HARDWARE]`)
- [x] CMake 1.0.0 `install()` + `CPack` ZIP/TGZ packaging & deferred RTX 5080 validator (`scripts/run_gpu_validation_1_0.ps1`)

## v1.0 completed
- [x] M2: KV prefix caching for multi-turn prompt reuse
- [x] M3: RoPE scaling (`linear`/`yarn`/`llama3` + GGUF `rope_freqs.weight`) and model-aware chat templates
- [x] M4: Broader GGUF quantization support (`Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, `IQ4_NL`, `IQ4_XS`)
- [x] M5: Constrained decoding (`json_object`, `json_schema`, required `tool_calls`)
- [x] M6: Native PNG / JPEG / GIF / WebP image decoding
- [x] M8: Native `qwen35` hybrid GGUF (3:1 Gated DeltaNet + gated GQA + partial/M-RoPE, CPU & CUDA)
- [x] M9: Full GGUF CLIP/ViT + `qwen3vl_merger` vision encoder and 3D M-RoPE multimodal injection

## v1.1 — Native & Standalone Engram + CUDA MoE Streaming (`Implemented`)
- [x] **True Async I/O Worker & Pin-Safe Eviction (`ThreeTierPagedTable`):** Background NVMe/RAM prefetch worker thread, duplicate-prefetch coalescing, non-blocking `prefetch_async`, `read_page_slice`, and eviction-safe `pin_page`/`unpin_page`.
- [x] **Native & Standalone DeepSeek Engram (`arXiv:2601.07372`):** Clean-room `CompressedTokenizer`, multi-head `NgramHashMapping`, RMSNorm context-aware sigmoid gate, depthwise causal `ShortConv` + SiLU, PTX 7.5 GPU kernels (`sm_120`), deterministic token-ID prefetching into System RAM / NVMe (`table_vram_bytes == 0`), `aether-cli --engram` / `engram-inspect`, and `POST /aether/engram` hot-attach/detach.
- [x] **CUDA-Side Dynamic MoE Expert Streaming (`CudaMoeStreamer`):** 3-tier VRAM / System RAM / mmap-backing MoE expert cache integrated into `CudaModelRunner`, pin-safe LRU eviction, `PredictiveCoActivationScheduler` next-layer prefetching, zero cross-tier weight duplication, and live `resize_moe_budget`.
- [x] [RTX 5080 validation](BENCHMARKS.md#v11-validation-on-rtx-5080-sm_120-2026-12-18) passed 69 enabled Release tests. Qwen3-1.7B Q4_K_M reached 900.73 tok/s median prefill with b64 requested and partial b8 fallback. Synthetic MoE and Engram passed grouped prefill checks. DP4A remains opt-in due to changed logits and slower decode.
- [x] Mana native LoRA listing and scale replacement for locally registered attention, dense FFN and output-head adapters. See [scope and examples](docs/MANA_INTEGRATION.md#local-lora-adapters).
- **Research Throughput Goals *(Aspirational Targets — Not Verified Achieved Hardware Speeds)*:**
  - Minimum target for large out-of-VRAM models: `> 3 tok/s`
  - Initial milestone: `10 tok/s`
  - Long-term research target: `100 tok/s`
