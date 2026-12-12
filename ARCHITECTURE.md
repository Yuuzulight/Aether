# Project Aether Architecture

## 1. Design Principles

1. **Model-Agnostic & Hardware-Agnostic Core:** Model execution routes through `Backend` (`include/aether/backend/device.hpp`) and unified device enumeration (`factory.hpp`), cleanly separating model math from CPU, CUDA, Metal, HIP, and Vulkan backends.
2. **Zero-Copy Weight Loading:** Safetensors and GGUF files are mapped read-only via `MmapFile` without duplicating multi-gigabyte tensors into heap RAM (`duplicate_weight_bytes == 0`).
3. **Unified State for Dense & Hybrid Models:** `SequenceState` houses standard KV caches, `QuantizedKvCacheLayerState`, `RecurrentDeltaLayerState`, and `SparseIndexLayerState` under one sequence abstraction.
4. **Correctness Before Kernel Tricks:** Every CUDA kernel, quantized format (`AQ8_0`..`AQ2_0`), MoE router, and hybrid block validates differentially against the Phase 1 CPU reference engine and PyTorch references.
5. **Fail-Closed Untrusted Parsing & Safe Serving:** Container headers, tensor offsets, JSON nesting depth (`<= 64`), and HTTP request sizes (`<= 64 KiB` headers, `<= 32 MiB` bodies) are strictly bounded, and `aether-cli serve` binds `127.0.0.1` by default (refusing non-loopback binds without Bearer auth).

---

## 2. High-Level Subsystem Architecture

```mermaid
flowchart TB
    CLI["aether-cli & HTTP/SSE Server (server/)"] --> Engine["InferenceEngine (runtime/)"]
    Engine --> Tokenizer["BpeTokenizer (tokenizer/)"]
    Engine --> Model["Dense / Hybrid & MoE Models (model/)"]
    Engine --> Quant["Quantization Compiler (quant/)"]
    Engine --> MemMgr["ThreeTierPagedTable & DirectIO (memory/)"]
    Engine --> Sched["Expert Schedulers (scheduler/)"]

    Model --> SeqState["SequenceState (KV / QKV / DeltaNet / QSA)"]
    Engine --> Factory["Device Factory (backend/factory.hpp)"]

    Factory --> CPU["CpuBackend"]
    Factory --> CUDA["CudaBackend (Driver API + PTX 7.5 JIT)"]
    Factory --> Metal["MetalBackend (OBJCXX Unified Memory)"]
    Factory --> HIP["HipBackend (amdhip64 probe)"]
    Factory --> Vulkan["VulkanBackend (Queue + GLSL .comp)"]
```

---

## 3. Subsystems Implemented Across Phases 0–9

### 3.1 Core & Formats (`core/`, `format/`)
- **`Status` / `Result<T>`**, overflow-checked `DType` conversions (`F32`, `F16`, `BF16`, `I8..I64`), `TensorView`/`Tensor`, `ThreadPool`, FIPS 180-4 `Sha256`.
- **`parse_json`**, cross-platform 64-bit **`MmapFile`**, single/sharded **`SafetensorsArchive`**, and **`GgufFile`** (v2/v3 parser + bounds validation).

### 3.2 Execution Backends (`backend/`)
- **`CpuBackend`:** Reference `F32`/`F16`/`BF16` kernels and fused `AQ8_0`..`AQ2_0` + direct GGUF (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`) matvec.
- **`CudaBackend` & `CudaModelRunner`:** Dynamic `nvcuda.dll` / `libcuda.so.1` loader compiling inline PTX 7.5 kernels cleanly onto Blackwell `sm_120` without requiring `nvcc`, supporting Safetensors + single-file `.gguf` (`BF16`/`F16`/`F32`/`AQ8_0`/`AQ4_0`/`Q4_K`/`Q6_K`), 8-token batched prefill GEMMs (`cuda_ptx_batch.hpp`), and Q8_0 quantized KV cache (`rollback_kv` for speculative decoding).
- **`MetalBackend` (`APPLE`), `HipBackend`, `VulkanBackend` & `factory.cpp`:** Unified `enumerate_devices()` + `create_backend()`. Metal compiles `F32`/`BF16`/`F16` `.metal` compute pipelines over `MTLResourceStorageModeShared`; Vulkan embeds clean-room SPIR-V 1.0 compute shaders (`vulkan_spirv.hpp`); HIP resolves dynamic `amdhip64` memory/module APIs.

### 3.3 Dense, Hybrid, MoE & Vision Models (`model/`, `vision/`, `tokenizer/`, `runtime/`)
- **Dense & GGUF:** `LlamaForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM` loaded from Safetensors directories or single `.gguf` files (with `gguf` metadata & BPE vocab extraction).
- **MoE & Hybrid:** Auto-detected Hugging Face MoE checkpoints (`HybridTransformerModel::load_moe`), `MoeBlock`, `GatedDeltaNetBlock`, `QwenSparseAttentionBlock`, `PerLayerEmbeddingBlock`, `qwen4_35b_a3b_spec()`, and lossless N-gram speculative decoding with KV rollback in `InferenceEngine::generate`.
- **Vision Pipeline:** Clean-room Base64 / data-URI decoder, PPM/PGM/uncompressed-BMP raster decoder, and bilinear patch / linear ViT projector (`vision_encoder.hpp`) supporting Safetensors & `mmproj` GGUF files.

### 3.4 Three-Tier Memory & Adaptive Scheduling (`memory/`, `scheduler/`)
- **`OsDirectIoReader`:** Unbuffered / positional NVMe reader (`OVERLAPPED` / `pread`).
- **`ThreeTierPagedTable`:** Strictly single-tier residency (VRAM, pinned/pageable host RAM, or NVMe-only), async H2D prefetch, unified-memory tier collapse, and live `resize_budget()`.
- **Schedulers:** `StaticLayerPlacementScheduler`, `LruExpertScheduler`, `LfuExpertScheduler`, `CostAwareAdaptiveScheduler`, and `PredictiveCoActivationScheduler` (markov co-activation + prefetch hints without altering top-k routing).

### 3.5 Quantization Compiler (`quant/`)
- **`AQ8_0`, `AQ6_0`, `AQ5_0`, `AQ4_0`, `AQ4_1`, `AQ3_0`, `AQ2_0`** groupwise formats (32-weight groups), `SparseOutlierOverlay`, `QuantizedKvCacheLayerState`, FWHT incoherence transform & Trellis 2-bit quantizer (`trellis.hpp`), GGUF block dequantizers (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`), and `QuantizationCompiler` producing zero-copy Safetensors manifests (`aether_quant.json`).

### 3.6 HTTP/SSE Server & Mana Control Plane (`server/`, `integrations/mana/`)
- Embedded WinSock2/POSIX HTTP/1.1 + SSE server (`aether-cli serve`).
- Supports `/health`, `/props` (including `model_path` & `vision_loaded`), `/lora-adapters`, `/v1/models`, `/tokenize`, `/v1/chat/completions` (SSE streaming, multimodal `image_url`, `<think>`, `<tool_call>`, `response_format` JSON checks, disconnect cancellation, `timings`), plus `/aether/load`, `/aether/unload`, `/aether/budget`, `/aether/vision`, and `/aether/telemetry`.
- Opt-in Mana integration via `MANA_INFERENCE_ENGINE=aether` preserves Mana's existing `llama.cpp` pipeline by default.
