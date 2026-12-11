# Project Aether Architecture

## 1. Design Principles

1. **Model-Agnostic & Hardware-Agnostic Core:** Model execution expresses math through an abstract `Backend` interface (`aether/backend/device.hpp`). Hardware backends (`CpuBackend` now; `CudaBackend`, `MetalBackend`, `HipBackend`, `VulkanBackend` later) implement that contract without polluting model logic.
2. **Zero-Copy Safe Weight Loading:** Model weights stay memory-mapped in read-only storage views (`TensorView`) without duplicating multi-gigabyte tensors into heap RAM.
3. **Hybrid State from Day One:** Attention and state management are abstracted behind `SequenceState` so Phase 1 dense KV caches coexist cleanly with Phase 3 recurrent linear-attention states (Gated DeltaNet) and sparse-attention indexers (QSA).
4. **Correctness Before Optimization:** Every accelerated kernel or quantization format must pass differential parity against the Phase 1 CPU reference engine and PyTorch reference outputs.
5. **Fail-Closed Untrusted Parsing:** All container headers, JSON schemas, tensor shapes, and file offsets are overflow-checked and bounds-validated before any tensor data is accessed.

---

## 2. High-Level Subsystem Architecture

```mermaid
flowchart TB
    CLI["aether-cli (Phase 1) / HTTP Server (Phase 7)"] --> Engine["InferenceEngine (runtime/)"]
    Engine --> Tokenizer["BpeTokenizer (tokenizer/)"]
    Engine --> Model["Model Adapters (model/)"]
    Engine --> MemMgr["Adaptive MemoryManager (memory/)"]
    Engine --> Sched["Predictive ExpertScheduler (scheduler/)"]

    Model --> SeqState["Hybrid SequenceState (KV / DeltaNet / QSA)"]
    Model --> Backend["HAL Backend Interface (backend/)"]

    MemMgr --> Paged["PagedTensorTable (MoE Experts + PLE)"]
    MemMgr --> DirectIO["DirectIoReader (NVMe Tier)"]
    Model --> Loader["Safe Loaders: Safetensors & GGUF (format/)"]

    Backend --> CPU["CpuBackend (Phase 1 Reference)"]
    Backend --> CUDA["CudaBackend (Phase 2)"]
    Backend --> Metal["MetalBackend (Phase 8)"]
    Backend --> HIP["Hip/VulkanBackend (Phase 8)"]
```

---

## 3. Subsystem Breakdown & Implementation Status

### 3.1 Core Primitives (`include/aether/core/`, `src/core/`) — `Phase 1 Implemented`
- **`Status` & `Result<T>`:** Structured error propagation (`Ok`, `InvalidArgument`, `IoError`, `ParseError`, `BoundsError`, `IntegrityError`, `OutOfMemory`, `Unimplemented`, `Cancelled`, `InternalError`).
- **`DType` & IEEE-754 Conversions:** `F32`, `F16`, `BF16`, `I8`, `U8`, `I16`, `I32`, `I64` with round-to-nearest-even conversion routines and `uint64_t` overflow-checked `checked_numel` / `checked_byte_size`.
- **`TensorView` & `Tensor`:** Non-owning validated spans over mmap'd files (`TensorView`) and owning aligned host buffers (`Tensor`).
- **`ThreadPool`:** Lightweight C++20 worker pool with chunked `parallel_for` (inline execution when `threads <= 1`).
- **`Sha256`:** Standalone FIPS 180-4 implementation for checkpoint integrity verification.

### 3.2 Model Compiler & Loaders (`include/aether/format/`, `src/format/`) — `Phase 1 Implemented`
- **`JsonValue` / `parse_json`:** Independent RFC 8259 parser with strict nesting limit (`max_depth = 64`) and line/column diagnostics.
- **`MmapFile`:** Cross-platform 64-bit read-only file mapping (`CreateFileW`/`MapViewOfFile` on Windows, `open`/`mmap` on POSIX).
- **`SafetensorsFile` & `SafetensorsArchive`:** Supports single-file checkpoints and sharded Hugging Face directories (`model.safetensors.index.json`), validating header length (`<= 100 MiB`), dtypes, shapes, and byte offsets lazily per shard.
- **`GgufFile`:** Safe GGUF v2/v3 parser validating magic, version, KV metadata (including depth-capped arrays), alignment power-of-two checks, and tensor bounds. Exposes `TensorView` for unquantized `F32`/`F16`/`BF16` tensors and explicitly returns `Unimplemented` for quantized blocks until Phase 6.

### 3.3 Hardware Abstraction Layer (`include/aether/backend/`, `src/backend/`) — `Phase 1 Implemented`
- **`Backend`:** Abstract compute interface (`rms_norm`, `rope_inplace`, `matvec`, `add_inplace`, `swiglu`, `gqa_attention`, `embed_lookup`, `synchronize`).
- **`CpuBackend`:** Reference implementation executing directly from `F32`, `F16`, or `BF16` `TensorView` weights into `float` accumulators (no bulk dequant/upcast copy in RAM), using `double` precision for RMSNorm variance and RoPE trigonometry, and multi-threaded `matvec` / `gqa_attention`.

### 3.4 Adaptive 3-Tier Memory Manager (`include/aether/memory/`) — `Interfaces + Phase 1 Tracking`
- **`TierBudget` & `ResidencyStats`:** Tracks configured budgets and actual usage across `GpuVram`, `SystemRam`, and `NvmeStorage`.
- **`DirectIoReader` (Interface, Phase 4):** Abstraction for OS-bypassing asynchronous NVMe reads (`FILE_FLAG_NO_BUFFERING` Overlapped I/O on Windows, `pread`/`io_uring` on POSIX) to prevent Windows/Linux page-cache bloat.
- **`PagedTensorTable` (Interface, Phase 4):** Generic 3-tier page table managing fixed-size weight/embedding chunks across VRAM, pinned/pageable RAM, and NVMe SSD. Designed identically for **MoE experts** and **Qwen4's ~20.5B Per-Layer N-gram Embedding (PLE)** tables.

### 3.5 Predictive Expert Scheduler (`include/aether/scheduler/`) — `Interface Planned (Phases 3 & 5)`
- **`ExpertScheduler`:** Separates *routing* (computed by the model's exact router) from *residency* (which experts reside in VRAM vs RAM vs NVMe).
- **Default Correctness Guarantee:** Scheduling never alters top-k routing weights or expert selection unless an explicit approximation policy is opted into and benchmarked.

### 3.6 Hybrid Model Engine & Tokenizer (`include/aether/model/`, `include/aether/tokenizer/`, `include/aether/runtime/`) — `Phase 1 Implemented`
- **`ModelConfig`:** Parses Hugging Face `config.json`, supporting Llama, Qwen2, and Qwen3 (including explicit `head_dim`, `q_norm`/`k_norm`, `attention_bias`, tied embeddings, and integer-or-array `eos_token_id`).
- **`SequenceState`:** Polymorphic per-layer state container (`KvCacheLayerState` implemented in Phase 1; `RecurrentDelta` and `SparseIndex` variants typed for Phase 3 hybrid attention).
- **`DenseTransformerModel`:** Preallocated scratch buffers (zero decode-loop allocations), per-layer differential diagnostic hook (`LayerStatsCallback` for `--dump-layer-stats`), and cooperative cancellation (`std::atomic<bool>*`).
- **`Sampler`:** Deterministic seeded sampling supporting greedy argmax, repeat penalty, temperature, top-k, top-p, and min-p.
- **`BpeTokenizer`:** Byte-level BPE tokenizer parsing `tokenizer.json` (both `"a b"` and `["a", "b"]` merge encodings, `added_tokens`, reversible GPT-2/Qwen byte-unicode mapping).
- **`InferenceEngine`:** Unified lifecycle orchestrating model load, prefill/decode, streaming callbacks, and timing/memory telemetry.

---

## 4. Zero-Restart Mana Co-Residency Control Plane (`Designed for Phase 7`)

To eliminate Mana's current whole-process restarts and 16 GB RTX 5080 contention issues:

```mermaid
sequenceDiagram
    participant Mana as Mana (resource-coordinator.js)
    participant Aether as Aether Server (127.0.0.1)
    participant Mem as MemoryManager (VRAM/RAM/NVMe)

    Mana->>Aether: POST /aether/budget { vramMb: 4096, mode: "gaming" }
    Aether->>Mem: Evict cold KV/experts from VRAM -> RAM/NVMe (zero process kill)
    Mem-->>Aether: VRAM compacted <= 4096 MB
    Aether-->>Mana: 200 OK { vramAllocatedMb, ramAllocatedMb }
    Mana->>Aether: POST /v1/chat/completions (streaming SSE)
    Aether-->>Mana: Tokens + timings { cache_n, prompt_n }
```

Planned Mana integration endpoints:
- **OpenAI Compatible:** `POST /v1/chat/completions` (SSE streaming, tools, JSON schema structured output, `<think>` extraction & reasoning token budgets), `GET /v1/models`
- **Mana Compatibility:** `GET /health`, `GET /props`, `POST /tokenize`, `GET/POST /lora-adapters`
- **Aether Control Plane:** `POST /aether/budget` (live VRAM/RAM cap updates without model reload), `POST /aether/vision` (attach/detach vision encoder on demand), `GET /aether/telemetry` (tier residency, cache hit rates, NVMe I/O stats)
