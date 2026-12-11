# Aether

**Aether** is an independent, open-source, hardware-adaptive LLM inference and quantization engine created under **Mashiron Labs** (by Yuuzulight), licensed under Apache 2.0.

Its primary goal is high-quality local inference of large models—including sparse Mixture-of-Experts (MoE) and hybrid attention architectures—on consumer hardware by intelligently coordinating model weights across **GPU VRAM**, **system RAM**, and **NVMe storage** while preserving numerical correctness and model intelligence.

> **Clean-Room Independence:** Aether is written from scratch in C++20. It does not fork, wrap, vendor, or copy implementation code from `llama.cpp`, `LookAtMyQuant`, `Ollama`, or other inference engines. External engines and publications are used strictly as research references and benchmark baselines.

---

## Current Status

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **Phase 0** | Mana audit, Qwen4-35B-A3B & prior-art research, architecture design | **Implemented** |
| **Phase 1** | Correctness-first CPU reference engine (Safetensors/GGUF inspection, F32/F16/BF16 dense GQA + QK-Norm transformers, BPE tokenizer, sampler, differential layer debugger, PyTorch parity) | **Implemented** |
| **Phase 2** | CUDA backend & Blackwell (`sm_120`) acceleration | **Planned** *(requires CUDA Toolkit >= 12.8 on host)* |
| **Phase 3** | MoE routing, Gated DeltaNet & Qwen Sparse Attention (QSA) | **Planned** *(abstractions prepared in `SequenceState`)* |
| **Phase 4** | 3-tier VRAM / RAM / NVMe `PagedTensorTable` & direct I/O streaming | **Planned** *(interfaces prepared in `memory_manager.hpp`)* |
| **Phase 5** | Predictive expert scheduler & dynamic memory budgeting | **Planned** *(interfaces prepared in `expert_scheduler.hpp`)* |
| **Phase 6** | Original quantization compiler & fused dequantization kernels | **Planned** |
| **Phase 7** | OpenAI-compatible HTTP server & zero-restart Mana backend integration | **Planned** |
| **Phase 8** | Apple Metal, AMD HIP/ROCm, and Vulkan backends | **Planned** |
| **Phase 9** | Production hardening, packaging, and reproducible benchmark publication | **Planned** |

---

## Building from Source

### Prerequisites
- **C++20 compiler**: MSVC 19.30+ (Visual Studio 2022/2026 Build Tools), GCC 11+, or Clang 15+
- **CMake**: 3.20 or newer
- **Optional (for parity tests & tooling)**: Python 3.10+ with `torch`, `numpy`, `safetensors`, `transformers`, `pytest`

### Windows (MSVC + CMake)
```powershell
cmake -S . -B build -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

### Linux / macOS
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Offline GoogleTest Option
If building in an offline environment without cached `FetchContent` dependencies:
```bash
cmake -S . -B build -DAETHER_GTEST_SOURCE_DIR=/path/to/googletest
```
CMake checks `AETHER_GTEST_SOURCE_DIR`, then `find_package(GTest)`, and falls back to `FetchContent`.

---

## CLI Usage (`aether-cli`)

Inspect a Safetensors directory or GGUF file (safe bounds & metadata audit):
```bash
aether-cli inspect /path/to/model --json
```

Verify tensor bounds, offsets, and SHA-256 digests:
```bash
aether-cli verify /path/to/model
```

Run a forward pass with per-layer differential diagnostics and full-vocab logits dump:
```bash
aether-cli forward --model /path/to/model --tokens 1,2,3 --dump-layer-stats --logits-out logits.f32 --top-k 5 --ctx 512 --threads 8
```

Generate tokens on the CPU reference engine:
```bash
aether-cli generate --model /path/to/model --prompt "Hello" --max-tokens 32 --temp 0.0 --ctx 512 --threads 8
```

---

## Running Parity & Smoke Tests

```bash
# Synthetic PyTorch parity (Qwen3ForCausalLM F32/BF16 + LlamaForCausalLM F32)
python -m pytest tests/python/test_pytorch_parity.py -v

# Optional real local Qwen3 Safetensors parity check
AETHER_TEST_QWEN3_DIR=/path/to/Qwen3-1.7B-hf python -m pytest tests/python/test_qwen3_real_parity.py -v

# Optional real local GGUF header/bounds validation
AETHER_TEST_GGUF_PATH=/path/to/model.gguf python -m pytest tests/python/test_gguf_real_inspect.py -v
```

Environment diagnostic scripts:
- Windows: `pwsh -File scripts/check_env.ps1` (or `powershell -ExecutionPolicy Bypass -File scripts/check_env.ps1`)
- macOS / Linux: `bash scripts/check_env.sh`

---

## Documentation
- [ARCHITECTURE.md](ARCHITECTURE.md) — Subsystem architecture, memory tiers, and Mana zero-restart control plane
- [RESEARCH.md](RESEARCH.md) — Phase 0 audit of Mana, `Qwen4-35B-A3B`, `LookAtMyQuant`, and literature review
- [ROADMAP.md](ROADMAP.md) — Phase 0–9 development milestones and exit criteria
- [BENCHMARKS.md](BENCHMARKS.md) — Benchmark methodology and verified hardware measurements
- [SECURITY.md](SECURITY.md) — Untrusted checkpoint safety model and API security policy
- [CONTRIBUTING.md](CONTRIBUTING.md) — Clean-room policy and contribution guidelines
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Third-party dependency notices

---

## License

Copyright 2026 Mashiron Labs. Licensed under the [Apache License, Version 2.0](LICENSE).
