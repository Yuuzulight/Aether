# Aether

**Aether** is an independent, open-source, hardware-adaptive LLM inference and quantization engine created under **Mashiron Labs** (by Yuuzulight), licensed under Apache 2.0.

Its primary goal is high-quality local inference of large models—including sparse Mixture-of-Experts (MoE) and hybrid attention architectures—on consumer hardware by intelligently coordinating model weights across **GPU VRAM**, **system RAM**, and **NVMe storage** while preserving numerical correctness and model intelligence.

> **Clean-Room Independence:** Aether is written from scratch in C++20 (zero external runtime frameworks, zero Electron). It does not fork, wrap, vendor, or copy implementation code from `llama.cpp`, `LookAtMyQuant`, `Ollama`, or other inference engines. External engines and publications are used strictly as research references and benchmark baselines.

---

## Implementation Status (Phases 0–9 Complete Core)

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **Phase 0** | Mana audit, `Qwen4-35B-A3B` & prior-art research, architecture design | **Implemented** |
| **Phase 1** | CPU reference engine (`CpuBackend`, Safetensors/GGUF loaders, `BpeTokenizer`, `Sampler`, PyTorch parity) | **Implemented & Measured** |
| **Phase 2** | CUDA Driver API + PTX 7.5 JIT acceleration (Blackwell `sm_120`, zero `nvcc` required) | **Implemented & Measured** |
| **Phase 3** | MoE top-k + shared routing, Gated DeltaNet, Qwen Sparse Attention (QSA), PLE, lossless speculative decoding | **Implemented & Parity-Tested** |
| **Phase 4** | 3-tier VRAM / Pinned RAM / NVMe `ThreeTierPagedTable`, `OsDirectIoReader`, zero weight duplication, unified-memory mode | **Implemented & Tested** |
| **Phase 5** | Static, LRU, Cost-Aware, LFU-Decay & Predictive Co-Activation expert schedulers (`eval-schedulers`) | **Implemented & Simulated** |
| **Phase 6** | `AQ8_0`/`AQ6_0`/`AQ5_0`/`AQ4_0`/`AQ4_1`/`AQ3_0`/`AQ2_0` quantization, sparse outlier overlay, FWHT + Trellis 2-bit, GGUF dequant, fused CPU/CUDA kernels | **Implemented & Measured** |
| **Phase 7** | Native WinSock2/POSIX HTTP/1.1 + SSE server (`aether-cli serve`), bearer auth, live `/aether/*` budget control, Mana adapter (`integrations/mana/`) | **Implemented & Tested** |
| **Phase 8** | Unified device factory (`aether-cli devices`), Apple Metal (`.mm`/`.metal`), AMD HIP (`amdhip64`/`.hip`), Vulkan compute probing (`.comp`) | **Implemented** *(Metal/HIP execution `[PENDING HARDWARE]`)* |
| **Phase 9** | Reliability/fuzz tests (`test_reliability`), cross-engine `benchmark_suite.py` vs `llama-server`, documentation & CI | **Implemented & Measured** |

---

## Building from Source

### Prerequisites
- **C++20 compiler**: MSVC 19.30+ (Visual Studio 2022/2026 Build Tools), GCC 11+, or Clang 15+
- **CMake**: 3.20 or newer
- **Optional GPU execution**: Any NVIDIA GPU driver (Aether loads `nvcuda.dll` / `libcuda.so.1` dynamically at runtime); Apple Xcode/Metal on macOS
- **Optional (parity tests & benchmarks)**: Python 3.10+ with `torch`, `numpy`, `safetensors`, `transformers`, `pytest`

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
```bash
cmake -S . -B build -DAETHER_GTEST_SOURCE_DIR=/path/to/googletest
```

---

## CLI Usage (`aether-cli`)

Enumerate CPU, CUDA, Vulkan, Metal, and HIP devices:
```bash
aether-cli devices --json
```

Inspect or verify a Safetensors directory or GGUF file:
```bash
aether-cli inspect /path/to/model --json
aether-cli verify /path/to/model
```

Compile a Safetensors checkpoint into Aether quantized weights (`aq8_0`, `aq6_0`, `aq5_0`, `aq4_0`, `aq4_1`, `aq3_0`, `aq2_0`, or `mixed`):
```bash
aether-cli quantize --model /path/to/model --out /path/to/model-aq4 --format aq4_0 --json
```

Run inference (`cpu`, `cuda`, or `auto`):
```bash
aether-cli forward --model /path/to/model --tokens 1,2,3 --dump-layer-stats --logits-out logits.f32 --device cuda
aether-cli generate --model /path/to/model --prompt "Hello" --max-tokens 64 --temp 0.0 --ctx 2048 --device cuda
```

Evaluate simulated MoE expert placement schedulers:
```bash
aether-cli eval-schedulers --json
```

Start the localhost OpenAI-compatible HTTP/SSE server (for Mana or general clients):
```bash
aether-cli serve --model /path/to/model --host 127.0.0.1 --port 8092 --device cuda --ctx 16384 --vram-budget-mb 13312
```
*(Non-loopback binds such as `--host 0.0.0.0` are refused unless `--api-key` or `AETHER_API_KEY` is provided.)*

---

## Running Verification & Cross-Engine Benchmarks

```bash
# Full C++ test suite (31 tests across core, formats, CPU/CUDA ops, backends, memory tiers, scheduler, quant, MoE/hybrid, reliability)
ctest --test-dir build -C Release --output-on-failure

# Python parity & server API suite
python -m pytest tests/python/test_pytorch_parity.py tests/python/test_moe_hybrid_parity.py tests/python/test_server_api.py -v

# Optional real local Qwen3 Safetensors & GGUF validation
AETHER_TEST_QWEN3_DIR=/path/to/Qwen3-1.7B-hf python -m pytest tests/python/test_qwen3_real_parity.py -v
AETHER_TEST_GGUF_PATH=/path/to/model.gguf python -m pytest tests/python/test_gguf_real_inspect.py -v

# Reproducible cross-engine benchmark suite (Aether vs llama-server)
python python/aether_tools/benchmark_suite.py \
  --aether-cli build/Release/aether-cli.exe \
  --model-hf /path/to/Qwen3-1.7B-hf \
  --gguf-bf16 /path/to/Qwen3-1.7B-BF16.gguf \
  --gguf-q4 /path/to/Qwen3-1.7B-Q4_K_M.gguf \
  --llama-server /path/to/llama-server
```

Host scripts:
- Windows: `powershell -ExecutionPolicy Bypass -File scripts/smoke_test_windows.ps1`
- macOS / Linux: `bash scripts/smoke_test_macos.sh`

---

## Documentation
- [ARCHITECTURE.md](ARCHITECTURE.md) — Subsystem architecture, 3-tier memory, quantization, and Mana control plane
- [BENCHMARKS.md](BENCHMARKS.md) — Verified RTX 5080 / Ryzen 5800X measurements and cross-engine results vs `llama-server`
- [docs/MANA_INTEGRATION.md](docs/MANA_INTEGRATION.md) — Optional `aether-server-runtime.js` adapter guide
- [RESEARCH.md](RESEARCH.md) — Phase 0 audit of Mana, `Qwen4-35B-A3B`, `LookAtMyQuant`, and literature review
- [ROADMAP.md](ROADMAP.md) — Phase 0–9 milestone status and post-v0.1 optimization targets
- [SECURITY.md](SECURITY.md) — Untrusted checkpoint safety model and API security guarantees
- [CONTRIBUTING.md](CONTRIBUTING.md) — Clean-room policy and contribution guidelines
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Dependency and build-tool notices

---

## License

Copyright 2026 Mashiron Labs. Licensed under the [Apache License, Version 2.0](LICENSE).
