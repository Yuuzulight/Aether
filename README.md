# Aether

**Aether** is an independent, source-available, hardware-adaptive LLM inference and quantization engine created under **Mashiron Labs** (by Yuuzulight), licensed under [Mashiron-1.0](LICENSE).

Its primary goal is high-quality local inference of large models—including sparse Mixture-of-Experts (MoE) and hybrid attention architectures—on consumer hardware by intelligently coordinating model weights across **GPU VRAM**, **system RAM**, and **NVMe storage** while preserving numerical correctness and model intelligence.

> **Clean-Room Independence:** Aether is written from scratch in C++20 (zero external runtime frameworks, zero Electron). It does not fork, wrap, vendor, or copy implementation code from `llama.cpp`, `LookAtMyQuant`, `Ollama`, or other inference engines. External engines and publications are used strictly as research references and benchmark baselines.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/aether-architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/aether-architecture-light.svg">
  <img width="100%" src="docs/assets/aether-architecture-light.svg" alt="Aether groups prompt routes by expert, overlaps host-to-device copies with CUDA compute, and restores expert cache capacity after prefill. AQ4_0 stores 4-bit Hadamard-rotated keys and values.">
</picture>

### Verified measurements

| Test | Reference | Result | Scope |
| --- | ---: | ---: | --- |
| [Full-prompt prefill](https://github.com/Yuuzulight/Aether/pull/19) | 64 rows | 3.48× / 3.40× faster | Full first / 64 first |
| [Prompt H2D transfers](docs/cuda-moe-prefill.md) | 55,145 | 9,382 | Both run orders |
| [CUDA kernels](docs/cuda-two-bit.md) | 4096×4096 input | 956.96 / 325.92 effective GFLOP/s | AQ2_0 / FWHT256, resident buffers |
| [AQ4_0 KV storage](docs/AQ4_KV.md) | F16, 16 MiB | 4.5 MiB (−71.9%) | Logical K+V bytes including scales |

[PR #19](https://github.com/Yuuzulight/Aether/pull/19) measured opt-in full prefill before rebase on an RTX 5080 with Qwen3.6-35B-A3B-UD-Q4_K_M. Neither short comparison showed decode loss (1,223 prompt tokens, 26 generated). A separate 65-token probe matched all 248,320 final logits byte for byte. Kernel and KV measurements come from separate tests.

---

## v1.1 Release Status (Phases 0–9 + Native Standalone Engram & CUDA MoE Streaming)

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **Phase 0** | Mana audit, `Qwen4-35B-A3B`, `arXiv:2601.07372` Engram & prior-art research, architecture design | **Implemented** |
| **Phase 1** | CPU reference engine (`CpuBackend`, Safetensors + single-file `.gguf` execution, `BpeTokenizer`, `Sampler`, PyTorch parity) | **Implemented & Measured** |
| **Phase 2** | CUDA Driver API + PTX 7.5 JIT (Blackwell `sm_120`, zero `nvcc`, 8-token batched prefill GEMM, direct GGUF `Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`, Q8 KV cache, `qwen35` Gated DeltaNet & Engram kernels) | **Implemented & Measured** *(RTX 5080, see `BENCHMARKS.md`)* |
| **Phase 3** | MoE auto-detection + CUDA dynamic expert streaming + top-k/shared routing, native `qwen35` hybrid GGUF (CPU & CUDA), QSA, PLE, lossless speculative decoding (`--speculative`) | **Implemented & Measured** |
| **Phase 4** | 3-tier VRAM / System RAM / NVMe `ThreeTierPagedTable`, background async I/O worker + pinning, **Standalone Engram** (`--engram`), zero weight duplication (`duplicate_weight_bytes == 0`) | **Implemented & Measured** |
| **Phase 5** | Static, LRU, Cost-Aware, LFU-Decay & Predictive Co-Activation expert schedulers (`--scheduler`, `eval-schedulers`) | **Implemented & Tested** |
| **Phase 6** | `AQ8_0`..`AQ2_0` quantization, sparse outlier overlay, FWHT + Trellis 2-bit, GGUF dequant (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`), quantized KV caches (`--kv-quant`) | **Implemented & Measured** |
| **Phase 7** | Native WinSock2/POSIX HTTP/1.1 + SSE server (`aether-cli serve`), clean-room ViT + `qwen3vl_merger` `mmproj` vision encoder (`/aether/vision`, `image_url`, `--vision-model`/`--image`), hot-attach `/aether/engram` & `/aether/memory`, `GET /props` `model_path`, opt-in Mana backend | **Implemented & Measured** |
| **Phase 8** | Unified device factory (`aether-cli devices`), Apple Metal (`.mm`/`.metal` BF16/F16/AQ8/AQ4), AMD HIP (`amdhip64`), Vulkan SPIR-V 1.0 compute shaders | **Implemented** *(Vulkan `add_inplace`+`swiglu` measured on RTX 5080, see `BENCHMARKS.md`; Metal/HIP `[PENDING HARDWARE]`)* |
| **Phase 9** | Reliability/fuzz suite (`test_reliability`), vision & GGUF suites, CMake/CPack v1.0.0 packaging, deferred GPU validation kit (`scripts/run_gpu_validation_1_0.ps1`) | **Implemented & Verified** |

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

Inspect or verify a Safetensors directory, GGUF file, or standalone Engram package:
```bash
aether-cli inspect /path/to/model --json
aether-cli engram-inspect /path/to/engram_pkg --json
aether-cli verify /path/to/model
```

Compile a Safetensors checkpoint into Aether quantized weights (`aq8_0`, `aq6_0`, `aq5_0`, `aq4_0`, `aq4_1`, `aq3_0`, `aq2_0`, or `mixed`):
```bash
aether-cli quantize --model /path/to/model --out /path/to/model-aq4 --format aq4_0 --json
```

Run inference (`cpu`, `cuda`, `metal`, `hip`, `vulkan`, or `auto`) on Safetensors directories or single-file `.gguf` models (including `qwen35` hybrid and multimodal `--vision-model` `mmproj` GGUFs):
```bash
aether-cli forward --model /path/to/model --tokens 1,2,3 --dump-layer-stats --logits-out logits.f32 --device cpu
aether-cli generate --model /path/to/model.gguf --prompt "Hello" --max-tokens 64 --temp 0.0 --ctx 2048 --kv-quant aq8_0 --speculative --scheduler predictive
aether-cli generate --model /path/to/Qwen3.5-4B-Q4_K_M.gguf --vision-model /path/to/mmproj-Qwen3.5-4B-BF16.gguf --image image.png --prompt "Describe this image briefly." --max-tokens 32 --temp 0.0 --ctx 256 --device cuda
```

Start the localhost OpenAI-compatible HTTP/SSE server (with optional vision projector or standalone Engram memory, for Mana or general clients):
```bash
aether-cli serve --model /path/to/model.gguf --vision-model /path/to/mmproj.gguf --engram /path/to/engram_pkg --engram-ram-mb 2048 --host 127.0.0.1 --port 8092 --device auto --ctx 16384 --vram-budget-mb 13312 --ram-budget-mb 16384 --kv-quant aq8_0
```
*(Non-loopback binds such as `--host 0.0.0.0` are refused unless `--api-key` or `AETHER_API_KEY` is provided.)*

Build redistributable CPack v1.0.0 archives:
```powershell
cpack --config build/CPackConfig.cmake -C Release -B build/packages
```

---

## Running Verification & Deferred GPU Validation

```powershell
# CPU-only C++ test suite (when GPU is busy)
$env:AETHER_SKIP_GPU_TESTS = "1"
ctest --test-dir build -C Release --output-on-failure

# Full RTX 5080 / CUDA / Vulkan SPIR-V validation & benchmark report (when GPU is free)
powershell -ExecutionPolicy Bypass -File scripts/run_gpu_validation_1_0.ps1 -ModelPath /path/to/model.gguf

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

Copyright 2026 Mashiron Labs. Licensed under the [Mashiron License, Version 1.0](LICENSE) (`Mashiron-1.0`).

Commercial use is permitted subject to the license terms. Retain the license and attribution notices, including [NOTICE](NOTICE), and prominently mark modified files. Third-party AI training requires prior express written permission from Mashiron Labs. See [third-party notices](THIRD_PARTY_NOTICES.md) for dependency terms.

### CLI defaults and portable release staging

Run `aether-cli --help` for commands or `aether-cli --version` for a single version line.
`serve` defaults to 127.0.0.1 on port 8080 with a 2048-token context.
Use `--port 0` to let the OS choose a port and read the bound port from startup JSON.
Set `AETHER_API_KEY` for non-loopback access. The server can start without a model.
`forward` and `generate` require an existing `--model` path and default to a 512-token context.

Stage a prebuilt executable with Python 3.9+ from the repository root.

```sh
python scripts/package_release.py build/aether-cli dist/aether
```

On Windows pass the path to the .exe. The output directory must be new.
It contains the CLI under bin/, license and notice files, this README and a sorted
SHA256SUMS.txt covering all payload files. Run `sha256sum -c SHA256SUMS.txt`
inside that directory to verify. Models and external runtime dependencies are separate.
Configure with `-DAETHER_CLI_CPU_TESTS_ONLY=ON` to build and run the standalone
parser and packaging tests with CMake and CTest.
