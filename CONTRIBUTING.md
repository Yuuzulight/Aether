# Contributing to Aether

Thank you for contributing to **Aether** under **Mashiron Labs** (`Yuuzulight`).

## 1. Clean-Room Independence Policy (Mandatory)

Aether is an independently written inference and quantization engine licensed under **Apache 2.0**. Contributors **MUST NOT**:

- Copy, adapt, port, wrap, or vendor source code from `llama.cpp`, `ggml`, `LookAtMyQuant`, `Ollama`, `vLLM`, or other third-party inference runtimes.
- Submit code derived from reverse-engineering proprietary binaries.

Contributors **MAY**:
- Read published research papers, official format specifications (Safetensors, GGUF, Hugging Face `config.json` / `tokenizer.json`), and standard hardware SDK documentation (CUDA, Metal, HIP, Vulkan).
- Use competing engines as black-box benchmark baselines and numerical reference outputs.

Every algorithmic claim in documentation or PRs must cite verified literature or reproducible benchmarks.

## 2. Engineering Standards

- **Language & Build:** C++20 (`-Wall -Wextra -Wpedantic` on GCC/Clang, `/W4` on MSVC), zero compiler warnings on CI.
- **Safety:**
  - Always bounds-check tensor shapes, file offsets, and arithmetic (`checked_numel`, `checked_byte_size`).
  - Never perform unchecked pointer casts or ignore integer overflow on untrusted file inputs.
  - Keep functions focused, single-purpose, and cleanly separated across `core`, `format`, `backend`, `memory`, `scheduler`, `model`, `tokenizer`, and `runtime`.
- **Correctness First:**
  - Any new operator or kernel must pass numerical parity against the CPU reference implementation and/or PyTorch reference outputs before optimization work lands.
  - Never commit fake implementations, placeholder benchmarks, or fabricated metrics.
- **Privacy & Hygiene:**
  - Never commit personal names, private machine paths, credentials, API keys, or unrelated user data.

## 3. Pull Request Checklist

1. Code compiles cleanly in Release and Debug modes.
2. All C++ GoogleTest suites pass (`ctest --output-on-failure`).
3. Python parity tests pass (`pytest tests/python/test_pytorch_parity.py`).
4. Documentation (`ARCHITECTURE.md`, `ROADMAP.md`, `BENCHMARKS.md`, `THIRD_PARTY_NOTICES.md`) is updated if interfaces, dependencies, or measured results change.
5. Commits are small, focused, and follow Conventional Commits (`feat(...)`, `fix(...)`, `docs(...)`, `test(...)`).

## 4. License

By submitting a contribution, you agree that your work is licensed under the [Apache License, Version 2.0](LICENSE).
