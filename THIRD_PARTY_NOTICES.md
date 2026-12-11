# Third-Party Notices

Aether's core C++20 inference runtime (`aether_core`) is independently implemented from scratch and contains **zero vendored or copied third-party source code** in Phase 1.

The following external packages are used strictly for automated testing, build configuration, or reference parity verification:

## Test Dependencies (C++ Build)

- **GoogleTest** (`googletest` v1.15.2)
  - Repository: https://github.com/google/googletest
  - License: BSD-3-Clause
  - Usage: Linked exclusively into C++ unit test binaries under `tests/` when `AETHER_BUILD_TESTS=ON`. Not linked into `aether_core` or `aether-cli`.

## Development, Parity & Benchmarking Tooling (Python — Not Linked into Engine)

Used solely in `tests/python/` and `python/aether_tools/` for reference validation and benchmarking:

- **PyTorch** (`torch`) — BSD-3-Clause
- **Hugging Face Transformers** (`transformers`) — Apache-2.0
- **Hugging Face Safetensors** (`safetensors`) — Apache-2.0
- **NumPy** (`numpy`) — BSD-3-Clause
- **pytest** — MIT

## Attribution Policy

Any future hardware SDKs or optional runtime dependencies added in Phases 2–9 (e.g., CUDA Toolkit, Metal, HIP/ROCm, Vulkan headers, HTTP library) must be documented here with exact version, license, and usage scope after verifying license compatibility with Apache 2.0.
