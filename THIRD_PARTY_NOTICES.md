# Third-Party Notices

Aether's core C++20 runtime (`aether_core`) and HTTP/SSE server (`aether-cli serve`) are independently implemented from scratch and contain **zero vendored or copied third-party source code**.

All hardware driver/loader probes (`nvcuda.dll` / `libcuda.so.1`, `amdhip64.dll` / `libamdhip64.so`, `vulkan-1.dll` / `libvulkan.so.1`, WinSock2 `ws2_32`) bind purely to OS/driver system interfaces or minimal C ABI declarations at runtime.

## Build-Time System & Test Dependencies

- **GoogleTest** (`googletest` v1.15.2)
  - Repository: https://github.com/google/googletest
  - License: BSD-3-Clause
  - Usage: Linked exclusively into unit/reliability test binaries under `tests/` when `AETHER_BUILD_TESTS=ON`. Not linked into `aether_core` or `aether-cli`.
- **Apple Metal & Foundation Frameworks** (macOS builds only, `if(APPLE)`)
  - Vendor: Apple Inc. (system SDK frameworks linked dynamically on macOS)
- **Windows Sockets (`ws2_32`)** (Windows builds only, `if(WIN32)`)
  - Vendor: Microsoft Windows SDK system import library

## Development, Parity & Benchmarking Tooling (Python — Not Linked into Engine)

Used solely in `tests/python/` and `python/aether_tools/` for reference validation and cross-engine benchmarking:

- **PyTorch** (`torch`) — BSD-3-Clause
- **Hugging Face Transformers** (`transformers`) — Apache-2.0
- **Hugging Face Safetensors** (`safetensors`) — Apache-2.0
- **NumPy** (`numpy`) — BSD-3-Clause
- **pytest** — MIT

## Research & Baseline References (No Code Copied)

Architectural analysis and benchmark comparisons reference public specifications and binaries of:
- **llama.cpp** (`ggml-org/llama.cpp`) — MIT (used only as an external `llama-server` subprocess baseline in `benchmark_suite.py`)
- **LookAtMyQuant** (`ShinMegamiBoson/lookatmyquant`) — Apache-2.0
- **Mana** (`Yuuzulight/Mana`) — inspected solely to design compatible optional adapter contracts
