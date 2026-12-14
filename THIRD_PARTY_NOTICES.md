# Third-Party Notices

Aether's core LLM C++20 runtime (`aether_core`) and HTTP/SSE server (`aether-cli serve`) are independently implemented from scratch without copying inference or quantization code from existing engines. Compressed multimodal image decoding (`src/vision/vision_encoder.cpp`) integrates the standalone third-party codecs listed below.

All hardware driver/loader probes (`nvcuda.dll` / `libcuda.so.1`, `amdhip64.dll` / `libamdhip64.so`, `vulkan-1.dll` / `libvulkan.so.1`, WinSock2 `ws2_32`) bind purely to OS/driver system interfaces or minimal C ABI declarations at runtime.

## Third-Party Runtime Image Codecs

- **stb_image.h** (`third_party/stb/stb_image.h`)
  - Repository: https://github.com/nothings/stb
  - License: MIT / Public Domain (Unlicense)
  - SHA-256: `DFC2AADDA6295F67F677587773F25E5BF8C8AD427ED0DB7C518525C91E72E020`
  - Usage: In-memory PNG, JPEG, and GIF image decoding (`STBI_NO_STDIO`).
- **libwebp** (`v1.4.0`, `webpdecoder`)
  - Repository: https://chromium.googlesource.com/webm/libwebp
  - License: BSD-3-Clause
  - Usage: Native WebP header inspection (`WebPGetInfo`) and RGB decoding (`WebPDecodeRGB`), fetched via CMake `FetchContent` when `AETHER_WITH_WEBP=ON`.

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
