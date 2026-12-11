# Security Policy

## Threat Model

An LLM inference engine routinely loads untrusted model checkpoints (`safetensors`, `gguf`, `config.json`, `tokenizer.json`) downloaded from public hubs and may expose an HTTP inference server to local client applications such as **Mana**.

Aether treats **all model files, metadata headers, and network inputs as untrusted**.

## Security Invariants

### 1. Untrusted Model File Parsing
- **Header & Container Size Caps:**
  - Safetensors JSON headers are bounded (`<= 100 MiB`) and checked against actual mapped file size before parsing.
  - GGUF `tensor_count` and `kv_count` are capped (`<= 1,000,000`) and verified against remaining file bytes before allocation.
- **Integer Overflow & Bounds Checking:**
  - All tensor element counts and byte sizes use `uint64_t` overflow-checked arithmetic (`checked_numel`, `checked_byte_size`).
  - Every tensor slice `[data_offsets[0], data_offsets[1])` is validated to satisfy `begin <= end`, `end - begin == expected_byte_size`, and `data_base + end <= file_size`.
- **Depth-Limited JSON Parsing:**
  - Aether's standalone JSON parser enforces a hard nesting depth limit (`max_depth = 64`) to prevent stack exhaustion on crafted payloads.
- **Integrity Verification:**
  - `aether-cli verify` validates all tensor descriptors and computes FIPS 180-4 SHA-256 checksums across model artifacts.

### 2. Runtime & Memory Safety
- No silent out-of-bounds reads/writes on token IDs, KV cache positions, or prompt lengths; all runtime failures return structured `Status` / `Result<T>` errors.
- Graceful cancellation and out-of-memory error paths without leaking file mappings or device allocations.
- No `Electron` runtime or unvetted remote telemetry.

### 3. Network API Security (Phase 7 Server)
- **Localhost-Only Default:** The HTTP server binds strictly to `127.0.0.1` (`localhost`) by default.
- **Remote Exposure Requires Auth:** Binding to non-loopback interfaces will require explicit opt-in and bearer-token authentication.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on the Mashiron Labs repository (maintained by `Yuuzulight`) rather than opening public issues with exploit details. Include:
- Affected component and commit hash
- Minimal reproduction input or malformed header fixture
- Observed behavior vs. expected error status
