# Integrating Aether with Mana (Optional Backend)

Aether exposes an OpenAI-compatible HTTP/1.1 + Server-Sent Events (SSE) API server (`aether-cli serve`) alongside lifecycle and memory-budget endpoints tailored for desktop assistants such as [Mana](https://github.com/Yuuzulight/Mana).

## Design Principles

- **Optional & Non-Intrusive:** Mana continues using its existing `llama.cpp` backend by default. Aether runs strictly side-by-side when explicitly selected.
- **Localhost-Only by Default:** `aether-cli serve` binds `127.0.0.1` by default and refuses non-loopback binds (`0.0.0.0`, LAN IPs) unless an `--api-key` (or `AETHER_API_KEY`) is configured.
- **Zero Electron:** Aether ships a native C++20 WinSock2/POSIX socket server controlled via standard HTTP JSON/SSE or CLI subprocess.

## Starting the Server

```bash
aether-cli serve \
  --model /path/to/model \
  --models-dir /path/to/models \
  --host 127.0.0.1 \
  --port 8092 \
  --device auto \
  --ctx 16384 \
  --vram-budget-mb 13312
```

## Endpoints Provided

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Readiness probe (`status`, `model_loaded`, `device`) |
| `GET` | `/props` | Context limit, ChatML template metadata, loaded `model_path` (for Mana process adoption), and `vision_loaded` |
| `GET` | `/v1/models` | Loaded model plus discoverable models in `--models-dir` |
| `GET` | `/lora-adapters` | Compatibility stub (`[]`) |
| `POST` | `/tokenize` | BPE tokenization (`{"content": "..."}`) |
| `POST` | `/v1/chat/completions` | Chat completions (SSE streaming + JSON, multimodal `image_url`, `<think>` -> `reasoning_content`, `<tool_call>` parsing, `response_format` JSON validation, `timings`, socket-disconnect cancellation) |
| `POST` | `/aether/load` | Hot-load / switch active model & device (`auto`, `cpu`, `cuda`, `metal`, `hip`, `vulkan`) |
| `POST` | `/aether/unload` | Cancel active generation & release mapped weights/KV cache |
| `POST` | `/aether/vision` | Attach (`{"action":"attach","path":"..."}`) or detach (`{"action":"detach"}`) the vision projector |
| `POST` | `/aether/budget` | Update live VRAM/RAM/NVMe tier budget (`vram_budget_mb`, `ram_budget_mb`, `nvme_budget_mb`) |
| `GET` | `/aether/telemetry` | Active residency bytes, duplicate byte count (`0`), scheduler telemetry, `kv_quant`, vision state, and tier budgets |

## Using `aether-server-runtime.js` from Node.js / Mana

Copy or require [`integrations/mana/aether-server-runtime.js`](../integrations/mana/aether-server-runtime.js) inside an optional provider switch:

```js
const { AetherServerRuntime } = require('./aether-server-runtime');

const aether = new AetherServerRuntime({
  binaryPath: process.env.AETHER_CLI_PATH || 'aether-cli',
  port: 8092,
  device: 'auto',
  vramBudgetMb: 13312,
});

await aether.start('/path/to/Qwen3-1.7B-hf');
const reply = await aether.chatCompletion({
  messages: [{ role: 'user', content: 'Summarize Aether in one sentence.' }],
  max_tokens: 64,
  temperature: 0.0,
});
console.log(reply.choices[0].message.content);
await aether.stop();
```

### Vision Pipeline & Opt-In Mana Toggle (v1.0.0)

- OpenAI multimodal `messages[].content` arrays containing `type: "text"` and `type: "image_url"` (`data:image/...;base64,...` BMP/PPM/PGM payloads) are decoded and encoded cleanly via `VisionEncoder`, with runtime attach/detach via `POST /aether/vision`.
- On Mana builds carrying the `aether-backend.js` adapter, setting `MANA_INFERENCE_ENGINE=aether` + `MANA_AETHER_BIN=/path/to/aether-cli` switches Mana cleanly to Aether (defaulting to `llama.cpp` when unset).
