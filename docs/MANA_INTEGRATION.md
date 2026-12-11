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
| `GET` | `/props` | Context limit and ChatML template metadata |
| `GET` | `/v1/models` | Loaded model plus discoverable models in `--models-dir` |
| `GET` | `/lora-adapters` | Compatibility stub (`[]`) |
| `POST` | `/tokenize` | BPE tokenization (`{"content": "..."}`) |
| `POST` | `/v1/chat/completions` | Chat completions (SSE streaming + JSON, `<think>` -> `reasoning_content`, `<tool_call>` parsing, `response_format` JSON validation, `timings`, socket-disconnect cancellation) |
| `POST` | `/aether/load` | Hot-load / switch active model & device (`auto`, `cpu`, `cuda`) |
| `POST` | `/aether/unload` | Cancel active generation & release mapped weights/KV cache |
| `POST` | `/aether/budget` | Update live VRAM/RAM/NVMe tier budget (`vram_budget_mb`, etc.) |
| `GET` | `/aether/telemetry` | Active residency bytes, duplicate byte count (`0`), and tier budgets |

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

### Vision Pipeline Status

- Structured OpenAI multimodal message content arrays (`type: "text"`) are parsed cleanly without failing.
- Image tensor preprocessing (`image_url` -> vision encoder patch embeddings) remains pending vision-encoder adapter implementation; see [ROADMAP.md](../ROADMAP.md).
