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
  --vision-model /path/to/mmproj.gguf \
  --engram /path/to/engram_pkg \
  --engram-ram-mb 2048 \
  --engram-vram-mb 0 \
  --host 127.0.0.1 \
  --port 8092 \
  --device auto \
  --ctx 16384 \
  --vram-budget-mb 13312 \
  --ram-budget-mb 16384 \
  --scheduler predictive \
  --kv-quant aq8_0
```

## Endpoints Provided

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Readiness probe (`status`, `model_loaded`, `device`) |
| `GET` | `/props` | Context limit, ChatML template metadata, loaded `model_path` (for Mana process adoption), and `vision_loaded` |
| `GET` | `/v1/models` | Loaded model plus discoverable models in `--models-dir` |
| `GET`, `POST` | `/lora-adapters` | List or replace local adapter scales |
| `POST` | `/tokenize` | BPE tokenization (`{"content": "..."}`) |
| `POST` | `/v1/chat/completions` | Chat completions (SSE streaming + JSON, multimodal `image_url`, `<think>` -> `reasoning_content`, `<tool_call>` parsing, `response_format` JSON validation, `timings`, socket-disconnect cancellation) |
| `POST` | `/aether/load` | Hot-load / switch active model & device (`auto`, `cpu`, `cuda`, `metal`, `hip`, `vulkan`) |
| `POST` | `/aether/unload` | Cancel active generation & release mapped weights/KV cache |
| `POST` | `/aether/vision` | Attach (`{"action":"attach","path":"..."}`) or detach (`{"action":"detach"}`) the vision projector |
| `POST` | `/aether/engram` | Attach (`{"action":"attach","path":"...","ram_budget_mb":2048,"vram_budget_mb":0}`) or detach (`{"action":"detach"}`) a standalone Engram conditional memory package |
| `POST` | `/aether/budget` | Update live VRAM/RAM/NVMe tier budget (`vram_budget_mb`, `ram_budget_mb`, `nvme_budget_mb`) |
| `GET` | `/aether/telemetry` *(alias `/aether/memory`)* | Active residency bytes, duplicate byte count (`0`), scheduler telemetry, Engram stats (`table_ram_bytes`, `table_vram_bytes`, `lookups`), CUDA MoE streamer stats, `kv_quant`, vision state, and tier budgets |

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

### Vision, Standalone Engram & Opt-In Mana Toggle (v1.1)

- OpenAI multimodal `messages[].content` arrays containing `type: "text"` and `type: "image_url"` (`data:image/...;base64,...` PNG/JPEG/GIF/WebP/BMP/PPM/PGM payloads) are decoded and encoded cleanly via `VisionEncoder`, with runtime attach/detach via `POST /aether/vision`.
- Standalone DeepSeek Engram conditional memory packages (`engram_config.json`, `engram_weights.safetensors`, `engram_tables.bin`) can be attached/detached without restarting via `aether.attachEngram(path, { ramBudgetMb, vramBudgetMb })` / `aether.detachEngram()` (`POST /aether/engram`) while keeping large embedding tables in System RAM / NVMe.
- On Mana builds carrying the `aether-backend.js` adapter, setting `MANA_INFERENCE_ENGINE=aether` + `MANA_AETHER_BIN=/path/to/aether-cli` switches Mana cleanly to Aether (defaulting to `llama.cpp` when unset), with optional `MANA_AETHER_ENGRAM_PATH`, `MANA_AETHER_ENGRAM_RAM_MB`, and `MANA_AETHER_ENGRAM_VRAM_MB` environment controls.

## Local LoRA adapters

Pass `serve --model MODEL --lora first.gguf --lora second.gguf` or configure
`loraPaths` in the JS runtime. IDs start at zero in registration order. Each
model load validates all registered files before replacing the engine and starts
with scales zero. Use `getLoraAdapters()` to list IDs and scales, then
`setLoraAdapters([{ id: 0, scale: 0.75 }])` to replace the complete selection.
Omitted IDs are disabled and `[]` disables all. POST returns `{"success":true}`.
Malformed entries, duplicate IDs or keys, extra fields and nonfinite scales
return 400. Unknown IDs or an unloaded model return 404 on POST. Requests
cannot supply paths. Switching waits for generation to finish and clears
prefix, recurrent and logits caches.

Supported GGUF adapters have `adapter.type=lora` and one or more F32, F16 or
BF16 pairs. Append `.weight.lora_a` and `.weight.lora_b` to `output` or
`blk.L.{attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down}`.
Qwen35 DeltaNet layers accept `blk.L.{attn_qkv,attn_gate,ssm_alpha,ssm_beta,ssm_out}`.
Shared experts accept `blk.L.{ffn_gate_shexp,ffn_up_shexp,ffn_down_shexp,ffn_gate_inp_shexp}`.
The last target is the optional scalar gate. Each projection must exist on that
layer. Individual routed experts, routers and convolution weights remain unsupported.
GGML dimensions are [input, rank] for A and [rank, output] for B.
A positive `adapter.lora.alpha` multiplies the selected scale by alpha/rank
for each pair. Zero or absent alpha leaves the scale unchanged. Shape checks
cannot verify training provenance.

CPU and CUDA add each scaled low-rank product before subsequent operations.
CUDA stages replacement weights in VRAM before switching and runs eager
per-row adapter matvecs during prefill and decode. Allow VRAM for both sets
during a change, including two float scratch vectors per selection sized to
the largest rank or output width. A rejected update preserves the prior
selection and prefix. Successful changes invalidate the decode graph.
Disabling all adapters allows a new baseline graph capture.

For streaming chat, send `stream: true`, a positive integer `max_tokens` and
`temperature: 0` for greedy decoding. The server holds back possible stop
prefixes across tokens, then emits a terminal chunk with usage and
`timings.cache_n` followed by one `[DONE]` event. A repeated hybrid prompt
can reuse its entire checkpoint. Ordinary KV reuse recomputes the final
prompt token.

## CUDA MoE streaming

`--prefetch-experts` or JS `prefetchExperts: true` queues scheduler predictions or the previous top-k
of the next routed layer on the transfer worker. The demand path still executes
the actual router selection. Inspect `moe_streamer.prefetch_*` in
`/aether/telemetry`. Predictions may miss or be skipped under memory pressure.

The single-file GGUF path slices contiguous `blk.L.ffn_{gate,up,down}_exps.weight`
matrices by expert, or accepts `ffn_gate_up_exps.weight` with gate rows followed
by up rows inside each expert. Packed layouts include GGML Q4_0 (AQ4_0, ID 2),
Q4_K (12), Q6_K (14) and Aether private AQ2_0 (0x80000002, distinct from Q2_K).
Slices borrow the mapping. Staging copies packed bytes without expanding weights.
Qwen3-Coder-30B-A3B and Qwen3.5-35B-A3B remain real-model qualification targets.
GGUF MoE requires CUDA, supported router and projection layouts, and sufficient
VRAM for non-streamed weights and KV. Qwen3.5 also depends on compatible SSM
geometry, separate alpha/beta projections and shared expert tensors. Synthetic
slab tests do not establish tokenizer, long-context or full-model parity.
