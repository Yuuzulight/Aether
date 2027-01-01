import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync, spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const RUNELLE_DIR = path.resolve(__dirname, '..');
const BIN = path.join(RUNELLE_DIR, 'target', 'aether');

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'aether-e2e-'));
const activeProcs = new Set();

function cleanup() {
  for (const p of activeProcs) {
    try { p.kill('SIGTERM'); } catch {}
  }
  activeProcs.clear();
  try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch {}
}
process.on('exit', cleanup);
process.on('SIGTERM', () => { cleanup(); process.exit(143); });
process.on('SIGINT', () => { cleanup(); process.exit(130); });

// --- Synthetic GGUF v3 & Safetensors builders ---

function makeDetFloats(count, seed = 42) {
  const out = new Float32Array(count);
  let x = seed >>> 0;
  for (let i = 0; i < count; i++) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    out[i] = ((x & 0xFFFF) / 32768.0 - 1.0) * 0.25;
  }
  return out;
}

class BinWriter {
  constructor() { this.chunks = []; this.len = 0; }
  u32(v) { const b = Buffer.alloc(4); b.writeUInt32LE(v >>> 0, 0); this.chunks.push(b); this.len += 4; }
  u64(v) { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v), 0); this.chunks.push(b); this.len += 8; }
  f32(v) { const b = Buffer.alloc(4); b.writeFloatLE(v, 0); this.chunks.push(b); this.len += 4; }
  str(s) {
    const sb = Buffer.from(s, 'utf8');
    this.u64(sb.length);
    this.chunks.push(sb);
    this.len += sb.length;
  }
  strArray(arr) {
    this.u32(9); // ARRAY
    this.u32(8); // STRING
    this.u64(arr.length);
    for (const s of arr) this.str(s);
  }
  align(a = 32) {
    const rem = this.len % a;
    if (rem !== 0) {
      const pad = Buffer.alloc(a - rem);
      this.chunks.push(pad);
      this.len += pad.length;
    }
  }
  raw(buf) { this.chunks.push(buf); this.len += buf.length; }
  toBuffer() { return Buffer.concat(this.chunks); }
}

function buildSyntheticGgufMoe(filePath) {
  const dim = 32;
  const nHeads = 2;
  const nKv = 2;
  const ffn = 32;
  const nExp = 2;
  const topK = 2;
  // Vocab includes JSON structural chars + letters for BPE & JSON-constraint testing
  const vocab = ['<pad>', '<bos>', '<eos>', '{', '}', '[', ']', ':', ',', '"', ' ', '0', '1', 'a', 'b', 'h', 'e', 'l', 'o', 'he', 'll', 'hello'];
  const merges = ['h e', 'l l', 'he ll', 'hell o'];
  const vocabSize = vocab.length;

  const w = new BinWriter();
  const tensors = [];
  const dataParts = [];
  let offset = 0;

  function addTensor(name, shapeRowMajor, seed) {
    // GGUF dims are reversed (ne0=cols, ne1=rows)
    const ggufDims = [...shapeRowMajor].reverse();
    const numel = shapeRowMajor.reduce((a, b) => a * b, 1);
    const floats = makeDetFloats(numel, seed);
    const bytes = Buffer.from(floats.buffer, floats.byteOffset, floats.byteLength);
    tensors.push({ name, ggufDims, offset });
    dataParts.push(bytes);
    offset += bytes.length;
  }

  addTensor('token_embd.weight', [vocabSize, dim], 11);
  addTensor('output_norm.weight', [dim], 12);
  addTensor('blk.0.attn_norm.weight', [dim], 13);
  addTensor('blk.0.ffn_norm.weight', [dim], 14);
  addTensor('blk.0.attn_q.weight', [dim, dim], 15);
  addTensor('blk.0.attn_k.weight', [dim, dim], 16);
  addTensor('blk.0.attn_v.weight', [dim, dim], 17);
  addTensor('blk.0.attn_output.weight', [dim, dim], 18);
  addTensor('blk.0.ffn_gate_inp.weight', [nExp, dim], 19);
  for (let e = 0; e < nExp; e++) {
    addTensor(`blk.0.ffn_gate.${e}.weight`, [ffn, dim], 20 + e * 3);
    addTensor(`blk.0.ffn_up.${e}.weight`, [ffn, dim], 21 + e * 3);
    addTensor(`blk.0.ffn_down.${e}.weight`, [dim, ffn], 22 + e * 3);
  }

  const kvCount = 15;
  w.u32(0x46554747); // GGUF
  w.u32(3);          // v3
  w.u64(tensors.length);
  w.u64(kvCount);

  w.str('general.architecture'); w.u32(8); w.str('llama');
  w.str('general.alignment'); w.u32(4); w.u32(32);
  w.str('llama.block_count'); w.u32(4); w.u32(1);
  w.str('llama.embedding_length'); w.u32(4); w.u32(dim);
  w.str('llama.attention.head_count'); w.u32(4); w.u32(nHeads);
  w.str('llama.attention.head_count_kv'); w.u32(4); w.u32(nKv);
  w.str('llama.feed_forward_length'); w.u32(4); w.u32(ffn);
  w.str('llama.context_length'); w.u32(4); w.u32(128);
  w.str('llama.expert_count'); w.u32(4); w.u32(nExp);
  w.str('llama.expert_used_count'); w.u32(4); w.u32(topK);
  w.str('llama.rope.freq_base'); w.u32(6); w.f32(10000.0);
  w.str('tokenizer.ggml.bos_token_id'); w.u32(4); w.u32(1);
  w.str('tokenizer.ggml.eos_token_id'); w.u32(4); w.u32(2);
  w.str('tokenizer.ggml.tokens'); w.strArray(vocab);
  w.str('tokenizer.ggml.merges'); w.strArray(merges);

  for (const t of tensors) {
    w.str(t.name);
    w.u32(t.ggufDims.length);
    for (const d of t.ggufDims) w.u64(d);
    w.u32(0); // F32
    w.u64(t.offset);
  }
  w.align(32);
  for (const dp of dataParts) w.raw(dp);
  const buf = w.toBuffer();
  fs.writeFileSync(filePath, buf);
  return { sha256: crypto.createHash('sha256').update(buf).digest('hex'), tensors: tensors.length };
}

function buildSyntheticSafetensorsModel(dirPath) {
  fs.mkdirSync(dirPath, { recursive: true });
  const dim = 32;
  const ffn = 32;
  const vocab = 259;
  const cfg = {
    model_type: 'llama',
    num_hidden_layers: 1,
    hidden_size: dim,
    num_attention_heads: 2,
    num_key_value_heads: 2,
    intermediate_size: ffn,
    vocab_size: vocab,
    max_position_embeddings: 64,
  };
  fs.writeFileSync(path.join(dirPath, 'config.json'), JSON.stringify(cfg));

  const header = { __metadata__: { format: 'pt' } };
  const parts = [];
  let off = 0;
  function add(name, shape, seed) {
    const n = shape.reduce((a, b) => a * b, 1);
    const fl = makeDetFloats(n, seed);
    const b = Buffer.from(fl.buffer, fl.byteOffset, fl.byteLength);
    header[name] = { dtype: 'F32', shape, data_offsets: [off, off + b.length] };
    parts.push(b);
    off += b.length;
  }
  add('model.embed_tokens.weight', [vocab, dim], 101);
  add('model.layers.0.input_layernorm.weight', [dim], 102);
  add('model.layers.0.self_attn.q_proj.weight', [dim, dim], 103);
  add('model.layers.0.self_attn.k_proj.weight', [dim, dim], 104);
  add('model.layers.0.self_attn.v_proj.weight', [dim, dim], 105);
  add('model.layers.0.self_attn.o_proj.weight', [dim, dim], 106);
  add('model.layers.0.post_attention_layernorm.weight', [dim], 107);
  add('model.layers.0.mlp.gate_proj.weight', [ffn, dim], 108);
  add('model.layers.0.mlp.up_proj.weight', [ffn, dim], 109);
  add('model.layers.0.mlp.down_proj.weight', [dim, ffn], 110);
  add('model.norm.weight', [dim], 111);

  const hbuf = Buffer.from(JSON.stringify(header), 'utf8');
  const lenBuf = Buffer.alloc(8);
  lenBuf.writeBigUInt64LE(BigInt(hbuf.length), 0);
  const full = Buffer.concat([lenBuf, hbuf, ...parts]);
  const stPath = path.join(dirPath, 'model.safetensors');
  fs.writeFileSync(stPath, full);
  return { stPath, sha256: crypto.createHash('sha256').update(full).digest('hex') };
}

function runCli(args) {
  return execFileSync(BIN, args, { encoding: 'utf8', timeout: 15000 });
}

function startServer(args) {
  return new Promise((resolve, reject) => {
    const proc = spawn(BIN, args, { stdio: ['ignore', 'pipe', 'pipe'] });
    activeProcs.add(proc);
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => {
      proc.kill('SIGTERM');
      reject(new Error(`Server startup timeout. stdout=${stdout} stderr=${stderr}`));
    }, 5000);
    proc.stdout.on('data', (chunk) => {
      stdout += chunk.toString('utf8');
      const nl = stdout.indexOf('\n');
      if (nl >= 0) {
        clearTimeout(timer);
        const line = stdout.slice(0, nl).trim();
        try {
          const info = JSON.parse(line);
          resolve({ proc, info });
        } catch (e) {
          reject(new Error(`Bad server startup line: ${line}`));
        }
      }
    });
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('exit', (code) => {
      activeProcs.delete(proc);
      clearTimeout(timer);
      reject(new Error(`Server exited early with code ${code}: ${stderr}`));
    });
  });
}

function stopServer(proc) {
  return new Promise((resolve) => {
    if (!proc || proc.exitCode !== null) return resolve();
    proc.once('exit', () => { activeProcs.delete(proc); resolve(); });
    proc.kill('SIGTERM');
    setTimeout(() => {
      if (proc.exitCode === null) proc.kill('SIGKILL');
      activeProcs.delete(proc);
      resolve();
    }, 2000).unref();
  });
}

// --- Build fixtures ---
const ggufPath = path.join(tmpDir, 'tiny_moe.gguf');
const ggufInfo = buildSyntheticGgufMoe(ggufPath);
const stDir = path.join(tmpDir, 'st_model');
const stInfo = buildSyntheticSafetensorsModel(stDir);
const corruptGgufPath = path.join(tmpDir, 'corrupt.gguf');
fs.writeFileSync(corruptGgufPath, Buffer.from('NOTGGUF_GARBAGE'));

test('version and help CLI', () => {
  assert.match(runCli(['--version']), /aether 1\.1\.0/);
  assert.match(runCli(['--help']), /eval-schedulers/);
});

test('devices --json probes CPU/RAM/GPU cleanly', () => {
  const d = JSON.parse(runCli(['devices', '--json']));
  assert.equal(d.engine, 'aether-runelle');
  assert.ok(d.cpu.cores >= 1);
  assert.ok(d.cpu.ram_total_mb > 0);
  assert.equal(d.vulkan.spirv_backend, true);
});

test('eval-schedulers --json compares all 5 policies with routing unchanged', () => {
  const r = JSON.parse(runCli(['eval-schedulers', '--json']));
  assert.equal(r.ok, true);
  assert.equal(r.routing_unchanged, true);
  assert.equal(r.results.length, 5);
  const byName = Object.fromEntries(r.results.map((x) => [x.policy, x]));
  for (const name of ['static', 'lru', 'lfu', 'cost_aware', 'predictive']) {
    assert.ok(byName[name], `missing ${name}`);
    assert.equal(byName[name].routing_unchanged, true);
  }
  assert.ok(byName.predictive.prefetches > 0);
  assert.ok(byName.predictive.effective_latency_us < byName.static.effective_latency_us);
});

test('inspect and verify GGUF v3 + Safetensors + fail-closed corrupt file', () => {
  const ig = JSON.parse(runCli(['verify', ggufPath, '--json']));
  assert.equal(ig.ok, true);
  assert.equal(ig.format, 'gguf');
  assert.equal(ig.version, 3);
  assert.equal(ig.tensor_count, ggufInfo.tensors);
  assert.equal(ig.sha256, ggufInfo.sha256);

  const is = JSON.parse(runCli(['verify', stDir, '--json']));
  assert.equal(is.ok, true);
  assert.equal(is.format, 'safetensors');
  assert.equal(is.sha256, stInfo.sha256);

  const bad = spawnSync(BIN, ['inspect', corruptGgufPath, '--json'], { encoding: 'utf8' });
  assert.notEqual(bad.status, 0);
  const badJson = JSON.parse(bad.stdout);
  assert.equal(badJson.ok, false);
});

test('quantize --format aq4_0 emits verified manifest and compressed weights', () => {
  const qOut = path.join(tmpDir, 'quant_aq4');
  const res = JSON.parse(runCli(['quantize', '--model', ggufPath, '--out', qOut, '--format', 'aq4_0', '--json']));
  assert.equal(res.ok, true);
  assert.equal(res.format, 'aq4_0');
  assert.ok(res.quantized_tensors > 0);
  assert.ok(res.compression_ratio > 1.2);
  const wBuf = fs.readFileSync(path.join(qOut, 'weights.aq'));
  const actualSha = crypto.createHash('sha256').update(wBuf).digest('hex');
  assert.equal(res.weights_sha256, actualSha);
  const manifest = JSON.parse(fs.readFileSync(path.join(qOut, 'aether_quant.json'), 'utf8'));
  assert.equal(manifest.ok, true);
});

test('forward on GGUF (F32 & Q8_0 KV) and Safetensors', () => {
  const f1 = JSON.parse(runCli(['forward', '--model', ggufPath, '--tokens', '1,2,3', '--json']));
  assert.equal(f1.ok, true);
  assert.equal(f1.top_k.length, 5);
  assert.ok(Number.isFinite(f1.top_k[0].logit));

  const f2 = JSON.parse(runCli(['forward', '--model', ggufPath, '--tokens', '1,2,3', '--kv-quant', 'aq8_0', '--json']));
  assert.equal(f2.ok, true);
  assert.equal(f2.kv_quant, 'aq8_0');

  const fs1 = JSON.parse(runCli(['forward', '--model', stDir, '--tokens', '1,2,3', '--json']));
  assert.equal(fs1.ok, true);
  assert.equal(fs1.top_k.length, 5);
});

test('generate greedy and speculative decode match identically', () => {
  const g1 = JSON.parse(runCli(['generate', '--model', ggufPath, '--prompt', 'hello', '--max-tokens', '8', '--temp', '0.0', '--json']));
  const g2 = JSON.parse(runCli(['generate', '--model', ggufPath, '--prompt', 'hello', '--max-tokens', '8', '--temp', '0.0', '--speculative', '--speculative-draft', '3', '--json']));
  assert.equal(g1.ok, true);
  assert.equal(g2.ok, true);
  assert.ok(g1.generated_tokens >= 1 && g1.generated_tokens <= 8);
  assert.deepEqual(g2.tokens, g1.tokens);
});

test('serve refuses non-loopback host without --api-key', () => {
  const r = spawnSync(BIN, ['serve', '--host', '0.0.0.0', '--port', '0'], { encoding: 'utf8', timeout: 5000 });
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /non-loopback/i);
});

test('live serve OpenAI HTTP/1.1 + SSE + telemetry + budget resize + auth', async () => {
  const { proc, info } = await startServer([
    'serve', '--model', ggufPath, '--model-id', 'tiny-moe',
    '--host', '127.0.0.1', '--port', '0', '--api-key', 'tok-secret-42',
    '--vram-budget-mb', '4', '--ram-budget-mb', '8',
  ]);
  const base = `http://127.0.0.1:${info.port}`;
  const auth = { Authorization: 'Bearer tok-secret-42' };
  try {
    // /health unauthenticated
    const h = await fetch(`${base}/health`);
    assert.equal(h.status, 200);
    assert.equal((await h.json()).status, 'ok');

    // /v1/models requires API key
    const unauth = await fetch(`${base}/v1/models`);
    assert.equal(unauth.status, 401);

    const models = await fetch(`${base}/v1/models`, { headers: auth });
    assert.equal(models.status, 200);
    const mj = await models.json();
    assert.equal(mj.data[0].id, 'tiny-moe');

    // /props
    const props = await (await fetch(`${base}/props`, { headers: auth })).json();
    assert.equal(props.loaded, true);

    // /tokenize
    const tokRes = await (await fetch(`${base}/tokenize`, {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: JSON.stringify({ content: 'hello' }),
    })).json();
    assert.ok(tokRes.count >= 1);

    // Non-streaming chat completion
    const chatRes = await (await fetch(`${base}/v1/chat/completions`, {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: 'tiny-moe',
        messages: [{ role: 'user', content: 'hello' }],
        max_tokens: 6,
        temperature: 0.0,
      }),
    })).json();
    assert.equal(chatRes.object, 'chat.completion');
    assert.equal(chatRes.choices.length, 1);

    // Streaming SSE chat completion
    const sseResp = await fetch(`${base}/v1/chat/completions`, {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: 'tiny-moe',
        messages: [{ role: 'user', content: 'hello' }],
        max_tokens: 4,
        temperature: 0.0,
        stream: true,
      }),
    });
    assert.equal(sseResp.status, 200);
    assert.match(sseResp.headers.get('content-type') || '', /text\/event-stream/);
    const sseText = await sseResp.text();
    assert.match(sseText, /data: \{.*"chat\.completion\.chunk"/);
    assert.match(sseText, /data: \[DONE\]/);

    // Telemetry + live budget resize
    const tel = await (await fetch(`${base}/aether/telemetry`, { headers: auth })).json();
    assert.equal(tel.ok, true);
    assert.equal(tel.memory_tiers.invariant_ok, true);
    assert.ok(tel.requests_total >= 4);

    const bRes = await (await fetch(`${base}/aether/budget`, {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: JSON.stringify({ vram_mb: 2, ram_mb: 4, nvme_mb: 16 }),
    })).json();
    assert.equal(bRes.memory_tiers.invariant_ok, true);
    assert.equal(bRes.memory_tiers.vram_budget, 2048);

    // /lora-adapters empty when no adapter loaded
    const loraEmpty = await (await fetch(`${base}/lora-adapters`, { headers: auth })).json();
    assert.equal(loraEmpty.ok, true);
    assert.equal(loraEmpty.count, 0);

    // /aether/vision with data URI PPM + reject remote URL
    const ppm = Buffer.concat([Buffer.from('P6\n4 4\n255\n'), Buffer.alloc(4 * 4 * 3, 128)]);
    const ppmUri = `data:image/x-portable-pixmap;base64,${ppm.toString('base64')}`;
    const vRes = await (await fetch(`${base}/aether/vision`, {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_url: ppmUri }),
    })).json();
    assert.equal(vRes.ok, true);
    assert.equal(vRes.width, 4);
    assert.equal(vRes.height, 4);

    const vRemote = await fetch(`${base}/aether/vision`, {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_url: 'https://example.com/pic.png' }),
    });
    assert.equal(vRemote.status, 400);

    // Multimodal image_url inside /v1/chat/completions
    const mmChat = await (await fetch(`${base}/v1/chat/completions`, {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: 'tiny-moe',
        messages: [{
          role: 'user',
          content: [
            { type: 'text', text: 'hello' },
            { type: 'image_url', image_url: { url: ppmUri } },
          ],
        }],
        max_tokens: 4,
        temperature: 0.0,
      }),
    })).json();
    assert.equal(mmChat.object, 'chat.completion');
    assert.ok(Array.isArray(mmChat.vision_tags) && mmChat.vision_tags.length === 1);
    assert.match(mmChat.vision_tags[0], /^\[vision: 4x4/);

    // /aether/unload -> /props loaded=false -> /aether/load -> /props loaded=true
    const ul = await (await fetch(`${base}/aether/unload`, {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: '{}',
    })).json();
    assert.equal(ul.ok, true);
    assert.equal(ul.loaded, false);
    const propsOff = await (await fetch(`${base}/props`, { headers: auth })).json();
    assert.equal(propsOff.loaded, false);

    const ld = await (await fetch(`${base}/aether/load`, {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: ggufPath, model_id: 'reloaded-moe', threads: 2, device: 'auto' }),
    })).json();
    assert.equal(ld.ok, true);
    assert.equal(ld.loaded, true);
    assert.equal(ld.model_id, 'reloaded-moe');
    assert.equal(ld.threads, 2);
  } finally {
    await stopServer(proc);
  }
});

test('device flags, LoRA + Vision serve props, and Q4_K/Q6_K quantize', async () => {
  // --device auto falls back cleanly
  const devAuto = JSON.parse(runCli(['devices', '--device', 'auto', '--threads', '2', '--json']));
  assert.equal(devAuto.cpu.threads, 2);

  // --device cuda fails cleanly on no-GPU hosts
  if (!devAuto.cuda.available) {
    const devCuda = spawnSync(BIN, ['forward', '--model', ggufPath, '--tokens', '1', '--device', 'cuda'], { encoding: 'utf8' });
    assert.notEqual(devCuda.status, 0);
    assert.match(devCuda.stderr, /cuda/i);
  }

  // Build 256-dim GGUF for Q4_K & Q6_K quantize + LoRA + Vision projector
  const kModelPath = path.join(tmpDir, 'k_model.gguf');
  const kLoraPath = path.join(tmpDir, 'k_lora.gguf');
  const kVisPath = path.join(tmpDir, 'k_vis.gguf');
  const dim = 256, nHeads = 4, nKv = 2, ffn = 256, vocab = 16;
  const mw = new BinWriter();
  const tensors = [];
  const data = [];
  let off = 0;
  const addT = (name, shape, seed) => {
    const n = shape.reduce((a, b) => a * b, 1);
    const fl = makeDetFloats(n, seed);
    const b = Buffer.from(fl.buffer, fl.byteOffset, fl.byteLength);
    tensors.push({ name, dims: [...shape].reverse(), off });
    data.push(b);
    off += b.length;
  };
  addT('token_embd.weight', [vocab, dim], 1);
  addT('output_norm.weight', [dim], 2);
  addT('blk.0.attn_norm.weight', [dim], 3);
  addT('blk.0.ffn_norm.weight', [dim], 4);
  addT('blk.0.attn_q.weight', [dim, dim], 5);
  addT('blk.0.attn_k.weight', [128, dim], 6);
  addT('blk.0.attn_v.weight', [128, dim], 7);
  addT('blk.0.attn_output.weight', [dim, dim], 8);
  addT('blk.0.ffn_gate.weight', [ffn, dim], 9);
  addT('blk.0.ffn_up.weight', [ffn, dim], 10);
  addT('blk.0.ffn_down.weight', [dim, ffn], 11);
  mw.u32(0x46554747); mw.u32(3); mw.u64(tensors.length); mw.u64(8);
  mw.str('general.architecture'); mw.u32(8); mw.str('llama');
  mw.str('general.alignment'); mw.u32(4); mw.u32(32);
  mw.str('llama.block_count'); mw.u32(4); mw.u32(1);
  mw.str('llama.embedding_length'); mw.u32(4); mw.u32(dim);
  mw.str('llama.attention.head_count'); mw.u32(4); mw.u32(nHeads);
  mw.str('llama.attention.head_count_kv'); mw.u32(4); mw.u32(nKv);
  mw.str('llama.feed_forward_length'); mw.u32(4); mw.u32(ffn);
  mw.str('llama.context_length'); mw.u32(4); mw.u32(64);
  for (const t of tensors) {
    mw.str(t.name); mw.u32(t.dims.length); for (const d of t.dims) mw.u64(d); mw.u32(0); mw.u64(t.off);
  }
  mw.align(32);
  for (const d of data) mw.raw(d);
  fs.writeFileSync(kModelPath, mw.toBuffer());

  for (const fmt of ['q4_k', 'q6_k']) {
    const outDir = path.join(tmpDir, `quant_${fmt}`);
    const qr = JSON.parse(runCli(['quantize', '--model', kModelPath, '--out', outDir, '--format', fmt, '--json']));
    assert.equal(qr.ok, true);
    assert.equal(qr.format, fmt);
    assert.ok(qr.quantized_tensors > 0);
    assert.ok(qr.compression_ratio > 1.2);
  }

  // LoRA adapter GGUF
  const lw = new BinWriter();
  const aFl = makeDetFloats(2 * dim, 55);
  const bFl = makeDetFloats(dim * 2, 56);
  const aBuf = Buffer.from(aFl.buffer, aFl.byteOffset, aFl.byteLength);
  const bBuf = Buffer.from(bFl.buffer, bFl.byteOffset, bFl.byteLength);
  lw.u32(0x46554747); lw.u32(3); lw.u64(2); lw.u64(2);
  lw.str('adapter.type'); lw.u32(8); lw.str('lora');
  lw.str('adapter.lora.alpha'); lw.u32(6); lw.f32(4.0);
  lw.str('blk.0.attn_q.weight.lora_a'); lw.u32(2); lw.u64(dim); lw.u64(2); lw.u32(0); lw.u64(0);
  lw.str('blk.0.attn_q.weight.lora_b'); lw.u32(2); lw.u64(2); lw.u64(dim); lw.u32(0); lw.u64(aBuf.length);
  lw.align(32); lw.raw(aBuf); lw.raw(bBuf);
  fs.writeFileSync(kLoraPath, lw.toBuffer());

  // Linear vision projector GGUF
  const vw = new BinWriter();
  const pflat = 4 * 4 * 3;
  const vFl = makeDetFloats(8 * pflat, 77);
  const vBuf = Buffer.from(vFl.buffer, vFl.byteOffset, vFl.byteLength);
  vw.u32(0x46554747); vw.u32(3); vw.u64(1); vw.u64(3);
  vw.str('clip.vision.image_size'); vw.u32(4); vw.u32(8);
  vw.str('clip.vision.patch_size'); vw.u32(4); vw.u32(4);
  vw.str('clip.vision.projection_dim'); vw.u32(4); vw.u32(8);
  vw.str('vision_proj.weight'); vw.u32(2); vw.u64(pflat); vw.u64(8); vw.u32(0); vw.u64(0);
  vw.align(32); vw.raw(vBuf);
  fs.writeFileSync(kVisPath, vw.toBuffer());

  const { proc, info } = await startServer([
    'serve', '--model', kModelPath, '--lora', kLoraPath, '--vision-model', kVisPath,
    '--host', '127.0.0.1', '--port', '0', '--threads', '2', '--device', 'auto',
  ]);
  const base = `http://127.0.0.1:${info.port}`;
  try {
    const props = await (await fetch(`${base}/props`)).json();
    assert.equal(props.loaded, true);
    assert.equal(props.vision_loaded, true);
    assert.equal(props.lora_loaded, true);
    assert.equal(props.threads, 2);

    const la = await (await fetch(`${base}/lora-adapters`)).json();
    assert.equal(la.ok, true);
    assert.equal(la.count, 1);
    assert.equal(la.adapters[0].pair_count, 1);

    const ppm = Buffer.concat([Buffer.from('P6\n8 8\n255\n'), Buffer.alloc(8 * 8 * 3, 99)]);
    const vr = await (await fetch(`${base}/aether/vision`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_url: `data:image/x-portable-pixmap;base64,${ppm.toString('base64')}` }),
    })).json();
    assert.equal(vr.ok, true);
    assert.equal(vr.has_loaded_projector, true);
    assert.equal(vr.embed_dim, 8);
  } finally {
    await stopServer(proc);
  }
});
