import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const RUNELLE_DIR = path.resolve(__dirname, '..');
const BIN = path.join(RUNELLE_DIR, 'target', 'aether');
const TRIALS = 7;

function stats(vals) {
  const s = [...vals].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  const median = s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
  const mean = s.reduce((a, b) => a + b, 0) / s.length;
  return {
    trials: s.length,
    min: Number(s[0].toFixed(3)),
    median: Number(median.toFixed(3)),
    mean: Number(mean.toFixed(3)),
    max: Number(s[s.length - 1].toFixed(3)),
  };
}

function makeTinyGguf(filePath) {
  const dim = 64, nHeads = 4, nKv = 2, ffn = 128, vocab = 64;
  const chunks = [];
  let len = 0;
  const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v >>> 0, 0); chunks.push(b); len += 4; };
  const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v), 0); chunks.push(b); len += 8; };
  const str = (s) => { const b = Buffer.from(s, 'utf8'); u64(b.length); chunks.push(b); len += b.length; };
  const tensors = [];
  const data = [];
  let off = 0;
  let rng = 123456;
  const add = (name, shape) => {
    const numel = shape.reduce((a, b) => a * b, 1);
    const fl = new Float32Array(numel);
    for (let i = 0; i < numel; i++) {
      rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
      fl[i] = ((rng & 0xFFFF) / 32768 - 1) * 0.1;
    }
    const b = Buffer.from(fl.buffer, fl.byteOffset, fl.byteLength);
    tensors.push({ name, dims: [...shape].reverse(), off });
    data.push(b);
    off += b.length;
  };
  add('token_embd.weight', [vocab, dim]);
  add('output_norm.weight', [dim]);
  for (let l = 0; l < 2; l++) {
    add(`blk.${l}.attn_norm.weight`, [dim]);
    add(`blk.${l}.ffn_norm.weight`, [dim]);
    add(`blk.${l}.attn_q.weight`, [dim, dim]);
    add(`blk.${l}.attn_k.weight`, [nKv * (dim / nHeads), dim]);
    add(`blk.${l}.attn_v.weight`, [nKv * (dim / nHeads), dim]);
    add(`blk.${l}.attn_output.weight`, [dim, dim]);
    add(`blk.${l}.ffn_gate.weight`, [ffn, dim]);
    add(`blk.${l}.ffn_up.weight`, [ffn, dim]);
    add(`blk.${l}.ffn_down.weight`, [dim, ffn]);
  }
  u32(0x46554747); u32(3); u64(tensors.length); u64(8);
  str('general.architecture'); u32(8); str('llama');
  str('general.alignment'); u32(4); u32(32);
  str('llama.block_count'); u32(4); u32(2);
  str('llama.embedding_length'); u32(4); u32(dim);
  str('llama.attention.head_count'); u32(4); u32(nHeads);
  str('llama.attention.head_count_kv'); u32(4); u32(nKv);
  str('llama.feed_forward_length'); u32(4); u32(ffn);
  str('llama.context_length'); u32(4); u32(128);
  for (const t of tensors) {
    str(t.name); u32(t.dims.length); for (const d of t.dims) u64(d); u32(0); u64(t.off);
  }
  if (len % 32) { const p = Buffer.alloc(32 - (len % 32)); chunks.push(p); len += p.length; }
  for (const d of data) chunks.push(d);
  fs.writeFileSync(filePath, Buffer.concat(chunks));
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'aether-bench-'));
try {
  const modelPath = path.join(tmp, 'bench_tiny.gguf');
  makeTinyGguf(modelPath);

  const binSizeBytes = fs.statSync(BIN).size;
  const devInfo = JSON.parse(execFileSync(BIN, ['devices', '--json'], { encoding: 'utf8' }));
  const mtThreads = Math.max(1, devInfo.cpu.cores);

  // 1. Cold devices --json latency
  const devicesMs = [];
  for (let i = 0; i < TRIALS; i++) {
    const t0 = performance.now();
    execFileSync(BIN, ['devices', '--json'], { encoding: 'utf8' });
    devicesMs.push(performance.now() - t0);
  }

  // 2. Paired 7-trial 1-thread vs multi-thread matvec throughput (1024x1024x10)
  // Includes F32, AQ8_0, AQ4_0, AQ2_0, Q4_K, and Q6_K.
  const fmts = ['f32', 'aq8_0', 'aq4_0', 'aq2_0', 'q4_k', 'q6_k'];
  const k1 = Object.fromEntries(fmts.map((f) => [f, []]));
  const km = Object.fromEntries(fmts.map((f) => [f, []]));
  let lastKern = null;
  for (let i = 0; i < TRIALS; i++) {
    const o1 = JSON.parse(execFileSync(BIN, ['bench-kernels', '--rows', '1024', '--cols', '1024', '--iters', '10', '--threads', '1', '--json'], { encoding: 'utf8' }));
    const om = JSON.parse(execFileSync(BIN, ['bench-kernels', '--rows', '1024', '--cols', '1024', '--iters', '10', '--threads', '0', '--json'], { encoding: 'utf8' }));
    lastKern = om;
    for (const f of fmts) {
      k1[f].push(o1[f].gflops);
      km[f].push(om[f].gflops);
    }
  }

  const matvecCompare = {};
  for (const f of fmts) {
    const s1 = stats(k1[f]);
    const sm = stats(km[f]);
    matvecCompare[f] = {
      t1_gflops: s1,
      mt_gflops: sm,
      median_speedup: s1.median > 0 ? Number((sm.median / s1.median).toFixed(3)) : 0,
    };
  }

  // 3. Tiny-model prefill (8 tokens, batched GEMM) + decode (16 tokens)
  const prefillMs = [];
  const decodeTps = [];
  for (let i = 0; i < TRIALS; i++) {
    const t0 = performance.now();
    execFileSync(BIN, ['forward', '--model', modelPath, '--tokens', '1,2,3,4,5,6,7,8', '--json'], { encoding: 'utf8' });
    prefillMs.push(performance.now() - t0);
    const g = JSON.parse(execFileSync(BIN, ['generate', '--model', modelPath, '--tokens', '1,2,3,4', '--max-tokens', '16', '--temp', '0.0', '--json'], { encoding: 'utf8' }));
    decodeTps.push(g.tokens_per_sec);
  }

  // 4. 5-scheduler comparison
  const schedReport = JSON.parse(execFileSync(BIN, ['eval-schedulers', '--json'], { encoding: 'utf8' }));

  // 5. Peak RSS via /usr/bin/time if available, else python3 getrusage(RUSAGE_CHILDREN)
  let peakRssKb = null;
  const timeProbe = spawnSync('/usr/bin/time', ['-f', '%M', BIN, 'generate', '--model', modelPath, '--tokens', '1,2,3', '--max-tokens', '8', '--json'], { encoding: 'utf8' });
  if (timeProbe.status === 0) {
    const lines = (timeProbe.stderr || '').trim().split('\n');
    const parsed = parseInt(lines[lines.length - 1], 10);
    if (Number.isFinite(parsed)) peakRssKb = parsed;
  } else {
    const pyProbe = spawnSync('python3', [
      '-c',
      'import resource,subprocess,sys; subprocess.run(sys.argv[1:],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True); print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)',
      BIN, 'generate', '--model', modelPath, '--tokens', '1,2,3', '--max-tokens', '8', '--json',
    ], { encoding: 'utf8' });
    if (pyProbe.status === 0) {
      const parsed = parseInt((pyProbe.stdout || '').trim(), 10);
      if (Number.isFinite(parsed)) peakRssKb = parsed;
    }
  }

  const report = {
    engine: 'aether-runelle',
    version: '1.1.0',
    trials: TRIALS,
    cpu_cores: devInfo.cpu.cores,
    mt_threads: mtThreads,
    binary_size_bytes: binSizeBytes,
    cold_devices_ms: stats(devicesMs),
    matvec_1024x1024x10_1t_vs_mt: matvecCompare,
    accuracy_vs_f32: {
      aq8_0: { max_abs: lastKern.aq8_0.max_abs, rmse: lastKern.aq8_0.rmse },
      aq4_0: { max_abs: lastKern.aq4_0.max_abs, rmse: lastKern.aq4_0.rmse },
      aq2_0: { max_abs: lastKern.aq2_0.max_abs, rmse: lastKern.aq2_0.rmse },
      q4_k: { max_abs: lastKern.q4_k.max_abs, rmse: lastKern.q4_k.rmse },
      q6_k: { max_abs: lastKern.q6_k.max_abs, rmse: lastKern.q6_k.rmse },
    },
    tiny_model_2L_64d: {
      prefill_8tok_cold_ms: stats(prefillMs),
      decode_16tok_tps: stats(decodeTps),
    },
    schedulers: schedReport.results,
    peak_rss_kb: peakRssKb,
  };
  console.log(JSON.stringify(report, null, 2));
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
