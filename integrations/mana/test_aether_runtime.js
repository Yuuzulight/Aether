'use strict';

const assert = require('node:assert/strict');
const http = require('node:http');
const test = require('node:test');

const { AetherServerRuntime } = require('./aether-server-runtime');

test('buildServeArgs forwards Engram, memory budgets, scheduler, kv-quant, vision, and overrides', () => {
  const rt = new AetherServerRuntime({
    port: 8095,
    device: 'cuda',
    contextSize: 8192,
    vramBudgetMb: 12288,
    ramBudgetMb: 16384,
    nvmeBudgetMb: 32768,
    threads: 6,
    schedulerPolicy: 'predictive',
    kvQuant: 'aq8_0',
    visionModelPath: 'mmproj.gguf',
    engramPath: 'engram_pkg',
    engramRamBudgetMb: 2048,
    engramVramBudgetMb: 0,
    speculative: true,
    apiKey: 'secret-token',
  });

  const args = rt.buildServeArgs('model.gguf');
  assert.deepEqual(args, [
    'serve',
    '--host', '127.0.0.1',
    '--port', '8095',
    '--device', 'cuda',
    '--ctx', '8192',
    '--vram-budget-mb', '12288',
    '--ram-budget-mb', '16384',
    '--nvme-budget-mb', '32768',
    '--threads', '6',
    '--scheduler', 'predictive',
    '--kv-quant', 'aq8_0',
    '--speculative',
    '--vision-model', 'mmproj.gguf',
    '--engram', 'engram_pkg',
    '--engram-ram-mb', '2048',
    '--api-key', 'secret-token',
    '--model', 'model.gguf',
  ]);

  const overrideArgs = rt.buildServeArgs('other.gguf', {
    engramVramBudgetMb: 512,
    engramRamBudgetMb: 4096,
    speculative: false,
  });
  assert.ok(overrideArgs.includes('--engram-ram-mb'));
  assert.equal(overrideArgs[overrideArgs.indexOf('--engram-ram-mb') + 1], '4096');
  assert.ok(overrideArgs.includes('--engram-vram-mb'));
  assert.equal(overrideArgs[overrideArgs.indexOf('--engram-vram-mb') + 1], '512');
  assert.ok(!overrideArgs.includes('--speculative'));
});

test('AetherServerRuntime HTTP helpers invoke Engram, Vision, Budget, and Memory endpoints', async () => {
  const seen = [];
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (c) => { raw += c; });
    req.on('end', () => {
      seen.push({
        method: req.method,
        url: req.url,
        auth: req.headers.authorization || '',
        body: raw ? JSON.parse(raw) : null,
      });
      res.writeHead(200, { 'Content-Type': 'application/json' });
      if (req.url === '/aether/engram') {
        const b = raw ? JSON.parse(raw) : {};
        res.end(JSON.stringify({
          status: b.action === 'detach' ? 'detached' : 'attached',
          engram_loaded: b.action !== 'detach',
        }));
      } else if (req.url === '/aether/vision') {
        const b = raw ? JSON.parse(raw) : {};
        res.end(JSON.stringify({
          status: b.action === 'detach' ? 'detached' : 'attached',
          vision_loaded: b.action !== 'detach',
        }));
      } else if (req.url === '/aether/memory' || req.url === '/aether/telemetry') {
        res.end(JSON.stringify({ model_loaded: true, engram_loaded: true }));
      } else {
        res.end(JSON.stringify({ status: 'ok' }));
      }
    });
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const rt = new AetherServerRuntime({ port, apiKey: 'test-key' });

  try {
    const attEng = await rt.attachEngram('engram_dir', { ramBudgetMb: 512, vramBudgetMb: 0 });
    assert.equal(attEng.engram_loaded, true);

    const mem = await rt.getMemory();
    assert.equal(mem.engram_loaded, true);

    const tel = await rt.getTelemetry();
    assert.equal(tel.model_loaded, true);

    const detEng = await rt.detachEngram();
    assert.equal(detEng.engram_loaded, false);

    const attVis = await rt.attachVision('mmproj.gguf');
    assert.equal(attVis.vision_loaded, true);

    const detVis = await rt.detachVision();
    assert.equal(detVis.vision_loaded, false);

    const bud = await rt.setMemoryBudget({ vramBudgetMb: 8192, ramBudgetMb: 4096, nvmeBudgetMb: 16384 });
    assert.equal(bud.status, 'ok');

    assert.equal(seen.length, 7);
    for (const r of seen) assert.equal(r.auth, 'Bearer test-key');
    assert.deepEqual(seen[0].body, {
      action: 'attach',
      path: 'engram_dir',
      ram_budget_mb: 512,
      vram_budget_mb: 0,
    });
    assert.deepEqual(seen[3].body, { action: 'detach' });
    assert.deepEqual(seen[6].body, {
      vram_budget_mb: 8192,
      ram_budget_mb: 4096,
      nvme_budget_mb: 16384,
    });
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});

test('local registration order fixes adapter IDs and prefetch is opt-in', () => {
  const rt = new AetherServerRuntime({ loraPaths: ['one.gguf', 'two.gguf'] });
  const args = rt.buildServeArgs(null);
  assert.deepEqual(args.slice(args.indexOf('--lora'), args.indexOf('--lora') + 4),
    ['--lora', 'one.gguf', '--lora', 'two.gguf']);
  assert.ok(!args.includes('--prefetch-experts'));
  assert.ok(rt.buildServeArgs(null, { prefetchExperts: true }).includes('--prefetch-experts'));
});

test('LoRA helpers send adapter arrays and propagate HTTP errors', async () => {
  const adapters = [{ id: 0, scale: 0.75 }, { id: 1, scale: 0 }];
  const requests = [];
  const server = http.createServer(async (req, res) => {
    let raw = '';
    for await (const chunk of req) raw += chunk;
    requests.push([req.method, req.url, req.headers.authorization, raw]);
    if (requests.length > 2) {
      res.writeHead(400);
      res.end(JSON.stringify({ error: { message: 'adapter unavailable' } }));
      return;
    }
    res.end(JSON.stringify(req.method === 'GET' ? adapters : { success: true }));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const rt = new AetherServerRuntime({ port: server.address().port, apiKey: 'key' });
    assert.deepEqual(await rt.getLoraAdapters(), adapters);
    assert.deepEqual(await rt.setLoraAdapters(adapters), { success: true });
    assert.deepEqual(requests, [
      ['GET', '/lora-adapters', 'Bearer key', ''],
      ['POST', '/lora-adapters', 'Bearer key', JSON.stringify(adapters)],
    ]);
    const error = { statusCode: 400, message: 'adapter unavailable' };
    await assert.rejects(rt.getLoraAdapters(), error);
    await assert.rejects(rt.setLoraAdapters([]), error);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});
