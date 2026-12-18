'use strict';

// Launched by tests/python/test_server_api.py against the native mini-model.
const assert = require('node:assert/strict');
const { AetherServerRuntime } = require('./aether-server-runtime');

async function main() {
  const rt = new AetherServerRuntime({ port: Number(process.argv[2]), apiKey: 'local-test' });
  const generate = () => rt._requestJson('POST', '/v1/chat/completions', {
    model: 'mini-qwen', messages: [{ role: 'user', content: 'hello' }],
    temperature: 0, max_tokens: 4,
  });
  const token = result => result.choices[0].message.content;
  const before = await generate();
  assert.ok(token(before).length);
  assert.deepEqual(await rt.getLoraAdapters(), [{ id: 0, scale: 0 }, { id: 1, scale: 0 }]);
  const selected = [{ id: 0, scale: 0.75 }];
  assert.deepEqual(await rt.setLoraAdapters(selected), { success: true });
  const after = await generate();
  assert.equal(after.timings.cache_n, 0);
  assert.notEqual(token(after), token(before));
  for (const [body, statusCode] of [
    [[{ id: 0, scale: 3e38 }], 400],
    [{}, 400], [[null], 400], [[{ id: true, scale: 1 }], 400],
    [[{ id: -1, scale: 1 }], 400], [[{ id: 0, scale: '1' }], 400],
    [[{ id: 0, scale: 1, path: '../bad.gguf' }], 400],
    [[...selected, ...selected], 400],
    [[{ id: 2, scale: 1 }, { id: 2, scale: 0 }], 400],
    [[{ id: 2, scale: 1 }], 404],
    [[{ id: 0, scale: 0 }, { id: 2, scale: 1 }], 404],
  ]) {
    await assert.rejects(rt.setLoraAdapters(body), { statusCode });
    assert.deepEqual(await rt.getLoraAdapters(), [...selected, { id: 1, scale: 0 }]);
  }
  assert.equal(token(await generate()), token(after));
  await rt.setLoraAdapters([{ id: 0, scale: -0.75 }]);
  const negative = await generate();
  assert.equal(negative.timings.cache_n, 0);
  assert.notEqual(token(negative), token(after));
  const both = [{ id: 0, scale: 0.75 }, { id: 1, scale: 0.75 }];
  await rt.setLoraAdapters(both);
  assert.deepEqual(await rt.getLoraAdapters(), both);
  const combined = await generate();
  assert.equal(combined.timings.cache_n, 0);
  assert.equal(token(combined), token(negative));
  await rt.setLoraAdapters([]);
  const restored = await generate();
  assert.equal(restored.timings.cache_n, 0);
  assert.equal(token(restored), token(before));
  console.log(JSON.stringify([before, after, negative, combined, restored].map(token)));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
