'use strict';

// Launched by tests/python/test_server_api.py against the native mini-model.
const assert = require('node:assert/strict');
const { AetherServerRuntime } = require('./aether-server-runtime');

async function main() {
  const rt = new AetherServerRuntime({ port: Number(process.argv[2]), apiKey: 'local-test' });
  const generate = () => rt._requestJson('POST', '/v1/chat/completions', {
    model: 'mini-qwen', messages: [{ role: 'user', content: 'hello' }],
    temperature: 0, max_tokens: 1,
  });
  const token = result => result.choices[0].message.content;
  const before = await generate();
  assert.deepEqual(await rt.getLoraAdapters(), [{ id: 0, scale: 0 }]);
  const selected = [{ id: 0, scale: 0.75 }];
  assert.deepEqual(await rt.setLoraAdapters(selected), { success: true });
  const after = await generate();
  assert.equal(after.timings.cache_n, 0);
  assert.notEqual(token(after), token(before));
  for (const [body, statusCode] of [
    [{}, 400], [[null], 400], [[{ id: true, scale: 1 }], 400],
    [[{ id: -1, scale: 1 }], 400], [[{ id: 0, scale: '1' }], 400],
    [[{ id: 0, scale: 1, path: '../bad.gguf' }], 400],
    [[...selected, ...selected], 400],
    [[{ id: 1, scale: 1 }, { id: 1, scale: 0 }], 400],
    [[{ id: 1, scale: 1 }], 404],
    [[{ id: 0, scale: 0 }, { id: 1, scale: 1 }], 404],
  ]) {
    await assert.rejects(rt.setLoraAdapters(body), { statusCode });
    assert.deepEqual(await rt.getLoraAdapters(), selected);
  }
  assert.equal(token(await generate()), token(after));
  await rt.setLoraAdapters([]);
  const restored = await generate();
  assert.equal(restored.timings.cache_n, 0);
  assert.equal(token(restored), token(before));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
