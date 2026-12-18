'use strict';

// Launched by tests/python/test_server_api.py against the native mini-model.
const assert = require('node:assert/strict');
const { AetherServerRuntime } = require('./aether-server-runtime');

async function main() {
  const rt = new AetherServerRuntime({ port: Number(process.argv[2]), apiKey: 'local-test' });
  const request = {
    model: 'mini-qwen', messages: [{ role: 'user', content: 'hello' }],
    temperature: 0, max_tokens: 4,
  };
  const path = '/v1/chat/completions';
  async function stream(options = {}) {
    const response = await fetch(`http://127.0.0.1:${process.argv[2]}${path}`, {
      method: 'POST', headers: { Authorization: 'Bearer local-test', 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...request, ...options, stream: true }),
    });
    assert.equal(response.status, 200);
    assert.match(response.headers.get('content-type'), /^text\/event-stream/);
    const frames = (await response.text()).split('\n\n');
    assert.equal(frames.pop(), '');
    assert.equal(frames.pop(), 'data: [DONE]');
    const events = frames.map(frame => {
      assert.match(frame, /^data: \{[^\n]*\}$/);
      return JSON.parse(frame.slice(6));
    });
    assert.equal(events[0].choices[0].delta.role, 'assistant');
    const tail = events.pop();
    assert.deepEqual(tail.choices[0].delta, {});
    for (const event of events) {
      assert.equal(event.id, tail.id);
      assert.equal(event.choices[0].finish_reason, null);
    }
    const content = events.map(e => e.choices[0].delta.content || '').join('');
    return { content, tail };
  }
  async function generate(warm = false) {
    const first = await stream();
    assert.equal(first.tail.timings.cache_n > 0, warm);
    assert.equal(first.tail.usage.completion_tokens, 4);
    assert.equal(first.tail.choices[0].finish_reason, 'length');
    const repeat = await stream();
    assert.ok(repeat.tail.timings.cache_n > 0);
    const expected = repeat.tail.usage.prompt_tokens - (process.argv[3] === 'blk.0.ssm_out' ? 0 : 1);
    assert.equal(repeat.tail.timings.cache_n, expected);
    assert.equal(first.content, repeat.content);
    const plain = await rt._requestJson('POST', path, request);
    assert.equal(first.content, plain.choices[0].message.content);
    return { ...plain, timings: first.tail.timings };
  }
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
  assert.equal(token(await generate(true)), token(after));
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
  const short = await stream({ max_tokens: 1 });
  assert.equal(short.tail.usage.completion_tokens, 1);
  assert.equal(short.content, token(before).slice(0, 1));
  const stop = token(before).slice(0, 3);
  assert.equal(stop.length, 3);
  const stopped = await stream({ stop: ['unused', stop] });
  assert.equal(stopped.content, '');
  assert.equal(stopped.tail.choices[0].finish_reason, 'stop');
  const plain = await rt._requestJson('POST', path, { ...request, stop });
  assert.equal(plain.choices[0].message.content, stopped.content);
  assert.equal(plain.usage.completion_tokens, stopped.tail.usage.completion_tokens);
  assert.equal(plain.choices[0].finish_reason, 'stop');
  for (const max_tokens of [0, -1, 1.5, 2147483647]) {
    await assert.rejects(rt._requestJson('POST', path, { ...request, max_tokens, stream: true }),
      { statusCode: 400 });
  }
  assert.equal((await stream({ stop: token(before) + '!' })).content, token(before));
  console.log(JSON.stringify([before, after, negative, combined, restored].map(token)));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
