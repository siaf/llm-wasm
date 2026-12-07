// A requested context that doesn't fit memory is clamped instead of failing the load.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { createEngine } from '../src/js/engine.js';

const MODEL = 'models/Qwen3-1.7B-Q8_0.gguf';
const skip = !existsSync(MODEL) && 'model file missing';

test('Qwen3-1.7B with ctx 32768 loads with a clamped context and still answers', { skip, timeout: 120_000 }, async () => {
  const e = await createEngine({ model: MODEL, threads: 4, ctx: 32768, batch: 16 });
  try {
    assert.equal(e.info.requestedCtx, 32768);
    assert.equal(e.info.ctxClamped, true);
    assert.ok(e.info.ctx >= 256 && e.info.ctx < 32768 && e.info.ctx % 256 === 0, `ctx ${e.info.ctx}`);
    let text = '';
    for await (const ev of e.generate('The capital of France is', { raw: true, temperature: 0, maxTokens: 1 })) {
      if (ev.type === 'token') text += ev.text;
    }
    assert.equal(text, ' Paris');
  } finally { await e.dispose(); }
});

test('ctxStrict keeps the hard failure', { skip, timeout: 60_000 }, async () => {
  await assert.rejects(createEngine({ model: MODEL, threads: 1, ctx: 32768, batch: 16, ctxStrict: true }), (err) => err.code === 'memory');
});
