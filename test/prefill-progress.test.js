// generate({ onPrefill }): progress while a prompt is read, with the same output as without it. wasm backend (Qwen3
// dense, Qwen3.5 hybrid: prefill in segments that end at the checkpoints); skipped without the model files.
import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../src/js/engine.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const LONG = 'The quick brown fox jumps over the lazy dog near the river bank. '.repeat(40);
const ask = (text) => [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: `${LONG}\n${text}` }];

for (const file of ['Qwen3-0.6B-Q8_0.gguf', 'Qwen3.5-0.8B-Q8_0.gguf']) {
  const path = join(root, 'models', file);
  describe(`prefill progress (${file}, wasm)`, { skip: existsSync(path) ? false : 'model not downloaded' }, () => {
    let engine;
    before(async () => { engine = await createEngine({ model: path, backend: 'wasm', threads: 2, ctx: 2048, autotune: false }); });
    after(async () => { await engine?.dispose(); });
    const run = async (messages, opts = {}) => {
      const ids = [];
      let stats;
      for await (const ev of engine.generate(messages, { temperature: 0, maxTokens: 8, ...opts })) {
        if (ev.type === 'token') ids.push(ev.id); else if (ev.type === 'done') stats = ev.stats;
      }
      return { ids, stats };
    };

    test('it grows to the whole prompt, and changes nothing', { timeout: 600e3 }, async () => {
      const plain = await run(ask('What animal jumps?'));
      engine.reset();
      const seen = [];
      const told = await run(ask('What animal jumps?'), { onPrefill: (p) => seen.push(p) });
      assert.deepEqual(told.ids, plain.ids);
      assert.equal(seen[0].done, 0);
      assert.ok(seen.length > 3, `${seen.length} reports`);
      for (let i = 1; i < seen.length; i++) assert.ok(seen[i].done > seen[i - 1].done, JSON.stringify(seen));
      assert.ok(seen.every((p) => p.total === told.stats.promptTokens));
      // a hybrid model's last token is a forward of its own
      assert.ok(seen.at(-1).done >= told.stats.promptTokens - 1);
      // what the cache holds counts as read
      const again = [];
      const next = [...ask('What animal jumps?'), { role: 'assistant', content: 'A fox.' }, { role: 'user', content: 'Over what?' }];
      await run(next, { onPrefill: (p) => again.push(p) });
      assert.ok(again[0].done > 500, JSON.stringify(again[0]));
    });
  });
}
