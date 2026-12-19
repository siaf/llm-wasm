// Several conversations on one engine (engine.session, finishEngine's sessions block): parking / restoring a
// conversation's state (be.sessionStore), the request queue with priorities, preemption at token boundaries, LRU
// eviction to the token list, partitions. Every interleaved / preempted / evicted run must produce exactly the tokens
// of the same requests run alone. wasm backend (Qwen3 dense, Qwen3.5 hybrid: recurrent state + checkpoints); skipped
// without the model files. The WebGPU store is checked in webgpu.test.js.
import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../src/js/engine.js';
import { templateFor } from '../src/js/chat-template.js';
import { formatChat, toolSchema } from '../src/js/tools-template.js';
import { createToolCallConstraint } from '../src/js/constrain/tool-constraint.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
// wall-clock limit per subtest: generous, as the full suite runs test files in parallel on a loaded machine
const LOADED_TIMEOUT = 600e3;
const SYS = { role: 'system', content: 'You are a concise assistant.' };
const A1 = [SYS, { role: 'user', content: 'Name three colors of the rainbow.' }];
const B1 = [SYS, { role: 'user', content: 'What is the capital of Italy? Answer in one word.' }];

async function collect(stream, onToken) {
  const ids = [];
  let text = '', stats;
  for await (const ev of stream) {
    if (ev.type === 'token') { ids.push(ev.id); text += ev.text; await onToken?.(ids.length); } else if (ev.type === 'done') stats = ev.stats;
  }
  return { ids, text, stats };
}
const turn2 = (first, r) => [...first, { role: 'assistant', content: r.text }, { role: 'user', content: 'And one more?' }];

for (const file of ['Qwen3-0.6B-Q8_0.gguf', 'Qwen3.5-0.8B-Q8_0.gguf']) {
  const path = join(root, 'models', file);
  describe(`sessions (${file}, wasm)`, { skip: existsSync(path) ? false : 'model not downloaded' }, () => {
    let engine;
    const G = { temperature: 0, maxTokens: 12 };
    before(async () => { engine = await createEngine({ model: path, backend: 'wasm', threads: 2, ctx: 1024, autotune: false }); });
    after(async () => { await engine?.dispose(); });

    // reference: the default conversation alone (two turns of A)
    async function solo(gopts = G) {
      engine.reset();
      const r1 = await collect(engine.generate(A1, gopts));
      const r2 = await collect(engine.generate(turn2(A1, r1), gopts));
      return { r1, r2 };
    }

    test('interleaved conversations: each continues from its parked state (no re-prefill), same tokens as alone', { timeout: LOADED_TIMEOUT }, async () => {
      const ref = await solo();
      engine.raw.setSessions({ maxBytes: 2 ** 30 });
      const ev = [];
      const a = await engine.session({ onEvent: (e) => ev.push(e) }), b = await engine.session();
      const a1 = await collect(a.generate(A1, G));
      const b1 = await collect(b.generate(B1, G));
      assert.equal(a.state, 'parked');
      assert.ok(engine.sessions.parkedBytes > 0);
      const a2 = await collect(a.generate(turn2(A1, a1), G));
      assert.deepEqual(a1.ids, ref.r1.ids);
      assert.deepEqual(a2.ids, ref.r2.ids, 'turn 2 after another conversation ran');
      assert.equal(a2.stats.cachedTokens, ref.r2.stats.cachedTokens, 'restored: the same prefix reuse as alone');
      assert.ok(b1.text.length > 0);
      assert.deepEqual(ev.map((e) => e.type), ['started', 'started']);
      a.close(); b.close();
    });

    test('a higher-priority request preempts a sampled, constrained generation at a token boundary; the resumed one is identical', { timeout: LOADED_TIMEOUT }, async () => {
      const tok = engine.tokenizer, template = templateFor(engine.info.config);
      const tools = [{ name: 'click', description: 'Click an element.', parameters: { type: 'object', properties: { bid: { type: 'string' } }, required: ['bid'] } }];
      const P = tok.encode(formatChat([{ role: 'user', content: 'First say what you will do in one sentence, then click the "cancel" button.\n[12] button \'submit\'\n[18] button \'cancel\'' }], { tools: tools.map(toolSchema), enableThinking: false, template }));
      const opts = () => ({ temperature: 0.8, seed: 7, maxTokens: 40, constraint: createToolCallConstraint({ tokenizer: tok, tools, toolChoice: 'auto', format: template === 'qwen3' ? 'json' : 'xml' }) });
      engine.reset();
      const ref = await collect(engine.generate(P, opts()));
      const ev = [];
      const lo = await engine.session({ onEvent: (e) => ev.push(`lo:${e.type}`) }), hi = await engine.session({ priority: 1, onEvent: (e) => ev.push(`hi:${e.type}`) });
      let hiRun = null;
      const r = await collect(lo.generate(P, opts()), (n) => { if (n === 4) hiRun = collect(hi.generate(B1, G)); });
      const h = await hiRun;
      assert.deepEqual(r.ids, ref.ids, 'preempted + resumed == uninterrupted (grammar state, RNG, KV / recurrent state)');
      assert.ok(h.text.length > 0);
      assert.ok(ev.indexOf('lo:preempted') > 0 && ev.indexOf('hi:started') > ev.indexOf('lo:preempted') && ev.indexOf('lo:resumed') > ev.indexOf('hi:started'), ev.join(' '));
      assert.ok(ev.includes('hi:queued'));
      assert.ok(r.stats.preemptedMs > 0);
      assert.equal(engine.sessions.preemptions >= 1, true);
      lo.close(); hi.close();
    });

    test('prioritize: a waiting conversation given a higher priority goes first, midway; the other resumes, same tokens', { timeout: LOADED_TIMEOUT }, async () => {
      const ref = await solo();
      const refB = (engine.reset(), await collect(engine.generate(B1, G)));
      engine.reset();
      const ev = [];
      const a = await engine.session({ onEvent: (e) => ev.push(e.type) }), b = await engine.session();
      const order = [];
      let second;
      const first = collect(a.generate(A1, G), (n) => {
        if (n === 2) second = collect(b.generate(B1, G)).then((r) => { order.push('b'); return r; });
        if (n === 5) b.prioritize(1);
      }).then((r) => { order.push('a'); return r; });
      const a1 = await first, b1 = await second;
      assert.deepEqual(order, ['b', 'a']);
      assert.deepEqual(a1.ids, ref.r1.ids);
      assert.deepEqual(b1.ids, refB.ids);
      assert.deepEqual(ev, ['started', 'preempted', 'queued', 'resumed']);
      a.close(); b.close();
    });

    test('evicted (budget too small): the conversation re-prefills, also when evicted while preempted; same tokens', { timeout: LOADED_TIMEOUT }, async () => {
      const ref = await solo();
      engine.raw.setSessions({ maxBytes: 1 });
      const ev = [];
      const a = await engine.session({ onEvent: (e) => ev.push(e.type) }), b = await engine.session({ priority: 1 });
      const a1 = await collect(a.generate(A1, G));
      await collect(b.generate(B1, G));
      assert.equal(a.state, 'empty');
      const a2 = await collect(a.generate(turn2(A1, a1), G));
      assert.deepEqual(a2.ids, ref.r2.ids);
      assert.equal(a2.stats.cachedTokens, 0, 'evicted: no prefix left');
      assert.ok(ev.includes('evicted'));
      // preempted mid-generation and evicted: rebuilt from the token list on resume
      engine.reset();
      const solo1 = await collect(engine.generate(A1, { ...G, maxTokens: 20 }));
      let hiRun = null;
      const c = await engine.session();
      const r = await collect(c.generate(A1, { ...G, maxTokens: 20 }), (n) => { if (n === 3) hiRun = collect(b.generate(B1, G)); });
      await hiRun;
      assert.deepEqual(r.ids, solo1.ids);
      engine.raw.setSessions({ maxBytes: 2 ** 30 });
      a.close(); b.close(); c.close();
    });

    test('queue: abort while queued; partitions share prefix rows, other partitions never do', { timeout: LOADED_TIMEOUT }, async () => {
      const a = await engine.session({ partition: 'site-a' }), a2 = await engine.session({ partition: 'site-a' }), x = await engine.session({ partition: 'site-b' });
      const ac = new AbortController();
      let queued = null;
      await collect(a.generate(A1, G), (n) => { if (n === 2) { queued = collect(x.generate(B1, { ...G, signal: ac.signal })); ac.abort(); } });
      const q = await queued;
      assert.equal(q.stats.stopReason, 'abort');
      assert.equal(q.ids.length, 0);
      const same = await collect(a2.generate([SYS, { role: 'user', content: 'Name a fruit.' }], G));
      assert.ok(same.stats.cachedTokens > 5, `same partition reuses the system prompt rows (${same.stats.cachedTokens})`);
      const other = await collect(x.generate([SYS, { role: 'user', content: 'Name a fruit.' }], G));
      assert.equal(other.stats.cachedTokens, 0, 'another partition: no shared rows (no TTFT side channel)');
      assert.deepEqual(other.ids, same.ids);
      a.close(); a2.close(); x.close();
    });
  });
}
