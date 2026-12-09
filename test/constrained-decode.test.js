// Constrained decoding paths of engine.generate({ constraint }) (engine.js, constrain/tool-constraint.js): the JS path
// (all logits masked in JS, as before), forced tokens (the grammar allows exactly one: taken without their logits,
// 'step' = one decode forward each, 'batch' = one prefill per run) and the on-device masked argmax protocol
// (setArgmaxMask bitsets; emulated here over the wasm backend's logits - the real WGSL kernel is in webgpu.test.js).
// The constrained tokens must be identical on every path. Skipped without the model files.
import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createEngine, finishEngine } from '../src/js/engine.js';
import { templateFor } from '../src/js/chat-template.js';
import { formatChat, toolSchema } from '../src/js/tools-template.js';
import { createToolCallConstraint } from '../src/js/constrain/tool-constraint.js';
import { maskBits } from '../src/js/constrain/token-mask.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
// wall-clock limit per subtest: generous, as the full suite runs test files in parallel on a loaded machine
const LOADED_TIMEOUT = 600e3;
const BID = { type: 'string', description: 'id of the element' };
const TOOLS = [
  { name: 'click', description: 'Click an element.', parameters: { type: 'object', properties: { bid: BID }, required: ['bid'] } },
  { name: 'fill', description: 'Type into a text field.', parameters: { type: 'object', properties: { bid: BID, value: { type: 'string' } }, required: ['bid', 'value'] } },
];
const PAGE = "[12] button 'submit'\n[16] textbox ''\n[18] button 'cancel'";
const GOALS = ['Click on the "cancel" button.', 'Enter "Myron" into the text field.'];

test('maskBits: allow / deny masks as bitsets over V rows (rows past the tokenizer vocab are denied)', () => {
  const a = maskBits({ allow: Int32Array.of(0, 33, 69) }, 70);
  assert.equal(a.length, 3);
  assert.deepEqual([...a], [1, 2, 1 << 5]);
  const d = maskBits({ deny: Int32Array.of(1, 40), vocabSize: 64 }, 70);
  assert.equal(d[0], 0xfffffffd);
  assert.equal(d[1], (0xffffffff & ~(1 << 8)) >>> 0);
  assert.equal(d[2], 0, 'rows 64..69 are past the vocabulary');
  const all = maskBits({ deny: Int32Array.of(2), vocabSize: Infinity }, 33);
  assert.deepEqual([...all], [0xfffffffb, 1]);
  const m = { allow: Int32Array.of(3) };
  assert.equal(maskBits(m, 64), maskBits(m, 64), 'cached on the mask object');
});

/** A backend wrapper that picks greedy tokens "on the device": the argmax over the logits with the set bitset. */
function emulatedDevice(be) {
  let words = null, last = -1;
  const pick = () => {
    const l = be.logits();
    let best = -1;
    for (let i = 0; i < l.length; i++) if ((!words || (words[i >>> 5] >>> (i & 31)) & 1) && (best < 0 || l[i] > l[best])) best = i;
    last = best < 0 ? 0xffffffff : best;
  };
  const w = { ...be, argmaxOnDevice: true, uploads: 0 };
  w.setArgmaxMask = (x) => { if (x && x !== words) w.uploads++; words = x ?? null; };
  w.forward = async (t, p, want) => { await be.forward(t, p, want); if (want === 'argmax') pick(); };
  w.prefill = async (tokens, p0, signal, want, snaps) => { const n = await be.prefill(tokens, p0, signal, want === 'argmax' ? 'logits' : want, snaps); if (want === 'argmax') pick(); return n; };
  w.argmax = () => last;
  return w;
}

for (const file of ['Qwen3-0.6B-Q8_0.gguf', 'Qwen3.5-0.8B-Q8_0.gguf']) {
  const path = join(root, 'models', file);
  describe(`constrained decoding paths (${file}, wasm)`, { skip: existsSync(path) ? false : 'model not downloaded' }, () => {
    let engine, dev, template;
    before(async () => {
      engine = await createEngine({ model: path, backend: 'wasm', threads: 2, ctx: 1024, autotune: false });
      template = templateFor(engine.info.config);
      const raw = engine.raw.be;
      dev = finishEngine({ be: emulatedDevice(raw), tokenizer: engine.tokenizer, ctxLen: engine.info.ctx, info: engine.info, template, stateSlots: engine.info.stateSlots });
    });
    after(async () => { await engine?.dispose(); });
    const run = async (e, goal, mode, toolChoice = 'required') => {
      e.reset();
      engine.reset();
      const prompt = engine.tokenizer.encode(formatChat([{ role: 'user', content: `${goal}\n${PAGE}` }], { tools: TOOLS.map(toolSchema), enableThinking: false, template }));
      const constraint = createToolCallConstraint({ tokenizer: engine.tokenizer, tools: TOOLS, toolChoice, format: template === 'qwen3' ? 'json' : 'xml' });
      const ids = [];
      let stats, text = '';
      for await (const ev of e.generate(prompt, { temperature: 0, maxTokens: 48, constraint, stopTokens: [engine.tokenizer.tokenToId('</tool_call>')], ...mode })) {
        if (ev.type === 'token') { ids.push(ev.id); text += ev.text; } else if (ev.type === 'done') stats = ev.stats;
      }
      return { ids, text, stats };
    };

    test('forced tokens (step / batch) and the on-device masked argmax give the JS path\'s tokens', { timeout: LOADED_TIMEOUT }, async () => {
      for (const goal of GOALS) {
        const js = await run(engine, goal, { maskOnDevice: false, forced: false });
        assert.match(js.text, /^<tool_call>/);
        assert.equal(js.stats.forcedTokens, 0);
        const step = await run(engine, goal, { forced: 'step' });
        assert.deepEqual(step.ids, js.ids, `forced step: ${goal}`);
        assert.ok(step.stats.forcedTokens >= 2, `forced tokens ${step.stats.forcedTokens}`);
        const batch = await run(engine, goal, { forced: 'batch' });
        assert.deepEqual(batch.ids, js.ids, `forced batch: ${goal}`);
        const d = await run(dev, goal, { forced: false });
        assert.deepEqual(d.ids, js.ids, `device mask: ${goal}`);
        const ds = await run(dev, goal, { forced: 'step' });
        assert.deepEqual(ds.ids, js.ids, `device mask + forced: ${goal}`);
        assert.ok(ds.stats.genTokens === js.stats.genTokens && ds.stats.stopReason === 'eos');
      }
      // the JS path on the device backend (maskOnDevice: false) reads the logits back, as before
      const old = await run(dev, GOALS[0], { maskOnDevice: false, forced: false });
      const js = await run(engine, GOALS[0], { maskOnDevice: false, forced: false });
      assert.deepEqual(old.ids, js.ids);
    });

    test('toolChoice auto: free text before the call is unconstrained on every path', { timeout: LOADED_TIMEOUT }, async () => {
      const goal = 'First say in one short sentence what you will do, then call the function. ' + GOALS[0];
      const js = await run(engine, goal, { maskOnDevice: false, forced: false }, 'auto');
      const d = await run(dev, goal, { forced: 'step' }, 'auto');
      assert.deepEqual(d.ids, js.ids);
    });
  });
}
