// End-to-end tests of the WAT forward pass + engine against the pure-JS reference
// (skipped when models/Qwen3-0.6B-Q8_0.gguf is missing).
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../src/js/engine.js';
import { argmax, topK } from '../src/js/reference.js';

const MODEL = fileURLToPath(new URL('../models/Qwen3-0.6B-Q8_0.gguf', import.meta.url));
const skip = existsSync(MODEL) ? false : 'model not downloaded (models/Qwen3-0.6B-Q8_0.gguf)';
const fixture = JSON.parse(readFileSync(new URL('./fixtures/reference-logits.json', import.meta.url), 'utf8'));
const THREADS = Math.min(8, navigator.hardwareConcurrency || 4);

let engine;
before(async () => { if (!skip) engine = await createEngine({ model: MODEL, threads: THREADS, ctx: 512, batch: 64 }); });
after(async () => { await engine?.dispose(); });

async function collect(stream) {
  const ids = [];
  let text = '', stats;
  for await (const ev of stream) {
    if (ev.type === 'token') { if (ev.id >= 0) ids.push(ev.id); text += ev.text; } else stats = ev.stats;
  }
  return { ids, text, stats };
}

async function seqLogits(tokens) {
  for (let i = 0; i < tokens.length; i++) await engine.raw.forward(tokens[i], i);
  return engine.raw.logits().slice();
}

test('logits match the JS reference (int8 activations)', { skip }, async () => {
  engine.raw.setThreads({ decode: THREADS });
  let worst = 0;
  for (const p of fixture.positions) {
    await engine.raw.forward(p.token, p.pos);
    const l = engine.raw.logits();
    // argmax must match, except at reference near-ties (pos 5: ',' vs '.' 0.077 apart; pos 9:
    // 0.069): int8 activations move logits by up to ~0.2, so there the pick must be one of the
    // tied tokens (any int8-activation engine, e.g. llama.cpp's Q8_0 path, can flip them).
    const gapTo = (id) => p.top5[0].logit - (p.top5.find((e) => e.id === id)?.logit ?? -Infinity);
    if (gapTo(argmax(l)) > 0) assert.ok(gapTo(argmax(l)) < 0.25, `argmax at pos ${p.pos}: ${argmax(l)} (reference ${p.argmax}, gap ${gapTo(argmax(l))})`);
    const d = Math.max(...p.top5.map((e) => Math.abs(l[e.id] - e.logit)));
    // pos 0 (attention-sink token): one ffn input of layer 27 is ~500 vs a median of 0.04, so
    // Q8_0 activation quantization (as in llama.cpp) zeroes its block-mates -> ~2.7 logit shift.
    // It only affects pos 0's own logits (last layer), never used when generating.
    assert.ok(d < (p.pos === 0 ? 3.5 : 0.5), `top-5 logit delta ${d} at pos ${p.pos}`);
    if (p.pos > 0) worst = Math.max(worst, d);
    const got = topK(l, 5).map((e) => e.id);
    assert.equal(got.filter((id) => p.top5.some((e) => e.id === id)).length >= 4, true, `top-5 ids at pos ${p.pos}: ${got}`);
  }
  console.log(`max |delta| top-5 logits, pos 1..9: ${worst.toFixed(3)}`);
});

test('single-thread == multi-thread (static and dynamic splits), bit-identical logits', { skip }, async () => {
  const toks = fixture.tokens;
  engine.raw.setThreads({ decode: 1 }); engine.raw.setChunk(0);
  const ref = await seqLogits(toks);
  for (const [n, chunk] of [[2, 0], [3, 0], [THREADS, 0], [3, -1], [THREADS, -1], [3, 64], [THREADS, 256], [THREADS, 4]]) {
    engine.raw.setThreads({ decode: n }); engine.raw.setChunk(chunk);
    assert.deepEqual(await seqLogits(toks), ref, `threads=${n} chunk=${chunk}`);
  }
  engine.raw.setChunk(0); engine.raw.setThreads({ decode: THREADS });
});

test('batched prefill == token-by-token forward (bit-identical)', { skip }, async () => {
  const toks = fixture.tokens;
  engine.raw.setThreads({ decode: 1 });
  const ref = await seqLogits(toks);
  for (const [n, chunk, split] of [[1, 0, 10], [THREADS, 0, 10], [3, 64, 10], [THREADS, 0, 3], [2, 0, 9]]) {
    engine.raw.setThreads({ prefill: n }); engine.raw.setChunk(chunk);
    await engine.raw.forwardBatch(toks.slice(0, split), 0, split === toks.length);
    if (split < toks.length) await engine.raw.forwardBatch(toks.slice(split), split, true);
    assert.deepEqual(engine.raw.logits().slice(), ref, `threads=${n} chunk=${chunk} split=${split}`);
  }
  engine.raw.setChunk(0); engine.raw.setThreads({ decode: THREADS, prefill: THREADS });
});

test('greedy "The capital of France is" -> " Paris"', { skip }, async () => {
  const r = await collect(engine.generate('The capital of France is', { raw: true, temperature: 0, maxTokens: 1 }));
  assert.equal(r.text, ' Paris');
  assert.equal(r.stats.stopReason, 'length');
});

test('chat (thinking off) answers Paris; multi-turn reuses the KV cache', { skip }, async () => {
  engine.reset();
  const msgs = [{ role: 'user', content: 'What is the capital of France?' }];
  const a = await collect(engine.generate(msgs, { temperature: 0, maxTokens: 40 }));
  console.log(`answer: ${JSON.stringify(a.text)} ${JSON.stringify(a.stats)}`);
  assert.match(a.text, /Paris/);
  assert.equal(a.stats.stopReason, 'eos');
  assert.ok(!a.text.includes('<|im_end|>'));
  const turn2 = [...msgs, { role: 'assistant', content: a.text }, { role: 'user', content: 'And of Germany?' }];
  const b = await collect(engine.generate(turn2, { temperature: 0, maxTokens: 40 }));
  // Qwen3's template drops the (empty) <think> block from earlier assistant turns, so the cached
  // prefix ends at that turn's header; everything before it is reused.
  assert.ok(b.stats.cachedTokens >= 10, `cached ${b.stats.cachedTokens}`);
  assert.match(b.text, /Berlin/);
  engine.reset();
  const c = await collect(engine.generate(turn2, { temperature: 0, maxTokens: 40 }));
  assert.equal(c.stats.cachedTokens, 0);
  assert.deepEqual(c.ids, b.ids, 'prefix reuse must not change the output');
  // raw continuation: prompt + generated tokens are all reused
  const p = 'The capital of France is';
  const r1 = await collect(engine.generate(p, { raw: true, temperature: 0, maxTokens: 8 }));
  const r2 = await collect(engine.generate(p + r1.text + ' Also,', { raw: true, temperature: 0, maxTokens: 4 }));
  assert.ok(r2.stats.cachedTokens >= r1.stats.promptTokens + r1.stats.genTokens - 2, `raw cached ${r2.stats.cachedTokens}`);
  engine.reset();
  const r3 = await collect(engine.generate(p + r1.text + ' Also,', { raw: true, temperature: 0, maxTokens: 4 }));
  assert.deepEqual(r3.ids, r2.ids);
});

test('token-id prompts and logitsProcessor (masking)', { skip }, async () => {
  engine.reset();
  const ids = engine.tokenizer.encode('The capital of France is');
  const a = await collect(engine.generate(ids, { temperature: 0, maxTokens: 1 }));
  assert.equal(a.text, ' Paris');
  const b = await collect(engine.generate(Int32Array.from(ids), { temperature: 0, maxTokens: 1 }));
  assert.equal(b.stats.cachedTokens, ids.length - 1);
  // forbid " Paris": the processor sees the generated ids so far and may edit the logits in place
  const paris = a.ids[0], seen = [];
  const c = await collect(engine.generate(ids, {
    temperature: 0, maxTokens: 3,
    logitsProcessor: (logits, gen) => { seen.push(gen.length); logits[paris] = -Infinity; },
  }));
  assert.notEqual(c.ids[0], paris);
  assert.deepEqual(seen, [0, 1, 2]);
  assert.ok(c.stats.processorMs >= 0);
});

test('sampling is reproducible with a seed', { skip }, async () => {
  const opts = { temperature: 0.8, topK: 40, topP: 0.95, minP: 0.02, repetitionPenalty: 1.1, seed: 42, maxTokens: 16 };
  const a = await collect(engine.generate('Write a haiku about the sea.', opts));
  const b = await collect(engine.generate('Write a haiku about the sea.', opts));
  assert.deepEqual(a.ids, b.ids);
  assert.equal(a.ids.length, 16);
});

test('context overflow stops with stopReason "ctx"', { skip }, async () => {
  engine.reset();
  const long = await collect(engine.generate('word '.repeat(600), { raw: true, temperature: 0 }));
  assert.equal(long.stats.stopReason, 'ctx');
  assert.equal(long.stats.genTokens, 0);
  const near = await collect(engine.generate('hello '.repeat(505), { raw: true, temperature: 0, maxTokens: 100 }));
  assert.equal(near.stats.stopReason, 'ctx');
  assert.equal(near.stats.promptTokens + near.stats.genTokens, 512 + 1);
});

test('abort signal stops generation', { skip }, async () => {
  const ac = new AbortController();
  let n = 0, stats;
  for await (const ev of engine.generate('Count to 100.', { temperature: 0, signal: ac.signal })) {
    if (ev.type === 'token' && ++n === 3) ac.abort();
    if (ev.type === 'done') stats = ev.stats;
  }
  assert.equal(stats.stopReason, 'abort');
  assert.equal(stats.genTokens, 3);
});

test('abort before/during prefill stops without decoding; the engine stays usable', { skip }, async () => {
  const ac = new AbortController();
  ac.abort();
  let stats;
  for await (const ev of engine.generate('The capital of France is', { raw: true, temperature: 0, signal: ac.signal })) {
    if (ev.type === 'done') stats = ev.stats;
  }
  assert.equal(stats.stopReason, 'abort');
  assert.equal(stats.genTokens, 0);
  let text = '';
  for await (const ev of engine.generate('The capital of France is', { raw: true, temperature: 0, maxTokens: 1 })) {
    if (ev.type === 'token') text += ev.text;
  }
  assert.equal(text, ' Paris');
});

test('explicit decodeThreads survives thread autotune', { skip: skip || THREADS < 2 }, async () => {
  const e = await createEngine({ model: MODEL, threads: 'auto', decodeThreads: 1, ctx: 128, batch: 16 });
  try {
    assert.equal(e.info.threads, 1);
  } finally { await e.dispose(); }
});

test('dispose() terminates the workers and releases the runtime; info exposes timings + memory split', { skip }, async () => {
  const e = await createEngine({ model: MODEL, threads: 2, ctx: 128, batch: 16 });
  const { timings: tm, memoryBytes, weightBytes, kvBytes, scratchBytes } = e.info;
  for (const k of ['headerMs', 'compileMs', 'memoryMs', 'instantiateMs', 'workersMs', 'loadMs', 'readMs', 'repackMs', 'totalMs']) {
    assert.ok(tm[k] >= 0, `timings.${k}`);
  }
  assert.equal(weightBytes + kvBytes + scratchBytes, memoryBytes);
  const rt = e.raw.rt;
  await e.dispose();
  await e.dispose(); // idempotent
  assert.equal(rt.memory, null);
  assert.equal(rt.pool, null);
  await assert.rejects(async () => { for await (const ev of e.generate('hi')) void ev; }, /disposed/);
});

test('single-thread fallback build (llm-st, no workers, no atomics) gives the same greedy tokens', { skip }, async () => {
  const st = await createEngine({ model: MODEL, build: 'llm-st', ctx: 128, batch: 16 });
  try {
    assert.equal(st.info.poolSize, 1);
    const prompt = 'The capital of France is';
    const a = await collect(st.generate(prompt, { raw: true, temperature: 0, maxTokens: 6 }));
    const b = await collect(engine.generate(prompt, { raw: true, temperature: 0, maxTokens: 6 }));
    assert.deepEqual(a.ids, b.ids);
  } finally {
    await st.dispose();
  }
});

test('scalar and simd builds (no relaxed SIMD) give the same logits within int8 noise', { skip }, async () => {
  engine.raw.setThreads({ decode: THREADS });
  const ref = [];
  for (const [pos, tok] of fixture.tokens.entries()) { await engine.raw.forward(tok, pos); ref.push(engine.raw.logits().slice()); }
  for (const build of ['llm-scalar', 'llm-simd']) {
    const e = await createEngine({ model: MODEL, build, threads: THREADS, ctx: 128, batch: 16 });
    try {
      assert.equal(e.info.variant, build === 'llm-scalar' ? 'scalar' : 'simd');
      for (const [pos, tok] of fixture.tokens.entries()) {
        await e.raw.forward(tok, pos);
        const l = e.raw.logits(), r = ref[pos], top = topK(r, 5);
        for (const { id } of top) assert.ok(Math.abs(l[id] - r[id]) < 0.3, `${build} pos ${pos} token ${id}: ${l[id]} vs ${r[id]}`);
        if (top[0].logit - top[1].logit > 0.3) assert.equal(argmax(l), top[0].id, `${build} argmax at pos ${pos}`);
      }
    } finally {
      await e.dispose();
    }
  }
});
