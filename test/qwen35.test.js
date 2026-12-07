// Qwen3.5 (arch qwen35: Gated DeltaNet + gated full attention) on the wasm engine: logits vs the pure-JS
// reference (fixtures from scripts/ref-generate.mjs, itself validated against llama.cpp), bit-identical
// results across thread counts and batched vs token-by-token prefill, recurrent-state checkpoints for
// multi-turn / regenerate / abort, the per-model module choice and the non-relaxed builds.
// Skipped when models/Qwen3.5-0.8B-Q8_0.gguf is missing.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../src/js/engine.js';
import { planMemory, defaultStateSlots } from '../src/js/model.js';
import { argmax, topK } from '../src/js/reference.js';
import { parseGGUFHeader, modelConfig, inprojParts } from '../src/js/gguf.js';
import { ggufBytes } from './fixtures/gguf-writer.js';

const path = (q) => fileURLToPath(new URL(`../models/Qwen3.5-0.8B-${q}.gguf`, import.meta.url));
const MODEL = path('Q8_0'), MODEL_Q4 = path('Q4_K_M');
const MERGED = fileURLToPath(new URL('../models/ggml-org-Qwen3.5-0.8B-Q8_0.gguf', import.meta.url));
const skip = existsSync(MODEL) ? false : 'model not downloaded (models/Qwen3.5-0.8B-Q8_0.gguf)';
const skipQ4 = existsSync(MODEL_Q4) ? false : 'model not downloaded (models/Qwen3.5-0.8B-Q4_K_M.gguf)';
const fixture = (q) => JSON.parse(readFileSync(new URL(`./fixtures/reference-logits-qwen35-${q}.json`, import.meta.url), 'utf8'));
const THREADS = Math.min(8, navigator.hardwareConcurrency || 4);

let engine;
before(async () => { if (!skip) engine = await createEngine({ model: MODEL, backend: 'wasm', threads: THREADS, ctx: 512, batch: 64 }); });
after(async () => { await engine?.dispose(); });

async function collect(stream) {
  const ids = [];
  let text = '', stats;
  for await (const ev of stream) {
    if (ev.type === 'token') { if (ev.id >= 0) ids.push(ev.id); text += ev.text; } else stats = ev.stats;
  }
  return { ids, text, stats };
}
async function seqLogits(e, tokens) {
  for (let i = 0; i < tokens.length; i++) await e.raw.forward(tokens[i], i);
  return e.raw.logits().slice();
}
// top-5 logits within tol of the f32 reference; argmax may only differ at reference near-ties (gap < 0.25)
async function checkFixture(e, fx, tol) {
  let worst = 0;
  for (const p of fx.positions) {
    await e.raw.forward(p.token, p.pos);
    const l = e.raw.logits();
    const gapTo = (id) => p.top5[0].logit - (p.top5.find((x) => x.id === id)?.logit ?? -Infinity);
    if (gapTo(argmax(l)) > 0) assert.ok(gapTo(argmax(l)) < 0.25, `argmax at pos ${p.pos}: ${argmax(l)} (reference ${p.argmax}, gap ${gapTo(argmax(l))})`);
    const d = Math.max(...p.top5.map((x) => Math.abs(l[x.id] - x.logit)));
    assert.ok(d < tol, `top-5 logit delta ${d} at pos ${p.pos}`);
    worst = Math.max(worst, d);
  }
  return worst;
}

test('Qwen3.5 Q8_0: per-model module, memory split, logits match the JS reference', { skip }, async () => {
  assert.equal(engine.info.build, 'llm-qwen35-q8');
  assert.equal(engine.info.config.arch, 'qwen35');
  // 6 attention layers x 2 kv heads x 256 dims x 2 (K, V) x bf16 x ctx; DeltaNet states are fixed size
  assert.equal(engine.info.kvBytes, 6 * 512 * 512 * 2 * 2);
  assert.equal(engine.info.stateBytes, 18 * (3 * 6144 + 16 * 128 * 128) * 4);
  // checkpoint slots are planned wasm memory (4 by default; 3 when one state is > 32 MiB, e.g. Qwen3.5-4B)
  assert.equal(engine.info.stateSlots, 4);
  assert.equal(engine.info.checkpointBytes, 4 * engine.info.stateBytes);
  const plan = planMemory(engine.info.config, { ctx: 512, tmax: 64, threads: THREADS });
  assert.equal(plan.checkpoints, 4 * plan.state);
  assert.equal(defaultStateSlots({ ...engine.info.config, ssm: { ...engine.info.config.ssm, nV: 32, inner: 4096 } }), 3);
  const worst = await checkFixture(engine, fixture('Q8_0'), 0.5);
  console.log(`Q8_0: max |delta| top-5 logits vs reference: ${worst.toFixed(3)}`);
});

test('Qwen3.5: single-thread == multi-thread (static and dynamic splits), bit-identical logits', { skip }, async () => {
  const toks = fixture('Q8_0').tokens;
  engine.raw.setThreads({ decode: 1 }); engine.raw.setChunk(0);
  const ref = await seqLogits(engine, toks);
  for (const [n, chunk] of [[2, 0], [3, 0], [THREADS, 0], [3, -1], [THREADS, 64]]) {
    engine.raw.setThreads({ decode: n }); engine.raw.setChunk(chunk);
    assert.deepEqual(await seqLogits(engine, toks), ref, `threads=${n} chunk=${chunk}`);
  }
  engine.raw.setChunk(0); engine.raw.setThreads({ decode: THREADS });
});

test('Qwen3.5: batched prefill == token-by-token forward (bit-identical, any split)', { skip }, async () => {
  const toks = fixture('Q8_0').tokens;
  engine.raw.setThreads({ decode: 1 });
  const ref = await seqLogits(engine, toks);
  for (const [n, chunk, split] of [[1, 0, 10], [THREADS, 0, 10], [3, 64, 10], [THREADS, 0, 3], [2, 0, 9], [THREADS, 1, 1]]) {
    engine.raw.setThreads({ prefill: n }); engine.raw.setChunk(chunk);
    if (split === 1) await engine.raw.forward(toks[0], 0); else await engine.raw.forwardBatch(toks.slice(0, split), 0, split === toks.length);
    if (split < toks.length) await engine.raw.forwardBatch(toks.slice(split), split, true);
    assert.deepEqual(engine.raw.logits().slice(), ref, `threads=${n} chunk=${chunk} split=${split}`);
  }
  engine.raw.setChunk(0); engine.raw.setThreads({ decode: THREADS, prefill: THREADS });
});

test('Qwen3.5: greedy "The capital of France is" -> " Paris." (as llama.cpp)', { skip }, async () => {
  const r = await collect(engine.generate('The capital of France is', { raw: true, temperature: 0, maxTokens: 2 }));
  assert.equal(r.text, ' Paris.');
});

test('Qwen3.5 chat: multi-turn, regenerate, edit and abort reuse checkpoints and match fresh runs', { skip }, async () => {
  const fresh = async (input, opts) => { engine.reset(); return collect(engine.generate(input, opts)); };
  const g = { temperature: 0, maxTokens: 24 };
  engine.reset();
  const msgs = [{ role: 'user', content: 'What is the capital of France?' }];
  const a = await collect(engine.generate(msgs, g));
  console.log(`answer: ${JSON.stringify(a.text)}`);
  assert.match(a.text, /Paris/);
  assert.equal(a.stats.cachedTokens, 0);
  // checkpoints at the user turn's and the assistant header's <|im_start|> and before the last token
  const ckp = engine.raw.checkpoints().map((c) => c.pos);
  assert.equal(ckp.length, 3);
  assert.equal(ckp.at(-1), a.stats.promptTokens - 1);
  // regenerate: the live state is past the prompt; resume from the checkpoint before its last token
  const a2 = await collect(engine.generate(msgs, g));
  assert.equal(a2.stats.cachedTokens, a.stats.promptTokens - 1);
  assert.deepEqual(a2.ids, a.ids);
  // second turn (the template re-renders the answer): resume from the turn-1 checkpoint or the live state
  const turn2 = [...msgs, { role: 'assistant', content: a.text }, { role: 'user', content: 'And of Germany?' }];
  const b = await collect(engine.generate(turn2, g));
  assert.ok(b.stats.cachedTokens >= ckp[1], `cached ${b.stats.cachedTokens}`);
  assert.match(b.text, /Berlin/);
  const bf = await fresh(turn2, g);
  assert.deepEqual(b.ids, bf.ids, 'prefix reuse must not change the output');
  // edit the last user message: shares the turn-2 prefix up to that message
  const turn2e = [...msgs, { role: 'assistant', content: a.text }, { role: 'user', content: 'And of Italy?' }];
  await collect(engine.generate(turn2, g));
  const c = await collect(engine.generate(turn2e, g));
  assert.ok(c.stats.cachedTokens > 0 && c.stats.cachedTokens < c.stats.promptTokens - 1, `cached ${c.stats.cachedTokens}`);
  assert.deepEqual(c.ids, (await fresh(turn2e, g)).ids);
  // abort mid-generation, then continue with another prompt
  const ac = new AbortController();
  let n = 0;
  for await (const ev of engine.generate(turn2, { ...g, signal: ac.signal })) if (ev.type === 'token' && ++n === 3) ac.abort();
  const d = await collect(engine.generate(turn2e, g));
  assert.deepEqual(d.ids, c.ids);
  // raw continuation: everything cached is reused (append-only, live state)
  engine.reset();
  const p = 'The capital of France is';
  const r1 = await collect(engine.generate(p, { raw: true, temperature: 0, maxTokens: 8 }));
  const r2 = await collect(engine.generate(p + r1.text + ' Also,', { raw: true, temperature: 0, maxTokens: 6 }));
  assert.ok(r2.stats.cachedTokens >= r1.stats.promptTokens + r1.stats.genTokens - 2, `raw cached ${r2.stats.cachedTokens}`);
  assert.deepEqual(r2.ids, (await fresh(p + r1.text + ' Also,', { raw: true, temperature: 0, maxTokens: 6 })).ids);
  // abort during prefill leaves a usable engine
  const ab = new AbortController();
  ab.abort();
  const e1 = await collect(engine.generate(turn2, { ...g, signal: ab.signal }));
  assert.equal(e1.stats.stopReason, 'abort');
  assert.deepEqual((await collect(engine.generate(turn2, g))).ids, bf.ids);
});

test('Qwen3.5: checkpoints taken inside one prefill (any chunk) equal the state after exactly that many tokens', { skip }, async () => {
  const toks = engine.tokenizer.encode('The sea is wide and deep. '.repeat(20)).slice(0, 100);
  assert.equal(toks.length, 100);
  const { rt, plan } = engine.raw, bytes = engine.info.stateBytes;
  const slot = (k) => new Uint8Array(rt.memory.buffer, plan.ckBase + k * bytes, bytes).slice();
  const live = () => new Uint8Array(rt.memory.buffer, plan.stateBase, bytes).slice();
  // batch 64: pos 37 inside the first chunk, 64 at its end, 90 in the second chunk
  await engine.raw.prefill(toks, 0, [{ pos: 37, slot: 0 }, { pos: 64, slot: 1 }, { pos: 90, slot: 2 }]);
  const snaps = [slot(0), slot(1), slot(2)];
  for (const [k, c] of [37, 64, 90].entries()) {
    await engine.raw.prefill(toks.slice(0, c), 0);
    assert.ok(Buffer.from(live()).equals(Buffer.from(snaps[k])), `snapshot at ${c} differs`);
  }
  engine.reset();
});

test('Qwen3.5 Q4_K_M (Q4_K + Q5_K + Q6_K + Q8_0): module q4km5, logits match the JS reference', { skip: skip || skipQ4 }, async () => {
  const e = await createEngine({ model: MODEL_Q4, backend: 'wasm', threads: THREADS, ctx: 256, batch: 32 });
  try {
    assert.equal(e.info.build, 'llm-qwen35-q4km5');
    const worst = await checkFixture(e, fixture('Q4_K_M'), 0.5);
    console.log(`Q4_K_M: max |delta| top-5 logits vs reference: ${worst.toFixed(3)}`);
    const r = await collect(e.generate('The capital of France is', { raw: true, temperature: 0, maxTokens: 4 }));
    assert.equal(r.text, ' the capital of the');
  } finally { await e.dispose(); }
});

test('Qwen3.5: single-thread (-st), simd and scalar builds agree with the relaxed build', { skip }, async () => {
  const toks = fixture('Q8_0').tokens;
  engine.raw.setThreads({ decode: THREADS });
  const ref = [];
  for (const [pos, tok] of toks.entries()) { await engine.raw.forward(tok, pos); ref.push(engine.raw.logits().slice()); }
  for (const build of ['llm-qwen35-q8-st', 'llm-qwen35-q8-simd', 'llm-qwen35-q8-scalar', 'llm']) {
    const e = await createEngine({ model: MODEL, backend: 'wasm', build, threads: build.endsWith('-st') ? 1 : THREADS, ctx: 128, batch: 16 });
    try {
      for (const [pos, tok] of toks.entries()) {
        await e.raw.forward(tok, pos);
        const l = e.raw.logits(), r = ref[pos], top = topK(r, 5);
        for (const { id } of top) assert.ok(Math.abs(l[id] - r[id]) < 0.3, `${build} pos ${pos} token ${id}: ${l[id]} vs ${r[id]}`);
        if (top[0].logit - top[1].logit > 0.3) assert.equal(argmax(l), top[0].id, `${build} argmax at pos ${pos}`);
      }
    } finally { await e.dispose(); }
  }
});

test('newer llama.cpp conversions: merged attn_qkv_gate / ssm_beta_alpha and an MTP block', async () => {
  const meta = {
    'general.architecture': 'qwen35', 'qwen35.block_count': 3, 'qwen35.nextn_predict_layers': 1, 'qwen35.embedding_length': 64,
    'qwen35.attention.head_count': 2, 'qwen35.attention.head_count_kv': 1, 'qwen35.attention.key_length': 32, 'qwen35.feed_forward_length': 128,
    'qwen35.full_attention_interval': 2, 'qwen35.ssm.state_size': 16, 'qwen35.ssm.group_count': 2, 'qwen35.ssm.time_step_rank': 2,
    'qwen35.ssm.inner_size': 32, 'qwen35.ssm.conv_kernel': 4, 'qwen35.rope.dimension_count': 16,
  };
  const h = parseGGUFHeader(ggufBytes(meta, [{ name: 'blk.0.attn_qkv_gate.weight', dims: [64, 128], type: 8 }, { name: 'blk.2.nextn.eh_proj.weight', dims: [128, 64], type: 8 }]));
  const cfg = modelConfig(h.metadata, h.tensors);
  assert.equal(cfg.nLayers, 2); // block 2 is the MTP block
  assert.deepEqual(cfg.layerTypes, ['deltanet', 'attn']);
  assert.equal(cfg.ssm.merged, true);
  assert.deepEqual(inprojParts(cfg, 0), [['blk.0.attn_qkv_gate.weight', 96 + 32], ['blk.0.ssm_beta_alpha.weight', 4]]);
  assert.deepEqual(inprojParts({ ssm: { ...cfg.ssm, merged: false } }, 1).map(([n, r]) => `${n}:${r}`),
    ['blk.1.attn_qkv.weight:96', 'blk.1.attn_gate.weight:32', 'blk.1.ssm_beta.weight:2', 'blk.1.ssm_alpha.weight:2']);
});

test('ggml-org Qwen3.5-0.8B Q8_0 (merged tensors + MTP block): loads, logits match the JS reference', { skip: existsSync(MERGED) ? false : `${MERGED} not downloaded` }, async () => {
  const e = await createEngine({ model: MERGED, backend: 'wasm', threads: THREADS, ctx: 256, batch: 32 });
  try {
    assert.equal(e.info.config.nLayers, 24);
    const fx = JSON.parse(readFileSync(new URL('./fixtures/reference-logits-qwen35-merged-Q8_0.json', import.meta.url), 'utf8'));
    const worst = await checkFixture(e, fx, 0.5);
    console.log(`merged Q8_0: max |delta| top-5 logits vs reference: ${worst.toFixed(3)}`);
    const r = await collect(e.generate('The capital of France is', { raw: true, temperature: 0, maxTokens: 2 }));
    assert.equal(r.text, ' Paris.');
  } finally { await e.dispose(); }
});