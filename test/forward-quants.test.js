// End-to-end tests of the 4/6-bit weight paths (Q4_K_M = Q4_K + Q6_K, Q4_0 = Q4_0 + Q4_1 + Q6_K,
// Q6_K) against the pure-JS reference (llama.cpp dequantization, f32 activations), per model file
// (each skipped when the file is missing): logits, bit-identity across thread counts / splits and
// batched vs token-by-token, greedy " Paris", the per-model wasm module, SIMD128 and scalar builds.
import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../src/js/engine.js';
import { argmax, topK } from '../src/js/reference.js';

const THREADS = Math.min(8, navigator.hardwareConcurrency || 4);
const MODELS = [
  { quant: 'Q4_K_M', build: 'llm-qwen3-q4km' },
  { quant: 'Q4_0', build: 'llm-qwen3-q40' },
  { quant: 'Q6_K', build: 'llm-qwen3-q6k' },
];

async function collect(stream) {
  const ids = [];
  let text = '', stats;
  for await (const ev of stream) {
    if (ev.type === 'token') { if (ev.id >= 0) ids.push(ev.id); text += ev.text; } else stats = ev.stats;
  }
  return { ids, text, stats };
}

for (const { quant, build } of MODELS) {
  const model = fileURLToPath(new URL(`../models/Qwen3-0.6B-${quant}.gguf`, import.meta.url));
  const skip = existsSync(model) ? false : `model not downloaded (models/Qwen3-0.6B-${quant}.gguf)`;
  const fixture = JSON.parse(readFileSync(new URL(`./fixtures/reference-logits-${quant}.json`, import.meta.url), 'utf8'));

  describe(`Qwen3-0.6B-${quant}`, { skip }, () => {
    let engine;
    const seqLogits = async (tokens) => {
      for (let i = 0; i < tokens.length; i++) await engine.raw.forward(tokens[i], i);
      return engine.raw.logits().slice();
    };
    before(async () => { engine = await createEngine({ model, threads: THREADS, ctx: 512, batch: 64 }); });
    after(async () => { await engine?.dispose(); });

    test(`loads the per-model module (${build}) with ${quant} weights`, () => {
      assert.equal(engine.info.build, build);
      assert.equal(engine.info.variant, 'relaxed');
      assert.equal(engine.info.config.fileType, quant);
    });

    test('logits match the JS reference (int8 activations)', async () => {
      engine.raw.setThreads({ decode: THREADS });
      let worst = 0;
      for (const p of fixture.positions) {
        await engine.raw.forward(p.token, p.pos);
        const l = engine.raw.logits();
        // argmax must match unless the reference's top logits are within 0.25 (int8 activations move
        // logits by ~0.1-0.2); position 0 (attention-sink token) is skipped as for Q8_0, see forward.test.js (only a loose
        // bound: K-quant matrices take one activation scale per 256 columns, quantize_k, which resolves its outliers worse)
        const gapTo = (id) => p.top5[0].logit - (p.top5.find((e) => e.id === id)?.logit ?? -Infinity);
        if (p.pos > 0 && gapTo(argmax(l)) > 0) assert.ok(gapTo(argmax(l)) < 0.25, `argmax at pos ${p.pos}: ${argmax(l)} (reference ${p.argmax}, gap ${gapTo(argmax(l))})`);
        const d = Math.max(...p.top5.map((e) => Math.abs(l[e.id] - e.logit)));
        assert.ok(d < (p.pos === 0 ? 7 : 0.5), `top-5 logit delta ${d} at pos ${p.pos}`);
        if (p.pos > 0) {
          worst = Math.max(worst, d);
          const got = topK(l, 5).map((e) => e.id);
          assert.ok(got.filter((id) => p.top5.some((e) => e.id === id)).length >= 4, `top-5 ids at pos ${p.pos}: ${got}`);
        }
      }
      console.log(`${quant}: max |delta| top-5 logits, pos 1..9: ${worst.toFixed(3)}`);
    });

    test('bit-identical logits for any thread count / split, and batched prefill == token-by-token', async () => {
      const toks = fixture.tokens;
      engine.raw.setThreads({ decode: 1 }); engine.raw.setChunk(0);
      const ref = await seqLogits(toks);
      for (const [n, chunk] of [[2, 0], [3, 0], [THREADS, 0], [3, -1], [THREADS, 64]]) {
        engine.raw.setThreads({ decode: n }); engine.raw.setChunk(chunk);
        assert.deepEqual(await seqLogits(toks), ref, `threads=${n} chunk=${chunk}`);
      }
      engine.raw.setChunk(0);
      for (const [n, chunk, split] of [[1, 0, 10], [THREADS, 0, 10], [3, 1, 10], [THREADS, 1, 3], [2, 0, 9]]) {
        engine.raw.setThreads({ prefill: n }); engine.raw.setChunk(0, chunk);
        await engine.raw.forwardBatch(toks.slice(0, split), 0, split === toks.length);
        if (split < toks.length) await engine.raw.forwardBatch(toks.slice(split), split, true);
        assert.deepEqual(engine.raw.logits().slice(), ref, `prefill threads=${n} chunk=${chunk} split=${split}`);
      }
      engine.raw.setChunk(0, 1); engine.raw.setThreads({ decode: THREADS, prefill: THREADS });
    });

    test('greedy "The capital of France is" -> " Paris"; chat answer mentions Paris', async () => {
      engine.reset();
      const r = await collect(engine.generate('The capital of France is', { raw: true, temperature: 0, maxTokens: 1 }));
      assert.equal(r.text, ' Paris');
      const c = await collect(engine.generate([{ role: 'user', content: 'What is the capital of France?' }], { temperature: 0, maxTokens: 40 }));
      assert.match(c.text, /Paris/);
    });

    // FMA (relaxed_madd) vs mul+add changes last bits, which int8 activation rounding amplifies chaotically
    // (Q4_0 pos 6: relaxed 14.76, simd 15.12, scalar 15.11, reference 14.99): tolerance as vs the reference
    test('SIMD128 and scalar builds give the same logits within int8 noise', async () => {
      engine.raw.setThreads({ decode: THREADS });
      const ref = [];
      for (const [pos, tok] of fixture.tokens.entries()) { await engine.raw.forward(tok, pos); ref.push(engine.raw.logits().slice()); }
      for (const b of [`${build}-simd`, `${build}-scalar-st`]) {
        const e = await createEngine({ model, build: b, threads: THREADS, ctx: 128, batch: 16 });
        try {
          assert.equal(e.info.variant, b.includes('scalar') ? 'scalar' : 'simd');
          for (const [pos, tok] of fixture.tokens.entries()) {
            await e.raw.forward(tok, pos);
            const l = e.raw.logits(), r = ref[pos], top = topK(r, 5);
            for (const { id } of top) assert.ok(Math.abs(l[id] - r[id]) < 0.8, `${b} pos ${pos} token ${id}: ${l[id]} vs ${r[id]}`);
            if (top[0].logit - top[1].logit > 0.5) assert.equal(argmax(l), top[0].id, `${b} argmax at pos ${pos}`);
          }
          // batched prefill (per-token kernels in these builds) == the build's own decode
          const last = e.raw.logits().slice();
          await e.raw.forwardBatch(fixture.tokens, 0, true);
          assert.deepEqual(e.raw.logits().slice(), last);
        } finally {
          await e.dispose();
        }
      }
    });
  });
}

const BIG = fileURLToPath(new URL('../models/Qwen3-1.7B-Q4_K_M.gguf', import.meta.url));
test('Qwen3-1.7B-Q4_K_M: loads (dim 2048) and answers " Paris"', { skip: existsSync(BIG) ? false : 'model not downloaded' }, async () => {
  const e = await createEngine({ model: BIG, threads: THREADS, ctx: 256, batch: 32 });
  try {
    assert.equal(e.info.build, 'llm-qwen3-q4km');
    const r = await collect(e.generate('The capital of France is', { raw: true, temperature: 0, maxTokens: 1 }));
    assert.equal(r.text, ' Paris');
  } finally {
    await e.dispose();
  }
});
