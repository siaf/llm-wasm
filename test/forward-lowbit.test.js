// End-to-end tests of the Q2_K / Q3_K / IQ4_NL / IQ4_XS weight paths on the wasm engine, per model file (each
// skipped when the file is missing): Qwen3-0.6B Q2_K (Q2_K + Q3_K + Q6_K), Q3_K_M (Q3_K + Q4_K + Q5_K + Q6_K), IQ4_XS,
// IQ4_NL, UD-Q4_K_XL; Qwen3.5-0.8B Q3_K_M (+ Q8_0), IQ4_NL, IQ4_XS (+ Q5_K, Q6_K, Q8_0), UD-Q4_K_XL. Logits vs the pure-JS reference
// (llama.cpp dequantization, f32 activations; fixtures from scripts/ref-generate.mjs), bit-identical logits across
// thread counts / splits and batched vs token-by-token, greedy text = llama.cpp (Vulkan build, whose activations stay
// f16 / f32; the CPU build's per-256 Q8_K activations flip Q2_K's second token, a 0.9-logit gap in the reference), the
// per-model module, SIMD128 and scalar builds.
import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../src/js/engine.js';
import { argmax, topK } from '../src/js/reference.js';

const THREADS = Math.min(8, navigator.hardwareConcurrency || 4);
// greedy: the first 24 generated tokens of llama.cpp b13041 (llama-completion --temp 0 -ngl 99, Vulkan) for the raw
// prompt "The capital of France is"
const MODELS = [
  { file: 'Qwen3-0.6B-Q2_K', fixture: 'Q2_K', build: 'llm-qwen3-q2k', fileType: 'Q2_K', tiers: true,
    greedy: ' the city of Paris. The city of Paris is the city of Paris. The city of Paris is the city of Paris' },
  { file: 'Qwen3-0.6B-Q3_K_M', fixture: 'Q3_K_M', build: 'llm-qwen3-q3km', fileType: 'Q3_K_M',
    greedy: ' located in the city of Paris. The capital of France is located in the city of Paris. The capital of France is' },
  { file: 'Qwen3.5-0.8B-Q3_K_M', fixture: 'qwen35-Q3_K_M', build: 'llm-qwen35-q3km5', fileType: 'Q3_K_M', tiers: true,
    greedy: ' the capital of the United States.\nThe capital of France is the capital of the United States.\nThe capital of' },
  { file: 'Qwen3.5-0.8B-IQ4_NL', fixture: 'qwen35-IQ4_NL', build: 'llm-qwen35-iq4nl5', fileType: 'IQ4_NL', tiers: true,
    greedy: ' Paris.\nThe capital of France is Paris.\nThe capital of France is Paris.\nThe capital of France is' },
  { file: 'Qwen3.5-0.8B-IQ4_XS', fixture: 'qwen35-IQ4_XS', build: 'llm-qwen35-iq45', fileType: 'IQ4_XS',
    greedy: ' Paris.\nThe capital of France is Paris.\nThe capital of France is Paris.\nThe capital of France is' },
  // unsloth dynamic: K-quants + IQ4_XS (+ F16 ssm_alpha / ssm_beta, re-quantized to Q8_0 at load)
  { file: 'Qwen3.5-0.8B-UD-Q4_K_XL', fixture: 'qwen35-UD-Q4_K_XL', build: 'llm-qwen35-iq45', fileType: 'Q4_K_M',
    greedy: ' Paris.\nThe capital of France is Paris.\nThe capital of France is Paris.\nThe capital of France is' },
  { file: 'Qwen3-0.6B-UD-Q4_K_XL', fixture: 'UD-Q4_K_XL', build: 'llm-qwen3-iq4', fileType: 'Q4_K_M', tiers: true,
    greedy: ' Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The' },
  { file: 'Qwen3-0.6B-IQ4_XS', fixture: 'IQ4_XS', build: 'llm-qwen3-iq4', fileType: 'IQ4_XS',
    greedy: ' Paris. The capital of the United States is Washington, D.C. The capital of the United Kingdom is London. The' },
  { file: 'Qwen3-0.6B-IQ4_NL', fixture: 'IQ4_NL', build: 'llm-qwen3-iq4nl', fileType: 'IQ4_NL',
    greedy: ' Paris. The capital of the United States is Washington, D.C. The capital of the United Kingdom is London. The' },
];

async function collect(stream) {
  let text = '';
  for await (const ev of stream) if (ev.type === 'token') text += ev.text;
  return { text };
}

for (const { file, fixture: fxName, build, fileType, greedy, tiers } of MODELS) {
  const model = fileURLToPath(new URL(`../models/${file}.gguf`, import.meta.url));
  const skip = existsSync(model) ? false : `model not downloaded (models/${file}.gguf)`;
  const fixture = JSON.parse(readFileSync(new URL(`./fixtures/reference-logits-${fxName}.json`, import.meta.url), 'utf8'));

  describe(file, { skip }, () => {
    let engine;
    const seqLogits = async (tokens) => {
      for (let i = 0; i < tokens.length; i++) await engine.raw.forward(tokens[i], i);
      return engine.raw.logits().slice();
    };
    before(async () => { engine = await createEngine({ model, backend: 'wasm', threads: THREADS, ctx: 512, batch: 64 }); });
    after(async () => { await engine?.dispose(); });

    test(`loads the per-model module (${build})`, () => {
      assert.equal(engine.info.build, build);
      assert.equal(engine.info.variant, 'relaxed');
      assert.equal(engine.info.config.fileType, fileType);
    });

    test('logits match the JS reference (int8 activations)', async () => {
      engine.raw.setThreads({ decode: THREADS });
      let worst = 0;
      for (const p of fixture.positions) {
        await engine.raw.forward(p.token, p.pos);
        const l = engine.raw.logits();
        const gapTo = (id) => p.top5[0].logit - (p.top5.find((e) => e.id === id)?.logit ?? -Infinity);
        if (p.pos > 0 && gapTo(argmax(l)) > 0) assert.ok(gapTo(argmax(l)) < 0.25, `argmax at pos ${p.pos}: ${argmax(l)} (reference ${p.argmax}, gap ${gapTo(argmax(l))})`);
        const d = Math.max(...p.top5.map((e) => Math.abs(l[e.id] - e.logit)));
        // position 0 (the attention-sink token: activations with huge outliers, which int8 quantization resolves
        // poorly) is off by ~2-6 on every wasm file (Q8_0 included; the WebGPU path, f32 activations, is within 0.003
        // there): only a loose bound. K-quant matrices take one activation scale per 256 columns (llama.cpp's Q8_K,
        // quantize_k), coarser than per 32: positions 1-9 move up to ~0.65 (per 32: <= 0.44)
        assert.ok(d < (p.pos === 0 ? 7 : 0.75), `top-5 logit delta ${d} at pos ${p.pos}`);
        if (p.pos > 0) {
          worst = Math.max(worst, d);
          const got = topK(l, 5).map((e) => e.id);
          assert.ok(got.filter((id) => p.top5.some((e) => e.id === id)).length >= 4, `top-5 ids at pos ${p.pos}: ${got}`);
        }
      }
      console.log(`${file}: max |delta| top-5 logits, pos 1..9: ${worst.toFixed(3)}`);
    });

    test('bit-identical logits for any thread count / split, and batched prefill == token-by-token', async () => {
      const toks = fixture.tokens;
      engine.raw.setThreads({ decode: 1 }); engine.raw.setChunk(0);
      const ref = await seqLogits(toks);
      for (const [n, chunk] of [[3, 0], [THREADS, 0], [3, -1], [THREADS, 64]]) {
        engine.raw.setThreads({ decode: n }); engine.raw.setChunk(chunk);
        assert.deepEqual(await seqLogits(toks), ref, `threads=${n} chunk=${chunk}`);
      }
      engine.raw.setChunk(0);
      for (const [n, chunk, split] of [[1, 0, 10], [THREADS, 0, 10], [3, 1, 10], [THREADS, 1, 3]]) {
        engine.raw.setThreads({ prefill: n }); engine.raw.setChunk(0, chunk);
        await engine.raw.forwardBatch(toks.slice(0, split), 0, split === toks.length);
        if (split < toks.length) await engine.raw.forwardBatch(toks.slice(split), split, true);
        assert.deepEqual(engine.raw.logits().slice(), ref, `prefill threads=${n} chunk=${chunk} split=${split}`);
      }
      engine.raw.setChunk(0, 1); engine.raw.setThreads({ decode: THREADS, prefill: THREADS });
    });

    // equal text, or (int8 activation noise at a near-tie) llama.cpp's every token within 0.25 of our top logit when
    // its continuation is fed (Qwen3-0.6B Q3_K_M / UD-Q4_K_XL, Qwen3.5-0.8B Q3_K_M with K-format activations: <= 0.19)
    test('greedy text = llama.cpp (24 tokens; near-ties excepted)', async () => {
      engine.reset();
      const r = await collect(engine.generate('The capital of France is', { raw: true, temperature: 0, maxTokens: 24, ignoreEos: true }));
      if (r.text === greedy) return;
      engine.reset();
      let pos = 0;
      for (const t of engine.tokenizer.encode('The capital of France is')) await engine.raw.forward(t, pos++);
      for (const t of engine.tokenizer.encode(greedy)) {
        const l = engine.raw.logits(), top = l[argmax(l)];
        assert.ok(top - l[t] < 0.25, `pos ${pos}: llama.cpp token ${t} is ${top - l[t]} below our top logit (ours: ${JSON.stringify(r.text)})`);
        await engine.raw.forward(t, pos++);
      }
    });

    // SIMD128 / scalar tiers: once per new module set and kind (the kernel tests cover every kind and tier)
    if (tiers) test('SIMD128 and scalar builds give the same logits within int8 noise', async () => {
      engine.raw.setThreads({ decode: THREADS });
      const ref = [];
      for (const [pos, tok] of fixture.tokens.entries()) { await engine.raw.forward(tok, pos); ref.push(engine.raw.logits().slice()); }
      for (const b of [`${build}-simd`, `${build}-scalar-st`]) {
        const e = await createEngine({ model, backend: 'wasm', build: b, threads: THREADS, ctx: 128, batch: 16 });
        try {
          assert.equal(e.info.variant, b.includes('scalar') ? 'scalar' : 'simd');
          for (const [pos, tok] of fixture.tokens.entries()) {
            await e.raw.forward(tok, pos);
            const l = e.raw.logits(), r = ref[pos], top = topK(r, 5);
            // each tier is within ~0.66 of the f32 reference (K-format activations; Q2_K pos 7), so they may differ by the sum
            for (const { id } of top) assert.ok(Math.abs(l[id] - r[id]) < 1.25, `${b} pos ${pos} token ${id}: ${l[id]} vs ${r[id]}`);
            if (top[0].logit - top[1].logit > 0.5) assert.equal(argmax(l), top[0].id, `${b} argmax at pos ${pos}`);
          }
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
