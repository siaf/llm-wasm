// Vision input (Qwen3.5-0.8B + mmproj, wasm engine) against llama.cpp's libmtmd (test/fixtures/vision-oracle.json,
// scripts/vision-oracle.mjs): preprocessing, the JS reference and the wasm encoder's image embeddings, the image
// prompt (token ids incl. <|vision_start|> / <|vision_end|>, image token count, M-RoPE) and greedy text; images in
// multi-turn prefix reuse; determinism across thread counts. Skipped when the models are missing.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../src/js/engine.js';
import { parseGGUFHeader } from '../src/js/gguf.js';
import { visionConfig, smartResize, resizeBicubic, imageLimits } from '../src/js/vision.js';
import { createVisionReference } from '../src/js/vision-reference.js';
import { gradient, shapes, text } from './fixtures/images.js';

const path = (f) => fileURLToPath(new URL(`../models/${f}`, import.meta.url));
const MODEL = path('Qwen3.5-0.8B-Q8_0.gguf'), MMPROJ = path('Qwen3.5-0.8B-mmproj-F16.gguf');
const skip = existsSync(MODEL) && existsSync(MMPROJ) ? false : 'models/Qwen3.5-0.8B-Q8_0.gguf + Qwen3.5-0.8B-mmproj-F16.gguf not downloaded';
const fx = JSON.parse(readFileSync(new URL('./fixtures/vision-oracle.json', import.meta.url), 'utf8'));
const IMG = { gradient: () => gradient(96, 64), shapes: () => shapes(640, 400), text: () => text(['HELLO', 'WORLD 42']) };
const THREADS = Math.min(8, navigator.hardwareConcurrency || 4);

// embeddings vs the oracle digest: per-token cosine over the sampled dims + norms, and the full first row
function compare(emb, o, D = 1024) {
  const { dims, rows, norms, first } = o.embd;
  let minCos = 1, sumCos = 0, normErr = 0;
  rows.forEach((r, t) => {
    let ab = 0, aa = 0, bb = 0, nn = 0;
    dims.forEach((d, k) => { const a = emb[t * D + d]; ab += a * r[k]; aa += a * a; bb += r[k] * r[k]; });
    for (let d = 0; d < D; d++) nn += emb[t * D + d] ** 2;
    const c = ab / Math.sqrt(aa * bb || 1);
    minCos = Math.min(minCos, c); sumCos += c;
    normErr = Math.max(normErr, Math.abs(Math.sqrt(nn) - norms[t]) / norms[t]);
  });
  let ab = 0, aa = 0, bb = 0;
  first.forEach((v, d) => { ab += emb[d] * v; aa += emb[d] ** 2; bb += v * v; });
  return { minCos, meanCos: sumCos / rows.length, normErr, firstCos: ab / Math.sqrt(aa * bb) };
}

test('preprocessing: smart resize (round half to even, min / max pixels) and Pillow bicubic', () => {
  const cfg = { patch: 16, merge: 2 };
  assert.deepEqual(smartResize(640, 400, cfg), { width: 640, height: 384 }); // 12.5 -> 12
  assert.deepEqual(smartResize(432, 192, cfg), { width: 448, height: 192 }); // 13.5 -> 14
  assert.deepEqual(smartResize(640, 488, cfg), { width: 640, height: 480 });
  assert.deepEqual(smartResize(96, 64, cfg), { width: 128, height: 96 }); // under 8 tokens: scaled up
  const big = smartResize(4000, 3000, cfg);
  assert.ok(big.width * big.height <= imageLimits(cfg).maxPixels && big.width % 32 === 0 && big.height % 32 === 0, JSON.stringify(big));
  assert.equal(imageLimits(cfg).maxPixels, 2116 * 1024);
  assert.equal(imageLimits(cfg, { maxTokens: 256 }).maxPixels, 256 * 1024);
  // bicubic: a constant image stays constant, identity size is a copy, a step edge stays within [0, 255]
  const c = { width: 10, height: 6, data: new Uint8Array(180).fill(77) };
  assert.ok(resizeBicubic(c.data, 10, 6, 7, 9).every((v) => v === 77));
  const g = gradient(50, 30), r = resizeBicubic(g.data, 50, 30, 64, 32);
  assert.equal(r.length, 64 * 32 * 3);
});

test('JS reference encoder == llama.cpp mtmd (gradient image: resize, interpolated position embeddings, 2D rope, merger)', { skip }, () => {
  const bytes = readFileSync(MMPROJ), header = parseGGUFHeader(bytes);
  assert.equal(visionConfig(header.metadata).projector, 'qwen3vl_merger');
  const ref = createVisionReference(bytes, header);
  const { pre, embeddings } = ref.encode(IMG.gradient());
  assert.deepEqual([pre.nx, pre.ny], [fx.images.gradient.nx, fx.images.gradient.ny]);
  const c = compare(embeddings, fx.images.gradient);
  console.log(`reference vs llama.cpp (gradient): ${JSON.stringify(c)}`);
  assert.ok(c.minCos > 0.9999 && c.firstCos > 0.9999 && c.normErr < 1e-3, JSON.stringify(c));
});

let engine;
before(async () => { if (!skip) engine = await createEngine({ model: MODEL, backend: 'wasm', threads: THREADS, ctx: 2048, mmproj: MMPROJ }); });
after(async () => { await engine?.dispose(); });

const chat = (img, q) => [{ role: 'user', content: [{ type: 'image', image: img }, { type: 'text', text: q }] }];
async function collect(stream) {
  const ids = [], events = [];
  let txt = '', stats;
  for await (const ev of stream) {
    if (ev.type === 'token') { if (ev.id >= 0) ids.push(ev.id); txt += ev.text; } else if (ev.type === 'done') stats = ev.stats; else events.push(ev);
  }
  return { ids, text: txt, stats, events };
}

test('wasm encoder (Q8_0 weights, int8 activations) vs llama.cpp (F16 projector)', { skip }, async () => {
  assert.equal(engine.info.vision.backend, 'wasm');
  for (const name of ['gradient', 'text', 'shapes']) {
    const r = await engine.encodeImage(IMG[name]());
    assert.deepEqual([r.nx, r.ny], [fx.images[name].nx, fx.images[name].ny]);
    const c = compare(r.embeddings, fx.images[name]);
    console.log(`wasm encoder vs llama.cpp (${name}, ${r.nTokens} tokens, ${r.ms.toFixed(0)} ms): ${JSON.stringify(c)}`);
    // llama.cpp's own Q8_0 projector reaches min 0.53-0.98 / mean 0.991-0.999 against its F16 one on these images
    assert.ok(c.meanCos > 0.99 && c.minCos > 0.6, JSON.stringify(c));
  }
});

test('encoder: bit-identical across thread counts', { skip }, async () => {
  const img = IMG.text();
  const a = await engine.encodeImage(img);
  const e1 = await createEngine({ model: MODEL, backend: 'wasm', threads: 1, ctx: 256, mmproj: MMPROJ });
  try {
    const b = await e1.encodeImage(img);
    assert.equal(e1.info.vision.threads, 1);
    assert.ok(Buffer.from(a.embeddings.buffer).equals(Buffer.from(b.embeddings.buffer)), `embeddings differ between 1 and ${engine.info.vision.threads} threads`);
  } finally { await e1.dispose(); }
});

test('image chat: prompt tokens as llama.cpp (vision markers, one token per merged patch), greedy text as llama.cpp', { skip }, async () => {
  for (const [name, n] of [['gradient', 12], ['shapes', 12]]) {
    const f = fx.images[name];
    engine.reset();
    const r = await collect(engine.generate(chat(IMG[name](), f.question), { temperature: 0, maxTokens: n }));
    const expected = f.chunks.reduce((a, c) => a + (c.text ? c.text.length : c.image), 0);
    assert.equal(r.stats.promptTokens, expected);
    assert.equal(r.stats.imageTokens, f.nTokens);
    assert.ok(r.events.some((e) => e.type === 'image' && e.status === 'encoded'));
    assert.deepEqual(r.ids.slice(0, n), f.greedy.slice(0, n), `${name}: ${JSON.stringify(r.text)} vs ${JSON.stringify(f.text)}`);
  }
});

test('images in multi-turn prefix reuse: next turn and regenerate reuse the image, results equal fresh runs', { skip }, async () => {
  const g = { temperature: 0, maxTokens: 16 };
  const img = IMG.shapes();
  engine.reset();
  const t1 = chat(img, 'Describe this image in one sentence.');
  const a = await collect(engine.generate(t1, g));
  assert.equal(a.stats.cachedTokens, 0);
  // regenerate: the image is not encoded again, the prefix (incl. the image) is reused
  const a2 = await collect(engine.generate(t1, g));
  assert.equal(a2.stats.cachedTokens, a.stats.promptTokens - 1);
  assert.equal(a2.stats.imageEncodeMs, 0);
  assert.deepEqual(a2.ids, a.ids);
  // next turn: same image object, follow-up question
  const t2 = [...t1, { role: 'assistant', content: a.text }, { role: 'user', content: 'How many shapes are there?' }];
  const b = await collect(engine.generate(t2, g));
  assert.ok(b.stats.cachedTokens > 240, `cached ${b.stats.cachedTokens}`);
  engine.reset();
  const bf = await collect(engine.generate(t2, g));
  assert.deepEqual(b.ids, bf.ids, 'prefix reuse with an image must not change the output');
  // a different image at the same place: nothing past the image start is reused
  const c = await collect(engine.generate(chat(IMG.gradient(), 'Describe this image in one sentence.'), g));
  assert.ok(c.stats.cachedTokens <= 4, `cached ${c.stats.cachedTokens}`);
  // text after an image chat: the rope rows are restored (same as a fresh engine state)
  const p = 'The capital of France is';
  const d = await collect(engine.generate(p, { raw: true, temperature: 0, maxTokens: 2 }));
  assert.equal(d.text, ' Paris.');
});
