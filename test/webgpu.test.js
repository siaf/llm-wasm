// WebGPU backend (src/js/webgpu.js) in the installed Chrome (Playwright channel 'chrome': the bundled
// Chromium has no GPU adapter): logits of every supported quant type vs the pure-JS reference forward
// (f32), batched prefill vs token-by-token, long-context (split attention) decode vs the wasm engine,
// weight buffers split at a small binding limit, the on-device greedy path vs logits + sampler,
// logitsProcessor, backend 'auto', greedy " Paris" (0.6B, 1.7B). Skipped without Chrome, a hardware
// adapter or the model files. Env LLM_WASM_GPU_CHANNEL picks another browser channel (e.g. msedge).
//
// The GPU path is not bit-identical to the wasm path: activations stay f32 (the wasm kernels quantize
// them to int8 per 32 values), the KV cache is f16 (wasm: bf16) and accumulation orders differ. Measured
// against the f32 reference it is the closer of the two: top-5 |delta| <= 0.01 at positions 0-9 for every
// quant type (wasm: ~0.2, and ~2.7 at position 0); asserted < 0.05.
import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { existsSync, readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { acquireHeavyLock } from './heavy-lock.mjs';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const model = (name) => join(root, 'models', name);
const fixture = (quant) => JSON.parse(readFileSync(join(root, 'test', 'fixtures', quant === 'Q8_0' ? 'reference-logits.json' : `reference-logits-${quant}.json`), 'utf8'));
let skip = false, server, browser, base;

before(async () => {
  try {
    const { chromium } = await import('playwright');
    browser = await chromium.launch({ channel: process.env.LLM_WASM_GPU_CHANNEL || 'chrome' });
  } catch (e) {
    skip = `installed Chrome unavailable: ${e.message.split('\n')[0]}`;
    return;
  }
  const port = await new Promise((resolve) => {
    const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => resolve(p)); });
  });
  server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((resolve, reject) => {
    server.stdout.on('data', (d) => { if (String(d).includes('http://')) resolve(); });
    server.on('exit', (c) => reject(new Error(`server exited ${c}`)));
  });
  base = `http://localhost:${port}`;
  const page = await openPage();
  const a = await page.evaluate(() => window.adapter());
  await page.close();
  if (!a || a.isFallbackAdapter) skip = `no hardware WebGPU adapter (${JSON.stringify(a)})`;
  else console.log(`WebGPU adapter: ${a.vendor} ${a.architecture}`);
});
after(async () => {
  await browser?.close();
  server?.kill();
});

async function openPage(file) {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error('[page error]', e.message));
  await page.goto(`${base}/test/fixtures/webgpu.html`);
  await page.waitForFunction(() => window.ready === true);
  if (file) await page.setInputFiles('#file', file);
  return page;
}

/** Compare per-position GPU logits with a reference fixture (pure-JS f32 forward). */
function checkFixture(fx, got, { tol, tol0 }) {
  let worst = 0;
  for (const p of fx.positions) {
    const g = got[p.pos], ref = new Map(p.top5.map((e) => [e.id, e.logit]));
    const gap = (id) => p.top5[0].logit - (ref.get(id) ?? -Infinity);
    const am = g.top[0][0];
    if (am !== p.argmax) assert.ok(gap(am) < 0.25, `argmax at pos ${p.pos}: ${am} (reference ${p.argmax}, gap ${gap(am)})`);
    const d = Math.max(...p.top5.map((e, i) => Math.abs(g.at[i] - e.logit)));
    assert.ok(d < (p.pos === 0 ? tol0 : tol), `top-5 logit delta ${d} at pos ${p.pos}`);
    if (p.pos > 0) worst = Math.max(worst, d);
    assert.ok(g.top.filter(([id]) => ref.has(id)).length >= 4, `top-5 ids at pos ${p.pos}: ${g.top.map((x) => x[0])}`);
  }
  return worst;
}

const QUANTS = [
  { quant: 'Q8_0', file: 'Qwen3-0.6B-Q8_0.gguf', weights: ['q8_0'] },
  { quant: 'Q4_K_M', file: 'Qwen3-0.6B-Q4_K_M.gguf', weights: ['q4_k', 'q6_k'] },
  { quant: 'Q4_0', file: 'Qwen3-0.6B-Q4_0.gguf', weights: ['q4_0', 'q4_1', 'q6_k'] },
  { quant: 'Q6_K', file: 'Qwen3-0.6B-Q6_K.gguf', weights: ['q6_k'] },
  // greedy: llama.cpp b13041 Vulkan (f16 / f32 activations, as here), the raw prompt 'The capital of France is'
  { quant: 'Q2_K', file: 'Qwen3-0.6B-Q2_K.gguf', weights: ['q2_k', 'q3_k', 'q6_k'], greedy: ' the city of Paris. The city of Paris is the city of Paris.' },
  { quant: 'Q3_K_M', file: 'Qwen3-0.6B-Q3_K_M.gguf', weights: ['q3_k', 'q4_k', 'q5_k', 'q6_k'], greedy: ' located in the city of Paris. The capital of France is located' },
  { quant: 'IQ4_NL', file: 'Qwen3-0.6B-IQ4_NL.gguf', weights: ['iq4_nl', 'q6_k'] },
  { quant: 'UD-Q4_K_XL', file: 'Qwen3-0.6B-UD-Q4_K_XL.gguf', weights: ['iq4_xs', 'q4_k', 'q5_k', 'q6_k'] },
];

for (const { quant, file, weights, greedy } of QUANTS) {
  const missing = existsSync(model(file)) ? false : `models/${file} not downloaded`;
  describe(`WebGPU Qwen3-0.6B-${quant}`, { skip: missing }, () => {
    let page, info;
    const fx = fixture(quant);
    const ids = fx.positions.map((p) => p.top5.map((e) => e.id));
    before(async () => {
      if (skip) return;
      page = await openPage(model(file));
      info = await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 1024 }));
      assert.equal(info.backend, 'webgpu');
      assert.deepEqual([...info.gpu.kernels.weights].sort(), [...weights].sort());
      console.log(`${quant}: loaded in ${info.loadMs.toFixed(0)} ms (autotune ${info.gpu.timings.tuneMs?.toFixed(0)} ms: matvec ${JSON.stringify(info.gpu.tuning?.matvec)}, matmul ${JSON.stringify(info.gpu.tuning?.matmul)}), ${info.gpu.chunks} weight buffers, ${(info.weightBytes / 2 ** 20).toFixed(0)} MiB weights`);
    });
    after(async () => { await page?.evaluate(() => window.unload('gpu')); await page?.close(); });

    test('logits match the JS reference forward; batched prefill matches token-by-token', { timeout: 120e3 }, async (t) => {
      if (skip) return t.skip(skip);
      const got = await page.evaluate(([tok, at]) => window.seq('gpu', tok, at), [fx.tokens, ids]);
      const worst = checkFixture(fx, got, { tol: 0.05, tol0: 0.05 });
      const last = fx.positions.at(-1);
      const pf = await page.evaluate(([tok, at]) => window.prefill('gpu', tok, at), [fx.tokens.slice(0, last.pos + 1), ids[last.pos]]);
      const dp = Math.max(...pf.at.map((v, i) => Math.abs(v - got[last.pos].at[i])));
      const dr = Math.max(...pf.at.map((v, i) => Math.abs(v - last.top5[i].logit)));
      // prefill matmuls with f16 tiles (autotuned where 'shader-f16' wins) round activations and weights
      // to f16: ~0.02 logit noise vs the f32 decode path; int8 tiles (dot4I8Packed) quantize activations
      // per 32 values like the wasm kernels: ~0.1-0.2; with f32 tiles only the summation order differs
      const mm = info.gpu.tuning?.matmul ?? {}, tol = mm.i8 ? 0.35 : mm.f16 ? 0.1 : 0.02, tile = mm.i8 ? 'int8' : mm.f16 ? 'f16' : 'f32';
      const gap = last.top5[0].logit - (last.top5.find((e) => e.id === pf.top[0][0])?.logit ?? -Infinity);
      assert.ok(pf.top[0][0] === got[last.pos].top[0][0] || gap < 0.25, `prefill argmax ${pf.top[0][0]} (reference gap ${gap})`);
      assert.ok(dp < tol, `prefill vs token-by-token: top-5 delta ${dp} (${tile} tiles)`);
      assert.ok(dr < Math.max(tol, 0.05), `prefill vs reference: top-5 delta ${dr}`);
      const d0 = Math.max(...fx.positions[0].top5.map((e, i) => Math.abs(got[0].at[i] - e.logit)));
      console.log(`${quant}: max |delta| top-5 logits vs reference, pos 1..9: ${worst.toFixed(3)} (pos 0: ${d0.toFixed(3)}); prefill (${tile} tiles) vs sequential ${dp.toFixed(3)}, vs reference ${dr.toFixed(3)}`);
    });

    test(greedy ? 'greedy text = llama.cpp' : 'greedy " Paris"', { timeout: 60e3 }, async (t) => {
      if (skip) return t.skip(skip);
      const r = await page.evaluate((n) => window.gen('gpu', 'The capital of France is', { raw: true, temperature: 0, maxTokens: n, ignoreEos: true }), greedy ? 16 : 8);
      if (greedy) assert.ok(r.text.startsWith(greedy), JSON.stringify(r.text));
      else assert.match(r.text, /^ Paris/);
    });
  });
}

// gpu.pleTable (Qwen4): the PLE n-gram rows hashed + gathered on the GPU must equal the CPU reader (src/js/ple.js: gguf.js
// pleRows + IQ4_NL dequantization) exactly - EOS cuts, image tokens, positions 0 / 1, predecessors from this step's
// tokens and from earlier steps (HIST), 64-bit hashes, a table split over 6 buffers (as under D3D12's 2 GiB binding
// limit). No model needed.
test('pleGather (PLE rows on the GPU) = the CPU PLE reader', { timeout: 60e3 }, async (t) => {
  if (skip) return t.skip(skip);
  const page = await openPage();
  try {
    const r = await page.evaluate(async () => {
      const { pleGather } = await import('/src/js/webgpu-ple.js'), { createPleReader } = await import('/src/js/ple.js');
      const H = 16, HD = 128, VOC = 31, rb = 72, nRows = H * VOC, rpc = 96, nCh = Math.ceil(nRows / rpc), EOS = 7, IMG = 9;
      const P = { layer: 0, nGram: 3, perGram: 8, heads: H, headDim: HD, conv: 4, eos: EOS, image: IMG,
        mult: [0x9e3779b97f4a7c15n, 0xc2b2ae3d27d4eb4fn, 0xffffffff00000001n],
        offsets: Array.from({ length: H }, (_, h) => BigInt(h * VOC)), vocabs: Array(H).fill(BigInt(VOC)) };
      const table = new Uint8Array(nRows * rb);
      let seed = 1;
      const rnd = () => (seed = (seed * 1103515245 + 12345) >>> 0) >>> 24;
      for (let r = 0; r < nRows; r++) for (let b = 0; b < 4; b++) {
        const o = r * rb + b * 18;
        table[o] = rnd(); table[o + 1] = 0x30 + (rnd() & 7) | (rnd() & 0x80); // finite f16 scales of either sign
        for (let j = 0; j < 16; j++) table[o + 2 + j] = rnd();
      }
      const base = 64, file = new Uint8Array(base + table.length);
      file.set(table, base);
      const header = { tensorMap: new Map([['per_layer_token_embd.weight', { type: 20, offset: base }]]) };
      const cpu = createPleReader({ size: file.length, async readInto(o, d) { d.set(file.subarray(o, o + d.length)); } }, header, { ple: P }, 64);
      const ad = await navigator.gpu.requestAdapter(), dev = await ad.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: Math.min(ad.limits.maxStorageBuffersPerShaderStage, 10) } });
      if (dev.limits.maxStorageBuffersPerShaderStage < nCh + 3) return { skip: `${dev.limits.maxStorageBuffersPerShaderStage} storage buffers per stage` };
      const B = GPUBufferUsage, mk = (size, u) => dev.createBuffer({ size: Math.max(16, size), usage: u });
      const chunks = Array.from({ length: nCh }, (_, c) => { const n = Math.min(nRows, (c + 1) * rpc) - c * rpc, b = mk(n * rb, B.STORAGE | B.COPY_DST); dev.queue.writeBuffer(b, 0, table, c * rpc * rb, n * rb); return b; });
      const TOK = mk(64, B.STORAGE | B.COPY_DST), HIST = mk(64 * 4, B.STORAGE), STEP = mk(48, B.UNIFORM | B.COPY_DST);
      const PE = mk(8 * H * HD * 4, B.STORAGE | B.COPY_SRC), RB = mk(8 * H * HD * 4, B.MAP_READ | B.COPY_DST);
      const pipe = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: dev.createShaderModule({ code: pleGather(P, rpc, nCh) }), entryPoint: 'main' } });
      const bgr = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [TOK, HIST, PE, STEP, ...chunks].map((b, i) => ({ binding: i + 1, resource: { buffer: b } })) });
      // steps: [pos0, tokens] (image tokens < 0; EOS = 7 cuts the n-gram context)
      const steps = [[0, [5, 123456, EOS, 42, -3]], [5, [77]], [6, [EOS]], [7, [1, 2, -1]], [10, [300000, 31, 31, 999]], [14, [4]]];
      let worst = 0, n = 0;
      for (const [pos0, toks] of steps) {
        dev.queue.writeBuffer(TOK, 0, Int32Array.from(toks));
        dev.queue.writeBuffer(STEP, 0, Uint32Array.of(pos0, toks.length, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
        const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bgr); pass.dispatchWorkgroups(1, toks.length, 1); pass.end();
        enc.copyBufferToBuffer(PE, 0, RB, 0, toks.length * H * HD * 4);
        dev.queue.submit([enc.finish()]);
        await RB.mapAsync(GPUMapMode.READ);
        const got = new Float32Array(RB.getMappedRange(0, toks.length * H * HD * 4).slice(0));
        RB.unmap();
        const want = await cpu.embed(toks, pos0);
        for (let i = 0; i < want.length; i++) { if (!Object.is(got[i], want[i])) worst++; n++; }
      }
      dev.destroy();
      return { mismatches: worst, values: n, chunks: nCh };
    });
    if (r.skip) return t.skip(r.skip);
    assert.equal(r.chunks, 6);
    assert.equal(r.mismatches, 0, `${r.mismatches} of ${r.values} PLE values differ`);
  } finally { await page.close(); }
});

describe('WebGPU engine (Qwen3-0.6B-Q8_0)', { skip: existsSync(model('Qwen3-0.6B-Q8_0.gguf')) ? false : 'model not downloaded' }, () => {
  let page;
  before(async () => {
    if (skip) return;
    page = await openPage(model('Qwen3-0.6B-Q8_0.gguf'));
  });
  after(async () => { await page?.close(); });

  test('backend auto picks WebGPU and reports the adapter; the kernel autotune is cached', { timeout: 90e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const info = await page.evaluate(() => window.load('auto', { ctx: 512 }));
    await page.evaluate(() => window.unload('auto'));
    const again = await page.evaluate(() => window.load('auto', { ctx: 512 }));
    await page.evaluate(() => window.unload('auto'));
    assert.equal(info.gpu.tuning.cached, false);
    assert.ok(info.gpu.tuning.candidates.matvec.length >= 3 && info.gpu.tuning.candidates.matmul.length >= 3);
    assert.equal(again.gpu.tuning.cached, true);
    assert.deepEqual([again.gpu.tuning.matvec, again.gpu.tuning.matmul], [info.gpu.tuning.matvec, info.gpu.tuning.matmul]);
    assert.equal(info.backend, 'webgpu');
    assert.ok(info.gpu.adapter.vendor || info.gpu.adapter.architecture, 'adapter info');
    assert.equal(info.memoryBytes, 0, 'no wasm memory on the GPU path');
    assert.ok(info.gpu.timings.selfTestMs >= 0);
  });

  test('gpuProfile around greedy decoding works (no speculative submit while profiling)', { timeout: 90e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const r = await page.evaluate(async () => {
      await window.load('prof', { backend: 'webgpu', ctx: 256, gpu: { tune: false } });
      const e = window.engines.prof;
      let text = '';
      const prof = await e.raw.gpuProfile(async () => {
        for await (const ev of e.generate('The capital of France is', { raw: true, temperature: 0, maxTokens: 6 })) if (ev.type === 'token') text += ev.text;
      });
      await window.unload('prof');
      return { text, kernels: Object.keys(prof ?? {}).length };
    });
    assert.match(r.text, /^ Paris/);
    assert.ok(r.kernels > 0, 'profile has per-kernel timings');
  });

  test('weights split across buffers at a 16 MiB binding limit give identical logits', { timeout: 120e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const toks = [785, 6722, 315, 9625, 374];
    await page.evaluate(() => window.load('a', { backend: 'webgpu', ctx: 256, gpu: { tune: false } }));
    const a = await page.evaluate((tk) => window.seq('a', tk), toks);
    await page.evaluate(() => window.unload('a'));
    const info = await page.evaluate(() => window.load('b', { backend: 'webgpu', ctx: 256, gpu: { maxBinding: 16 << 20, tune: false } }));
    const b = await page.evaluate((tk) => window.seq('b', tk), toks);
    await page.evaluate(() => window.unload('b'));
    assert.ok(info.gpu.chunks > 141, `chunks ${info.gpu.chunks}`);
    assert.deepEqual(b, a);
  });

  test('long context (split-K decode attention) and greedy paths agree with the wasm engine', { timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 2048 }));
    await page.evaluate(() => window.load('cpu', { backend: 'wasm', ctx: 2048 }));
    const text = readFileSync(join(root, 'bench', 'ppl', 'alice-ch1-2.txt'), 'utf8').slice(0, 4000);
    const prompt = await page.evaluate((s) => window.encode('gpu', s), text);
    const opts = { temperature: 0, maxTokens: 24, ignoreEos: true };
    // on-device argmax + speculative steps vs CPU argmax over read-back logits (a no-op processor forces it)
    const g1 = await page.evaluate(([p, o]) => window.gen('gpu', p, o), [prompt, opts]);
    const g2 = await page.evaluate(([p, o]) => window.gen('gpu', p, o, 'noop'), [prompt, opts]);
    const c = await page.evaluate(([p, o]) => window.gen('cpu', p, o), [prompt, opts]);
    assert.ok(prompt.length > 800, `prompt ${prompt.length} tokens`);
    assert.deepEqual(g1.ids, g2.ids, 'on-device greedy == read-back logits + sampler');
    assert.equal(g2.calls, 24, 'logitsProcessor called per token');
    let same = 0;
    while (same < g1.ids.length && g1.ids[same] === c.ids[same]) same++;
    console.log(`long context: ${prompt.length}-token prompt, GPU and wasm greedy agree for ${same}/24 tokens; GPU prefill ${g1.stats.prefillTokS.toFixed(0)} tok/s, decode ${g1.stats.decodeTokS.toFixed(1)} tok/s`);
    assert.ok(same >= 8, `GPU vs wasm greedy diverge at token ${same}`);
    // banned token never appears
    const b = await page.evaluate(([p, o]) => window.gen('gpu', p, o, 'ban'), [prompt, opts]);
    assert.ok(!b.ids.includes(12095));
    await page.evaluate(() => window.unload('gpu'));
    await page.evaluate(() => window.unload('cpu'));
  });
});

// ggml-org's Qwen3.5 conversion: merged attn_qkv_gate / ssm_beta_alpha matrices + an MTP block (skipped)
for (const file of ['Qwen3-1.7B-Q8_0.gguf', 'Qwen3-1.7B-Q4_K_M.gguf', 'ggml-org-Qwen3.5-0.8B-Q8_0.gguf']) {
  test(`WebGPU ${file}: greedy " Paris"`, { skip: existsSync(model(file)) ? false : `models/${file} not downloaded`, timeout: 180e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const page = await openPage(model(file));
    try {
      await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 512 }));
      const r = await page.evaluate(() => window.gen('gpu', 'The capital of France is', { raw: true, temperature: 0, maxTokens: 8 }));
      assert.match(r.text, /^ Paris/);
      await page.evaluate(() => window.unload('gpu'));
    } finally { await page.close(); }
  });
}

// ------------------------------------------------------------------ Qwen3.5 (Gated DeltaNet + gated attention)
const fixture35 = (quant) => JSON.parse(readFileSync(join(root, 'test', 'fixtures', `reference-logits-qwen35-${quant}.json`), 'utf8'));
const Q35 = [
  { quant: 'Q8_0', file: 'Qwen3.5-0.8B-Q8_0.gguf', weights: ['q8_0'], greedy: ' Paris.\nThe capital of France is Paris.' },
  { quant: 'Q4_K_M', file: 'Qwen3.5-0.8B-Q4_K_M.gguf', weights: ['q4_k', 'q5_k', 'q6_k', 'q8_0'], greedy: ' the capital of the country.\nThe capital' },
  { quant: 'Q3_K_M', file: 'Qwen3.5-0.8B-Q3_K_M.gguf', weights: ['q3_k', 'q4_k', 'q5_k', 'q6_k', 'q8_0'], greedy: ' the capital of the United States.\nThe' },
  { quant: 'IQ4_NL', file: 'Qwen3.5-0.8B-IQ4_NL.gguf', weights: ['iq4_nl', 'q5_k', 'q6_k', 'q8_0'], greedy: ' Paris.\nThe capital of France is Paris.' },
  { quant: 'IQ4_XS', file: 'Qwen3.5-0.8B-IQ4_XS.gguf', weights: ['iq4_xs', 'q5_k', 'q6_k', 'q8_0'], greedy: ' Paris.\nThe capital of France is Paris.' },
  // F16 ssm_alpha / ssm_beta: the GPU's f32 weight kind
  { quant: 'UD-Q4_K_XL', file: 'Qwen3.5-0.8B-UD-Q4_K_XL.gguf', weights: ['iq4_xs', 'q4_k', 'q5_k', 'q6_k', 'q8_0', 'f32'], greedy: ' Paris.\nThe capital of France is Paris.' },
];
for (const { quant, file, weights, greedy } of Q35) {
  const missing = existsSync(model(file)) ? false : `models/${file} not downloaded`;
  describe(`WebGPU Qwen3.5-0.8B-${quant}`, { skip: missing }, () => {
    let page, info;
    const fx = fixture35(quant);
    const ids = fx.positions.map((p) => p.top5.map((e) => e.id));
    before(async () => {
      if (skip) return;
      page = await openPage(model(file));
      info = await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 2048 }));
      assert.equal(info.backend, 'webgpu');
      assert.deepEqual([...info.gpu.kernels.weights].sort(), [...weights].sort());
      assert.equal(info.stateBytes, info.gpu.stateBytes);
      console.log(`Qwen3.5 ${quant}: loaded in ${info.loadMs.toFixed(0)} ms, ${(info.weightBytes / 2 ** 20).toFixed(0)} MiB weights, KV ${(info.kvBytes / 2 ** 20).toFixed(1)} MiB, state ${(info.stateBytes / 2 ** 20).toFixed(1)} MiB x 2 slots`);
    });
    after(async () => { await page?.evaluate(() => window.unload('gpu')); await page?.close(); });

    test('logits match the JS reference forward; batched prefill matches token-by-token; greedy as llama.cpp', { timeout: 120e3 }, async (t) => {
      if (skip) return t.skip(skip);
      const got = await page.evaluate(([tok, at]) => window.seq('gpu', tok, at), [fx.tokens, ids]);
      const worst = checkFixture(fx, got, { tol: 0.05, tol0: 0.05 });
      const last = fx.positions.at(-1);
      const pf = await page.evaluate(([tok, at]) => window.prefill('gpu', tok, at), [fx.tokens.slice(0, last.pos + 1), ids[last.pos]]);
      const dp = Math.max(...pf.at.map((v, i) => Math.abs(v - got[last.pos].at[i])));
      const mm = info.gpu.tuning?.matmul ?? {}, tol = mm.i8 ? 0.35 : mm.f16 ? 0.1 : 0.02;
      assert.ok(dp < tol, `prefill vs token-by-token: top-5 delta ${dp}`);
      console.log(`Qwen3.5 ${quant}: max |delta| top-5 logits vs reference: ${worst.toFixed(4)}; prefill vs sequential ${dp.toFixed(3)}`);
      const r = await page.evaluate(() => window.gen('gpu', 'The capital of France is', { raw: true, temperature: 0, maxTokens: 10, ignoreEos: true }));
      assert.ok(r.text.startsWith(greedy), JSON.stringify(r.text));
    });

    test('chat: recurrent-state checkpoints with speculative greedy decoding (regenerate, next turn, edit)', { timeout: 120e3 }, async (t) => {
      if (skip) return t.skip(skip);
      const r = await page.evaluate(async () => {
        const e = window.engines.gpu;
        const run = async (input) => {
          const ids = [];
          let stats;
          for await (const ev of e.generate(input, { temperature: 0, maxTokens: 20 })) { if (ev.type === 'token') { if (ev.id >= 0) ids.push(ev.id); } else stats = ev.stats; }
          return { ids, stats };
        };
        const fresh = async (input) => { e.reset(); return run(input); };
        const m1 = [{ role: 'user', content: 'What is the capital of France?' }];
        e.reset();
        const a = await run(m1), a2 = await run(m1);
        const text = e.tokenizer.decode(a.ids);
        const m2 = [...m1, { role: 'assistant', content: text }, { role: 'user', content: 'And of Germany?' }];
        const m2e = [...m1, { role: 'assistant', content: text }, { role: 'user', content: 'And of Italy?' }];
        const b = await run(m2), c = await run(m2e);
        return { a, a2, b, c, bf: await fresh(m2), cf: await fresh(m2e) };
      });
      assert.deepEqual(r.a2.ids, r.a.ids, 'regenerate');
      assert.equal(r.a2.stats.cachedTokens, r.a.stats.promptTokens - 1);
      assert.deepEqual(r.b.ids, r.bf.ids, 'next turn == fresh');
      assert.ok(r.b.stats.cachedTokens > 0);
      assert.deepEqual(r.c.ids, r.cf.ids, 'edited message == fresh');
      assert.ok(r.c.stats.cachedTokens > 0);
    });
  });
}

// multi-step greedy decode (decodeSteps: 8 forwards per readback, the map poller on) against token by token: the same
// ids, also when a stop token lands inside a batch (forwards ran past it; Qwen3.5's recurrent state is rewound) and the
// next turn continues from the live state
for (const file of ['Qwen3-0.6B-Q8_0.gguf', 'Qwen3.5-0.8B-Q8_0.gguf']) {
  test(`WebGPU ${file}: multi-step greedy decode == token by token (stop inside a batch, next turn)`, { skip: existsSync(model(file)) ? false : 'model not downloaded', timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const page = await openPage(model(file));
    try {
      const one = await page.evaluate(() => window.load('one', { backend: 'webgpu', ctx: 1024, gpu: { steps: 1, mapPoll: false } }));
      const multi = await page.evaluate(() => window.load('multi', { backend: 'webgpu', ctx: 1024, gpu: { steps: 8, mapPoll: true } }));
      assert.match(multi.gpu.kernels.greedy, /8 steps per readback/);
      assert.match(one.gpu.kernels.greedy, /speculative next step/);
      const r = await page.evaluate(async () => {
        const run = async (name, input, opts, reset) => {
          const e = window.engines[name];
          if (reset) e.reset();
          const ids = [];
          let stats;
          for await (const ev of e.generate(input, { temperature: 0, raw: true, ...opts })) { if (ev.type === 'token' && ev.id >= 0) ids.push(ev.id); else if (ev.type === 'done') stats = ev.stats; }
          return { ids, stats };
        };
        const tok = window.engines.one.tokenizer;
        const P = tok.encode('The three primary colors are');
        const full = await run('one', P, { maxTokens: 40, ignoreEos: true }, true);
        const m40 = await run('multi', P, { maxTokens: 40, ignoreEos: true }, true);
        // a stop at generated token 3 = the batch's third id: 5 forwards past it
        let k = 3;
        while (full.ids.slice(0, k).includes(full.ids[k])) k++;
        const stop = { maxTokens: 40, stopTokens: [full.ids[k]] };
        const out = {};
        for (const name of ['one', 'multi']) {
          const a = await run(name, P, stop, true);
          const P2 = [...P, ...a.ids, ...tok.encode(' Mixing them gives')];
          const b = await run(name, P2, { maxTokens: 24, ignoreEos: true }, false);
          out[name] = { a: a.ids, b: b.ids, stop: a.stats.stopReason, cached: b.stats.cachedTokens };
        }
        return { k, full: full.ids, m40: m40.ids, out };
      });
      assert.deepEqual(r.m40, r.full, '40 greedy tokens: 8 per readback == 1 per readback');
      assert.deepEqual(r.out.multi.a, r.full.slice(0, r.k));
      assert.deepEqual(r.out.one.a, r.full.slice(0, r.k));
      assert.equal(r.out.multi.stop, 'eos');
      assert.equal(r.out.multi.cached, r.out.one.cached, 'the next turn reuses the same prefix');
      assert.deepEqual(r.out.multi.b, r.out.one.b, 'next turn after a stop inside a batch');
    } finally { await page.close(); }
  });
}

for (const file of ['Qwen3-0.6B-Q8_0.gguf', 'Qwen3.5-0.8B-Q8_0.gguf']) {
  test(`WebGPU ${file}: constrained tool calls - masked argmax on the GPU and forced tokens == the JS path (logits read back)`, { skip: existsSync(model(file)) ? false : 'model not downloaded', timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const page = await openPage(model(file));
    try {
      await page.evaluate(() => window.load('g', { backend: 'webgpu', ctx: 1024 }));
      await page.evaluate(() => window.load('m', { backend: 'webgpu', ctx: 1024, gpu: { steps: 8, mapPoll: true } }));
      const r = await page.evaluate(async () => {
        const BID = { type: 'string' };
        const tools = [
          { name: 'click', description: 'Click an element.', parameters: { type: 'object', properties: { bid: BID }, required: ['bid'] } },
          { name: 'fill', description: 'Type into a text field.', parameters: { type: 'object', properties: { bid: BID, value: { type: 'string' } }, required: ['bid', 'value'] } },
        ];
        const page = "[12] button 'submit'\n[16] textbox ''\n[18] button 'cancel'";
        const e = window.engines.g, tok = e.tokenizer;
        const { formatChat, toolSchema } = await import('../../src/js/tools-template.js');
        const { templateFor } = await import('../../src/js/chat-template.js');
        const template = templateFor(e.info.config), close = tok.tokenToId('</tool_call>');
        const out = [];
        for (const [goal, choice] of [['Click on the "cancel" button.', 'required'], ['Enter "Myron" into the text field.', 'required'], ['Say in one sentence what you will do, then call the function: click "submit".', 'auto']]) {
          const P = tok.encode(formatChat([{ role: 'user', content: goal + '\n' + page }], { tools: tools.map(toolSchema), enableThinking: false, template }));
          const o = { temperature: 0, maxTokens: 48, stopTokens: [close] }, run = (name, mode) => window.genTool(name, P, tools, o, { toolChoice: choice, ...mode });
          out.push({ goal, choice, js: await run('g', { maskOnDevice: false, forced: false }), dev: await run('g', { forced: false }), step: await run('g', { forced: 'step' }),
            batch: await run('g', { forced: 'batch' }), multi: await run('m', { forced: 'step' }) });
        }
        // the mask is cleared after a constrained call: plain greedy as before
        const plain = async (name) => { const ids = []; for await (const ev of window.engines[name].generate(tok.encode('The capital of France is'), { temperature: 0, raw: true, maxTokens: 6, ignoreEos: true })) if (ev.type === 'token') ids.push(ev.id); return ids; };
        window.engines.g.reset();
        return { out, plainAfter: await plain('g'), plainFresh: await (async () => { await window.load('f', { backend: 'webgpu', ctx: 1024 }); return plain('f'); })() };
      });
      for (const c of r.out) {
        if (c.choice === 'required') assert.ok(c.js.text.startsWith('<tool_call>'), c.js.text);
        assert.deepEqual(c.dev.ids, c.js.ids, `masked GPU argmax: ${c.goal}`);
        assert.deepEqual(c.step.ids, c.js.ids, `+ forced step: ${c.goal}`);
        assert.deepEqual(c.multi.ids, c.js.ids, `multi-step backend: ${c.goal}`);
        if (c.choice === 'required') assert.ok(c.step.stats.forcedTokens >= 1);
        if (JSON.stringify(c.batch.ids) !== JSON.stringify(c.js.ids)) console.log(`forced batch differs (${c.goal}): ${c.batch.text} vs ${c.js.text}`);
      }
      assert.deepEqual(r.plainAfter, r.plainFresh, 'greedy after a constrained call');
    } finally { await page.close(); }
  });
}

for (const file of ['Qwen3-0.6B-Q8_0.gguf', 'Qwen3.5-0.8B-Q8_0.gguf']) {
  test(`WebGPU ${file}: sessions - parked in GPU buffers or host memory, interleaved and preempted runs == alone`, { skip: existsSync(model(file)) ? false : 'model not downloaded', timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const page = await openPage(model(file));
    try {
      await page.evaluate(() => window.load('g', { backend: 'webgpu', ctx: 1024 }));
      const r = await page.evaluate(async () => {
        const e = window.engines.g, G = { temperature: 0, maxTokens: 12 };
        const sys = { role: 'system', content: 'You are a concise assistant.' };
        const A1 = [sys, { role: 'user', content: 'Name three colors of the rainbow.' }], B1 = [sys, { role: 'user', content: 'Capital of Italy, one word?' }];
        const col = async (st, on) => { const ids = []; let text = '', stats; for await (const ev of st) { if (ev.type === 'token') { ids.push(ev.id); text += ev.text; await on?.(ids.length); } else if (ev.type === 'done') stats = ev.stats; } return { ids, text, stats }; };
        const t2 = (r) => [...A1, { role: 'assistant', content: r.text }, { role: 'user', content: 'And one more?' }];
        e.reset();
        const ref1 = await col(e.generate(A1, G)), ref2 = await col(e.generate(t2(ref1), G));
        const refLong = await (async () => { e.reset(); return col(e.generate(A1, { ...G, maxTokens: 24 })); })();
        const out = {};
        for (const host of [false, true]) {
          e.raw.setSessions({ host, maxBytes: 2 ** 30 });
          const a = await e.session(), b = await e.session({ priority: 1 });
          const a1 = await col(a.generate(A1, G));
          await col(b.generate(B1, G));
          const a2 = await col(a.generate(t2(a1), G));
          let hi = null;
          const c = await e.session();
          const pre = await col(c.generate(A1, { ...G, maxTokens: 24 }), (n) => { if (n === 5) hi = col(b.generate(B1, G)); });
          await hi;
          out[host ? 'host' : 'gpu'] = { a1: a1.ids, a2: a2.ids, cached: a2.stats.cachedTokens, pre: pre.ids, preempted: e.sessions.preemptions };
          a.close(); b.close(); c.close();
        }
        return { ref1: ref1.ids, ref2: ref2.ids, refCached: ref2.stats.cachedTokens, refLong: refLong.ids, out };
      });
      for (const [k, o] of Object.entries(r.out)) {
        assert.deepEqual(o.a1, r.ref1, k);
        assert.deepEqual(o.a2, r.ref2, `${k}: turn 2 after another conversation`);
        assert.equal(o.cached, r.refCached, `${k}: restored prefix`);
        assert.deepEqual(o.pre, r.refLong, `${k}: preempted + resumed`);
        assert.ok(o.preempted >= 1);
      }
    } finally { await page.close(); }
  });
}

describe('WebGPU Qwen3.5-0.8B-Q8_0 vs the wasm engine', { skip: existsSync(model('Qwen3.5-0.8B-Q8_0.gguf')) ? false : 'model not downloaded' }, () => {
  test('long prompt: GPU and wasm greedy agree; on-device argmax == read-back logits', { timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const page = await openPage(model('Qwen3.5-0.8B-Q8_0.gguf'));
    try {
      await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 2048 }));
      await page.evaluate(() => window.load('cpu', { backend: 'wasm', ctx: 2048 }));
      const text = readFileSync(join(root, 'bench', 'ppl', 'alice-ch1-2.txt'), 'utf8').slice(0, 4000);
      const prompt = await page.evaluate((s) => window.encode('gpu', s), text);
      const opts = { temperature: 0, maxTokens: 24, ignoreEos: true };
      const g1 = await page.evaluate(([p, o]) => window.gen('gpu', p, o), [prompt, opts]);
      const g2 = await page.evaluate(([p, o]) => window.gen('gpu', p, o, 'noop'), [prompt, opts]);
      const c = await page.evaluate(([p, o]) => window.gen('cpu', p, o), [prompt, opts]);
      assert.deepEqual(g1.ids, g2.ids, 'on-device greedy == read-back logits + sampler');
      let same = 0;
      while (same < g1.ids.length && g1.ids[same] === c.ids[same]) same++;
      console.log(`Qwen3.5 long context: ${prompt.length}-token prompt, GPU and wasm greedy agree for ${same}/24 tokens; GPU prefill ${g1.stats.prefillTokS.toFixed(0)} tok/s, decode ${g1.stats.decodeTokS.toFixed(1)} tok/s`);
      assert.ok(same >= 8, `GPU vs wasm greedy diverge at token ${same}`);
      await page.evaluate(() => window.unload('gpu'));
      await page.evaluate(() => window.unload('cpu'));
    } finally { await page.close(); }
  });
});

// ------------------------------------------------------------------ vision (Qwen3.5-0.8B + mmproj): WebGPU and the browser wasm path
const fxv = JSON.parse(readFileSync(join(root, 'test', 'fixtures', 'vision-oracle.json'), 'utf8'));
const MMPROJ = model('Qwen3.5-0.8B-mmproj-F16.gguf');
describe('vision (Qwen3.5-0.8B + mmproj) in the browser vs llama.cpp', { skip: existsSync(model('Qwen3.5-0.8B-Q8_0.gguf')) && existsSync(MMPROJ) ? false : 'model / mmproj not downloaded' }, () => {
  const raw = (im) => ({ width: im.width, height: im.height, data: Array.from(im.data) });
  const digest = (emb, o, D = 1024) => {
    let minCos = 1, sum = 0;
    o.rows.forEach((row, t) => {
      let ab = 0, aa = 0, bb = 0;
      o.dims.forEach((d, k) => { ab += emb[t * D + d] * row[k]; aa += emb[t * D + d] ** 2; bb += row[k] ** 2; });
      const c = ab / Math.sqrt(aa * bb); minCos = Math.min(minCos, c); sum += c;
    });
    return { minCos, meanCos: sum / o.rows.length };
  };
  for (const backend of ['webgpu', 'wasm']) {
    test(`${backend}: image embeddings, image prompt and greedy text as llama.cpp; image prefix reuse`, { timeout: 300e3 }, async (t) => {
      if (skip) return t.skip(skip);
      const { shapes } = await import('./fixtures/images.js');
      const page = await openPage(model('Qwen3.5-0.8B-Q8_0.gguf'));
      try {
        await page.setInputFiles('#mmproj', MMPROJ);
        await page.setInputFiles('#image', join(root, 'test', 'fixtures', 'newspaper.jpg'));
        await page.evaluate((b) => window.load('e', { backend: b, ctx: 2048 }), backend);
        const vi = await page.evaluate(() => window.loadVision('e'));
        assert.equal(vi.backend, backend);
        const sh = raw(shapes(640, 400)), f = fxv.images.shapes;
        const r = await page.evaluate(([x]) => window.encodeImage('e', x), [sh]);
        assert.deepEqual([r.nx, r.ny], [f.nx, f.ny]);
        const c = digest(r.embeddings, f.embd);
        console.log(`${backend} encoder vs llama.cpp (shapes, ${r.nTokens} tokens, ${r.ms.toFixed(0)} ms): ${JSON.stringify(c)}`);
        assert.ok(c.meanCos > (backend === 'webgpu' ? 0.9999 : 0.999) && c.minCos > (backend === 'webgpu' ? 0.999 : 0.99), JSON.stringify(c));
        // newspaper photo (JPEG decoded by the browser, as the oracle's input)
        const np = fxv.images.newspaper;
        const g = await page.evaluate(([q]) => window.genImage('e', 'file', q, { temperature: 0, maxTokens: 8 }), [np.question]);
        assert.equal(g.stats.promptTokens, np.chunks.reduce((a, x) => a + (x.text ? x.text.length : x.image), 0));
        assert.equal(g.stats.imageTokens, np.nTokens);
        assert.equal(g.text, np.text);
        // shapes: greedy as llama.cpp (WebGPU: f32 activations; wasm: int8 activations, until a near-tie)
        const s = await page.evaluate(([x, q]) => window.genImage('e', x, q, { temperature: 0, maxTokens: 12 }), [sh, f.question]);
        assert.deepEqual(s.ids.slice(0, backend === 'webgpu' ? 12 : 8), f.greedy.slice(0, backend === 'webgpu' ? 12 : 8), s.text);
        // regenerate reuses the prefix incl. the image without encoding it again
        const s2 = await page.evaluate(([x, q]) => window.genImage('e', x, q, { temperature: 0, maxTokens: 12 }, false), [sh, f.question]);
        assert.equal(s2.stats.cachedTokens, s.stats.promptTokens - 1);
        assert.equal(s2.stats.imageEncodeMs, 0);
        assert.deepEqual(s2.ids, s.ids);
        await page.evaluate(() => window.unload('e'));
      } finally { await page.close(); }
    });
  }
});
// Qwen4 MoE (qwen4exp, unsloth Qwen4-35B-A3B UD-Q4_K_M, 2-part split GGUF, ~23 GB of GPU buffers)
const Q4_PARTS = [1, 2].map((i) => model(`Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-0000${i}-of-00002.gguf`));
describe('WebGPU Qwen4-35B-A3B (MoE)', { skip: Q4_PARTS.every((p) => existsSync(p)) ? false : 'models/Qwen4-35B-A3B not downloaded' }, () => {
  let page, info, release;
  const fx = JSON.parse(readFileSync(join(root, 'test', 'fixtures', 'reference-logits-qwen4.json'), 'utf8'));
  before(async () => {
    if (skip) return;
    release = await acquireHeavyLock(); // not at the same time as the wasm Qwen4 test (qwen4.test.js)
    page = await openPage(Q4_PARTS);
    info = await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 1024 }));
    console.log(`Qwen4: loaded in ${(info.loadMs / 1000).toFixed(1)} s, ${(info.weightBytes / 2 ** 30).toFixed(1)} GiB of weights in ${info.gpu.chunks} buffers`);
  });
  after(async () => { try { await page?.evaluate(() => window.unload('gpu')); await page?.close(); } finally { release?.(); } });

  test('logits match the JS reference forward; greedy = llama.cpp', { timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    assert.deepEqual([...info.gpu.kernels.weights].sort(), ['f32', 'iq4_xs', 'q4_k', 'q5_k', 'q6_k', 'q8_0']);
    const ids = fx.positions.map((p) => p.top5.map((e) => e.id));
    const got = await page.evaluate(([tok, at]) => window.seq('gpu', tok, at), [fx.tokens, ids]);
    const worst = checkFixture(fx, got, { tol: 0.02, tol0: 0.02 });
    // llama.cpp b13041 (llama-completion --temp 0, CPU): the same 24 tokens
    const r = await page.evaluate(() => window.gen('gpu', 'def fibonacci(n):', { raw: true, temperature: 0, maxTokens: 24 }));
    assert.equal(r.text, '\n    if n <= 1:\n        return n\n    else:\n        return fibonacci(n-1)');
    console.log(`Qwen4: max |delta| top-5 logits vs reference ${worst.toFixed(4)}; decode ${r.stats.decodeTokS.toFixed(1)} tok/s`);
  });

  test('MTP speculative decoding: the same greedy tokens as plain decoding; sampling', { timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    assert.equal(info.speculative, 'mtp'); // default for Qwen4
    const run = (o) => page.evaluate(async (o) => {
      const e = window.engines.gpu, ids = [];
      let st;
      e.reset();
      for await (const ev of e.generate('def fibonacci(n):', { raw: true, maxTokens: 48, ignoreEos: true, ...o })) { if (ev.type === 'token') ids.push(ev.id); else if (ev.type === 'done') st = ev.stats; }
      return { ids, spec: st.spec ?? null, tokS: st.decodeTokS };
    }, o);
    // 'always': draft every step (the default, adaptive, drafts only while it beats plain decoding)
    const plain = await run({ temperature: 0, speculative: false }), spec = await run({ temperature: 0, speculative: 'always' });
    const ad = await run({ temperature: 0 });
    assert.deepEqual(ad.ids, plain.ids, 'adaptive greedy == plain greedy');
    assert.ok(ad.spec.drafts > 0 && ['mtp', 'plain'].includes(ad.spec.mode), JSON.stringify(ad.spec));
    assert.equal((await run({ temperature: 0.8, seed: 1 })).ids.length, 48); // adaptive sampling (plain steps sample too)
    assert.equal(plain.spec, null);
    assert.deepEqual(spec.ids, plain.ids);
    assert.ok(spec.spec.acceptRate > 0.5, `acceptance ${spec.spec.acceptRate}`);
    const s = await run({ temperature: 0.8, seed: 1, speculative: 'always' });
    assert.equal(s.ids.length, 48);
    assert.ok(s.spec.drafts > 0);
    console.log(`Qwen4 MTP: greedy ${plain.tokS.toFixed(1)} -> ${spec.tokS.toFixed(1)} tok/s, acceptance ${(100 * spec.spec.acceptRate).toFixed(0)}%; sampling acceptance ${(100 * s.spec.acceptRate).toFixed(0)}%`);
  });

  test('image input (mmproj): prompt tokens and greedy text as llama.cpp (newspaper.jpg)', { timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const mm = model('Qwen4-35B-A3B/mmproj-F16.gguf');
    if (!existsSync(mm)) return t.skip('models/Qwen4-35B-A3B/mmproj-F16.gguf not downloaded');
    const f = JSON.parse(readFileSync(join(root, 'test', 'fixtures', 'vision-qwen4.json'), 'utf8')).images.newspaper;
    await page.setInputFiles('#mmproj', mm);
    await page.setInputFiles('#image', join(root, 'test', 'fixtures', 'newspaper.jpg'));
    const vi = await page.evaluate(() => window.loadVision('gpu'));
    assert.equal(vi.backend, 'webgpu');
    const g = await page.evaluate(([q]) => window.genImage('gpu', 'file', q, { enableThinking: false, temperature: 0, maxTokens: 16 }), [f.question]);
    assert.equal(g.stats.promptTokens, f.promptTokens);
    assert.equal(g.stats.imageTokens, f.nx * f.ny);
    assert.deepEqual(g.ids, f.greedy.slice(0, 16), JSON.stringify(g.text));
    console.log(`Qwen4 image (WebGPU): ${g.stats.imageTokens} image tokens, encode ${g.stats.imageEncodeMs.toFixed(0)} ms: ${JSON.stringify(g.text)}`);
  });

  // without the MTP draft block (speculative: false; also what expert offload and gpu.trace load): the trunk alone
  test('loads without the MTP block (speculative: false); greedy = llama.cpp', { timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    await page.evaluate(() => window.unload('gpu'));
    const i = await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 1024, speculative: false }));
    assert.equal(i.speculative, false);
    const r = await page.evaluate(() => window.gen('gpu', 'def fibonacci(n):', { raw: true, temperature: 0, maxTokens: 24 }));
    assert.equal(r.text, '\n    if n <= 1:\n        return n\n    else:\n        return fibonacci(n-1)');
  });

  test('gpu.pleTable: logits identical to the CPU PLE row reads; speculative decode steps', { timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const auto = await page.evaluate(() => window.engines.gpu.info.gpu.pleTable); // default 'auto': the outcome + its reason
    assert.equal(auto.mode, 'auto');
    assert.equal(typeof auto.reason, 'string');
    const ids = fx.positions.map((p) => p.top5.map((e) => e.id));
    await page.evaluate(() => window.unload('gpu'));
    const off = await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 1024, speculative: false, gpu: { pleTable: false } }));
    assert.deepEqual(off.gpu.pleTable, { mode: false, on: false, bytes: 0, reason: 'gpu.pleTable: false' });
    const cpu = await page.evaluate(([tok, at]) => window.seq('gpu', tok, at), [fx.tokens, ids]);
    await page.evaluate(() => window.unload('gpu'));
    const i = await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 1024, speculative: false, gpu: { pleTable: true } }));
    if (!i.gpu.pleTable?.on) return t.skip(`PLE table not on the GPU: ${i.gpu.pleTable?.reason}`);
    const gpu = await page.evaluate(([tok, at]) => window.seq('gpu', tok, at), [fx.tokens, ids]);
    assert.deepEqual(gpu, cpu);
    const r = await page.evaluate(() => window.gen('gpu', 'def fibonacci(n):', { raw: true, temperature: 0, maxTokens: 24 }));
    assert.equal(r.text, '\n    if n <= 1:\n        return n\n    else:\n        return fibonacci(n-1)');
    const c = await page.evaluate(() => window.engines.gpu.raw.be.counters);
    assert.ok(c.specHits > 0, `speculative hits ${c.specHits}`);
    console.log(`Qwen4 pleTable (default here: ${auto.on ? 'on' : 'off'}, ${auto.reason}): ${(i.gpu.pleTable.bytes / 2 ** 30).toFixed(1)} GiB in ${i.gpu.pleTable.chunks} buffers (${(i.gpu.timings.pleTableMs / 1000).toFixed(1)} s); decode ${r.stats.decodeTokS.toFixed(1)} tok/s, ${c.specHits} speculative hits`);
    await page.evaluate(() => window.unload('gpu'));
  });

  test('QSA sparse attention (indexer top_k 16) = llama.cpp', { timeout: 300e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const q = JSON.parse(readFileSync(join(root, 'test', 'fixtures', 'qsa-k16-llama.json'), 'utf8'));
    await page.evaluate(() => window.unload('gpu'));
    const qi = await page.evaluate(([c, k]) => window.load('gpu', { backend: 'webgpu', ctx: c, qsa: { topK: k } }), [q.nCtx, q.topK]);
    assert.deepEqual(qi.gpu.qsa, { topK: 16, ratio: 4, heads: 4, keyLen: 128 });
    const got = await page.evaluate(([tok, f]) => window.logpNext('gpu', tok, f), [q.tokens, q.first]);
    // At top_k 16 a token keeps only its 4 best of up to 31 blocks, and near-tied block scores flip with the activation
    // arithmetic: llama.cpp's own CPU (Q8_K activations) and Metal (f32 / f16) backends differ by mean |delta log p| 0.028
    // (PPL 1.0273 / 1.0560) on this fixture. A GPU engine is compared with both llama.cpp realizations and has to match
    // one of them within the same bounds (llama.cpp CPU matches itself across machines / batch sizes at 0.010-0.013).
    // Dense attention fails against both (M4 Metal: 0.014 / PPL off by 0.010 vs CPU, 0.040 / 0.039 vs Metal).
    const metal = JSON.parse(readFileSync(join(root, 'test', 'fixtures', 'qsa-k16-llama-metal.json'), 'utf8'));
    const ppl = (a) => Math.exp(-a.reduce((x, y) => x + y, 0) / a.length);
    const cmp = (r) => ({ mean: got.reduce((a, v, i) => a + Math.abs(v - r.logpNext[i]), 0) / got.length, dPpl: Math.abs(ppl(got) - ppl(r.logpNext)) });
    const vs = { cpu: cmp(q), metal: cmp(metal) };
    const fmt = (k) => `${k}: mean |delta log p| ${vs[k].mean.toFixed(4)}, PPL ${ppl(got).toFixed(4)} vs ${ppl((k === 'cpu' ? q : metal).logpNext).toFixed(4)}`;
    assert.ok(Object.values(vs).some((v) => v.mean < 0.014 && v.dPpl < 0.005), `no llama.cpp realization within bounds: ${fmt('cpu')}; ${fmt('metal')}`);
    console.log(`Qwen4 QSA (top_k 16) vs llama.cpp ${fmt('cpu')}; ${fmt('metal')}`);
  });

  test('sessions: interleaved and preempted conversations past top_k (QSA keys, PLE history on the GPU, MTP ring parked) == alone', { timeout: 600e3 }, async (t) => {
    if (skip) return t.skip(skip);
    const text = readFileSync(join(root, 'bench', 'ppl', 'alice-ch1-2.txt'), 'utf8').slice(0, 11000);
    await page.evaluate(() => window.unload('gpu'));
    const li = await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 4096, gpu: { budgetBytes: Infinity } }));
    const r = await page.evaluate(async (doc) => {
      const e = window.engines.gpu, G = { temperature: 0, maxTokens: 16 };
      const A1 = [{ role: 'system', content: doc }, { role: 'user', content: 'Who is the main character? One sentence.' }];
      const B1 = [{ role: 'user', content: 'Capital of Italy, one word?' }];
      const col = async (st, on) => { const ids = []; let text = '', stats; for await (const ev of st) { if (ev.type === 'token') { ids.push(ev.id); text += ev.text; await on?.(ids.length); } else if (ev.type === 'done') stats = ev.stats; } return { ids, text, stats }; };
      const t2 = (r) => [...A1, { role: 'assistant', content: r.text }, { role: 'user', content: 'Where does she go? One sentence.' }];
      e.reset();
      const ref1 = await col(e.generate(A1, G)), ref2 = await col(e.generate(t2(ref1), G));
      e.reset();
      const refLong = await col(e.generate(A1, { ...G, maxTokens: 32 }));
      const out = {};
      for (const host of [false, true]) {
        e.raw.setSessions({ host, maxBytes: 4 * 2 ** 30 });
        const a = await e.session(), b = await e.session({ priority: 1 });
        const a1 = await col(a.generate(A1, G));
        await col(b.generate(B1, G));
        const parked = e.sessions.parkedBytes;
        const a2 = await col(a.generate(t2(a1), G));
        let hi = null;
        const c = await e.session();
        const pre = await col(c.generate(A1, { ...G, maxTokens: 32 }), (n) => { if (n === 6) hi = col(b.generate(B1, G)); });
        await hi;
        out[host ? 'host' : 'gpu'] = { a1: a1.ids, a2: a2.ids, cached: a2.stats.cachedTokens, pre: pre.ids, preempted: e.sessions.preemptions, parked };
        a.close(); b.close(); c.close();
      }
      return { prompt: ref1.stats.promptTokens, ref1: ref1.ids, ref2: ref2.ids, refCached: ref2.stats.cachedTokens, refLong: refLong.ids, spec: refLong.stats.spec?.drafts ?? 0, out };
    }, text);
    assert.ok(li.gpu.qsa && r.prompt > 2100, `QSA active: ${r.prompt}-token prompt`);
    for (const [k, o] of Object.entries(r.out)) {
      assert.deepEqual(o.a1, r.ref1, k);
      assert.deepEqual(o.a2, r.ref2, `${k}: turn 2 after another conversation`);
      assert.equal(o.cached, r.refCached, `${k}: restored prefix`);
      assert.deepEqual(o.pre, r.refLong, `${k}: preempted + resumed`);
      assert.ok(o.preempted >= 1);
    }
    console.log(`Qwen4 sessions: ${r.prompt}-token prompt (QSA), pleTable ${li.gpu.pleTable?.on}, MTP drafts ${r.spec}; parked ${(r.out.gpu.parked / 2 ** 20).toFixed(0)} MiB; GPU and host stores == alone`);
  });
});
