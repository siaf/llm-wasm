// Multi-memory (models whose weights exceed one 4 GiB wasm32 memory): memory plans, the weight-kernel module
// (dist/wmem*.wasm), and logits that stay bit-identical when the weights are forced into several memories
// (every kind: Q8_0, Q4_0 / Q4_1, Q4_K / Q6_K, Q5_K; prefill + decode; thread counts; the -st build).
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { createEngine } from '../src/js/engine.js';
import { openSource, readHeader, planMemory, chooseCtx, HARD_LIMIT } from '../src/js/model.js';
import { qwen3Config } from '../src/js/gguf.js';

const path = (name) => `models/${name}.gguf`;
const has = (name) => existsSync(path(name));
async function config(name) {
  const src = await openSource(path(name));
  try { const h = await readHeader(src); return qwen3Config(h.metadata, h.tensors); } finally { await src.close(); }
}

// prefill (37 tokens: 4-token blocks + a tail) then 3 decode steps; every logit vector
const PROMPT = Array.from({ length: 37 }, (_, i) => 1000 + 37 * i);
async function logitsOf(opts) {
  const e = await createEngine({ backend: 'wasm', ctx: 256, batch: 64, autotune: false, warmupTokens: 0, ...opts });
  try {
    await e.raw.forwardBatch(PROMPT, 0, true);
    const out = [e.raw.logits().slice()];
    for (let i = 0; i < 3; i++) { await e.raw.forward(2000 + i, PROMPT.length + i); out.push(e.raw.logits().slice()); }
    return { out, info: e.info };
  } finally { await e.dispose(); }
}
function assertSame(a, b, what) {
  a.forEach((v, k) => {
    const i = v.findIndex((x, j) => !Object.is(x, b[k][j]));
    assert.equal(i, -1, `${what}: step ${k} logit ${i}: ${v[i]} != ${b[k][i]}`);
  });
}

test('wmem modules: two imported memories, kernel table + repack exports', () => {
  for (const name of ['wmem', 'wmem-simd', 'wmem-scalar', 'wmem-st']) {
    const mod = new WebAssembly.Module(readFileSync(`dist/${name}.wasm`));
    assert.deepEqual(WebAssembly.Module.imports(mod).map((i) => `${i.name}:${i.kind}`), ['wmem:memory', 'mem:memory'], name); // weights are memory 0 (scripts/lib/wmem.mjs)
    const ex = WebAssembly.Module.exports(mod).map((e) => e.name);
    assert.ok(ex.includes('kt') && ex.includes('repack_q8_0') && ex.includes('repack_q4_k'), `${name} exports ${ex}`);
  }
});

describe('memory plans', { skip: !has('Qwen3-0.6B-Q8_0') && 'needs models/Qwen3-0.6B-Q8_0.gguf' }, () => {
  test('one memory by default; forced n spreads the weight segments, token embedding in memory 0', async () => {
    const cfg = await config('Qwen3-0.6B-Q8_0');
    const one = planMemory(cfg, { ctx: 512 });
    assert.deepEqual(one.sizes, [one.total]);
    assert.equal(planMemory(cfg, { ctx: 512, memories: 'auto' }).sizes.length, 1, 'auto: fits one memory');
    const three = planMemory(cfg, { ctx: 512, memories: 3 });
    assert.equal(three.sizes.length, 3);
    assert.equal(three.assign[0], 0, 'token embedding in memory 0');
    assert.deepEqual([...new Set(three.assign)], [0, 1, 2], 'in allocation order');
    assert.ok(three.sizes[1] > 150e6 && three.sizes[2] > 150e6, `balanced: ${three.sizes}`);
    assert.ok(Math.abs(three.total - one.total) < 4 << 20, 'same bytes, spread');
    // a long context on a model that fits one memory is clamped, not spread
    assert.equal(chooseCtx(cfg, { ctx: 32768, tmax: 128, threads: 4, memories: 'auto' }), chooseCtx(cfg, { ctx: 32768, tmax: 128, threads: 4 }));
  });

  test('a model over 4 GiB: needs multi-memory; auto packs it into 4 GiB memories', { skip: !has('Qwen3.5-4B-Q8_0') && 'needs models/Qwen3.5-4B-Q8_0.gguf' }, async () => {
    const cfg = await config('Qwen3.5-4B-Q8_0');
    assert.ok(planMemory(cfg, { ctx: 256 }).total > HARD_LIMIT);
    assert.throws(() => chooseCtx(cfg, { tmax: 128, threads: 4 }), (e) => e.code === 'memory' && /multi-memory/.test(e.message));
    const ctx = chooseCtx(cfg, { tmax: 128, threads: 4, memories: 'auto' });
    assert.equal(ctx, 4096);
    const p = planMemory(cfg, { ctx, tmax: 128, threads: 4, memories: 'auto' });
    assert.equal(p.sizes.length, 2);
    assert.ok(p.sizes.every((s) => s <= HARD_LIMIT), `${p.sizes}`);
  });
});

const CASES = [
  { model: 'Qwen3-0.6B-Q8_0', memories: 3 },
  { model: 'Qwen3-0.6B-Q4_0', memories: 2 }, // Q4_0 + Q4_1 + Q6_K
  { model: 'Qwen3-0.6B-Q4_K_M', memories: 2, build: 'llm-st' }, // single-thread build, non-shared memories
  { model: 'Qwen3.5-0.8B-Q4_K_M', memories: 3 }, // Q4_K + Q5_K + Q6_K + Q8_0, Gated DeltaNet
  { model: 'Qwen3-0.6B-Q2_K', memories: 2 }, // Q2_K + Q3_K + Q6_K
  { model: 'Qwen3.5-0.8B-IQ4_NL', memories: 2 }, // IQ4_NL + Q5_K + Q6_K + Q8_0
  { model: 'Qwen3.5-0.8B-UD-Q4_K_XL', memories: 2 }, // + IQ4_XS, F16 matrices re-quantized to Q8_0
];
for (const { model, memories, build } of CASES) {
  test(`${model}${build ? ` (${build})` : ''}: weights in ${memories} memories give bit-identical logits`, { skip: !has(model) && `needs ${path(model)}`, timeout: 180_000 }, async () => {
    const threads = build ? 1 : 4;
    const a = await logitsOf({ model: path(model), threads, build, memories: 1 });
    const b = await logitsOf({ model: path(model), threads, build, memories });
    assert.equal(a.info.memories, 1);
    assert.equal(b.info.memories, memories);
    assertSame(b.out, a.out, `${memories} memories vs 1`);
    if (!build) assertSame((await logitsOf({ model: path(model), threads: 1, memories })).out, a.out, '1 thread vs 4');
  });
}

test('without multi-memory a model over 4 GiB fails with a clear error', { skip: !has('Qwen3.5-4B-Q8_0') && 'needs models/Qwen3.5-4B-Q8_0.gguf' }, async () => {
  const validate = WebAssembly.validate;
  WebAssembly.validate = (b) => (b.length === 15 ? false : validate(b)); // the multi-memory probe (features.js)
  try {
    await assert.rejects(createEngine({ model: path('Qwen3.5-4B-Q8_0'), backend: 'wasm', threads: 1 }),
      (e) => e.code === 'memory' && /multi-memory, which this engine lacks - use the WebGPU backend or a smaller quant/.test(e.message));
    await assert.rejects(createEngine({ model: path('Qwen3-0.6B-Q8_0'), backend: 'wasm', threads: 1, memories: 2 }), (e) => e.code === 'multi-memory');
  } finally { WebAssembly.validate = validate; }
});
