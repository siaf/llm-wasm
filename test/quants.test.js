// Low-bit weight kinds (Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, IQ4_XS, Q2_K, Q3_K, IQ4_NL): WAT repack == JS repack (the layout spec), kernels
// vs a reference built from llama.cpp's dequantization, prefill (4-token) kernels bit-identical to
// decode kernels, embedding rows exact; on random blocks and on real tensors of the model files.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, openSync, readSync, closeSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { loadWasm } from '../src/js/loader.js';
import { Arena, createMemory } from '../src/js/alloc.js';
import { VARIANTS, buildVariants } from '../src/js/features.js';
import { parseGGUFHeader } from '../src/js/gguf.js';
import { KINDS, kindOfType, matBytes, quantSetFor, headerKinds, buildFileName, parseBuildName, guessTypes } from '../src/js/quants.js';
import { dequantRow, ggufRowBytes, repackRows, randomRows } from '../src/js/quants-ref.js';
import { quantizeQ8Ref } from '../src/js/q8.js';

const TYPES = { Q4_0: 2, Q4_1: 3, Q4_K: 12, Q6_K: 14, Q5_K: 13, IQ4_XS: 23, Q2_K: 10, Q3_K: 11, IQ4_NL: 20 };

async function instantiate(build) {
  const module = await loadWasm(build);
  const memory = createMemory({ shared: !build.endsWith('-st'), initialMB: 16, maxMB: 512 });
  const { exports } = await WebAssembly.instantiate(module, { env: { mem: memory, now: () => performance.now() } });
  return { ex: exports, arena: new Arena(memory) };
}
function rng(seed) {
  return () => ((seed = (Math.imul(seed ^ (seed >>> 15), 0x2c1b3c6d) + 0x6d2b79f5) >>> 0) / 4294967296);
}

// GGUF rows -> wasm: repack with the WAT function (one thread); checks it against the JS spec.
function load(ex, arena, type, src, rows, cols) {
  const kind = kindOfType(type), b = matBytes(kind, rows, cols);
  const p = { kind, src: arena.alloc(src.length, 16), q: arena.alloc(b.q, 16), s: arena.alloc(b.s, 16) };
  arena.u8(p.src, src.length).set(src);
  arena.u8(p.q, b.q).fill(0xa5); // the repack must not depend on zeroed memory
  arena.u8(p.s, b.s).fill(0);
  ex[`repack_${KINDS[kind].name.toLowerCase()}`](p.src, rows, cols, p.q, p.s, 0, 1);
  const js = repackRows(type, src, rows, cols);
  assert.deepEqual(arena.u8(p.q, b.q), js.q, `${KINDS[kind].name} ${rows}x${cols}: repacked weights`);
  assert.deepEqual(arena.u8(p.s, b.s), js.s, `${KINDS[kind].name} ${rows}x${cols}: repacked scales`);
  return p;
}

// y_ref[r] = sum_c W[r][c] * xs[c/32] * xq[c] (f64) with W dequantized like llama.cpp, and a magnitude
// bound for the tolerance (block max |w| covers the min / offset terms).
function reference(type, src, rows, cols, xq, xs) {
  const rb = ggufRowBytes(type, cols), w = new Float32Array(cols), y = new Float64Array(rows), mag = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    dequantRow(type, src, r * rb, cols, w);
    for (let b = 0; b < cols / 32; b++) {
      let m = 0, ax = 0;
      for (let k = 0; k < 32; k++) {
        const c = b * 32 + k;
        y[r] += w[c] * xs[b] * xq[c];
        m = Math.max(m, Math.abs(w[c]));
        ax += Math.abs(xs[b] * xq[c]);
      }
      mag[r] += 2 * m * ax;
    }
  }
  return { y, mag };
}

function quantize(ex, arena, x, k = false) {
  const n = x.length, p = { x: arena.alloc(n * 4, 16), xq: arena.alloc(4 * n, 16), xs: arena.alloc(n / 8, 16) };
  arena.f32(p.x, n).set(x);
  ex[k ? 'quantize_k' : 'quantize_q8'](p.x, p.xq, p.xs, n);
  return { ...p, xqv: arena.i8(p.xq, n).slice(), xsv: arena.f32(p.xs, n / 32).slice() };
}
// K-family kinds (256-column superblocks): their relaxed kernels take K-format activations (quantize_k)
const isKFam = (type) => KINDS[kindOfType(type)].block === 256;

const SHAPES = { Q4_0: [[1, 32], [5, 96], [8, 160], [37, 1024], [13, 3072]], Q4_1: [[3, 64], [9, 256], [37, 1024]],
  Q4_K: [[1, 256], [7, 512], [16, 1024], [37, 3072]], Q6_K: [[1, 256], [7, 512], [16, 1024], [37, 3072]],
  Q5_K: [[1, 256], [7, 512], [16, 1024], [37, 3072]], IQ4_XS: [[1, 256], [7, 512], [16, 1024], [37, 2048]],
  Q2_K: [[1, 256], [7, 512], [16, 1024], [37, 3072]], Q3_K: [[1, 256], [7, 512], [16, 1024], [37, 3072]], IQ4_NL: [[1, 32], [5, 96], [8, 160], [37, 1024]] };

test('Q2_K / Q3_K / IQ4_NL rows of real tensors dequantize exactly as llama.cpp (gguf-py oracle)', () => {
  // scripts/oracle/dequant-oracle.py on Qwen3-0.6B Q2_K / Q3_K_M, Qwen3.5-0.8B Q3_K_M / IQ4_NL rows
  const fx = JSON.parse(readFileSync(new URL('./fixtures/k23-dequant-oracle.json', import.meta.url), 'utf8'));
  for (const type of [10, 11, 20]) assert.ok(fx.rows.some((r) => r.type === type), `type ${type} in the oracle`);
  for (const r of fx.rows) {
    const bytes = Uint8Array.from(r.hex.match(/../g), (h) => parseInt(h, 16));
    assert.deepEqual(Array.from(dequantRow(r.type, bytes, 0, r.values.length)), r.values.map((v) => Math.fround(v)), ` row ${r.row}`);
  }
});

test('quantize_q8 writes the block sums of xq (i16 per 16-half, f32 xs * sum; all tiers)', async () => {
  for (const build of ['llm', 'llm-simd', 'llm-scalar']) {
    const { ex, arena } = await instantiate(build), r = rng(5), n = 1024;
    const x = Float32Array.from({ length: n }, () => (r() * 2 - 1) * 3);
    const { xq, xs } = quantizeQ8Ref(x);
    const check = (p, what) => {
      const dv = new DataView(arena.memory.buffer, p.xq + 3 * n, n / 4);
      for (let b = 0; b < n / 32; b++) {
        let s0 = 0, s1 = 0;
        for (let k = 0; k < 16; k++) { s0 += xq[b * 32 + k]; s1 += xq[b * 32 + 16 + k]; }
        assert.equal(dv.getInt16(8 * b, true), s0, `${build} ${what} block ${b} sum 0`);
        assert.equal(dv.getInt16(8 * b + 2, true), s1, `${build} ${what} block ${b} sum 1`);
        assert.equal(dv.getFloat32(8 * b + 4, true), Math.fround((s0 + s1) * xs[b]), `${build} ${what} block ${b} xs*sum`);
      }
    };
    const p = quantize(ex, arena, x);
    check(p, 'quantize_q8');
    arena.u8(p.xq + 3 * n, n / 4).fill(0);
    ex.quantize_q8_scalar(p.x, p.xq, p.xs, n);
    check(p, 'quantize_q8_scalar');
  }
});

test('quantize_k: one scale per 256 columns (in xs for each of its 8 blocks), block sums, contiguous i16 32-block sums (all tiers)', async () => {
  for (const build of ['llm', 'llm-simd', 'llm-scalar']) {
    const { ex, arena } = await instantiate(build), r = rng(6), n = 1024;
    const x = Float32Array.from({ length: n }, (_, i) => (r() * 2 - 1) * (i % 256 < 32 ? 9 : 1));
    for (const fn of ['quantize_k', 'quantize_k_scalar']) {
      const p = quantize(ex, arena, x);
      arena.u8(p.xq, 4 * n).fill(0);
      ex[fn](p.x, p.xq, p.xs, n);
      const xq = arena.i8(p.xq, n), xs = arena.f32(p.xs, n / 32), dv = new DataView(arena.memory.buffer, p.xq + 3 * n, n / 4 + n / 16);
      for (let g = 0; g < n / 256; g++) {
        let amax = 0;
        for (let i = 0; i < 256; i++) amax = Math.max(amax, Math.abs(x[g * 256 + i]));
        const d = Math.fround(amax / 127), id = Math.fround(1 / d);
        for (let i = 0; i < 256; i++) {
          const v = Math.fround(x[g * 256 + i] * id), q = v - Math.floor(v) === 0.5 ? 2 * Math.round(v / 2) : Math.round(v);
          assert.equal(xq[g * 256 + i], q + 0, `${build} ${fn} q[${g * 256 + i}]`);
        }
        for (let b = 8 * g; b < 8 * g + 8; b++) {
          assert.equal(xs[b], d, `${build} ${fn} xs[${b}]`);
          let s0 = 0, s1 = 0;
          for (let k = 0; k < 16; k++) { s0 += xq[b * 32 + k]; s1 += xq[b * 32 + 16 + k]; }
          assert.equal(dv.getInt16(8 * b, true), s0);
          assert.equal(dv.getInt16(8 * b + 2, true), s1);
          assert.equal(dv.getFloat32(8 * b + 4, true), Math.fround((s0 + s1) * d));
          assert.equal(dv.getInt16(n / 4 + 2 * b, true), s0 + s1, `${build} ${fn} S32[${b}]`);
        }
      }
    }
  }
});

for (const build of ['llm', 'llm-simd', 'llm-scalar']) {
  for (const variant of buildVariants(build)) {
    for (const [tname, type] of Object.entries(TYPES)) {
      test(`${build}/${variant} ${tname}: repack == JS spec; matvec matches the dequantized reference; row ranges`, async () => {
        const { ex, arena } = await instantiate(build), r = rng(type * 7 + variant.length);
        const kind = kindOfType(type);
        for (const [rows, cols] of SHAPES[tname]) {
          const m = arena.mark();
          const src = randomRows(type, rows, cols, r);
          const p = load(ex, arena, type, src, rows, cols);
          const xv = quantize(ex, arena, Float32Array.from({ length: cols }, () => (r() * 2 - 1) * 2), isKFam(type));
          const { y: ref, mag } = reference(type, src, rows, cols, xv.xqv, xv.xsv);
          const R8 = (rows + 7) & ~7, py = arena.alloc(R8 * 4 + 64, 16);
          const check = (rb, re) => {
            const y = arena.f32(py, R8 + 1);
            y.fill(-7);
            ex.matvec(kind * 8 + VARIANTS[variant], p.q, p.s, xv.xq, xv.xs, py, cols, rb, re);
            const re8 = (re + 7) & ~7;
            for (let i = 0; i <= R8; i++) {
              if (i < rb || i >= re8) { assert.equal(y[i], -7, `row ${i} outside [${rb},${re8}) written`); continue; }
              if (i >= rows) continue; // padding rows: scales are zero, value unspecified-but-finite
              assert.ok(Math.abs(y[i] - ref[i]) <= 1e-5 * mag[i] + 1e-30, `${tname} ${rows}x${cols} row ${i}: ${y[i]} vs ${ref[i]} (mag ${mag[i]})`);
            }
          };
          check(0, rows);
          if (rows > 9) check(8, rows - 1);
          if (rows > 17) check(8, 16);
          arena.reset(m);
        }
      });
    }
  }
}

// 4-token prefill kernels: matmul_mt over n tokens must equal n decode matvecs bit for bit.
for (const [tname, type] of Object.entries(TYPES)) {
  for (const variant of ['relaxed', 'relaxed_signed', 'simd', 'scalar']) {
    test(`llm/${variant} ${tname}: matmul_mt (4-token blocks + tail) == per-token matvec, bit-identical`, async () => {
      const { ex, arena } = await instantiate('llm'), r = rng(type + 99), kind = kindOfType(type);
      const rows = 40, cols = 512, n = 7, R8 = 40, nb = cols / 32;
      const src = randomRows(type, rows, cols, r), p = load(ex, arena, type, src, rows, cols);
      const xq = arena.alloc(n * 4 * cols, 16), xs = arena.alloc(n * nb * 4, 16), x = arena.alloc(cols * 4, 16);
      const y = arena.alloc(n * R8 * 4, 16), y1 = arena.alloc(R8 * 4, 16), ctl = arena.alloc(2048, 64);
      arena.u8(ctl, 2048).fill(0);
      for (let t = 0; t < n; t++) {
        arena.f32(x, cols).set(Float32Array.from({ length: cols }, () => (r() * 2 - 1) * 4));
        ex[isKFam(type) ? 'quantize_k' : 'quantize_q8'](x, xq + t * 4 * cols, xs + t * nb * 4, cols);
      }
      ex.matmul_mt(kind * 8 + VARIANTS[variant], p.q, p.s, xq, xs, y, rows, cols, R8 * 4, n, 0, 1, ctl, 0);
      for (let t = 0; t < n; t++) {
        ex.matvec(kind * 8 + VARIANTS[variant], p.q, p.s, xq + t * 4 * cols, xs + t * nb * 4, y1, cols, 0, rows);
        assert.deepEqual([...arena.f32(y + t * R8 * 4, rows)], [...arena.f32(y1, rows)], `token ${t}`);
      }
    });
  }
}

test('embedding rows (embed_k) equal llama.cpp dequantization exactly', async () => {
  for (const build of ['llm', 'llm-scalar']) {
    const { ex, arena } = await instantiate(build), r = rng(77);
    for (const [tname, type] of Object.entries(TYPES)) {
      const rows = 21, cols = 512, src = randomRows(type, rows, cols, r), p = load(ex, arena, type, src, rows, cols);
      const out = arena.alloc(cols * 4, 16), rb = ggufRowBytes(type, cols);
      for (const tok of [0, 3, 4, 7, 8, 13, 20]) {
        ex.embed_k(p.kind, p.q, p.s, cols, tok, out);
        assert.deepEqual([...arena.f32(out, cols)], [...dequantRow(type, src, tok * rb, cols)], `${build} ${tname} row ${tok}`);
      }
    }
  }
});

test('per-model module choice: quant sets, names, kinds() of every build', async () => {
  assert.equal(quantSetFor([0]), 'q8');
  assert.equal(quantSetFor([3, 4]), 'q4km');
  assert.equal(quantSetFor([3]), 'q4km');
  assert.equal(quantSetFor([1, 2, 4]), 'q40');
  assert.equal(quantSetFor([4]), 'q6k');
  assert.equal(quantSetFor([0, 3]), 'all');
  assert.equal(quantSetFor([3, 5, 4, 0], 'qwen35'), 'q4km5');
  assert.equal(quantSetFor([0], 'qwen35'), 'q8');
  assert.equal(quantSetFor([3, 5, 4]), 'q3km');
  assert.equal(quantSetFor([7, 8, 4]), 'q2k');
  assert.equal(quantSetFor([8, 4]), 'q2k');
  assert.equal(quantSetFor([8, 3, 5, 4]), 'q3km');
  assert.equal(quantSetFor([9, 4]), 'iq4nl');
  assert.equal(quantSetFor([6, 3, 5, 4]), 'iq4');
  assert.equal(quantSetFor([0, 8, 3, 5, 4], 'qwen35'), 'q3km5');
  assert.equal(quantSetFor([0, 9, 5, 4], 'qwen35'), 'iq4nl5');
  assert.equal(quantSetFor([0, 6, 3, 5, 4], 'qwen35'), 'iq45');
  assert.equal(quantSetFor([7, 8, 0], 'qwen35'), 'all');
  assert.equal(buildFileName({ set: 'q4km5', arch: 'qwen35', tier: 'simd' }), 'llm-qwen35-q4km5-simd');
  assert.deepEqual(parseBuildName('llm-qwen35-q8-st'), { set: 'q8', arch: 'qwen35', tier: 'relaxed', st: true, prof: false });
  assert.equal(buildFileName({ set: 'q4km', tier: 'simd', st: true }), 'llm-qwen3-q4km-simd-st');
  assert.equal(buildFileName({ set: 'all', tier: 'relaxed' }), 'llm');
  assert.deepEqual(parseBuildName('llm-qwen3-q40-scalar'), { set: 'q40', arch: 'qwen3', tier: 'scalar', st: false, prof: false });
  assert.deepEqual(parseBuildName('llm-simd-st'), { set: 'all', arch: null, tier: 'simd', st: true, prof: false });
  const masks = { all: 1023, q8: 1, q4km: 24, q40: 22, q6k: 16, q2k: 400, q3km: 312, iq4: 120, iq4nl: 528, 'qwen35:q8': 1, 'qwen35:q4km5': 57, 'qwen35:q3km5': 313, 'qwen35:iq45': 121, 'qwen35:iq4nl5': 561, 'qwen4exp:q4x': 121 };
  for (const [key, mask] of Object.entries(masks)) {
    const [arch, set] = key.includes(':') ? key.split(':') : ['qwen3', key];
    for (const tier of ['relaxed', 'simd', 'scalar']) {
      for (const st of [false, true]) {
        const { ex } = await instantiate(buildFileName({ set, tier, st, arch }));
        assert.equal(ex.kinds(), mask, buildFileName({ set, tier, st, arch }));
      }
    }
  }
});

test('guessTypes (memory plans without a tensor list) matches the real files', async (t) => {
  const { modelConfig } = await import('../src/js/gguf.js');
  let n = 0;
  for (const f of ['Qwen3-0.6B-Q4_K_M', 'Qwen3-1.7B-Q4_K_M', 'Qwen3-0.6B-Q4_0', 'Qwen3-0.6B-Q6_K', 'Qwen3-0.6B-Q8_0', 'Qwen3-0.6B-Q2_K', 'Qwen3-0.6B-Q3_K_M',
    'Qwen3.5-0.8B-Q3_K_M', 'Qwen3.5-0.8B-IQ4_NL', 'Qwen3.5-0.8B-IQ4_XS']) {
    const path = fileURLToPath(new URL(`../models/${f}.gguf`, import.meta.url));
    if (!existsSync(path)) continue;
    const fd = openSync(path, 'r'), hb = new Uint8Array(16 << 20);
    readSync(fd, hb, 0, hb.length, 0);
    closeSync(fd);
    const h = parseGGUFHeader(hb), cfg = modelConfig(h.metadata, h.tensors);
    const g = guessTypes(cfg);
    // Qwen3.5 configs also list the DeltaNet vectors' types: compare the matrices the guess covers
    assert.deepEqual(g, cfg.arch === 'qwen35' ? Object.fromEntries(Object.keys(g).map((k) => [k, cfg.types[k]])) : cfg.types, f);
    n++;
  }
  if (!n) t.skip('no model files');
});

// Real tensors: the first rows of a few tensors of each model file.
const QWEN3_TENSORS = ['token_embd.weight', 'blk.0.attn_q.weight', 'blk.0.attn_v.weight', 'blk.0.ffn_down.weight', 'blk.3.ffn_down.weight', 'blk.27.ffn_up.weight'];
const QWEN35_TENSORS = ['blk.0.attn_qkv.weight', 'blk.0.attn_gate.weight', 'blk.0.ffn_down.weight', 'blk.3.attn_q.weight', 'blk.3.attn_v.weight', 'blk.5.ffn_up.weight'];
const MODELS = [...['Q4_K_M', 'Q4_0', 'Q6_K', 'Q2_K', 'Q3_K_M'].map((q) => [`Qwen3-0.6B-${q}`, QWEN3_TENSORS]),
  ...['Q3_K_M', 'IQ4_NL', 'IQ4_XS'].map((q) => [`Qwen3.5-0.8B-${q}`, QWEN35_TENSORS])]
  .map(([f, tensors]) => [fileURLToPath(new URL(`../models/${f}.gguf`, import.meta.url)), tensors]);
for (const [path, tensors] of MODELS) {
  const name = path.split(/[\\/]/).pop();
  test(`${name}: real tensors - repack == JS spec, relaxed matvec vs dequantized reference`, { skip: existsSync(path) ? false : 'model not downloaded' }, async () => {
    const fd = openSync(path, 'r'), hb = new Uint8Array(16 << 20);
    readSync(fd, hb, 0, hb.length, 0);
    const header = parseGGUFHeader(hb);
    const arch = header.metadata.get('general.architecture');
    assert.notEqual(quantSetFor(headerKinds(header), arch), 'all');
    const { ex, arena } = await instantiate('llm'), r = rng(3);
    for (const tn of tensors) {
      const t = header.tensorMap.get(tn), cols = t.dims[0], rows = 45, rb = ggufRowBytes(t.type, cols);
      const src = new Uint8Array(rows * rb);
      readSync(fd, src, 0, src.length, t.offset + Math.min(1000, t.dims[1] - rows) * rb);
      const m = arena.mark(), kind = kindOfType(t.type);
      const p = load(ex, arena, t.type, src, rows, cols);
      const xv = quantize(ex, arena, Float32Array.from({ length: cols }, () => (r() * 2 - 1) * 2), isKFam(t.type));
      const { y: ref, mag } = reference(t.type, src, rows, cols, xv.xqv, xv.xsv);
      const py = arena.alloc(48 * 4, 16);
      ex.matvec(kind * 8 + VARIANTS.relaxed, p.q, p.s, xv.xq, xv.xs, py, cols, 0, rows);
      const y = arena.f32(py, rows);
      for (let i = 0; i < rows; i++) assert.ok(Math.abs(y[i] - ref[i]) <= 1e-5 * mag[i], `${tn} (${t.typeName}) row ${i}: ${y[i]} vs ${ref[i]}`);
      arena.reset(m);
    }
    closeSync(fd);
  });
}
