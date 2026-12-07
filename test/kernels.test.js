import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadWasm } from '../src/js/loader.js';
import { Arena, createMemory } from '../src/js/alloc.js';
import { VARIANTS, buildVariants, detectFeatures, probeRelaxedDot, wasmBuildName } from '../src/js/features.js';
import { quantizeQ8Ref, matvecRef, matvecIntRef, matvecJs, repackQ8_0, packQ8x4, paddedRows, roundEven, f16ToF32 } from '../src/js/q8.js';

const BUILDS = ['llm', 'llm-simd', 'llm-scalar', 'llm-st', 'llm-simd-st', 'llm-scalar-st'];
const features = detectFeatures();

async function instantiate(build) {
  const module = await loadWasm(build);
  const memory = createMemory({ shared: !build.endsWith('-st'), initialMB: 8, maxMB: 256 });
  const { exports } = await WebAssembly.instantiate(module, { env: { mem: memory, now: () => performance.now() } });
  return { ex: exports, arena: new Arena(memory) };
}

function rng(seed) {
  return () => ((seed = (Math.imul(seed ^ (seed >>> 15), 0x2c1b3c6d) + 0x6d2b79f5) >>> 0) / 4294967296);
}

// Generate a row-major matrix + activation in JS, pack it (Q8_0x4) into wasm memory;
// returns pointers and the row-major JS data.
function setup(arena, rows, cols, { qgen, sgen, xgen }) {
  const nb = cols / 32, R4 = paddedRows(rows);
  const p = {
    q: arena.alloc(R4 * cols, 16), s: arena.alloc(R4 * nb * 4), x: arena.alloc(cols * 4),
    xq: arena.alloc(cols, 16), xs: arena.alloc(nb * 4), y: arena.alloc(R4 * 4 + 64),
  };
  const q = Int8Array.from({ length: rows * cols }, (_, i) => qgen(i));
  const s = Float32Array.from({ length: rows * nb }, (_, i) => sgen(i));
  const x = Float32Array.from({ length: cols }, (_, i) => xgen(i));
  packQ8x4(q, s, rows, cols, arena.i8(p.q, R4 * cols), arena.f32(p.s, R4 * nb));
  arena.f32(p.x, cols).set(x);
  return { p, q, s, x };
}

const CASES = [
  [1, 32], [3, 32], [4, 32], [5, 64], [7, 96], [13, 160], [8, 128], [37, 1024], [33, 3072], [130, 2048], [6, 2080],
];

for (const build of BUILDS) {
  test(`${build}: quantize_q8 matches JS reference bit-exactly`, async () => {
    const { ex, arena } = await instantiate(build);
    const r = rng(1);
    const n = 1024;
    const xs = [
      (i) => (r() * 2 - 1) * 10 ** (Math.floor(i / 32) % 7 - 3),
      () => 0,
      (i) => [127, 2.5, 3.5, -2.5, -3.5, 0.5, -0.5, 126.5][i % 8], // ties -> nearest even
      (i) => (i % 32 === 5 ? -1 : 0),
    ];
    for (const gen of xs) {
      const x = Float32Array.from({ length: n }, (_, i) => gen(i));
      const px = arena.alloc(n * 4), pq = arena.alloc(n), ps = arena.alloc(n / 8);
      arena.f32(px, n).set(x);
      const ref = quantizeQ8Ref(x);
      for (const fn of ['quantize_q8', 'quantize_q8_scalar']) {
        arena.i8(pq, n).fill(99);
        ex[fn](px, pq, ps, n);
        assert.deepEqual(arena.i8(pq, n), ref.xq, fn);
        assert.deepEqual(arena.f32(ps, n / 32), ref.xs, fn);
      }
    }
  });

  for (const variant of buildVariants(build)) {
    test(`${build}/${variant}: matvec matches reference (random, edge shapes, row ranges)`, async () => {
      const { ex, arena } = await instantiate(build);
      const r = rng(42);
      for (const [rows, cols] of CASES) {
        const m = arena.mark();
        const { p, q, s, x } = setup(arena, rows, cols, {
          qgen: () => Math.floor(r() * 255) - 127, sgen: () => r() * 0.02, xgen: () => r() * 4 - 2,
        });
        ex.quantize_q8(p.x, p.xq, p.xs, cols);
        const xq = arena.i8(p.xq, cols).slice(), xsv = arena.f32(p.xs, cols / 32).slice();
        const ref = matvecRef(q, s, xq, xsv, rows, cols);
        // magnitude bound for the tolerance
        const mag = new Float64Array(rows);
        for (let i = 0; i < rows; i++) for (let b = 0; b < cols / 32; b++) {
          let d = 0;
          for (let k = 0; k < 32; k++) d += Math.abs(q[i * cols + b * 32 + k] * xq[b * 32 + k]);
          mag[i] += Math.abs(s[i * cols / 32 + b] * xsv[b]) * d;
        }
        const R4 = paddedRows(rows);
        const check = (rb, re) => {
          const y = arena.f32(p.y, R4 + 1);
          y.fill(-7);
          ex.matvec(VARIANTS[variant], p.q, p.s, p.xq, p.xs, p.y, cols, rb, re);
          const re4 = paddedRows(re); // kernels work on whole 4-row groups
          for (let i = 0; i <= R4; i++) {
            if (i < rb || i >= re4) { assert.equal(y[i], -7, `row ${i} outside [${rb},${re4}) written`); continue; }
            if (i >= rows) { assert.equal(y[i], 0, `padding row ${i}`); continue; }
            assert.ok(Math.abs(y[i] - ref[i]) <= 1e-5 * mag[i] + 1e-30, `${rows}x${cols} row ${i}: ${y[i]} vs ${ref[i]}`);
          }
        };
        check(0, rows);
        if (rows > 5) check(4, rows - 1);
        if (rows > 9) check(4, 8);
        arena.reset(m);
      }
    });

    test(`${build}/${variant}: integer dots are exact (unit scales, extreme values)`, async () => {
      const { ex, arena } = await instantiate(build);
      const r = rng(7);
      const gens = [
        { q: () => -127, x: () => -1 },
        { q: () => 127, x: () => -1 },
        { q: (i) => (i % 2 ? 127 : -127), x: (i) => (i % 3 ? 1 : -1) },
        { q: () => 0, x: () => 1 },
        { q: () => Math.floor(r() * 255) - 127, x: () => 0 },
        { q: () => Math.floor(r() * 255) - 127, x: () => r() * 2 - 1 },
      ];
      for (const [rows, cols] of [[5, 32], [9, 1024], [6, 96]]) {
        for (const g of gens) {
          const m = arena.mark();
          const { p, q } = setup(arena, rows, cols, { qgen: g.q, sgen: () => 1, xgen: g.x });
          ex.quantize_q8(p.x, p.xq, p.xs, cols);
          arena.f32(p.xs, cols / 32).fill(1);
          const xq = arena.i8(p.xq, cols).slice();
          ex.matvec(VARIANTS[variant], p.q, p.s, p.xq, p.xs, p.y, cols, 0, rows);
          assert.deepEqual([...arena.f32(p.y, rows)], [...matvecIntRef(q, xq, rows, cols)]);
          arena.reset(m);
        }
      }
    });
  }
}

test('relaxed_signed: behaviour follows the relaxed-dot probe', async () => {
  const sem = probeRelaxedDot();
  if (process.arch === 'x64') assert.equal(sem, 'unsigned-b');
  if (process.arch === 'arm64') assert.equal(sem, 'signed');
  const { ex, arena } = await instantiate('llm');
  const rows = 16, cols = 256, r = rng(3);
  const { p, q } = setup(arena, rows, cols, { qgen: () => Math.floor(r() * 255) - 127, sgen: () => 1, xgen: () => r() * 2 - 1 });
  ex.quantize_q8(p.x, p.xq, p.xs, cols);
  arena.f32(p.xs, cols / 32).fill(1);
  const exact = [...matvecIntRef(q, arena.i8(p.xq, cols).slice(), rows, cols)];
  ex.matvec(VARIANTS.relaxed_signed, p.q, p.s, p.xq, p.xs, p.y, cols, 0, rows);
  const got = [...arena.f32(p.y, rows)];
  if (sem === 'signed') assert.deepEqual(got, exact);
  if (sem === 'unsigned-b') assert.notDeepEqual(got, exact); // negative x lanes read as x+256
});

test('JS baseline matvec matches reference', () => {
  const r = rng(9), rows = 19, cols = 160;
  const q = Int8Array.from({ length: rows * cols }, () => Math.floor(r() * 255) - 127);
  const s = Float32Array.from({ length: rows * cols / 32 }, () => r() * 0.1);
  const { xq, xs } = quantizeQ8Ref(Float32Array.from({ length: cols }, () => r() - 0.5));
  const ref = matvecRef(q, s, xq, xs, rows, cols), y = matvecJs(q, s, xq, xs, new Float32Array(rows), cols);
  for (let i = 0; i < rows; i++) assert.ok(Math.abs(y[i] - ref[i]) <= 1e-5 * (Math.abs(ref[i]) + 1));
});

test('repackQ8_0 decodes GGUF blocks (f16 scale, int8, -128 clamp)', () => {
  const src = new Uint8Array(68);
  const dv = new DataView(src.buffer);
  dv.setUint16(0, 0x3c00, true); // 1.0
  dv.setUint16(34, 0xb800, true); // -0.5
  for (let k = 0; k < 32; k++) { src[2 + k] = (k - 16) & 0xff; src[36 + k] = k === 0 ? 0x80 : k; }
  const q = new Int8Array(256).fill(5), s = new Float32Array(8).fill(5); // 1 row -> padded to 4
  repackQ8_0(src, 1, 64, q, s);
  assert.deepEqual([...s], [1, 0, 0, 0, -0.5, 0, 0, 0]);
  assert.equal(q[0], -16); assert.equal(q[31], 15); assert.equal(q[128], -127); assert.equal(q[159], 31);
  assert.ok(q.subarray(32, 128).every((v) => v === 0) && q.subarray(160).every((v) => v === 0));
  assert.equal(f16ToF32(0x7bff), 65504); assert.equal(f16ToF32(0x0001), 2 ** -24);
  assert.equal(roundEven(2.5), 2); assert.equal(roundEven(-3.5), -4);
});

test('feature detection (Node)', () => {
  assert.equal(features.simd, true);
  assert.equal(features.relaxedSimd, true);
  assert.equal(features.threads, true);
  assert.equal(wasmBuildName(features), 'llm');
  assert.equal(wasmBuildName({ ...features, threads: false }), 'llm-st');
  assert.equal(wasmBuildName({ ...features, relaxedSimd: false }), 'llm-simd');
  assert.equal(wasmBuildName({ ...features, simd: false, relaxedSimd: false, threads: false }), 'llm-scalar-st');
});
