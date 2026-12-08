import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadWasm } from '../src/js/loader.js';
import { Arena, createMemory } from '../src/js/alloc.js';
import { VARIANTS, buildVariants, detectFeatures, probeRelaxedDot, qualifySignedKernel, wasmBuildName } from '../src/js/features.js';
import { quantizeQ8Ref, matvecRef, matvecIntRef, matvecJs, repackQ8_0, packQ8x8, paddedRows, roundEven, f16ToF32, f32ToF16, f16Round } from '../src/js/q8.js';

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

// Generate a row-major matrix + activation in JS, pack it (Q8_0x8, f16 scales) into wasm memory;
// returns pointers and the row-major JS data (scales already rounded to f16).
function setup(arena, rows, cols, { qgen, sgen, xgen }) {
  const nb = cols / 32, R8 = paddedRows(rows);
  const p = {
    q: arena.alloc(R8 * cols, 16), s: arena.alloc(R8 * nb * 2), x: arena.alloc(cols * 4),
    xq: arena.alloc(4 * cols, 16), xs: arena.alloc(nb * 4), y: arena.alloc(R8 * 4 + 64),
  };
  const q = Int8Array.from({ length: rows * cols }, (_, i) => qgen(i));
  const s = Float32Array.from({ length: rows * nb }, (_, i) => f16Round(sgen(i)));
  const x = Float32Array.from({ length: cols }, (_, i) => xgen(i));
  packQ8x8(q, s, rows, cols, arena.i8(p.q, R8 * cols), new Uint16Array(arena.memory.buffer, p.s, R8 * nb));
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
      const px = arena.alloc(n * 4), pq = arena.alloc(4 * n), ps = arena.alloc(n / 8);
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
        const R8 = paddedRows(rows);
        const check = (rb, re) => {
          const y = arena.f32(p.y, R8 + 1);
          y.fill(-7);
          ex.matvec(VARIANTS[variant], p.q, p.s, p.xq, p.xs, p.y, cols, rb, re);
          const re8 = paddedRows(re); // kernels work on whole 8-row groups
          for (let i = 0; i <= R8; i++) {
            if (i < rb || i >= re8) { assert.equal(y[i], -7, `row ${i} outside [${rb},${re8}) written`); continue; }
            if (i >= rows) { assert.equal(y[i], 0, `padding row ${i}`); continue; }
            assert.ok(Math.abs(y[i] - ref[i]) <= 1e-5 * mag[i] + 1e-30, `${rows}x${cols} row ${i}: ${y[i]} vs ${ref[i]}`);
          }
        };
        check(0, rows);
        if (rows > 9) check(8, rows - 1);
        if (rows > 17) check(8, 16);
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

// Qualification fills arena scratch with random matrices; model data allocated there afterwards (descriptor,
// layer records) must not inherit them. Forced to run on any CPU: on x86 it stops at the first mismatch.
test('qualifySignedKernel leaves the arena memory it used zeroed', async () => {
  const { ex, arena } = await instantiate('llm');
  const ctl = arena.alloc(512, 64);
  arena.u8(ctl, 512).fill(0);
  const mark = arena.mark();
  const r = qualifySignedKernel({ relaxedDot: 'signed' }, { exports: ex, arena, ctl });
  assert.equal(typeof r.ok, 'boolean');
  assert.equal(arena.mark(), mark);
  const used = arena.u8(mark, arena.memory.buffer.byteLength - mark);
  assert.equal(used.findIndex((v) => v !== 0), -1, 'qualification scratch left in the arena');
});

// matmul_mt (prefill: 4-token register blocks + per-token tail) on n tokens with unit scales must
// give exact integer dots. relaxed_signed (ARM SDOT path) is only exercised with x >= 0 here:
// there the signed and the x86 unsigned-b relaxed-dot semantics agree, so its layout/indexing is
// tested on every platform (negative x is covered at runtime by qualifySignedKernel).
for (const [variant, nonneg] of [['relaxed', false], ['relaxed_signed', true], ['simd', false], ['scalar', false]]) {
  test(`llm/${variant}: matmul_mt (n tokens, 4-token blocks + tail) gives exact integer dots`, async () => {
    const { ex, arena } = await instantiate('llm');
    const r = rng(variant.length);
    const rows = 40, cols = 256, n = 7, nb = cols / 32, R8 = paddedRows(rows);
    const q = Int8Array.from({ length: rows * cols }, () => Math.floor(r() * 255) - 127);
    const p = { q: arena.alloc(R8 * cols, 16), s: arena.alloc(R8 * nb * 2), x: arena.alloc(n * cols * 4), xq: arena.alloc(n * 4 * cols, 16),
      xs: arena.alloc(n * nb * 4), y: arena.alloc(n * R8 * 4), ctl: arena.alloc(512, 64) };
    arena.u8(p.ctl, 512).fill(0);
    packQ8x8(q, new Float32Array(rows * nb).fill(1), rows, cols, arena.i8(p.q, R8 * cols), new Uint16Array(arena.memory.buffer, p.s, R8 * nb));
    const xqs = [];
    for (let t = 0; t < n; t++) {
      arena.f32(p.x + t * cols * 4, cols).set(Float32Array.from({ length: cols }, () => (nonneg ? r() * 2 : r() * 4 - 2)));
      ex.quantize_q8(p.x + t * cols * 4, p.xq + t * 4 * cols, p.xs + t * nb * 4, cols);
      arena.f32(p.xs + t * nb * 4, nb).fill(1);
      xqs.push(arena.i8(p.xq + t * 4 * cols, cols).slice());
    }
    ex.matmul_mt(VARIANTS[variant], p.q, p.s, p.xq, p.xs, p.y, rows, cols, R8 * 4, n, 0, 1, p.ctl, 0);
    for (let t = 0; t < n; t++) assert.deepEqual([...arena.f32(p.y + t * R8 * 4, rows)], [...matvecIntRef(q, xqs[t], rows, cols)], `token ${t}`);
  });
}

test('JS baseline matvec matches reference', () => {
  const r = rng(9), rows = 19, cols = 160;
  const q = Int8Array.from({ length: rows * cols }, () => Math.floor(r() * 255) - 127);
  const s = Float32Array.from({ length: rows * cols / 32 }, () => r() * 0.1);
  const { xq, xs } = quantizeQ8Ref(Float32Array.from({ length: cols }, () => r() - 0.5));
  const ref = matvecRef(q, s, xq, xs, rows, cols), y = matvecJs(q, s, xq, xs, new Float32Array(rows), cols);
  for (let i = 0; i < rows; i++) assert.ok(Math.abs(y[i] - ref[i]) <= 1e-5 * (Math.abs(ref[i]) + 1));
});

test('repackQ8_0 decodes GGUF blocks (f16 scale, int8, -128 clamp, negative scales)', () => {
  const src = new Uint8Array(68);
  const dv = new DataView(src.buffer);
  dv.setUint16(0, 0x3c00, true); // 1.0
  dv.setUint16(34, 0xb800, true); // -0.5 -> stored as 0.5 with negated weights
  for (let k = 0; k < 32; k++) { src[2 + k] = (k - 16) & 0xff; src[36 + k] = k === 0 ? 0x80 : k; }
  const q = new Int8Array(512).fill(5), s = new Uint16Array(16).fill(5); // 1 row -> padded to 8
  repackQ8_0(src, 1, 64, q, s);
  assert.deepEqual([...s], [0x3c00, 0, 0, 0, 0, 0, 0, 0, 0x3800, 0, 0, 0, 0, 0, 0, 0]);
  // column c of block b, row 0: b*256 + (c>>2)*16 + (c&3)
  assert.equal(q[0], -16); assert.equal(q[115], 15); assert.equal(q[256], 127); assert.equal(q[256 + 115], -31);
  const row0 = new Set([...Array(64).keys()].map((c) => (c >> 5) * 256 + ((c >> 2) & 7) * 16 + (c & 3)));
  assert.ok(q.every((v, i) => row0.has(i) || v === 0), 'other rows are zero');
  assert.equal(f16ToF32(0x7bff), 65504); assert.equal(f16ToF32(0x0001), 2 ** -24);
  for (const v of [1, -0.5, 65504, 2 ** -24, 3 * 2 ** -25, 0.1, 1e-7, 1e9, 0]) assert.equal(f32ToF16(f16ToF32(f32ToF16(v))), f32ToF16(v));
  assert.equal(f32ToF16(1 + 2 ** -11), 0x3c00); // tie -> even
  assert.equal(f32ToF16(1 + 3 * 2 ** -11), 0x3c02);
  assert.equal(roundEven(2.5), 2); assert.equal(roundEven(-3.5), -4);
});

test('kernel region of llm.wat matches scripts/gen-kernels.mjs', async () => {
  const { execFileSync } = await import('node:child_process');
  execFileSync(process.execPath, [new URL('../scripts/gen-kernels.mjs', import.meta.url).pathname.replace(/^\/(\w:)/, '$1'), '--check'], { stdio: 'pipe' });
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
