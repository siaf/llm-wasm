import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { createRuntime } from '../src/js/runtime.js';
import { VARIANTS } from '../src/js/features.js';

const MAXT = Math.min(16, navigator.hardwareConcurrency || 4);
const rt = await createRuntime({ threads: MAXT, initialMB: 32 });
after(() => rt.close());

function rng(seed) {
  return () => ((seed = (Math.imul(seed ^ (seed >>> 15), 0x2c1b3c6d) + 0x6d2b79f5) >>> 0) / 4294967296);
}

function setup(rows, cols, seed) {
  const a = rt.arena, r = rng(seed), nb = cols / 32, R4 = (rows + 7) & ~7;
  const p = { q: a.alloc(R4 * cols), s: a.alloc(R4 * nb * 2), x: a.alloc(cols * 4), xq: a.alloc(4 * cols), xs: a.alloc(nb * 4), y: a.alloc(R4 * 4), y1: a.alloc(R4 * 4) };
  // random data straight into the Q8_0x4 buffers (layout is irrelevant for these tests)
  a.i8(p.q, R4 * cols).forEach((_, i, v) => { v[i] = Math.floor(r() * 255) - 127; });
  new Uint16Array(a.memory.buffer, p.s, R4 * nb).forEach((_, i, v) => { v[i] = 0x1800 + Math.floor(r() * 0x800); }); // f16 scales ~ 2^-9..2^-8
  a.f32(p.x, cols).forEach((_, i, v) => { v[i] = r() * 2 - 1; });
  // single-thread reference on the main thread
  rt.exports.quantize_q8(p.x, p.xq, p.xs, cols);
  return p;
}

const threadCounts = [...new Set([1, 2, 3, 5, 8, MAXT])].filter((n) => n <= MAXT);

test('pool + barrier + dynamic counter: stress_mt has no races', async () => {
  const rows = 157, cnt = rt.arena.alloc(rows * 4);
  for (const n of threadCounts) {
    for (const chunk of [1, 4, 13, 64, 1000]) {
      rt.arena.i32(cnt, rows).fill(0);
      const iters = 2000;
      const errs = await rt.run('stress_mt', [rt.ctl, cnt, rows, chunk, iters, '$tid', '$n'], n);
      assert.deepEqual(errs, new Array(n).fill(0), `n=${n} chunk=${chunk}`);
      assert.ok(rt.arena.i32(cnt, rows).every((v) => v === iters), `n=${n} chunk=${chunk} counts`);
    }
  }
});

for (const variant of ['relaxed', 'simd', 'scalar']) {
  test(`${variant}: matvec_mt is bit-identical to single-thread for every split`, async () => {
    for (const [rows, cols] of [[1003, 1024], [3, 64], [64, 3072], [13, 32]]) {
      const m = rt.arena.mark();
      const p = setup(rows, cols, rows + cols);
      rt.exports.matvec(VARIANTS[variant], p.q, p.s, p.xq, p.xs, p.y, cols, 0, rows);
      const ref = rt.arena.f32(p.y, rows).slice();
      for (const n of threadCounts) {
        for (const chunk of [0, -1, 4, 7, 32, 256]) { // 0: static + stealing, -1: plain static
          rt.arena.f32(p.y1, rows).fill(NaN);
          await rt.run('quantize_mt', [p.x, p.xq, p.xs, cols, '$tid', '$n', rt.ctl], n);
          await rt.run('matvec_mt', [VARIANTS[variant], p.q, p.s, p.xq, p.xs, p.y1, rows, cols, '$tid', '$n', rt.ctl, chunk], n);
          assert.deepEqual(rt.arena.f32(p.y1, rows), ref, `${rows}x${cols} n=${n} chunk=${chunk}`);
        }
      }
      rt.arena.reset(m);
    }
  });
}

test('bench_matvec: many back-to-back (quantize + matvec + barrier) iterations stay correct', async () => {
  const rows = 515, cols = 1024;
  const p = setup(rows, cols, 5);
  rt.exports.matvec(VARIANTS.relaxed, p.q, p.s, p.xq, p.xs, p.y, cols, 0, rows);
  const ref = rt.arena.f32(p.y, rows).slice();
  for (const chunk of [0, -1, 8]) {
    rt.arena.f32(p.y1, rows).fill(NaN);
    const ms = await rt.run('bench_matvec', [VARIANTS.relaxed, p.q, p.s, 0, 0, 1, p.x, p.xq, p.xs, p.y1, rows, cols, 3000, '$tid', '$n', rt.ctl, chunk], MAXT);
    assert.equal(ms.length, MAXT);
    assert.ok(ms[0] > 0);
    assert.deepEqual(rt.arena.f32(p.y1, rows), ref);
  }
});

test('autotune picks one of the candidates', async () => {
  const r = await rt.pool.autotune(async (n) => 4 / n + n, { candidates: [1, 2, 4] });
  assert.equal(r.threads, 2);
  assert.equal(rt.pool.threads, 2);
  rt.pool.threads = MAXT;
});

test('single-thread fallback build (non-shared memory, no workers) runs the same entry points', async () => {
  const st = await createRuntime({ build: 'llm-st', initialMB: 8 });
  try {
    assert.equal(st.pool, null);
    assert.equal(st.memory.buffer instanceof SharedArrayBuffer, false);
    const a = st.arena, rows = 37, cols = 256, nb = cols / 32, R4 = 40, r = rng(11); // R4: rows padded to 8
    const p = { q: a.alloc(R4 * cols), s: a.alloc(R4 * nb * 2), x: a.alloc(cols * 4), xq: a.alloc(4 * cols), xs: a.alloc(nb * 4), y: a.alloc(R4 * 4), y1: a.alloc(R4 * 4) };
    a.i8(p.q, R4 * cols).forEach((_, i, v) => { v[i] = Math.floor(r() * 255) - 127; });
    new Uint16Array(a.memory.buffer, p.s, R4 * nb).fill(0x211f); // f16 ~0.01
    a.f32(p.x, cols).forEach((_, i, v) => { v[i] = r() - 0.5; });
    st.exports.quantize_q8(p.x, p.xq, p.xs, cols);
    st.exports.matvec(VARIANTS[st.variant], p.q, p.s, p.xq, p.xs, p.y, cols, 0, rows);
    await st.run('quantize_mt', [p.x, p.xq, p.xs, cols, '$tid', '$n', st.ctl]);
    await st.run('matvec_mt', [VARIANTS[st.variant], p.q, p.s, p.xq, p.xs, p.y1, rows, cols, '$tid', '$n', st.ctl, 8]);
    assert.deepEqual(a.f32(p.y1, rows), a.f32(p.y, rows));
  } finally {
    st.close();
  }
});

// Safari caps navigator.hardwareConcurrency (8 on a 16-core M4 Max) and has no relaxed SIMD: its decode was fastest on
// 8 threads, but the autotune only tried up to half the pool (4)
test('thread autotune candidates: a small pool tries all of it for decode, a large one up to half', async () => {
  const { tuneCandidates } = await import('../src/js/engine.js');
  assert.deepEqual(tuneCandidates(8).decode, [1, 2, 3, 4, 6, 8]);
  assert.deepEqual(tuneCandidates(4).decode, [1, 2, 3, 4]);
  assert.deepEqual(tuneCandidates(16).decode, [1, 2, 3, 4, 6, 8]);
  assert.deepEqual(tuneCandidates(12).decode, [1, 2, 3, 4, 6]);
  assert.deepEqual(tuneCandidates(16).prefill, [8, 12, 16]);
  assert.deepEqual(tuneCandidates(8).prefill, [4, 6, 8]);
});
