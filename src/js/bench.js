// Q8_0 matvec benchmark (browser + Node). Shapes are Qwen3-0.6B's.
import { VARIANTS, buildVariants } from './features.js';
import { matvecJs } from './q8.js';
import { defaultCandidates } from './pool.js';

export const LAYERS = 28;
export const SHAPES = [
  { name: 'q', rows: 2048, cols: 1024 },
  { name: 'k', rows: 1024, cols: 1024 },
  { name: 'v', rows: 1024, cols: 1024 },
  { name: 'o', rows: 1024, cols: 2048 },
  { name: 'gate', rows: 3072, cols: 1024 },
  { name: 'up', rows: 3072, cols: 1024 },
  { name: 'down', rows: 1024, cols: 3072 },
  { name: 'lm_head', rows: 151936, cols: 1024 },
];
const MAX_ROWS = 151936, MAX_COLS = 3072;
// Every config cycles through as many copies of its matrix as fit in Q_REGION (>= the
// biggest matrix, ~10x the L3), so weights stream from DRAM as in real decoding.
const Q_REGION = 160 << 20, S_REGION = Q_REGION / 8;

export const weightBytes = (rows, cols) => rows * cols + (rows * cols) / 16; // int8 + f16 scales
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };

export function setupBench(rt) {
  const a = rt.arena;
  const buf = {
    q: a.alloc(Q_REGION), s: a.alloc(S_REGION), x: a.alloc(MAX_COLS * 4),
    xq: a.alloc(3 * MAX_COLS), xs: a.alloc(MAX_COLS / 8), y: a.alloc(MAX_ROWS * 4),
  };
  let seed = 0x9e3779b9;
  const rnd = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return seed >>> 0; };
  const step = 1 << 24;
  for (let off = 0; off < Q_REGION; off += step) {
    const v = a.i8(buf.q + off, step);
    for (let i = 0; i < step; i++) v[i] = (rnd() % 255) - 127;
  }
  const s = new Uint16Array(a.memory.buffer, buf.s, S_REGION / 2); // f16 scales in [2^-10, 2^-6)
  for (let i = 0; i < s.length; i++) s[i] = 0x1400 + (rnd() % 0x1000);
  const x = a.f32(buf.x, MAX_COLS);
  for (let i = 0; i < x.length; i++) x[i] = (rnd() / 2 ** 32) * 2 - 1;
  return buf;
}

// Median ms per (quantize + matvec) over `reps` timed runs of >= minMs each, measured
// inside wasm by thread 0 (no postMessage overhead).
export async function measure(rt, buf, { variant, rows, cols, threads, chunk = 0, minMs = 100, reps = 5 }) {
  if (variant === 'js') return measureJs(rt, buf, { rows, cols, minMs, reps });
  const ncopy = Math.max(1, Math.floor(Q_REGION / (rows * cols)));
  const run = async (iters) => (await rt.run('bench_matvec', [VARIANTS[variant], buf.q, buf.s, rows * cols, (rows * cols) / 8,
    ncopy, buf.x, buf.xq, buf.xs, buf.y, rows, cols, iters, '$tid', '$n', rt.ctl, chunk], threads))[0];
  await run(Math.min(ncopy, 4));
  const est = (await run(2)) / 2;
  const iters = Math.max(1, Math.min(200000, Math.ceil(minMs / Math.max(est, 1e-3))));
  const times = [];
  for (let r = 0; r < reps; r++) times.push((await run(iters)) / iters);
  return median(times);
}

// ms per full pass over the 160 MB weight region with plain v128 loads (-1 if unsupported).
async function measureRead(rt, buf, threads, minMs, reps) {
  const run = async (iters) => (await rt.run('bench_read', [buf.q, Q_REGION, iters, '$tid', '$n', rt.ctl], threads))[0];
  const est = await run(2) / 2;
  if (est < 0) return -1;
  const iters = Math.max(1, Math.ceil(minMs / est));
  const times = [];
  for (let r = 0; r < reps; r++) times.push((await run(iters)) / iters);
  return median(times);
}

function measureJs(rt, buf, { rows, cols, minMs, reps }) {
  const a = rt.arena, n = rows * cols, ncopy = Math.max(1, Math.floor(Q_REGION / n));
  rt.exports.quantize_q8(buf.x, buf.xq, buf.xs, cols);
  const xq = a.i8(buf.xq, cols), xs = a.f32(buf.xs, cols / 32), y = a.f32(buf.y, rows);
  const views = Array.from({ length: Math.min(ncopy, 64) }, (_, k) => [a.i8(buf.q + k * n, n), a.f32(buf.s + (k * n) / 8, n / 32)]);
  let k = 0;
  const one = () => { const [q, s] = views[k]; k = (k + 1) % views.length; matvecJs(q, s, xq, xs, y, cols, 0, rows); };
  one();
  let t = performance.now(); one(); one();
  const iters = Math.max(1, Math.ceil(minMs / ((performance.now() - t) / 2)));
  const times = [];
  for (let r = 0; r < reps; r++) {
    t = performance.now();
    for (let i = 0; i < iters; i++) one();
    times.push((performance.now() - t) / iters);
  }
  return median(times);
}

// Decode upper bound from per-shape ms: 28 x (q+k+v+o+gate+up+down) + lm_head.
export function decodeEstimate(msByShape) {
  const layer = SHAPES.filter((s) => s.name !== 'lm_head').reduce((t, s) => t + msByShape[s.name], 0);
  const ms = LAYERS * layer + msByShape.lm_head;
  return { msPerToken: ms, tokPerSec: 1000 / ms };
}

export async function runBench(rt, { quick = false, log = () => {}, onResult = () => {}, shapes = SHAPES, variants } = {}) {
  const t0 = performance.now();
  const minMs = quick ? 40 : 100, reps = quick ? 3 : 5;
  const maxT = rt.maxThreads;
  variants ??= [...(rt.signed.ok ? ['relaxed_signed'] : []), ...buildVariants(rt.buildName), 'js'];
  const best = variants[0] === 'js' ? 'scalar' : variants[0];
  log(`build=${rt.buildName} kernel=${rt.variant} threads<=${maxT} signed=${rt.signed.ok} (${rt.signed.reason})`);
  log('filling 180 MB of random weights...');
  const buf = setupBench(rt);
  const gate = SHAPES.find((s) => s.name === 'gate');

  // 1. thread-count auto-tune (dynamic chunking, gate shape) with the chosen kernel
  let tune = { threads: 1, timings: [] };
  if (rt.pool) {
    tune = await rt.pool.autotune((n) => measure(rt, buf, { variant: best, ...gate, threads: n, chunk: 32, minMs, reps: 3 }));
    log(`autotune (${best}, gate 3072x1024): ` + tune.timings.map((t) => `${t.threads}t=${t.ms.toFixed(4)}ms`).join(' ') + ` -> ${tune.threads}`);
  }
  // 1b. pure-read bandwidth ceiling (same threads + barriers, no compute)
  const readBw = [];
  for (const n of rt.pool ? defaultCandidates(maxT) : [1]) {
    const ms = await measureRead(rt, buf, n, minMs, reps);
    if (ms > 0) readBw.push({ threads: n, ms, gbps: Q_REGION / ms / 1e6 });
  }
  if (readBw.length) log('wasm read bandwidth (160 MB, v128 loads): ' + readBw.map((r) => `${r.threads}t=${r.gbps.toFixed(1)}`).join(' ') + ' GB/s');

  // 2. dynamic chunk-size sweep at the tuned thread count
  let chunk = 32;
  const chunkSweep = [];
  if (rt.pool && tune.threads > 1) {
    for (const c of [8, 16, 32, 64, 128, 256]) {
      let ms = 0;
      for (const sh of [gate, SHAPES.at(-1)]) ms += (await measure(rt, buf, { variant: best, ...sh, threads: tune.threads, chunk: c, minMs, reps: 3 })) / weightBytes(sh.rows, sh.cols);
      chunkSweep.push({ chunk: c, score: ms });
    }
    chunk = chunkSweep.reduce((a, b) => (b.score < a.score ? b : a)).chunk;
    log(`chunk sweep: ${chunkSweep.map((c) => `${c.chunk}`).join(',')} -> ${chunk}`);
  }

  // 3. main matrix
  const threadList = [...new Set([1, 2, 4, 8, 16].filter((n) => n <= maxT).concat(tune.threads))].sort((a, b) => a - b);
  const results = [];
  for (const variant of variants) {
    const tl = variant === 'js' ? [1] : variant === 'scalar' ? [...new Set([1, tune.threads])] : threadList;
    for (const threads of tl) {
      for (const mode of threads === 1 ? ['static'] : ['static', 'dynamic']) {
        for (const sh of shapes) {
          const ms = await measure(rt, buf, { variant, rows: sh.rows, cols: sh.cols, threads, chunk: mode === 'dynamic' ? chunk : 0, minMs, reps });
          const r = { shape: sh.name, rows: sh.rows, cols: sh.cols, variant, threads, mode, auto: threads === tune.threads,
            ms, gbps: weightBytes(sh.rows, sh.cols) / ms / 1e6 };
          results.push(r);
          onResult(r);
        }
      }
    }
  }

  // 4. decode estimates per (variant, threads, mode)
  const decode = [];
  const keys = new Map();
  for (const r of results) {
    const k = `${r.variant}|${r.threads}|${r.mode}`;
    if (!keys.has(k)) keys.set(k, { variant: r.variant, threads: r.threads, mode: r.mode, by: {} });
    keys.get(k).by[r.shape] = r.ms;
  }
  for (const v of keys.values()) {
    if (SHAPES.every((s) => s.name in v.by)) decode.push({ variant: v.variant, threads: v.threads, mode: v.mode, ...decodeEstimate(v.by) });
  }
  return {
    date: new Date().toISOString(), env: rt.features.env, features: rt.features, build: rt.buildName, kernel: rt.variant,
    signed: rt.signed, autotune: tune, readBw, chunk, chunkSweep, results, decode, seconds: (performance.now() - t0) / 1000,
  };
}

// Plain-text tables (console / README).
export function formatResults(res) {
  const lines = [];
  if (res.readBw?.length) {
    const best = res.readBw.reduce((a, b) => (b.gbps > a.gbps ? b : a));
    lines.push(`wasm pure-read bandwidth (GB/s): ${res.readBw.map((r) => `${r.threads}t ${r.gbps.toFixed(1)}`).join(', ')}; best ${best.gbps.toFixed(1)} @ ${best.threads}t`);
  }
  lines.push(`autotuned threads: ${res.autotune.threads}, dynamic chunk: ${res.chunk} rows`);
  const variants = [...new Set(res.results.map((r) => r.variant))];
  for (const v of variants) {
    const rows = res.results.filter((r) => r.variant === v);
    const cfgs = [...new Set(rows.map((r) => `${r.threads}t ${r.mode}`))];
    const shapes = [...new Set(rows.map((r) => r.shape))];
    lines.push(`\n${v}: ms per matvec (GB/s)`);
    lines.push(['config'.padEnd(14), ...shapes.map((s) => s.padStart(17))].join(''));
    for (const c of cfgs) {
      const cells = shapes.map((s) => {
        const r = rows.find((r) => r.shape === s && `${r.threads}t ${r.mode}` === c);
        return (r ? `${r.ms.toFixed(r.ms < 1 ? 4 : 2)} (${r.gbps.toFixed(1)})` : '-').padStart(17);
      });
      lines.push([c.padEnd(14), ...cells].join(''));
    }
  }
  lines.push('\ndecode estimate (28 layers + lm_head):');
  for (const d of [...res.decode].sort((a, b) => a.msPerToken - b.msPerToken)) {
    lines.push(`  ${d.variant.padEnd(15)} ${String(d.threads).padStart(2)}t ${d.mode.padEnd(8)} ${d.msPerToken.toFixed(2).padStart(9)} ms/token  ${d.tokPerSec.toFixed(1).padStart(7)} tok/s`);
  }
  return lines.join('\n');
}
