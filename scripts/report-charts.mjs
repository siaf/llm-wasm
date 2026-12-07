// Zero-dependency SVG charts for the benchmark report (docs/img/*.svg) from the results JSON.
//
//   node scripts/report-charts.mjs [--compare results/compare-<date>.json] [--lifecycle results/lifecycle-<date>.json]
//     [--size-json file | (runs scripts/size.mjs --json)] [--out docs/img]
//     [--before-compare f] [--before-regimes f] [--before-lifecycle f] [--before-size f]   adds
//     llm.wasm's numbers from an earlier run as an extra "llm.wasm v1" series (before/after charts)
//     [--regimes f] [--prefix v2-]   (file name prefix of every chart written)
//     (--lifecycle none / --regimes none: skip those charts)
//
// Charts: decode tok/s and prefill tok/s per thread count (median bars, min–max whiskers),
// TTFT, code size (log scale), lifecycle load times.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import { root, parseArgs } from './lib/common.mjs';

const a = parseArgs();
const latest = (prefix) => {
  const f = readdirSync(join(root, 'results')).filter((x) => x.startsWith(prefix) && x.endsWith('.json')).sort().pop();
  return f ? join(root, 'results', f) : null;
};
const comparePath = a.compare ?? latest('compare-');
const lifecyclePath = a.lifecycle === 'none' ? null : a.lifecycle ?? latest('lifecycle-');
const outDir = join(root, a.out ?? 'docs/img');
mkdirSync(outDir, { recursive: true });

const COLORS = { llmwasm_v1: '#93c5fd', llmwasm: '#2563eb', wllama: '#f59e0b', llamacpp: '#16a34a', llmasm: '#dc2626', llamacppwsl: '#86efac' };
const LABELS = { llmwasm_v1: 'llm.wasm v1, before (Chromium)', llmwasm: 'llm.wasm (Chromium)', wllama: 'wllama 4.0 (Chromium)', llamacpp: 'llama.cpp native (Windows)', llmasm: 'llm.asm (WSL2)', llamacppwsl: 'llama.cpp native (WSL2)' };
const hasBefore = ['before-compare', 'before-regimes', 'before-lifecycle', 'before-size'].some((k) => a[k]);
if (hasBefore) { LABELS.llmwasm_v1 = 'llm.wasm v1, before (Chromium)'; LABELS.llmwasm = 'llm.wasm v2, after (Chromium)'; }
const prefix = a.prefix ?? '';
const BEFORE_NOTE = 'bars: median; whiskers: min–max. llm.wasm v1 = earlier session; the other engines moved ±5–10 % between sessions (compare ratios).';
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const FONT = 'font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif"';

function niceMax(v) {
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

/** Grouped vertical bars: groups = x categories, series = engines; values {median,min,max}. */
function groupedBars({ title, subtitle, yLabel, groups, series, get, digits = 0, note = 'bars: median; whiskers: min–max over runs. Thread label: requested (auto = each engine\'s own default).' }) {
  const legendW = (s) => 34 + LABELS[s].length * 6.6;
  const legendRows = series.reduce((acc, s) => { if (acc.x + legendW(s) > 790) { acc.rows++; acc.x = 0; } acc.x += legendW(s); return acc; }, { rows: 1, x: 0 }).rows;
  const W = 860, H = 420 + legendRows * 20, L = 70, R = 20, T = 70, B = 75 + legendRows * 20;
  const pw = W - L - R, ph = H - T - B;
  let vmax = 0;
  for (const g of groups) for (const s of series) { const v = get(s, g); if (v) vmax = Math.max(vmax, v.max ?? v.median); }
  const ymax = niceMax(vmax * 1.08 || 1);
  const y = (v) => T + ph - (v / ymax) * ph;
  const gw = pw / groups.length, bw = Math.min(34, (gw * 0.8) / series.length);
  const out = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" ${FONT}>`,
    `<rect width="${W}" height="${H}" fill="#fff"/>`,
    `<text x="${L}" y="28" font-size="18" font-weight="600" fill="#111">${esc(title)}</text>`,
    `<text x="${L}" y="49" font-size="12" fill="#555">${esc(subtitle)}</text>`];
  for (let i = 0; i <= 5; i++) {
    const v = (ymax * i) / 5;
    out.push(`<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="#e5e7eb"/>`,
      `<text x="${L - 8}" y="${y(v) + 4}" font-size="11" text-anchor="end" fill="#555">${+v.toFixed(1)}</text>`);
  }
  out.push(`<text transform="translate(18 ${T + ph / 2}) rotate(-90)" font-size="12" text-anchor="middle" fill="#333">${esc(yLabel)}</text>`);
  groups.forEach((g, gi) => {
    const gx = L + gi * gw + (gw - bw * series.length) / 2;
    series.forEach((s, si) => {
      const v = get(s, g);
      const x = gx + si * bw;
      if (!v) { out.push(`<text x="${x + bw / 2}" y="${T + ph - 4}" font-size="9" text-anchor="middle" fill="#999">n/a</text>`); return; }
      out.push(`<rect x="${x + 1}" y="${y(v.median)}" width="${bw - 2}" height="${T + ph - y(v.median)}" fill="${COLORS[s]}"><title>${esc(LABELS[s])} ${g.label}: ${v.median.toFixed(digits)} (${v.min.toFixed(digits)}–${v.max.toFixed(digits)})</title></rect>`);
      if (v.n > 1 && v.max > v.min) {
        const cx = x + bw / 2;
        out.push(`<line x1="${cx}" x2="${cx}" y1="${y(v.max)}" y2="${y(v.min)}" stroke="#111" stroke-width="1"/>`,
          `<line x1="${cx - 4}" x2="${cx + 4}" y1="${y(v.max)}" y2="${y(v.max)}" stroke="#111"/>`,
          `<line x1="${cx - 4}" x2="${cx + 4}" y1="${y(v.min)}" y2="${y(v.min)}" stroke="#111"/>`);
      }
      out.push(`<text x="${x + bw / 2}" y="${y(v.max ?? v.median) - 4}" font-size="9.5" text-anchor="middle" fill="#222">${v.median.toFixed(digits)}</text>`);
    });
    out.push(`<text x="${L + gi * gw + gw / 2}" y="${T + ph + 18}" font-size="12.5" text-anchor="middle" fill="#111">${esc(g.label)}</text>`);
  });
  out.push(`<line x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}" stroke="#333"/>`);
  let lx = L, ly = H - 18 - legendRows * 20;
  series.forEach((s) => {
    if (lx > L && lx - L + legendW(s) > 790) { lx = L; ly += 20; }
    out.push(`<rect x="${lx}" y="${ly}" width="12" height="12" fill="${COLORS[s]}"/>`, `<text x="${lx + 17}" y="${ly + 10}" font-size="12" fill="#222">${esc(LABELS[s])}</text>`);
    lx += legendW(s);
  });
  out.push(`<text x="${L}" y="${H - 8}" font-size="10.5" fill="#666">${esc(note)}</text>`);
  out.push('</svg>');
  return out.join('\n');
}

/** Horizontal bars, log-scale x (sizes from ~4 KB to ~16 MB). */
function hbarsLog({ title, subtitle, rows }) {
  const W = 860, rowH = 30, T = 70, L = 330, R = 110;
  const H = T + rows.length * rowH + 50;
  const lo = 1024, hi = niceMax(Math.max(...rows.map((r) => r.value)) * 1.5);
  const x = (v) => L + ((Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo))) * (W - L - R);
  const fmt = (b) => (b >= 2 ** 20 ? `${(b / 2 ** 20).toFixed(1)} MiB` : `${(b / 1024).toFixed(1)} KiB`);
  const out = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" ${FONT}>`,
    `<rect width="${W}" height="${H}" fill="#fff"/>`,
    `<text x="20" y="28" font-size="18" font-weight="600" fill="#111">${esc(title)}</text>`,
    `<text x="20" y="49" font-size="12" fill="#555">${esc(subtitle)}</text>`];
  for (let p = 10; 2 ** p <= hi; p += 2) {
    const v = 2 ** p;
    if (v < lo) continue;
    out.push(`<line x1="${x(v)}" x2="${x(v)}" y1="${T - 6}" y2="${T + rows.length * rowH}" stroke="#e5e7eb"/>`,
      `<text x="${x(v)}" y="${T + rows.length * rowH + 16}" font-size="10.5" text-anchor="middle" fill="#555">${fmt(v)}</text>`);
  }
  rows.forEach((r, i) => {
    const yy = T + i * rowH;
    out.push(`<text x="${L - 8}" y="${yy + 18}" font-size="12" text-anchor="end" fill="#111">${esc(r.label)}</text>`,
      `<rect x="${L}" y="${yy + 5}" width="${Math.max(1, x(r.value) - L)}" height="${rowH - 10}" fill="${r.color}"/>`,
      `<text x="${x(r.value) + 6}" y="${yy + 18}" font-size="11.5" fill="#222">${fmt(r.value)}</text>`);
  });
  out.push(`<text x="20" y="${H - 8}" font-size="10.5" fill="#666">log scale; uncompressed bytes on disk / over the wire before compression</text>`, '</svg>');
  return out.join('\n');
}

const written = [];
const save = (name, svg) => { writeFileSync(join(outDir, prefix + name), svg + '\n'); written.push(prefix + name); };

// rows of llm.wasm from an earlier result file, relabelled as the "llmwasm_v1" series
const beforeRows = (path, pick) => {
  if (!path) return null;
  try { return pick(JSON.parse(readFileSync(path, 'utf8'))); } catch (e) { console.error(`${path}: ${e.message}`); return null; }
};
if (comparePath) {
  const R = JSON.parse(readFileSync(comparePath, 'utf8'));
  const B = beforeRows(a['before-compare'], (x) => x.models);
  for (const M of Object.values(R.models)) {
    const bm = B?.[M.file];
    if (bm) M.summary = [...bm.summary.filter((r) => r.engine === 'llmwasm').map((r) => ({ ...r, engine: 'llmwasm_v1' })), ...M.summary];
    const tag = Object.keys(R.models).length > 1 ? `-${M.file.replace(/\.gguf$/, '')}` : '';
    const engines = [...new Set(M.summary.map((r) => r.engine))].filter((e) => COLORS[e]);
    const groups = R.opts.threads.map((t) => ({ key: t, label: t === 'auto' ? 'auto' : `${t} thread${t === 1 ? '' : 's'}` }));
    const row = (e, g) => M.summary.find((r) => r.engine === e && r.threads === g.key && !r.error);
    const sub = `${M.file}, ${M.promptTokens}-token raw prompt, ${R.opts.gen} greedy tokens, ${R.opts.runs} runs per config, ${R.date.slice(0, 10)}, ${R.machine.cpu}`;
    save(`decode${tag}.svg`, groupedBars({ title: 'Decode throughput (tokens/s, higher is better)', subtitle: sub, yLabel: 'decode tok/s', note: bm ? BEFORE_NOTE : undefined, groups, series: engines, get: (e, g) => row(e, g)?.decodeTokS, digits: 1 }));
    save(`prefill${tag}.svg`, groupedBars({ title: 'Prefill throughput, 128-token prompt (tokens/s, higher is better)', subtitle: sub, yLabel: 'prefill tok/s', note: bm ? BEFORE_NOTE : undefined, groups, series: engines, get: (e, g) => row(e, g)?.prefillTokS }));
    const ttftEngines = engines.filter((e) => M.summary.some((r) => r.engine === e && r.ttftMs));
    save(`ttft${tag}.svg`, groupedBars({ title: 'Time to first token, 128-token prompt (ms, lower is better)', subtitle: sub, yLabel: 'TTFT ms', note: bm ? BEFORE_NOTE : undefined, groups, series: ttftEngines, get: (e, g) => row(e, g)?.ttftMs }));
  }

  let size = null;
  try {
    size = a['size-json'] ? JSON.parse(readFileSync(a['size-json'], 'utf8')) : JSON.parse(execFileSync(process.execPath, [join(root, 'scripts', 'size.mjs'), '--json'], { encoding: 'utf8' }));
  } catch (e) { console.error('size.mjs --json failed:', e.message); }
  const rows = [];
  const bs = beforeRows(a['before-size'], (x) => x);
  if (bs) {
    rows.push({ label: 'llm.wasm v1: wasm module', value: bs.a.raw, color: COLORS.llmwasm_v1 });
    rows.push({ label: 'llm.wasm v1: wasm + runtime JS (total)', value: bs.b.raw, color: COLORS.llmwasm_v1 });
  }
  if (size) {
    const v = bs ? 'llm.wasm v2' : 'llm.wasm';
    rows.push({ label: `${v}: wasm module (dist/llm.wasm)`, value: size.a.raw, color: COLORS.llmwasm });
    rows.push({ label: `${v}: runtime JS (minified)`, value: size.js.raw, color: '#60a5fa' });
    rows.push({ label: `${v}: wasm + runtime JS (total)`, value: size.b.raw, color: COLORS.llmwasm });
  }
  const S = R.sizes ?? {};
  if (S.llmasm) rows.push({ label: 'llm.asm: build/asm-llm (static ELF)', value: S.llmasm.bytes, color: COLORS.llmasm });
  if (S.wllama) rows.push({ label: 'wllama: wllama.wasm + index.min.js', value: S.wllama.bytes, color: COLORS.wllama });
  if (S.llamacpp) rows.push({ label: 'llama.cpp: llama-completion + DLLs', value: S.llamacpp.bytes, color: COLORS.llamacpp });
  if (rows.length) save('code-size.svg', hbarsLog({ title: 'Inference code size (excluding the model)', subtitle: 'each engine: everything needed to load a GGUF/.asmbin and generate text (see report for what each includes)', rows }));
}

if (lifecyclePath) {
  const R = JSON.parse(readFileSync(lifecyclePath, 'utf8'));
  const B = beforeRows(a['before-lifecycle'], (x) => x.models);
  for (const M of Object.values(R.models)) {
    const tag = `-${M.file.replace(/\.gguf$/, '')}`;
    const bm = B?.[M.file];
    if (bm) M.summary = [...bm.summary.filter((r) => r.engine === 'llmwasm').map((r) => ({ ...r, engine: 'llmwasm_v1' })), ...M.summary];
    const ctx = Math.max(...R.opts.ctx);
    const rows = M.summary.filter((r) => r.ctx === ctx);
    const phases = [
      { key: 'fileLoadMs', label: 'from File / disk' }, { key: 'opfsLoadMs', label: 'from OPFS (restart)' }, { key: 'reloadMs', label: 'reload (same page)' }, { key: 'ttftMs', label: 'TTFT after load' },
    ];
    const engines = rows.map((r) => r.engine).filter((e) => COLORS[e]);
    save(`lifecycle${tag}.svg`, groupedBars({
      title: `Model lifecycle: time to ready (ms, lower is better), ctx ${ctx}`, subtitle: `${M.file}, ${R.opts.runs} runs, ${R.date.slice(0, 10)}; native engines mmap the file (no OPFS)`,
      yLabel: 'ms', groups: phases.map((p) => ({ key: p.key, label: p.label })), series: engines,
      note: 'bars: median; whiskers: min–max over runs; threads auto; n/a = not applicable (native engines read the file directly)',
      get: (e, g) => rows.find((r) => r.engine === e)?.[g.key] ?? null,
    }));
  }
}
const regimesPath = a.regimes === 'none' ? null : a.regimes ?? (() => { const f = readdirSync(join(root, 'results')).filter((x) => /^regimes-\d{4}-\d\d-\d\d\.json$/.test(x)).sort().pop(); return f ? join(root, 'results', f) : null; })();
if (regimesPath) {
  const R = JSON.parse(readFileSync(regimesPath, 'utf8'));
  // llm.asm's depth numbers come from the run with a 32K-context .asmbin header when present
  const extraAsm = readdirSync(join(root, 'results')).filter((x) => /^regimes-llmasm-ctx32k-.*\.json$/.test(x)).sort().pop();
  if (extraAsm && R.summary.prefill?.llmasm) R.summary.depth.llmasm = JSON.parse(readFileSync(join(root, 'results', extraAsm), 'utf8')).summary.depth.llmasm;
  const B = beforeRows(a['before-regimes'], (x) => x.summary);
  if (B) {
    for (const sec of ['prefill', 'depth']) if (B[sec]?.llmwasm) R.summary[sec] = { llmwasm_v1: B[sec].llmwasm, ...R.summary[sec] };
  }
  const engines = Object.keys(R.summary.prefill).filter((e) => COLORS[e]);
  const sub = `${R.opts.model}, ${R.opts.threads} threads, ${R.opts.runs} runs, ${R.date.slice(0, 10)}`;
  save('prefill-sweep.svg', groupedBars({ title: 'Prefill throughput by prompt length (tokens/s, higher is better)', subtitle: sub, yLabel: 'prefill tok/s', note: B ? 'bars: median; whiskers: min–max; empty cache; same token ids. llm.wasm v1 = earlier session (see report)' : 'bars: median; whiskers: min–max over runs; empty cache; same token ids for every engine',
    groups: R.opts.prefill.map((n) => ({ key: n, label: `${n} tokens` })), series: engines, get: (e, g) => R.summary.prefill[e]?.[g.key] }));
  save('depth-decode.svg', groupedBars({ title: 'Decode throughput at context depth (tokens/s, higher is better)', subtitle: engines.includes('llmasm') ? `${sub}; llm.asm keeps at most 8192 prompt tokens` : sub, yLabel: 'decode tok/s', note: B ? 'bars: median; whiskers: min–max; 32 tokens after the prefilled context. llm.wasm v1 = earlier session' : 'bars: median; whiskers: min–max over runs; 32 tokens decoded after the prefilled context',
    groups: R.opts.depths.map((d) => ({ key: d, label: `depth ${d}` })), series: engines, get: (e, g) => R.summary.depth[e]?.[g.key], digits: 1 }));
}
console.log(`wrote ${written.map((w) => join(a.out ?? 'docs/img', w)).join(', ')}`);
