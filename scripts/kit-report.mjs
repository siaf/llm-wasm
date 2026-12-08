// Merge benchmark-kit results from several machines into one markdown report with SVG charts.
//
//   node scripts/kit-report.mjs [results/kit-*.json ...] [--out results/kit-report.md] [--reference file|none]
//   node scripts/kit-report.mjs --write-reference bench/kit-reference.json     (the reference column, see below)
//
// Inputs: results/kit-browser-*.json (web/bench-kit.html: one file per label and model, or the older one-model files)
// and results/kit-native-*.json (scripts/native-bench.mjs), from any number of machines (copy them into results/).
// Machines are grouped by machine label (bench-kit "machine label" / native-bench --label), else hostname.
// Reference column: the machine this kit was built on — its results/compare-*.json (scripts/compare.mjs, same prompt,
// same 128 greedy tokens; per model the one run (session) with the most engines, each engine at its best thread count)
// and results/offload-*.json (Qwen4 expert offload) when run in the repo, else the summary the
// kit zip carries (bench/kit-reference.json, written by npm run pack:bench).
// Output: the markdown report + one SVG per model (decode and prefill tok/s per backend x machine) next to it.
import { existsSync, readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname, basename, resolve, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { MODELS } from '../web/bench-kit-profiles.js';

import { scrubbedJson } from './lib/scrub.mjs';
const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const opt = (k) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : undefined; };
const optIdx = new Set(['out', 'reference', 'write-reference'].map((k) => argv.indexOf(`--${k}`) + 1).filter((i) => i > 0));
const resultsDir = join(root, 'results');
const GiB = 2 ** 30;

const idOfFile = (file) => Object.keys(MODELS).find((k) => MODELS[k].files[0].local.split('/').pop() === basename(String(file || ''))) ?? null;
const modelName = (id) => MODELS[id]?.name ?? id;
const browserFamily = (ua = '') => (/Edg\//.test(ua) ? 'Edge' : /Firefox\//.test(ua) ? 'Firefox' : /Chrome\//.test(ua) ? 'Chrome' : /Version\/.*Safari/.test(ua) ? 'Safari' : 'browser');
const browserVersion = (ua = '') => (/Edg\/([\d.]+)/.exec(ua) ? `Edge ${RegExp.$1}` : /Firefox\/([\d.]+)/.exec(ua) ? `Firefox ${RegExp.$1}` : /Chrome\/([\d.]+)/.exec(ua) ? `Chrome ${RegExp.$1}` : /Version\/([\d.]+).*Safari/.exec(ua) ? `Safari ${RegExp.$1}` : ua.slice(0, 40));
const ENGINE = { llmwasm: 'llm.wasm (wasm)', 'llmwasm-webgpu': 'llm.wasm WebGPU', wllama: 'wllama' };
const NATIVE = { cpu: 'CPU', cuda: 'CUDA', cuda13: 'CUDA', vulkan: 'Vulkan', metal: 'Metal' };
const best = (xs) => { const v = xs.filter((x) => Number.isFinite(x)); return v.length ? Math.max(...v) : null; };

// ---------------------------------------------------------------- reference (this repo's own measurements)
function buildReference() {
  if (!existsSync(resultsDir)) return null;
  const files = readdirSync(resultsDir).filter((f) => /^compare-.*\.json$/.test(f));
  if (!files.length) return null;
  const points = new Map();
  let machine = null;
  const put = (p) => {
    const k = `${p.model}|${p.row}`, o = points.get(k);
    if (!o || (p.decode ?? -1) > (o.decode ?? -1)) points.set(k, p);
  };
  const ROW = { llmwasm: 'llm.wasm (wasm) · Chrome', 'llmwasm-webgpu': 'llm.wasm WebGPU · Chrome', wllama: 'wllama · Chrome', llamacpp: 'llama.cpp CPU', 'llamacpp-vulkan': 'llama.cpp Vulkan' };
  // one session per model, so the engines compare like for like (best-of across sessions mixed machine states): the
  // run with the most reference engines, the latest on a tie; within it each engine's best thread count
  const sessions = new Map();
  for (const f of files) {
    let d;
    try { d = JSON.parse(readFileSync(join(resultsDir, f), 'utf8')); } catch { continue; }
    machine ??= d.machine;
    for (const m of Object.values(d.models ?? {})) {
      const id = idOfFile(m.file);
      if (!id) continue;
      const rows = (m.summary ?? []).filter((s) => ROW[s.engine] && s.decodeTokS);
      const s = { file: f, date: d.date ?? '', rows, engines: new Set(rows.map((r) => r.engine)).size };
      const o = sessions.get(id);
      if (!o || s.engines > o.engines || (s.engines === o.engines && s.date > o.date)) sessions.set(id, s);
    }
  }
  for (const [id, s] of sessions) {
    for (const r of s.rows) put({ model: id, row: ROW[r.engine], decode: r.decodeTokS.median, prefill: r.prefillTokS?.median ?? null, threads: r.threads, source: s.file, date: s.date });
  }
  const offload = [];
  for (const f of readdirSync(resultsDir).filter((x) => /^offload-.*\.json$/.test(x))) {
    let d;
    try { d = JSON.parse(readFileSync(join(resultsDir, f), 'utf8')); } catch { continue; }
    for (const r of d.results ?? []) {
      const t = r.texts?.find((x) => x.name === 'prompt-128');
      if (!t) continue;
      offload.push({ budget: r.budget, budgetBytes: r.budgetBytes, decode: t.decodeTokS, prefill: t.prefillTokS, hitRate: t.hitRate ?? null, missesPerTok: t.missesPerTok ?? null, uploadMBPerTok: t.uploadMBPerTok ?? null, stopsPerTok: t.stopsPerTok ?? null, expertsResident: r.offload?.expertsResident ?? null, expertsTotal: r.offload?.expertsTotal ?? null, source: f });
    }
  }
  // 16 GiB is the closest measured budget to a 16 GB GPU (the 4090 profile runs 15 GB)
  const o16 = offload.filter((x) => x.budget === '16').sort((a, b) => b.decode - a.decode)[0];
  if (o16) put({ model: 'qwen4-35b-a3b-ud-q4_k_m', row: 'llm.wasm WebGPU (expert offload) · Chrome', decode: o16.decode, prefill: o16.prefill, threads: 'gpu', source: `${o16.source} (16 GiB budget)` });
  const name = machine?.cpu ? `here: ${machine.cpu.replace(/ w\/ /, ' + ').replace(/AMD |\(R\)|\(TM\)/g, '')}` : 'here';
  return { kind: 'llm-wasm-kit-reference', generated: new Date().toISOString(), name, machine, points: [...points.values()], offload };
}

if (opt('write-reference')) {
  const ref = buildReference();
  if (!ref) { console.error('no results/compare-*.json here'); process.exit(1); }
  writeFileSync(resolve(opt('write-reference')), scrubbedJson(ref, 1));
  console.log(`wrote ${opt('write-reference')}: ${ref.points.length} reference points, ${ref.offload.length} offload rows (${ref.name})`);
  process.exit(0);
}

// ---------------------------------------------------------------- inputs
const outFile = resolve(opt('out') ?? join(resultsDir, 'kit-report.md'));
let files = argv.filter((x, i) => x.endsWith('.json') && !optIdx.has(i));
if (!files.length) files = (existsSync(resultsDir) ? readdirSync(resultsDir) : []).filter((f) => /^kit-(browser|native)-.*\.json$/.test(f)).map((f) => join(resultsDir, f));
let ref = null;
if (opt('reference') !== 'none') {
  ref = opt('reference') ? JSON.parse(readFileSync(resolve(opt('reference')), 'utf8')) : buildReference();
  if (!ref && existsSync(join(root, 'bench', 'kit-reference.json'))) ref = JSON.parse(readFileSync(join(root, 'bench', 'kit-reference.json'), 'utf8'));
}

const docs = [];
for (const f of files) {
  let d;
  try { d = JSON.parse(readFileSync(f, 'utf8')); } catch (e) { console.warn(`skipping ${f}: ${e.message}`); continue; }
  for (const x of Array.isArray(d) ? d : [d]) if (x?.kind) docs.push({ ...x, _file: basename(f) });
}
// browser docs: one per (label, model); keep the complete one, else the newest
const byKey = new Map();
for (const d of docs.filter((x) => x.kind === 'llm-wasm-bench-kit')) {
  const model = d.model?.id ?? idOfFile(d.cfg?.model) ?? basename(String(d.cfg?.model ?? 'model'));
  d._model = model;
  const k2 = `${d.label}|${model}`;
  const o = byKey.get(k2);
  if (!o || (d.complete !== false && o.complete === false) || ((d.complete !== false) === (o.complete !== false) && d.date > o.date)) byKey.set(k2, d);
}
const browserDocs = [...byKey.values()];
const nativeDocs = docs.filter((x) => x.kind === 'llm-wasm-bench-kit-native');
const machineKey = (d) => d.machineLabel || d.label || d.machine?.hostname || 'unknown';
const machines = new Map();
for (const d of [...browserDocs, ...nativeDocs]) {
  const k = machineKey(d);
  if (!machines.has(k)) machines.set(k, { key: k, machine: d.machine, browsers: new Set(), native: new Set(), docs: [] });
  const m = machines.get(k);
  m.machine ??= d.machine;
  m.docs.push(d);
  if (d.kind === 'llm-wasm-bench-kit') m.browsers.add(browserVersion(d.browser?.userAgent));
  else m.native.add(`${NATIVE[d.llamacpp.backend] ?? d.llamacpp.backend} (${d.llamacpp.build})`);
}

// ---------------------------------------------------------------- points: (model, row, column) -> {decode, prefill}
const cols = [...machines.keys()];
if (ref) cols.push(ref.name);
const points = new Map(); // model -> row -> col -> point
const put = (model, row, col, p) => {
  if (!points.has(model)) points.set(model, new Map());
  const R = points.get(model);
  if (!R.has(row)) R.set(row, new Map());
  const o = R.get(row).get(col);
  if (!o || (p.decode ?? -1) > (o.decode ?? -1)) R.get(row).set(col, { ...p, prefill: best([p.prefill, o?.prefill]) });
  else o.prefill = best([p.prefill, o.prefill]);
};
for (const d of browserDocs) {
  const fam = d.browserName ?? browserFamily(d.browser?.userAgent);
  for (const s of d.summary ?? []) {
    if (!s.decodeTokS) continue;
    // timer-bound: tokens arrived in bursts on a fixed interval (web/compare-common.js), so decode is the browser's timer's rate
    const row = `${ENGINE[s.engine] ?? s.engine}${s.offload?.active ? ' (expert offload)' : ''}${s.timerBound ? ' (timer-bound)' : ''} · ${fam}`;
    put(d._model, row, machineKey(d), { decode: s.decodeTokS.median, prefill: s.prefillTokS?.median, threads: s.threads, threadsUsed: s.threadsUsed });
  }
}
for (const d of nativeDocs) {
  const bk = NATIVE[d.llamacpp.backend] ?? d.llamacpp.backend;
  const groups = new Map();
  for (const r of d.rows ?? []) {
    if (r.error) continue;
    const model = r.model && MODELS[r.model] ? r.model : idOfFile(r.file ?? d.model) ?? r.model ?? d.model;
    const n = r.nCpuMoe ?? d.llamacpp.nCpuMoe ?? 0;
    const row = r.ngl > 0 ? `llama.cpp ${bk}${n ? ` -ncmoe ${n}` : ''}` : 'llama.cpp CPU';
    const k = `${model}|${row}`;
    if (!groups.has(k)) groups.set(k, { model, row, tg: [], pp: [] });
    if (r.nGen === 128 && !r.nPrompt && !r.depth) groups.get(k).tg.push(r.tokS);
    if (r.nPrompt === 128 && !r.nGen) groups.get(k).pp.push(r.tokS);
  }
  for (const g of groups.values()) if (g.tg.length || g.pp.length) put(g.model, g.row, machineKey(d), { decode: best(g.tg), prefill: best(g.pp) });
}
for (const p of ref?.points ?? []) put(p.model, p.row, ref.name, { decode: p.decode, prefill: p.prefill, threads: p.threads, source: p.source });

// ---------------------------------------------------------------- SVG (one per model: decode | prefill panels)
const PALETTE = ['#2563eb', '#16a34a', '#f59e0b', '#9333ea', '#dc2626', '#0891b2', '#db2777', '#65a30d'];
const color = (c) => (ref && c === ref.name ? '#9ca3af' : PALETTE[cols.indexOf(c) % PALETTE.length]);
const xml = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
function niceMax(v) { const p = 10 ** Math.floor(Math.log10(v || 1)); for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p; return 10 * p; }
function chart(model, R) {
  const rows = [...R.keys()];
  const present = cols.filter((c) => rows.some((r) => R.get(r).has(c)));
  const bh = 11, gap = 10, labelW = 270, panelW = 330, top = 62, legendH = 22;
  const gh = present.length * bh + gap;
  const H = top + rows.length * gh + legendH + 30, W = labelW + 2 * panelW + 40;
  const o = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`,
    `<rect width="${W}" height="${H}" fill="#fff"/>`,
    `<text x="12" y="24" font-size="16" font-weight="600" fill="#111">${xml(modelName(model))}: tok/s per backend and machine</text>`,
    `<text x="12" y="42" font-size="11" fill="#555">128-token prompt, 128 greedy tokens; best thread count, median of runs. Grey: ${xml(ref?.name ?? 'reference')}.</text>`];
  for (const [pi, [metric, title]] of [['decode', 'decode tok/s'], ['prefill', 'prefill tok/s (pp128)']].entries()) {
    const x0 = labelW + pi * panelW + 10, w = panelW - 50;
    const vmax = niceMax(Math.max(1, ...rows.flatMap((r) => present.map((c) => R.get(r).get(c)?.[metric] ?? 0))) * 1.05);
    o.push(`<text x="${x0}" y="${top - 6}" font-size="12" font-weight="600" fill="#333">${title}</text>`);
    for (let i = 0; i <= 4; i++) {
      const x = x0 + (w * i) / 4;
      o.push(`<line x1="${x}" x2="${x}" y1="${top}" y2="${top + rows.length * gh}" stroke="#eee"/>`, `<text x="${x}" y="${top + rows.length * gh + 12}" font-size="10" fill="#777" text-anchor="middle">${+((vmax * i) / 4).toFixed(1)}</text>`);
    }
    rows.forEach((r, ri) => {
      present.forEach((c, ci) => {
        const v = R.get(r).get(c)?.[metric];
        if (v == null) return;
        const y = top + ri * gh + ci * bh;
        o.push(`<rect x="${x0}" y="${y}" width="${Math.max(1, (v / vmax) * w)}" height="${bh - 2}" fill="${color(c)}"/>`,
          `<text x="${x0 + (v / vmax) * w + 3}" y="${y + bh - 3}" font-size="9" fill="#333">${v >= 100 ? v.toFixed(0) : v.toFixed(1)}</text>`);
      });
    });
  }
  rows.forEach((r, ri) => o.push(`<text x="${labelW}" y="${top + ri * gh + (present.length * bh) / 2 + 3}" font-size="11" fill="#222" text-anchor="end">${xml(r)}</text>`));
  let lx = 12;
  const ly = H - 14;
  for (const c of present) { o.push(`<rect x="${lx}" y="${ly - 9}" width="10" height="10" fill="${color(c)}"/>`, `<text x="${lx + 14}" y="${ly}" font-size="11" fill="#222">${xml(c)}</text>`); lx += 24 + c.length * 6.2; }
  o.push('</svg>');
  return o.join('\n');
}

// ---------------------------------------------------------------- markdown
const f = (x, d = 1) => (x == null || !Number.isFinite(x) ? '–' : x.toFixed(d));
const fs = (s, d = 0) => (s == null ? '–' : typeof s === 'number' ? s.toFixed(d) : `${s.median.toFixed(d)}${s.n > 1 && s.min !== s.max ? ` (${s.min.toFixed(d)}–${s.max.toFixed(d)})` : ''}`);
const describe = (m) => !m ? 'unknown machine' : [
  m.cpu, m.physicalCores ? `${m.physicalCores} cores / ${m.logicalCpus} threads` : m.logicalCpus ? `${m.logicalCpus} threads` : null,
  m.coreTypes?.performance ? `${m.coreTypes.performance}P + ${m.coreTypes.efficiency}E` : null,
  m.ramBytes ? `${(m.ramBytes / GiB).toFixed(0)} GB RAM${m.memory?.type ? ` ${m.memory.type}` : ''}${m.memory?.mtPerS ? `-${m.memory.mtPerS}` : ''}` : null,
  m.gpus?.map((g) => g.name).filter(Boolean).join(' + ') || null, m.nvidia ? `nvidia-smi: ${m.nvidia.join('; ')}` : null, m.os, m.power ? `power: ${m.power}` : null,
].filter(Boolean).join(', ');

const chartDir = dirname(outFile);
mkdirSync(chartDir, { recursive: true });
const stem = basename(outFile).replace(/\.md$/, '');
const L = ['# Benchmark kit report', '',
  `Generated ${new Date().toISOString().slice(0, 10)} from ${files.length} result file(s) (${browserDocs.length} browser runs, ${nativeDocs.length} native runs). `
  + 'Raw 128-token prompt (`bench/prompts/prompt-128.txt`), 128 greedy tokens, EOS ignored; tok/s, best thread count per engine '
  + '(median of runs); llama.cpp: llama-bench pp128 / tg128.', ''];
L.push('## Machines', '', '| machine | hardware | browsers | native llama.cpp |', '|---|---|---|---|');
for (const m of machines.values()) L.push(`| ${m.key} | ${describe(m.machine)} | ${[...m.browsers].join(', ') || '–'} | ${[...m.native].join(', ') || '–'} |`);
if (ref) L.push(`| ${ref.name} (reference) | ${describe(ref.machine)} | Chrome / Chromium (scripts/compare.mjs) | CPU, Vulkan (b13041) |`);
const incomplete = browserDocs.filter((d) => d.complete === false);
if (incomplete.length) L.push('', `Incomplete browser runs (the page stopped before the model finished): ${incomplete.map((d) => `${d.label} / ${modelName(d._model)}`).join(', ')}.`);
L.push('');

const order = Object.keys(MODELS);
// models measured on at least one kit machine (reference-only models are left out)
const models = [...points.keys()].filter((m) => [...points.get(m).values()].some((c) => [...c.keys()].some((k) => k !== ref?.name)))
  .sort((a, b) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99));
L.push('## Decode / prefill tok/s per model', '', 'Cells: decode / prefill (pp128) tok/s. Rows: backend · browser.', '');
for (const model of models) {
  const R = points.get(model);
  const present = cols.filter((c) => [...R.values()].some((x) => x.has(c)));
  const rowOrder = (r) => ['llm.wasm WebGPU', 'llm.wasm (wasm)', 'wllama', 'llama.cpp'].findIndex((p) => r.startsWith(p));
  const rows = [...R.keys()].sort((a, b) => rowOrder(a) - rowOrder(b) || a.localeCompare(b));
  const sorted = new Map(rows.map((r) => [r, R.get(r)]));
  const svg = `${stem}-${model.replace(/[^\w.-]+/g, '_')}.svg`;
  writeFileSync(join(chartDir, svg), chart(model, sorted));
  L.push(`### ${modelName(model)}`, '', `![${modelName(model)}](${svg})`, '');
  L.push(`| backend · browser | ${present.join(' | ')} |`, `|---|${present.map(() => '---:').join('|')}|`);
  for (const r of rows) L.push(`| ${r} | ${present.map((c) => { const p = R.get(r).get(c); return p ? `${f(p.decode)} / ${f(p.prefill, 0)}` : '–'; }).join(' | ')} |`);
  L.push('');
}

// expert offload (Qwen4 WebGPU under a GPU memory budget)
const offRows = [];
for (const d of browserDocs) for (const s of d.summary ?? []) if (s.offload) offRows.push({ who: `${machineKey(d)} · ${d.browserName ?? browserFamily(d.browser?.userAgent)}`, model: d._model, s });
if (offRows.length || ref?.offload?.length) {
  L.push('## Expert offload (MoE on WebGPU under a GPU memory budget)', '',
    'Decode-only cache stats over the measured 128 tokens. Experts on the GPU: slots in the GPU cache / all experts.', '',
    '| machine · browser | model | budget | experts on GPU | decode tok/s | prefill tok/s | decode hit rate | expert uploads / token | MB uploaded / token | stops / token |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|');
  for (const { who, model, s } of offRows) {
    const o = s.offload;
    L.push(`| ${who} | ${modelName(model)} | ${o.budgetBytes ? `${(o.budgetBytes / GiB).toFixed(0)} GiB` : '–'} | ${o.active ? `${o.expertsResident} / ${o.expertsTotal}` : 'all (fits)'} | ${fs(s.decodeTokS, 1)} | ${fs(s.prefillTokS)} | ${o.hitRate != null ? `${(o.hitRate * 100).toFixed(1)}%` : '–'} | ${f(o.missesPerTok)} | ${f(o.uploadMBPerTok)} | ${f(o.stopsPerTok)} |`);
  }
  for (const o of (ref?.offload ?? []).filter((x) => x.budget !== 'inf').sort((a, b) => b.decode - a.decode).filter((x, i, a) => a.findIndex((y) => y.budget === x.budget) === i)) {
    L.push(`| ${ref.name} · Chrome (offload-bench) | ${modelName('qwen4-35b-a3b-ud-q4_k_m')} | ${o.budget} GiB | ${o.expertsResident ?? '–'} / ${o.expertsTotal ?? '–'} | ${f(o.decode)} | ${f(o.prefill, 0)} | ${o.hitRate != null ? `${(o.hitRate * 100).toFixed(1)}%` : '–'} | ${f(o.missesPerTok)} | ${f(o.uploadMBPerTok)} | ${f(o.stopsPerTok)} |`);
  }
  L.push('');
}

// native MoE --n-cpu-moe sweep
const moeRows = nativeDocs.flatMap((d) => (d.rows ?? []).filter((r) => r.nCpuMoe != null).map((r) => ({ d, r })));
if (moeRows.length) {
  L.push('## llama.cpp --n-cpu-moe (MoE experts of the first n layers in RAM)', '', '| machine | backend | model | n-cpu-moe | pp128 tok/s | tg128 tok/s |', '|---|---|---|---:|---:|---:|');
  const g = new Map();
  for (const { d, r } of moeRows) {
    const k = `${machineKey(d)}|${d.llamacpp.backend}|${r.model}|${r.nCpuMoe}`;
    if (!g.has(k)) g.set(k, { m: machineKey(d), b: NATIVE[d.llamacpp.backend] ?? d.llamacpp.backend, model: r.model, n: r.nCpuMoe, pp: null, tg: null, err: null });
    const x = g.get(k);
    if (r.error) x.err = r.error; else if (r.nPrompt === 128) x.pp = best([x.pp, r.tokS]); else if (r.nGen === 128) x.tg = best([x.tg, r.tokS]);
  }
  for (const x of g.values()) L.push(`| ${x.m} | ${x.b} | ${modelName(x.model)} | ${x.n} | ${x.err && x.pp == null ? `failed: ${x.err.slice(0, 60).replace(/\|/g, '/')}` : f(x.pp, 0)} | ${f(x.tg)} |`);
  L.push('');
}

// vision
const vis = browserDocs.flatMap((d) => (d.vision ?? []).map((v) => ({ d, v })));
if (vis.length) {
  L.push('## Vision (Qwen3.5-0.8B + mmproj F16, synthetic 768×768 image)', '', '| machine · browser | engine | image tokens | encode ms | TTFT ms (image + question) |', '|---|---|---:|---:|---:|');
  for (const { d, v } of vis) L.push(`| ${machineKey(d)} · ${d.browserName ?? browserFamily(d.browser?.userAgent)} | ${ENGINE[v.engine] ?? v.engine} | ${v.tokens ?? '–'} | ${v.error ? `error: ${v.error.slice(0, 60)}` : fs(v.encodeMs)} | ${fs(v.ttftMs)} |`);
  L.push('');
}

// details per machine
L.push('## Details per machine', '');
for (const m of machines.values()) {
  L.push(`### ${m.key}`, '', describe(m.machine), '');
  for (const d of m.docs.filter((x) => x.kind === 'llm-wasm-bench-kit').sort((a, b) => (order.indexOf(a._model) - order.indexOf(b._model)) || a.label.localeCompare(b.label))) {
    const g = d.browser?.webgpu;
    L.push(`**${modelName(d._model)} — ${browserVersion(d.browser?.userAgent)}** (label ${d.label}, ${d.date.slice(0, 10)}${d.browser?.crossOriginIsolated === false ? ', NOT cross-origin isolated' : ''}${g ? `; WebGPU: ${[g.vendor, g.architecture, g.description].filter(Boolean).join(' ')}` : ''}${d.cfg?.gpuBudget ? `; GPU budget ${d.cfg.gpuBudget.text ?? d.cfg.gpuBudget.setting}` : ''}${d.complete === false ? '; INCOMPLETE' : ''})`, '');
    L.push('| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |', '|---|---|---:|---:|---:|---:|');
    for (const s of d.summary ?? []) L.push(`| ${s.engine} ${d.engines?.[s.engine]?.version ?? ''} | ${s.threads}${s.threadsUsed ? ` (${s.threadsUsed})` : ''} | ${fs(s.decodeTokS, 1)} | ${fs(s.prefillTokS)} | ${fs(s.ttftMs)} | ${fs(s.loadMs)} |`);
    for (const [e, v] of Object.entries(d.engines ?? {})) if (v.error || v.skipped) L.push(`| ${e} | – | ${v.error ? `error: ${v.error.slice(0, 100)}` : `skipped: ${v.skipped}`} | | | |`);
    const errs = (d.runs ?? []).filter((r) => r.error);
    if (errs.length) L.push(`| | | ${errs.length} failed run(s): ${errs[0].error.slice(0, 100)} | | | |`);
    const reg = (d.regimes ?? []).filter((r) => !r.error && r.prefill);
    if (reg.length) {
      const ns = reg[0].prefill.map((x) => x.tokens), ds = reg[0].depth.map((x) => x.depth);
      L.push('', `Prefill tok/s by prompt length and decode tok/s at depth (${reg[0].threads} threads, 1 run):`, '');
      L.push(`| engine | ${ns.map((n) => `pp${n}`).join(' | ')} | ${ds.map((x) => `tg @ ${x}`).join(' | ')} |`, `|---|${[...ns, ...ds].map(() => '---:').join('|')}|`);
      for (const r of reg) L.push(`| ${r.engine} | ${ns.map((n) => f(r.prefill.find((x) => x.tokens === n)?.tokS, 0)).join(' | ')} | ${ds.map((x) => f(r.depth.find((y) => y.depth === x)?.tokS)).join(' | ')} |`);
      const k = reg.find((r) => r.kernel)?.kernel;
      if (k) L.push('', `llm.wasm in-cache kernel (${k.kernel}): ` + k.results.map((x) => `${x.shape} ${x.threads}t GEMM ${x.gemmGmacs.toFixed(0)} / GEMV ${x.gemvGmacs.toFixed(0)} GMAC/s`).join('; '));
    }
    L.push('');
  }
  for (const n of m.docs.filter((x) => x.kind === 'llm-wasm-bench-kit-native')) {
    L.push(`**Native llama.cpp ${n.llamacpp.version} (${n.llamacpp.backend}, ${n.date.slice(0, 10)})**`, '', '| model | suite | ngl | threads | test | tok/s |', '|---|---|---:|---:|---|---:|');
    for (const r of n.rows) L.push(r.error ? `| ${modelName(r.model)} | ${r.suite} | | | failed | ${r.error.slice(0, 80).replace(/\|/g, '/').replace(/\s+/g, ' ')} |` : `| ${modelName(r.model ?? idOfFile(n.model) ?? n.model)} | ${r.suite} | ${r.ngl} | ${r.threads} | ${r.nPrompt ? `pp${r.nPrompt}` : `tg${r.nGen}`}${r.depth ? ` @ d${r.depth}` : ''} | ${r.tokS.toFixed(1)} |`);
    if (n.batched?.length) {
      L.push('', '| batched decode: model | ngl | sequences | decode tok/s (all sequences) |', '|---|---:|---:|---:|');
      for (const r of n.batched) L.push(`| ${modelName(r.model ?? idOfFile(n.model))} | ${r.ngl} | ${r.sequences} | ${r.tgTokS.toFixed(1)} |`);
    }
    L.push('');
  }
}
if (ref) L.push(`Reference column (${ref.name}): ${[...new Set(ref.points.map((p) => p.source.split(' ')[0]))].join(', ')}${ref.offload?.length ? ', offload-*.json' : ''} (one run per model, so its engines were measured in the same session) — scripts/compare.mjs runs llm.wasm / wllama in Playwright's Chromium (WebGPU: installed Chrome) and llama.cpp natively (llama-completion timings, not llama-bench); offload: scripts/offload-bench.mjs.`, '');
writeFileSync(outFile, L.join('\n') + '\n');
console.log(L.join('\n'));
console.log(`\nwrote ${relative(process.cwd(), outFile)} + ${models.length} SVG chart(s)`);
