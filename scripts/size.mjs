// Size report + budget check (npm run size). llm.asm's ~14.7 KB inference binary is the baseline.
//   (a) the compute module alone: the largest per-model module a page loads (relaxed SIMD + threads;
//       llm-qwen3-<set>.wasm, scripts/build.mjs), plus every build variant for information
//       (llm.wasm = all quant types, the fallback for unusual files)
//   (b) (a) + the minimal runtime JS for CLI-equivalent inference (engine, GGUF parse, tokenizer,
//       chat template, sampler, worker pool + worker), bundled and minified with esbuild
//   (c) the full chat demo page (HTML, CSS, icon, all JS it can load incl. lazy chunks, (a))
//   (d) the WebGPU backend (src/js/webgpu.js + WGSL kernels + the self-test's reference dequantization),
//       fetched with a dynamic import() only when the GPU is used; not part of (b)
//   (e) the vision input (lazy); (f) the multi-memory weight kernels dist/wmem.wasm (models > 4 GiB only)
// Fails (exit 1) when (a), llm.wasm, (b) or (d) exceed the budgets in scripts/size-budget.json.
// Flags: --json (machine-readable), --update-budget (set budgets = current + margin).
import { build } from 'esbuild';
import { readFileSync, writeFileSync, readdirSync, statSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync, brotliCompressSync, constants } from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { LOW_BIT_SETS } from '../src/js/quants.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const budgetFile = join(root, 'scripts', 'size-budget.json');
const args = process.argv.slice(2);

if (!existsSync(join(root, 'dist', 'llm.wasm'))) execFileSync(process.execPath, [join(root, 'scripts', 'build.mjs')], { stdio: 'inherit' });

const sizes = (buf) => ({
  raw: buf.length,
  gzip: gzipSync(buf, { level: 9 }).length,
  brotli: brotliCompressSync(buf, { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }).length,
});
const sum = (list) => list.reduce((a, s) => ({ raw: a.raw + s.raw, gzip: a.gzip + s.gzip, brotli: a.brotli + s.brotli }), { raw: 0, gzip: 0, brotli: 0 });

// external: module paths (regex sources) left as imports, e.g. the lazily loaded WebGPU backend
async function bundle(entryPoints, { splitting = false, external = [] } = {}) {
  const ext = external.length ? [{ name: 'external', setup(b) { b.onResolve({ filter: new RegExp(`(${external.join('|')})$`) }, (r) => ({ path: r.path, external: true })); } }] : [];
  const res = await build({
    entryPoints: entryPoints.map((e) => join(root, e)), bundle: true, minify: true, format: 'esm',
    platform: 'browser', target: 'es2022', write: false, splitting, outdir: join(root, 'results', 'size-tmp'),
    external: ['node:*', 'playwright'], logLevel: 'error', metafile: true, plugins: ext,
  });
  const outputs = res.outputFiles.filter((f) => f.path.endsWith('.js') || f.path.endsWith('.css'));
  const inputs = Object.keys(res.metafile.inputs).map((p) => p.replace(/\\/g, '/'));
  return { files: outputs.map((f) => sizes(Buffer.from(f.contents))), inputs };
}

// (a)
const wasmVariants = Object.fromEntries(readdirSync(join(root, 'dist')).filter((f) => f.endsWith('.wasm'))
  .map((f) => [f, sizes(readFileSync(join(root, 'dist', f)))]));
// low-bit sets (Q2_K / Q3_K / IQ4 files: 3-5 kinds per module) have their own budget (aLow)
const lowBit = (f) => LOW_BIT_SETS.includes(/^llm-qwen35?-(\w+)\.wasm$/.exec(f)?.[1]);
const largest = (names) => (names.length ? names.reduce((x, y) => (wasmVariants[y].raw > wasmVariants[x].raw ? y : x)) : null);
const perModel = Object.keys(wasmVariants).filter((f) => /^llm-qwen3-\w+\.wasm$/.test(f) && !lowBit(f));
const aName = perModel.reduce((x, y) => (wasmVariants[y].raw > wasmVariants[x].raw ? y : x));
const a = wasmVariants[aName], all = wasmVariants['llm.wasm'];
// Qwen3.5 modules (Gated DeltaNet layer program on top of the qwen3 code): their own budget
const perModel35 = Object.keys(wasmVariants).filter((f) => /^llm-qwen35-\w+\.wasm$/.test(f) && !lowBit(f));
const a35Name = perModel35.length ? perModel35.reduce((x, y) => (wasmVariants[y].raw > wasmVariants[x].raw ? y : x)) : null;
const a35 = a35Name ? wasmVariants[a35Name] : { raw: 0, gzip: 0, brotli: 0 };
// Qwen4 MoE modules (qwen4exp: the Qwen3.5 code + MoE, hyper-connections, n-gram embeddings, IQ4_XS kernels)
const perModel4 = Object.keys(wasmVariants).filter((f) => /^llm-qwen4exp-\w+\.wasm$/.test(f));
const a4Name = perModel4.length ? perModel4.reduce((x, y) => (wasmVariants[y].raw > wasmVariants[x].raw ? y : x)) : null;
const a4 = a4Name ? wasmVariants[a4Name] : { raw: 0, gzip: 0, brotli: 0 };
const aLowName = largest(Object.keys(wasmVariants).filter((f) => /^llm-qwen35?-\w+\.wasm$/.test(f) && lowBit(f)));
const aLow = aLowName ? wasmVariants[aLowName] : { raw: 0, gzip: 0, brotli: 0 };

// (b) minimal runtime JS alone; main-thread runtime + the worker script are separate entry points (tab-memory.js:
// loaded only on WebKit-UA browsers; storage-quota.js: only when a download starts; like the WebGPU / vision / MTP modules
// only when used)
const rt = await bundle(['src/js/engine.js', 'src/js/worker.js'], { external: ['/webgpu\\.js', '/vision[\\w-]*\\.js', '/speculative\\.js', '/tab-memory\\.js', '/storage-quota\\.js', '/sessions\\.js', '/overflow\\.js'] });
const js = sum(rt.files);
const b = sum([a, js]);
const forbidden = rt.inputs.filter((p) => /reference|bench|picker|models\.js$|mcp|agent|tools\//.test(p));

// (c): everything the chat page can load (static + dynamic imports via splitting)
const page = await bundle(['web/app.js', 'src/js/worker.js'], { splitting: true });
const staticFiles = ['web/index.html', 'web/style.css', 'web/icon.svg'].filter((f) => existsSync(join(root, f)))
  .map((f) => sizes(readFileSync(join(root, f))));
const c = sum([a, ...page.files, ...staticFiles]);

// (d): the WebGPU module alone (gguf.js / quants.js are shared with the runtime)
const gpuBundle = await bundle(['src/js/webgpu.js'], { external: ['/gguf\\.js', '/quants\\.js', '/webgpu-vision\\.js', '/webgpu-offload\\.js', '/gpu-memory\\.js', '/webgpu-qsa\\.js', '/webgpu-mtp\\.js', '/webgpu-ple\\.js'] });
const d = sum(gpuBundle.files);
// (e): the vision input modules (preprocessing, image context, the wasm encoder's loader + dist/vision.wasm, the WebGPU
// encoder), loaded with a projector
const visBundle = await bundle(['src/js/vision-wasm.js', 'src/js/webgpu-vision.js'], { splitting: true, external: ['/gguf\\.js', '/quants\\.js', '/features\\.js', '/loader\\.js', '/webgpu-kernels\\.js'] });
const e = sum([...visBundle.files, wasmVariants['vision.wasm'] ?? { raw: 0, gzip: 0, brotli: 0 }]);

// (f): the multi-memory weight kernels (dist/wmem.wasm: relaxed SIMD + threads, every kind), fetched only for models whose
// weights exceed one 4 GiB wasm memory
const f = wasmVariants['wmem.wasm'] ?? { raw: 0, gzip: 0, brotli: 0 };
// (g): expert offload (MoE weights over the GPU memory budget) + the GPU memory estimate, imported by the WebGPU backend
// only for MoE models under a finite budget
const offBundle = await bundle(['src/js/webgpu-offload.js', 'src/js/gpu-memory.js'], { splitting: true, external: ['/gguf\\.js', '/quants\\.js'] });
const g = sum(offBundle.files);
// (h): the QSA sparse-attention indexer kernels (Qwen4 contexts past indexer.top_k keys), imported by the WebGPU backend
const qsaBundle = await bundle(['src/js/webgpu-qsa.js'], { external: ['/webgpu-kernels\\.js'] });
const h = sum(qsaBundle.files);
// (i): MTP speculative decoding (Qwen4's draft block): the generation loop (engine.js imports it when a generation uses it)
// + the WebGPU draft-input kernel (imported by the backend when the block is loaded)
const mtpBundle = await bundle(['src/js/speculative.js', 'src/js/webgpu-mtp.js'], { splitting: true, external: ['/sampler\\.js', '/webgpu-kernels\\.js'] });
const i = sum(mtpBundle.files);
// (j): the Qwen4 PLE table on the GPU (gpu.pleTable): the row hash + gather kernel and the table upload
const pleBundle = await bundle(['src/js/webgpu-ple.js'], { external: ['/webgpu-kernels\\.js', '/tab-memory\\.js'] });
const j = sum(pleBundle.files);
// (k): several conversations on one engine (engine.session(): queue, parking, preemption), imported on the first session()
const sesBundle = await bundle(['src/js/sessions.js']);
const k = sum(sesBundle.files);
// (l): context-overflow policies (drop the oldest messages / cut the middle of the newest observation), imported when a prompt doesn't fit
const ovBundle = await bundle(['src/js/overflow.js']);
const l = sum(ovBundle.files);

const report = { aName, a, a35Name, a35, a4Name, a4, aLowName, aLow, all, js, b, c, d, e, f, g, h, i, j, k, l, wasmVariants, runtimeInputs: rt.inputs.length, forbidden };
const margin = (n) => Math.ceil(n * 1.1 / 256) * 256;
if (args.includes('--update-budget')) {
  const prev = existsSync(budgetFile) ? JSON.parse(readFileSync(budgetFile, 'utf8')) : {};
  const budget = { note: prev.note ?? 'bytes; update with: npm run size -- --update-budget', justification: prev.justification,
    wasmRaw: margin(a.raw), wasm35Raw: margin(a35.raw), wasm4Raw: margin(a4.raw), wasmLowRaw: margin(aLow.raw), wasmAllRaw: margin(all.raw), jsBrotli: margin(js.brotli), totalBrotli: margin(b.brotli), webgpuBrotli: margin(d.brotli), visionBrotli: margin(e.brotli), wmemRaw: margin(f.raw), offloadBrotli: margin(g.brotli), qsaBrotli: margin(h.brotli), mtpBrotli: margin(i.brotli), pleBrotli: margin(j.brotli), sessionsBrotli: margin(k.brotli), overflowBrotli: margin(l.brotli) };
  writeFileSync(budgetFile, JSON.stringify(budget, null, 2) + '\n');
}
const budget = JSON.parse(readFileSync(budgetFile, 'utf8'));

if (args.includes('--json')) {
  console.log(JSON.stringify({ ...report, budget }, null, 2));
} else {
  const kb = (n) => (n / 1024).toFixed(1).padStart(7) + ' KB';
  const row = (name, s) => console.log(`${name.padEnd(48)}${kb(s.raw)}${kb(s.gzip)}${kb(s.brotli)}`);
  console.log(`${''.padEnd(48)}${'raw'.padStart(10)}${'gzip'.padStart(10)}${'brotli'.padStart(10)}`);
  row(`(a) wasm: dist/${aName} (largest per-model)`, a);
  if (a35Name) row(`(a') wasm: dist/${a35Name} (largest Qwen3.5)`, a35);
  if (a4Name) row(`(a'') wasm: dist/${a4Name} (largest Qwen4)`, a4);
  if (aLowName) row(`(a*) wasm: dist/${aLowName} (largest Q2_K/Q3_K/IQ4 set)`, aLow);
  row('(b) minimal runtime JS (esbuild, minified)', js);
  row('(a)+(b) total for CLI-equivalent inference', b);
  row('(c) full chat demo page', c);
  row('(d) WebGPU backend JS (lazy, when used)', d);
  row('(e) vision input JS + vision.wasm (lazy)', e);
  row('(f) multi-memory weight kernels wmem.wasm (> 4 GiB)', f);
  row('(g) WebGPU expert offload JS (lazy, MoE > GPU budget)', g);
  row('(h) WebGPU QSA indexer kernels (lazy, Qwen4 > top_k)', h);
  row('(i) MTP speculative decoding JS (lazy, Qwen4)', i);
  row('(j) WebGPU PLE table JS (lazy, Qwen4 gpu.pleTable)', j);
  row('(k) sessions JS (lazy, engine.session())', k);
  row('(l) context-overflow policies JS (lazy)', l);
  console.log('\nwasm build variants:');
  for (const [n, s] of Object.entries(wasmVariants)) row(`    ${n}`, s);
  console.log(`\nbaseline: llm.asm inference binary ~14.7 KB (reported upstream; to be measured under WSL2)`);
  console.log(`budget: per-model wasm raw <= ${budget.wasmRaw} B (Qwen3.5 <= ${budget.wasm35Raw} B, Qwen4 <= ${budget.wasm4Raw} B, Q2_K/Q3_K/IQ4 sets <= ${budget.wasmLowRaw} B), llm.wasm raw <= ${budget.wasmAllRaw} B, runtime JS brotli <= ${budget.jsBrotli} B, total brotli <= ${budget.totalBrotli} B, WebGPU JS brotli <= ${budget.webgpuBrotli} B, vision brotli <= ${budget.visionBrotli} B, wmem.wasm raw <= ${budget.wmemRaw} B, offload brotli <= ${budget.offloadBrotli} B, QSA brotli <= ${budget.qsaBrotli} B, MTP brotli <= ${budget.mtpBrotli} B, PLE table brotli <= ${budget.pleBrotli} B, sessions brotli <= ${budget.sessionsBrotli} B, overflow brotli <= ${budget.overflowBrotli} B`);
}

const fails = [];
if (a.raw > budget.wasmRaw) fails.push(`(a) wasm ${aName} ${a.raw} B > budget ${budget.wasmRaw} B`);
if (a35.raw > (budget.wasm35Raw ?? Infinity)) fails.push(`(a') wasm ${a35Name} ${a35.raw} B > budget ${budget.wasm35Raw} B`);
if (a4.raw > (budget.wasm4Raw ?? Infinity)) fails.push(`(a'') wasm ${a4Name} ${a4.raw} B > budget ${budget.wasm4Raw} B`);
if (aLow.raw > (budget.wasmLowRaw ?? Infinity)) fails.push(`(a*) wasm ${aLowName} ${aLow.raw} B > budget ${budget.wasmLowRaw} B`);
if (all.raw > budget.wasmAllRaw) fails.push(`llm.wasm ${all.raw} B > budget ${budget.wasmAllRaw} B`);
if (js.brotli > budget.jsBrotli) fails.push(`(b) runtime JS ${js.brotli} B brotli > budget ${budget.jsBrotli} B`);
if (b.brotli > budget.totalBrotli) fails.push(`total ${b.brotli} B brotli > budget ${budget.totalBrotli} B`);
if (d.brotli > budget.webgpuBrotli) fails.push(`(d) WebGPU backend ${d.brotli} B brotli > budget ${budget.webgpuBrotli} B`);
if (e.brotli > (budget.visionBrotli ?? Infinity)) fails.push(`(e) vision ${e.brotli} B brotli > budget ${budget.visionBrotli} B`);
if (g.brotli > (budget.offloadBrotli ?? Infinity)) fails.push(`(g) expert offload ${g.brotli} B brotli > budget ${budget.offloadBrotli} B`);
if (h.brotli > (budget.qsaBrotli ?? Infinity)) fails.push(`(h) QSA kernels ${h.brotli} B brotli > budget ${budget.qsaBrotli} B`);
if (i.brotli > (budget.mtpBrotli ?? Infinity)) fails.push(`(i) MTP speculative decoding ${i.brotli} B brotli > budget ${budget.mtpBrotli} B`);
if (j.brotli > (budget.pleBrotli ?? Infinity)) fails.push(`(j) WebGPU PLE table ${j.brotli} B brotli > budget ${budget.pleBrotli} B`);
if (k.brotli > (budget.sessionsBrotli ?? Infinity)) fails.push(`(k) sessions ${k.brotli} B brotli > budget ${budget.sessionsBrotli} B`);
if (l.brotli > (budget.overflowBrotli ?? Infinity)) fails.push(`(l) overflow policies ${l.brotli} B brotli > budget ${budget.overflowBrotli} B`);
if (f.raw > (budget.wmemRaw ?? Infinity)) fails.push(`(f) wmem.wasm ${f.raw} B > budget ${budget.wmemRaw} B`);
if (forbidden.length) fails.push(`(b) runtime bundle pulls in non-core modules: ${forbidden.join(', ')}`);
if (fails.length) { console.error('\nSIZE BUDGET EXCEEDED:\n  ' + fails.join('\n  ')); process.exit(1); }
