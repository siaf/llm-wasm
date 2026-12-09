// Browser WebGPU engines on the same machine: llm.wasm (WebGPU backend, GGUF) vs WebLLM (MLC prebuilt models) vs
// transformers.js (ONNX Runtime Web, onnx-community exports), in the installed Chrome. Each engine runs its OWN weights
// and quantization (GGUF Q4_K_M / Q8_0 vs MLC q4f16_1 / q0f16 vs ONNX q4f16), so this compares engines on the closest
// prebuilt variant of the same model, not identical math. Per model x engine x round: a fresh page, load, a warm-up
// generation, then --gens measured generations of 128 tokens after the 128-token prompt (raw, greedy, EOS ignored).
// Rounds interleave the engines. Prefill / decode tok/s are the engines' own figures where they report them (llm.wasm,
// WebLLM) and from token arrival times otherwise (transformers.js); the wall decode rate (token arrival, same method for
// every engine) is reported for all. Models are cached in a persistent profile (results/.profiles/webgpu-libs): the
// first run downloads WebLLM / transformers.js models from Hugging Face.
//
//   node scripts/compare-webgpu-libs.mjs [--models qwen3-0.6b,qwen3-1.7b,qwen35-0.8b,qwen35-4b] [--engines llmwasm,webllm,transformersjs]
//     [--rounds 2] [--gens 3] [--label m4] [--out results/compare-webgpu-libs-<date>-<label>.json] [--headed]
import { createRequire } from 'node:module';
import { mkdirSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';
import { root, parseArgs, list, stats, fmtStat, startServer, resolveModel, modelUrl, machineInfo, today } from './lib/common.mjs';
import { scrubbedJson } from './lib/scrub.mjs';
import { execFileSync } from 'node:child_process';
import { loadavg } from 'node:os';

const { chromium } = createRequire(join(root, 'package.json'))('playwright');
const MODELS = {
  'qwen3-0.6b': { name: 'Qwen3-0.6B', llmwasm: ['models/Qwen3-0.6B-Q4_K_M.gguf', 'models/Qwen3-0.6B-Q8_0.gguf'], webllm: ['Qwen3-0.6B-q4f16_1-MLC', 'Qwen3-0.6B-q0f16-MLC'], transformersjs: ['onnx-community/Qwen3-0.6B-ONNX:q4f16'] },
  'qwen3-1.7b': { name: 'Qwen3-1.7B', llmwasm: ['models/Qwen3-1.7B-Q4_K_M.gguf'], webllm: ['Qwen3-1.7B-q4f16_1-MLC'], transformersjs: ['onnx-community/Qwen3-1.7B-ONNX:q4f16'] },
  'qwen35-0.8b': { name: 'Qwen3.5-0.8B', llmwasm: ['models/Qwen3.5-0.8B-Q4_K_M.gguf', 'models/Qwen3.5-0.8B-Q8_0.gguf'], webllm: ['Qwen3.5-0.8B-q4f16_1-MLC', 'Qwen3.5-0.8B-q0f16-MLC'], transformersjs: ['onnx-community/Qwen3.5-0.8B-ONNX:q4f16'] },
  'qwen35-4b': { name: 'Qwen3.5-4B', llmwasm: ['models/Qwen3.5-4B-Q4_K_M.gguf'], webllm: ['Qwen3.5-4B-q4f16_1-MLC'], transformersjs: ['onnx-community/Qwen3.5-4B-ONNX:q4f16'] },
};
const PAGES = { llmwasm: 'compare-llmwasm', webllm: 'compare-webllm', transformersjs: 'compare-transformersjs' };
const a = parseArgs();
const opts = {
  models: list(a.models, Object.keys(MODELS)), engines: list(a.engines, Object.keys(PAGES)),
  rounds: Number(a.rounds ?? 2), gens: Number(a.gens ?? 3), label: a.label ?? 'machine', headed: !!a.headed,
};
const out = resolveModel(a.out ?? `results/compare-webgpu-libs-${today()}-${opts.label}.json`);
const prompt = readFileSync(join(root, 'bench/prompts/prompt-128.txt'), 'utf8');
const log = (s) => console.log(s);

const server = await startServer();
const context = await chromium.launchPersistentContext(join(root, 'results', '.profiles', 'webgpu-libs'), {
  channel: process.env.LLM_WASM_GPU_CHANNEL || 'chrome', headless: !opts.headed,
});
let sha = '';
try { sha = execFileSync('git', ['-C', root, 'rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim(); } catch { /* not a checkout */ }
const results = { date: new Date().toISOString(), machine: machineInfo(), opts, versions: { llmwasm: `llm.wasm ${sha} (WebGPU backend)` }, runs: [] };
const save = () => { mkdirSync(join(out, '..'), { recursive: true }); writeFileSync(out, scrubbedJson(results, 1)); };

async function oneRun(engine, source, round) {
  const page = await context.newPage();
  page.on('pageerror', (e) => log(`    [pageerror] ${e.message}`));
  try {
    await page.goto(`${server.origin}/web/${PAGES[engine]}.html`);
    await page.waitForFunction(() => window.benchReady === true, null, { timeout: 120e3 });
    if (engine !== 'llmwasm') results.versions[engine] ??= await page.evaluate(() => window.benchEngine.version);
    if (!results.adapter) results.adapter = await page.evaluate(async () => { const x = await navigator.gpu?.requestAdapter(); return x ? { vendor: x.info.vendor, architecture: x.info.architecture } : null; });
    const src = engine === 'llmwasm' ? server.origin + modelUrl(resolveModel(source)) : source;
    const load = await page.evaluate((o) => window.benchLoad(o), { source: src, ctx: 4096, ...(engine === 'llmwasm' ? { backend: 'webgpu' } : {}) });
    await page.evaluate((p) => window.benchGenerate({ prompt: p, maxTokens: 16 }), prompt); // warm-up
    const gens = [];
    for (let i = 0; i < opts.gens; i++) {
      const g = await page.evaluate((p) => window.benchGenerate({ prompt: p, maxTokens: 128 }), prompt);
      gens.push({ prefillTokS: g.prefillTokS, decodeTokS: g.decodeTokS, decodeTokSWall: g.decodeTokSWall, ttftMs: g.ttftMs, promptTokens: g.promptTokens, genTokens: g.genTokens, text: g.text.slice(0, 120) });
    }
    await page.evaluate(() => window.benchUnload());
    return { engine, source: basename(source), round, loadMs: load.loadMs, info: load.info, gens };
  } catch (e) {
    return { engine, source: basename(source), round, error: String(e?.message || e).split('\n')[0] };
  } finally { await page.close(); }
}

try {
  for (const m of opts.models) {
    const M = MODELS[m];
    for (const p of M.llmwasm) if (!existsSync(resolveModel(p))) throw new Error(`missing ${p}`);
    const variants = opts.engines.flatMap((e) => M[e].map((s) => [e, s]));
    for (let r = 0; r < opts.rounds; r++) {
      const order = r % 2 ? [...variants].reverse() : variants;
      for (const [e, s] of order) {
        const run = { model: M.name, load1: +loadavg()[0].toFixed(1), ...(await oneRun(e, s, r)) };
        results.runs.push(run);
        const S = (k) => fmtStat(stats((run.gens ?? []).map((g) => g[k])), 1);
        log(`${M.name} r${r} [load ${run.load1}] ${e.padEnd(14)} ${run.source.padEnd(40)} ${run.error ? 'ERROR ' + run.error : `load ${(run.loadMs / 1000).toFixed(1)} s, prefill ${S('prefillTokS')}, decode ${S('decodeTokS')} (wall ${S('decodeTokSWall')})`}`);
        save();
      }
    }
  }
} finally {
  await context.close();
  server.close();
}

// summary: median over every measured generation of every round
const rows = [];
for (const m of opts.models) for (const e of opts.engines) for (const s of MODELS[m][e]) {
  const rs = results.runs.filter((x) => x.model === MODELS[m].name && x.engine === e && x.source === basename(s));
  const gs = rs.flatMap((x) => x.gens ?? []);
  rows.push({
    model: MODELS[m].name, engine: e, source: basename(s), n: gs.length, errors: rs.filter((x) => x.error).map((x) => x.error),
    loadMs: stats(rs.map((x) => x.loadMs)), prefillTokS: stats(gs.map((g) => g.prefillTokS)), decodeTokS: stats(gs.map((g) => g.decodeTokS)),
    decodeTokSWall: stats(gs.map((g) => g.decodeTokSWall)), promptTokens: gs[0]?.promptTokens ?? null, load1: stats(rs.map((x) => x.load1)),
  });
}
results.summary = rows;
save();
const L = [`### Browser WebGPU engines — ${results.date.slice(0, 10)} (${opts.label})`, '',
  `${results.machine.cpu}, ${(results.machine.ramBytes / 2 ** 30).toFixed(0)} GB, ${results.machine.os}; adapter ${results.adapter?.vendor} ${results.adapter?.architecture}. ${Object.entries(results.versions).map(([k, v]) => `${k}: ${v}`).join('; ')}.`,
  `Each engine runs its own prebuilt weights / quantization (not identical math). 128-token raw prompt, 128 greedy tokens, EOS ignored; ${opts.rounds} rounds × ${opts.gens} generations, median (min–max). 1-min load average at the start of the runs: ${fmtStat(stats(results.runs.map((x) => x.load1)), 1)}.`, '',
  '| model | engine | weights | prompt tokens | prefill tok/s | decode tok/s | decode tok/s (token arrival) | load s |', '|---|---|---|---:|---:|---:|---:|---:|'];
for (const r of rows) {
  if (!r.n) { L.push(`| ${r.model} | ${r.engine} | ${r.source} | – | ${r.errors[0] ?? 'not run'} | | | |`); continue; }
  L.push(`| ${r.model} | ${r.engine} | ${r.source} | ${r.promptTokens ?? '–'} | ${fmtStat(r.prefillTokS, 0)} | ${fmtStat(r.decodeTokS, 1)} | ${fmtStat(r.decodeTokSWall, 1)} | ${fmtStat(r.loadMs, 1, 1000)} |`);
}
writeFileSync(out.replace(/\.json$/, '.md'), L.join('\n') + '\n');
log('\n' + L.join('\n'));
