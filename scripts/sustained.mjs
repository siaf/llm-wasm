// Sustained / long generation: --tokens (2048) greedy tokens after the 128-token prompt, --runs (5) times back to back in
// one loaded engine, per engine: llm.wasm CPU (wasm) and WebGPU in the installed Chrome, llama.cpp CPU (-ngl 0) and GPU
// (-ngl 99; Metal on a Mac) via llama-bench tg<tokens> -r <runs>. Shows throughput over a long generation (per-window
// tok/s as the context grows, llm.wasm) and across back-to-back runs (thermal / sustained), with the machine's thermal
// state (macOS: pmset -g therm) after each engine block. Speculative decoding off on every engine (llama-bench has none).
//
//   LLAMA_CPP_DIR=... node scripts/sustained.mjs [--models a.gguf,b.gguf] [--engines llmwasm,llmwasm-webgpu,llamacpp,llamacpp-gpu]
//     [--tokens 2048] [--runs 5] [--window 256] [--label m4] [--out results/sustained-<date>-<label>.json]
import { createRequire } from 'node:module';
import { execFileSync, spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';
import { root, parseArgs, list, stats, fmtStat, startServer, resolveModel, modelUrl, machineInfo, today } from './lib/common.mjs';
import { scrubbedJson } from './lib/scrub.mjs';
import { loadavg } from 'node:os';

const { chromium } = createRequire(join(root, 'package.json'))('playwright');
const a = parseArgs();
const opts = {
  models: list(a.models, ['models/Qwen3-0.6B-Q8_0.gguf', 'models/Qwen3.5-4B-Q4_K_M.gguf', 'models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf']),
  engines: list(a.engines, ['llmwasm', 'llmwasm-webgpu', 'llamacpp', 'llamacpp-gpu']),
  tokens: Number(a.tokens ?? 2048), runs: Number(a.runs ?? 5), window: Number(a.window ?? 256), label: a.label ?? 'machine',
};
const out = resolveModel(a.out ?? `results/sustained-${today()}-${opts.label}.json`);
const llamaDir = process.env.LLAMA_CPP_DIR || join(root, 'tools', 'llama.cpp');
const prompt = readFileSync(join(root, 'bench/prompts/prompt-128.txt'), 'utf8');
const log = (s) => console.log(s);
const thermal = () => {
  if (process.platform !== 'darwin') return null;
  try { return execFileSync('pmset', ['-g', 'therm'], { encoding: 'utf8' }).split('\n').filter((l) => /=|warning/i.test(l)).map((l) => l.trim()).join('; '); } catch { return null; }
};
let sha = '';
try { sha = execFileSync('git', ['-C', root, 'rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim(); } catch { /* not a checkout */ }
const results = { date: new Date().toISOString(), machine: machineInfo(), opts: { ...opts, models: opts.models.map((m) => basename(m)) }, llmwasm: sha, thermalStart: thermal(), rows: [] };
const save = () => { mkdirSync(join(out, '..'), { recursive: true }); writeFileSync(out, scrubbedJson(results, 1)); };

async function browserRun(model, backend) {
  const server = await startServer();
  const browser = await chromium.launch({ channel: process.env.LLM_WASM_GPU_CHANNEL || 'chrome', headless: false });
  try {
    const page = await browser.newPage();
    await page.goto(`${server.origin}/web/compare-llmwasm.html`);
    await page.waitForFunction(() => window.benchReady === true);
    return await page.evaluate(async ({ url, backend, prompt, tokens, runs, window: W }) => {
      const { createEngine } = await import('/src/js/engine.js');
      const e = await createEngine({ model: url, backend, ctx: 4096, speculative: false, ...(backend === 'webgpu' ? { gpu: { budgetBytes: Infinity } } : {}) });
      const info = { backend: e.info.backend, threads: e.info.threads ?? null, build: e.info.build ?? null };
      for await (const ev of e.generate(prompt, { raw: true, temperature: 0, maxTokens: 16, ignoreEos: true })) void ev; // warm-up, as llama-bench
      const out = [];
      for (let r = 0; r < runs; r++) {
        e.reset();
        const times = [];
        let st;
        for await (const ev of e.generate(prompt, { raw: true, temperature: 0, maxTokens: tokens, ignoreEos: true })) {
          if (ev.type === 'token') times.push(performance.now()); else if (ev.type === 'done') st = ev.stats;
        }
        const windows = [];
        for (let i = 0; i + W < times.length; i += W) windows.push(+((W * 1000) / (times[i + W] - times[i])).toFixed(1));
        out.push({ tokens: times.length, decodeTokS: +st.decodeTokS.toFixed(1), prefillTokS: +st.prefillTokS.toFixed(1), wallS: +((times.at(-1) - times[0]) / 1000).toFixed(1), windows });
      }
      await e.dispose();
      return { info, runs: out };
    }, { url: server.origin + modelUrl(resolveModel(model)), backend, prompt, tokens: opts.tokens, runs: opts.runs, window: opts.window });
  } finally { await browser.close(); server.close(); }
}

function nativeRun(model, ngl) {
  const exe = join(llamaDir, process.platform === 'win32' ? 'llama-bench.exe' : 'llama-bench');
  if (!existsSync(exe)) throw new Error(`llama-bench not found in ${llamaDir} (set LLAMA_CPP_DIR)`);
  return new Promise((resolve, reject) => {
    const p = spawn(exe, ['-m', resolveModel(model), '-p', '0', '-n', String(opts.tokens), '-r', String(opts.runs), '-ngl', String(ngl), '-o', 'json'], { stdio: ['ignore', 'pipe', 'pipe'] });
    let so = '', se = '';
    p.stdout.on('data', (d) => { so += d; });
    p.stderr.on('data', (d) => { se += d; });
    p.on('close', (code) => {
      if (code) return reject(new Error(`llama-bench exit ${code}: ${se.slice(-400)}`));
      const x = JSON.parse(so)[0];
      resolve({ info: { build: x.build_number, backends: x.backends, threads: x.n_threads, ngl }, runs: x.samples_ts.map((t) => ({ tokens: opts.tokens, decodeTokS: +t.toFixed(1) })) });
    });
  });
}

for (const model of opts.models) {
  if (!existsSync(resolveModel(model))) { log(`skip ${model}: missing`); continue; }
  for (const engine of opts.engines) {
    const t0 = Date.now();
    let row = { model: basename(model), engine, load1: +loadavg()[0].toFixed(2) };
    try {
      const r = engine === 'llmwasm' ? await browserRun(model, 'wasm') : engine === 'llmwasm-webgpu' ? await browserRun(model, 'webgpu')
        : await nativeRun(model, engine === 'llamacpp' ? 0 : 99);
      const d = r.runs.map((x) => x.decodeTokS);
      row = { ...row, ...r, seconds: Math.round((Date.now() - t0) / 1000), decode: stats(d), firstToLast: d.length > 1 ? +(d.at(-1) / d[0]).toFixed(3) : null, thermal: thermal() };
      if (r.runs[0]?.windows?.length) row.windowFirstToLast = r.runs.map((x) => +(x.windows.at(-1) / x.windows[0]).toFixed(3));
    } catch (e) { row.error = String(e?.message || e).split('\n')[0]; }
    results.rows.push(row);
    log(`${row.model} [load ${row.load1}] ${engine.padEnd(15)} ${row.error ? 'ERROR ' + row.error : `runs ${row.runs.map((x) => x.decodeTokS).join(' / ')} tok/s; last/first run ${row.firstToLast}${row.windowFirstToLast ? `; last/first ${opts.window}-token window ${row.windowFirstToLast.join(' ')}` : ''}; ${row.thermal ?? ''}`}`);
    save();
  }
}
results.thermalEnd = thermal();
save();
const L = [`### Sustained generation — ${results.date.slice(0, 10)} (${opts.label})`, '',
  `${results.machine.cpu}, ${(results.machine.ramBytes / 2 ** 30).toFixed(0)} GB, ${results.machine.os}; llm.wasm ${sha}. ${opts.tokens} greedy tokens after a 128-token prompt (EOS ignored, speculative off), ${opts.runs} runs back to back per engine; ctx 4096.`, '',
  `| model | engine | load1 at start | decode tok/s per run (back to back) | median | last / first run | llm.wasm: last / first ${opts.window}-token window per run | thermal after |`, '|---|---|---:|---|---:|---:|---|---|'];
for (const r of results.rows) {
  if (r.error) { L.push(`| ${r.model} | ${r.engine} | ${r.load1} | ERROR ${r.error} | | | | |`); continue; }
  L.push(`| ${r.model} | ${r.engine} | ${r.load1} | ${r.runs.map((x) => x.decodeTokS).join(' / ')} | ${fmtStat(r.decode, 1)} | ${r.firstToLast ?? '–'} | ${r.windowFirstToLast?.join(' ') ?? '– (llama-bench reports a mean per run)'} | ${r.thermal ?? '–'} |`);
}
writeFileSync(out.replace(/\.json$/, '.md'), L.join('\n') + '\n');
log('\n' + L.join('\n'));
