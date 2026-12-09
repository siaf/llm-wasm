// Sustained / long generation: --tokens (2048) greedy tokens after the 128-token prompt, --runs (5) times back to back in
// one loaded engine, per engine: llm.wasm CPU (wasm) and WebGPU in the installed Chrome, llama.cpp CPU (-ngl 0) and GPU
// (-ngl 99; Metal on a Mac) via llama-bench tg<tokens> -r <runs>. Shows throughput over a long generation (per-window
// tok/s as the context grows, llm.wasm) and across back-to-back runs (thermal / sustained), with the machine's thermal
// state (macOS: pmset -g therm) after each engine block. Speculative decoding off on every engine (llama-bench has none).
// Foreign-CPU gate (--foreign-max, default 20 %): before each engine block, wait until no process outside this script's
// own tree has used more than that share of one core for 60 s (e.g. Spotlight / media analysis after a reboot); while the
// block runs, sample every 5 s, and if a foreign process passes the limit, mark the block contended and rerun it (2 retries).
// Always-on UI / agent processes (WindowServer, kernel_task, the Copilot runtime) are ignored.
//
//   LLAMA_CPP_DIR=... node scripts/sustained.mjs [--models a.gguf,b.gguf] [--engines llmwasm,llmwasm-webgpu,llamacpp,llamacpp-gpu]
//     [--tokens 2048] [--runs 5] [--window 256] [--label m4] [--out results/sustained-<date>-<label>.json]
import { createRequire } from 'node:module';
import { execFileSync, spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';
import { root, parseArgs, list, stats, fmtStat, startServer, resolveModel, modelUrl, machineInfo, today } from './lib/common.mjs';
import { scrubbedJson } from './lib/scrub.mjs';
import { loadavg as osLoadavg } from 'node:os';

const { chromium } = createRequire(join(root, 'package.json'))('playwright');
const a = parseArgs();
const opts = {
  models: list(a.models, ['models/Qwen3-0.6B-Q8_0.gguf', 'models/Qwen3.5-4B-Q4_K_M.gguf', 'models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf']),
  engines: list(a.engines, ['llmwasm', 'llmwasm-webgpu', 'llamacpp', 'llamacpp-gpu']),
  tokens: Number(a.tokens ?? 2048), runs: Number(a.runs ?? 5), window: Number(a.window ?? 256), label: a.label ?? 'machine',
  foreignMax: Number(a['foreign-max'] ?? 20),
};
// seconds since the last keyboard / mouse input (macOS IOHIDSystem); the display state matters for a headed browser
const hidIdle = () => {
  if (process.platform !== 'darwin') return null;
  try { const m = /"HIDIdleTime" = (\d+)/.exec(execFileSync('ioreg', ['-c', 'IOHIDSystem', '-d', '4'], { encoding: 'utf8' })); return m ? Math.round(Number(m[1]) / 1e9) : null; } catch { return null; }
};
const displayAwake = () => {
  if (process.platform !== 'darwin') return null;
  try { return /PreventUserIdleDisplaySleep\s+1/.test(execFileSync('pmset', ['-g', 'assertions'], { encoding: 'utf8' })); } catch { return null; }
};
const IGNORE = /^(WindowServer|kernel_task|copilot-runtime|github|ps)$/;
// processes outside this script's tree using more than foreignMax % CPU: [{pid, cpu, name}]
function foreign() {
  const rows = execFileSync('ps', ['-axo', 'pid=,ppid=,pcpu=,comm='], { encoding: 'utf8' }).trim().split('\n')
    .map((l) => /^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+(.*)$/.exec(l)).filter(Boolean)
    .map((m) => ({ pid: +m[1], ppid: +m[2], cpu: +m[3], name: basename(m[4].trim()) }));
  const kids = new Map();
  for (const r of rows) kids.set(r.ppid, [...(kids.get(r.ppid) ?? []), r.pid]);
  const own = new Set([process.pid]);
  for (const q = [process.pid]; q.length;) for (const k of kids.get(q.pop()) ?? []) if (!own.has(k)) { own.add(k); q.push(k); }
  return rows.filter((r) => !own.has(r.pid) && r.cpu > opts.foreignMax && !IGNORE.test(r.name)).map(({ pid, cpu, name }) => ({ pid, cpu, name }));
}
async function waitQuiet(maxMs = 30 * 60e3) {
  const t0 = Date.now();
  let quietSince = null;
  for (;;) {
    const f = foreign();
    if (f.length) quietSince = null; else quietSince ??= Date.now();
    if (quietSince && Date.now() - quietSince >= 60e3) return { waitedS: Math.round((Date.now() - t0) / 1000) };
    if (Date.now() - t0 > maxMs) throw new Error(`machine not quiet after ${maxMs / 60e3} min: ${f.map((x) => `${x.name} ${x.cpu}%`).join(', ')}`);
    await new Promise((r) => setTimeout(r, 5000));
  }
}
// run fn while sampling foreign CPU every 5 s; returns { result, foreign: [samples over the limit] }
async function watched(fn) {
  const seen = [];
  const t = setInterval(() => { for (const f of foreign()) seen.push({ t: new Date().toISOString().slice(11, 19), ...f }); }, 5000);
  try { return { result: await fn(), foreign: seen }; } finally { clearInterval(t); }
}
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
const loadavg = () => osLoadavg();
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
    let row, attempts = [];
    for (let attempt = 0; attempt < 3; attempt++) {
      const quiet = await waitQuiet();
      const t0 = Date.now();
      row = { model: basename(model), engine, load1: +loadavg()[0].toFixed(2), quietWaitS: quiet.waitedS, attempt, hidIdleS: hidIdle(), displayAwakeAssertion: displayAwake() };
      try {
        const w = await watched(() => (engine === 'llmwasm' ? browserRun(model, 'wasm') : engine === 'llmwasm-webgpu' ? browserRun(model, 'webgpu')
          : nativeRun(model, engine === 'llamacpp' ? 0 : 99)));
        const r = w.result, d = r.runs.map((x) => x.decodeTokS);
        row = { ...row, ...r, hidIdleEndS: hidIdle(), seconds: Math.round((Date.now() - t0) / 1000), decode: stats(d), firstToLast: d.length > 1 ? +(d.at(-1) / d[0]).toFixed(3) : null, thermal: thermal() };
        if (r.runs[0]?.windows?.length) row.windowFirstToLast = r.runs.map((x) => +(x.windows.at(-1) / x.windows[0]).toFixed(3));
        if (w.foreign.length) { row.contended = w.foreign.slice(0, 20); attempts.push({ attempt, contended: row.contended.slice(0, 5), decode: d }); log(`${row.model} ${engine}: contended (${w.foreign[0].name} ${w.foreign[0].cpu}%), retrying`); continue; }
      } catch (e) { row.error = String(e?.message || e).split('\n')[0]; }
      break;
    }
    if (attempts.length) row.discardedAttempts = attempts;
    results.rows.push(row);
    log(`${row.model} [load ${row.load1}, idle ${row.hidIdleS} s, display-awake ${row.displayAwakeAssertion}] ${engine.padEnd(15)} ${row.error ? 'ERROR ' + row.error : `runs ${row.runs.map((x) => x.decodeTokS).join(' / ')} tok/s; last/first run ${row.firstToLast}${row.windowFirstToLast ? `; last/first ${opts.window}-token window ${row.windowFirstToLast.join(' ')}` : ''}; ${row.thermal ?? ''}`}`);
    save();
  }
}
results.thermalEnd = thermal();
save();
const L = [`### Sustained generation — ${results.date.slice(0, 10)} (${opts.label})`, '',
  `${results.machine.cpu}, ${(results.machine.ramBytes / 2 ** 30).toFixed(0)} GB, ${results.machine.os}; llm.wasm ${sha}. ${opts.tokens} greedy tokens after a 128-token prompt (EOS ignored, speculative off), ${opts.runs} runs back to back per engine; ctx 4096. Each engine block started after 60 s with no foreign process above ${opts.foreignMax} % CPU and was rerun if one passed it during the block.`, '',
  `| model | engine | load1 at start | decode tok/s per run (back to back) | median | last / first run | llm.wasm: last / first ${opts.window}-token window per run | thermal after |`, '|---|---|---:|---|---:|---:|---|---|'];
for (const r of results.rows) {
  if (r.error) { L.push(`| ${r.model} | ${r.engine} | ${r.load1} | ERROR ${r.error} | | | | |`); continue; }
  L.push(`| ${r.model} | ${r.engine} | ${r.load1} | ${r.runs.map((x) => x.decodeTokS).join(' / ')}${r.contended ? ' (contended)' : ''} | ${fmtStat(r.decode, 1)} | ${r.firstToLast ?? '–'} | ${r.windowFirstToLast?.join(' ') ?? '– (llama-bench reports a mean per run)'} | ${r.thermal ?? '–'} |`);
}
writeFileSync(out.replace(/\.json$/, '.md'), L.join('\n') + '\n');
log('\n' + L.join('\n'));
