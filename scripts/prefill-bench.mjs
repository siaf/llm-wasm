// Prefill (prompt processing) benchmark: llm.wasm (Chromium, wasm backend) vs native llama.cpp CPU, same session,
// interleaved runs. Prefill of 128 / 512 token ids from an empty cache, threads 4 / 8 / auto; optionally decode.
//
//   node scripts/prefill-bench.mjs --models models/Qwen3-0.6B-Q4_K_M.gguf,... [--threads 4,8,auto] [--tokens 128,512]
//     [--runs 3] [--engines llmwasm,llamacpp] [--roots cur=.,base=.ab/base] [--reps 2] [--decode 64] [--out results/prefill-<date>.json]
//
// llm.wasm: one fresh Chromium per (run, root, model, threads); load from a local File, warm-up (64 + 128 ids), then
// per prompt length the best of --reps prefills (engine.raw.prefill). 'auto' = the engine's own thread tuning.
// --roots: several llm.wasm checkouts (each served by its own scripts/serve.mjs) for A/B runs of two builds.
// llama.cpp: llama-bench -p <tokens> -n <decode> -r <reps> (-t N; 'auto' = llama-bench's default thread count).
// --decode n: llm.wasm decodes n greedy steps after a 128-token prefill (best of --reps); llama.cpp: its tg<n>.
// Ids: bench/prompts/long.ids (Qwen3 vocabulary) or long-qwen35.ids for Qwen3.5 / Qwen4 files (--ids to override).
// Report: median (min-max) over runs; results/prefill-<date>.json|md (paths scrubbed).
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname, basename, resolve } from 'node:path';
import { createServer } from 'node:net';
import { root, parseArgs, list, stats, resolveModel, machineInfo, today, waitForIdle, modelParts } from './lib/common.mjs';
import { launchBrowser, openHarness } from './lib/engines/browser.mjs';
import { scrubbedJson } from './lib/scrub.mjs';

const a = parseArgs();
const opts = {
  models: list(a.models, ['models/Qwen3-0.6B-Q4_K_M.gguf']).map(resolveModel),
  threads: list(a.threads, ['4', '8', 'auto']).map((t) => (t === 'auto' ? 'auto' : Number(t))),
  tokens: list(a.tokens, ['128', '512']).map(Number),
  runs: Number(a.runs ?? 3),
  reps: Number(a.reps ?? 2),
  engines: list(a.engines, ['llmwasm', 'llamacpp']),
  roots: list(a.roots, ['cur=.']).map((s) => { const [name, p] = s.split('='); return { name, dir: resolve(root, p ?? '.') }; }),
  ctx: Number(a.ctx ?? 2048),
  idle: Number(a.idle ?? 0.15),
  build: a.build ?? null,
  decode: Number(a.decode ?? 0),
};
const out = resolveModel(a.out ?? `results/prefill-${today()}.json`);
const log = (s) => console.log(s);
const LLAMA_DIR = process.env.LLAMA_CPP_DIR || join(root, 'tools', 'llama.cpp');
const idsFor = (m) => readFileSync(resolveModel(a.ids ?? (/qwen3\.5|qwen4/i.test(basename(m)) ? 'bench/prompts/long-qwen35.ids' : 'bench/prompts/long.ids')), 'utf8').split(',').map(Number);

function run(cmd, args) {
  return new Promise((res, rej) => {
    const p = spawn(cmd, args, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    const o = [], e = [];
    p.stdout.on('data', (d) => o.push(d)); p.stderr.on('data', (d) => e.push(d));
    p.on('error', rej);
    p.on('close', (code) => res({ code, stdout: Buffer.concat(o).toString('utf8'), stderr: Buffer.concat(e).toString('utf8') }));
  });
}
async function serve(dir) {
  const port = await new Promise((r) => { const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => r(p)); }); });
  const server = spawn(process.execPath, [join(dir, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'], cwd: dir });
  await new Promise((res, rej) => {
    server.stdout.on('data', (d) => { if (String(d).includes('http://')) res(); });
    server.on('exit', (c) => rej(new Error(`server exited ${c}`)));
  });
  return { origin: `http://localhost:${port}`, close: () => server.kill() };
}

async function llmwasm(origin, model, threads) {
  const b = await launchBrowser();
  try {
    const page = await openHarness(b.context, origin, 'compare-llmwasm', (s) => a.verbose && log('    ' + s));
    await page.setInputFiles('#file', modelParts(model));
    const ld = await page.evaluate((o) => window.benchLoad(o), { source: 'file', threads, ctx: opts.ctx, ...(opts.build ? { build: opts.build } : {}) });
    const ids = idsFor(model);
    await page.evaluate((x) => window.benchPrefillIds({ ids: x }), ids.slice(0, 64));
    await page.evaluate((x) => window.benchPrefillIds({ ids: x }), ids.slice(0, 128));
    const res = {};
    for (const n of opts.tokens) {
      let best = 0;
      for (let i = 0; i < opts.reps; i++) best = Math.max(best, (await page.evaluate((x) => window.benchPrefillIds({ ids: x }), ids.slice(0, n))).tokS);
      res[n] = best;
    }
    // decode (--decode steps): greedy steps after a 128-token prefill, best of --reps
    if (opts.decode) {
      let best = 0;
      for (let i = 0; i < opts.reps; i++) best = Math.max(best, (await page.evaluate((o) => window.benchDepthDecode(o), { ids: ids.slice(0, 128), steps: opts.decode })).tokS);
      res.decode = best;
    }
    const info = ld.info;
    return { tokS: res, threads: info.threads, prefillThreads: info.prefillThreads, build: info.build, variant: info.variant };
  } finally { await b.close(); }
}

async function llamacpp(model, threads) {
  const args = ['-m', modelParts(model)[0], '-p', opts.tokens.join(','), '-n', String(opts.decode), '-r', String(opts.reps), '-o', 'json', ...(threads === 'auto' ? [] : ['-t', String(threads)])];
  const r = await run(join(LLAMA_DIR, process.platform === 'win32' ? 'llama-bench.exe' : 'llama-bench'), args);
  if (r.code !== 0) throw new Error(`llama-bench failed: ${r.stderr.slice(-500)}`);
  const rows = JSON.parse(r.stdout.slice(r.stdout.indexOf('[')));
  return { tokS: Object.fromEntries(rows.map((x) => (x.n_gen ? ['decode', x.avg_ts] : [x.n_prompt, x.avg_ts]))), threads: rows[0]?.n_threads, version: `${rows[0]?.build_commit} (${rows[0]?.build_number})`, backend: rows[0]?.backends };
}

const servers = {};
for (const r of opts.roots) if (opts.engines.includes('llmwasm')) servers[r.name] = await serve(r.dir);
const engineList = [
  ...(opts.engines.includes('llmwasm') ? opts.roots.map((r) => ({ name: opts.roots.length > 1 ? `llmwasm:${r.name}` : 'llmwasm', go: (m, t) => llmwasm(servers[r.name].origin, m, t) })) : []),
  ...(opts.engines.includes('llamacpp') ? [{ name: 'llamacpp', go: llamacpp }] : []),
];
const samples = []; // {run, engine, model, threads, tokens, tokS, meta}
const cols = [...opts.tokens, ...(opts.decode ? ['decode'] : [])];
try {
  for (let r = 0; r < opts.runs; r++) {
    for (const model of opts.models) {
      for (const t of opts.threads) {
        const order = engineList.map((_, i) => engineList[(i + r) % engineList.length]);
        for (const e of order) {
          await waitForIdle({ threshold: opts.idle });
          const res = await e.go(model, t);
          for (const n of cols) samples.push({ run: r, engine: e.name, model: basename(model), threads: t, tokens: n, tokS: res.tokS[n], meta: { ...res, tokS: undefined } });
          log(`run ${r + 1} ${basename(model)} t=${t} ${e.name}: ${cols.map((n) => `${n === 'decode' ? 'tg' + opts.decode : 'pp' + n} ${res.tokS[n]?.toFixed(1)}`).join(', ')}${res.prefillThreads ? ` (prefill threads ${res.prefillThreads})` : ''}`);
        }
      }
    }
  }
} finally { for (const s of Object.values(servers)) s.close(); }

const rows = [];
for (const model of opts.models.map((m) => basename(m))) {
  for (const t of opts.threads) {
    for (const n of cols) {
      const row = { model, threads: t, tokens: n === 'decode' ? `decode ${opts.decode}` : n };
      for (const e of engineList) row[e.name] = stats(samples.filter((s) => s.model === model && s.threads === t && s.tokens === n && s.engine === e.name).map((s) => s.tokS));
      rows.push(row);
    }
  }
}
const f = (s) => (s ? `${s.median.toFixed(0)} (${s.min.toFixed(0)}–${s.max.toFixed(0)})` : 'n/a');
const names = engineList.map((e) => e.name);
const ref = names.includes('llamacpp') ? 'llamacpp' : null;
const md = [`# Prefill benchmark ${today()}`, '', `Chromium (Playwright bundled), llm.wasm wasm backend; llama.cpp native CPU (llama-bench). ${opts.runs} interleaved runs, median (min–max) tok/s; best of ${opts.reps} per run.`, '',
  `| model | threads | tokens | ${names.join(' | ')}${ref ? ` | ${names.filter((n) => n !== ref).map((n) => `${n} / llama.cpp`).join(' | ')}` : ''} |`,
  `|---|---|---:|${names.map(() => '---:').join('|')}|${ref ? names.filter((n) => n !== ref).map(() => '---:').join('|') + '|' : ''}`,
  ...rows.map((r) => `| ${r.model} | ${r.threads} | ${r.tokens} | ${names.map((n) => f(r[n])).join(' | ')}${ref ? ' | ' + names.filter((n) => n !== ref).map((n) => (r[n] && r[ref] ? `${(r[n].median / r[ref].median).toFixed(2)}×` : 'n/a')).join(' | ') : ''} |`)].join('\n');
log('\n' + md);
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, scrubbedJson({ date: today(), machine: machineInfo(), opts: { ...opts, models: opts.models.map((m) => basename(m)) }, rows, samples }));
writeFileSync(out.replace(/\.json$/, '.md'), md + '\n');
log(`\nwrote ${out} (+ .md)`);
