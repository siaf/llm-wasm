// M3 Part B: model lifecycle benchmark (router use case: always-on small model vs on-demand big
// model). For every model file x ctx x run, per engine:
//   storage   file size; OPFS bytes after caching (navigator.storage.estimate delta + sum of OPFS files
//             + bytes on disk in the profile's "File System" folder)
//   cold      fresh browser, load from a local File (no network, no OPFS): time to ready + llm.wasm's
//             per-phase breakdown (engine.info.timings)
//   first     first visit through the engine's URL loader: download from the localhost server into OPFS + load
//   opfs      browser restarted (persistent profile), load from OPFS; OS page cache is warm
//   ttft      first token of a short prompt right after load
//   memory    renderer / total Chromium RSS (peak exact per process, steady after load + first
//             generation), JS heap, measureUserAgentSpecificMemory, wasm memory split (weights / KV / scratch)
//   unload    dispose (+ GC) -> RSS after; reload from OPFS in the same page -> time + RSS
// Native llama.cpp: llama-completion -n 1 (load time, TTFT, peak working set / private bytes).
// llm.asm (WSL2): asm-llm --tokens <ids> -n 1 (exec + mmap + init, TTFT, peak RSS; .asmbin bytes on disk).
//
//   npm run bench:lifecycle -- [--models models/a.gguf,models/b.gguf] [--ctx 4096,512] [--runs 3]
//     [--engines llmwasm,wllama,llamacpp,llmasm] [--threads auto] [--out results/lifecycle-<date>.json] [--headed]
// Engines also: llmwasm-webgpu (installed Chrome, WebGPU backend; the GPU process's peak is reported too) and
// llamacpp-metal (-ngl 99). On macOS llamacpp runs -ngl 0 (the Metal build would otherwise offload every layer), and
// memory is phys_footprint / its OS-tracked peak (scripts/lib/procmon.mjs; GPU buffers count in the process that owns
// them: Chrome's GPU process, llama.cpp itself), plus the sampled peak RSS.
import { mkdirSync, writeFileSync, readFileSync, statSync, existsSync, rmSync, readdirSync } from 'node:fs';
import { dirname, join, basename } from 'node:path';
import { root, parseArgs, list, stats, sleep, startServer, resolveModel, modelUrl, machineInfo, fmtStat, today, waitForIdle } from './lib/common.mjs';
import { launchBrowser, openHarness, browserMonitor, rendererOf, ENGINE_PAGES, GPU_CHANNEL } from './lib/engines/browser.mjs';
import { createLlamaCpp } from './lib/engines/llamacpp.mjs';
import { createLlmAsm } from './lib/engines/llmasm.mjs';
import { openSource, readHeader } from '../src/js/model.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { createBrowserEngine } from './lib/engines/browser.mjs';

import { scrubbedJson } from './lib/scrub.mjs';
import { loadavg } from 'node:os';
const a = parseArgs();
const opts = {
  models: list(a.models, ['models/Qwen3-0.6B-Q8_0.gguf']).map(resolveModel),
  ctx: list(a.ctx, ['4096', '512']).map(Number),
  runs: Number(a.runs ?? 3),
  engines: list(a.engines, ['llmwasm', 'wllama', 'llamacpp', 'llmasm']),
  threads: a.threads && a.threads !== 'auto' ? Number(a.threads) : 'auto',
  shortPromptFile: resolveModel(a['prompt-file'] ?? 'bench/prompts/prompt-short.txt'),
  idle: Number(a.idle ?? 0.1),
  headed: !!a.headed,
};
const out = resolveModel(a.out ?? `results/lifecycle-${today()}.json`);
const shortPrompt = readFileSync(opts.shortPromptFile, 'utf8');
for (const m of opts.models) if (!existsSync(m)) { console.error(`model not found: ${m}`); process.exit(1); }
const log = (s) => console.log(s);
const MiB = 2 ** 20;
const LAUNCH = { headed: opts.headed, extraArgs: ['--enable-blink-features=ForceEagerMeasureMemory'] };
// per-engine launch options and load options (llmwasm-webgpu: installed Chrome + the WebGPU backend)
const launchOf = (engine) => (engine === 'llmwasm-webgpu' ? { ...LAUNCH, channel: GPU_CHANNEL } : LAUNCH);
const loadOf = (engine, o) => (engine === 'llmwasm-webgpu' ? { ...o, backend: 'webgpu' } : o);
const gpuPeak = (summary) => summary.byProcess.filter((p) => p.type === 'gpu-process').sort((x, y) => y.peakWs - x.peakWs)[0]?.peakWs ?? null;
const profileDir = (engine) => join(root, 'results', '.profiles', `lifecycle-${engine}`);

function dirBytes(d) {
  let n = 0;
  if (!existsSync(d)) return 0;
  for (const e of readdirSync(d, { withFileTypes: true })) n += e.isDirectory() ? dirBytes(join(d, e.name)) : statSync(join(d, e.name)).size;
  return n;
}
const snap = (s) => (s ? { total: s.total, renderer: rendererOf(s) } : null);
const rendererPeak = (summary) => summary.byProcess.filter((p) => p.type === 'renderer').sort((x, y) => y.peakWs - x.peakWs)[0] ?? null;

async function settle(page, mon) {
  await page.evaluate(() => window.benchMemory({ ua: false })); // 2x gc()
  await sleep(1000);
  await mon.sample();
  return mon.sample();
}

/** Fresh (non-persistent) browser: cold load from a local File, short-prompt TTFT, memory, dispose. */
async function coldFromFile(engine, model, ctx, origin) {
  const b = await launchBrowser(launchOf(engine));
  let mon;
  try {
    const page = await openHarness(b.context, origin, ENGINE_PAGES[engine]);
    mon = await browserMonitor();
    const base = await settle(page, mon);
    await page.setInputFiles('#file', model);
    const load = await page.evaluate((o) => window.benchLoad(o), loadOf(engine, { source: 'file', threads: opts.threads, ctx, verbose: true }));
    const afterLoad = await mon.sample();
    const gen = await page.evaluate((o) => window.benchGenerate(o), { prompt: shortPrompt, maxTokens: 16 });
    const heap = await page.evaluate(() => window.benchMemory({ ua: true }));
    const steady = await settle(page, mon);
    const unload = await page.evaluate(() => window.benchUnload());
    const afterDispose = await settle(page, mon);
    const s = await mon.stop();
    mon = null;
    const rp = rendererPeak(s);
    return {
      browser: b.version, loadMs: load.loadMs, info: load.info, ttftMs: gen.ttftMs, firstText: gen.text, unloadMs: unload.unloadMs,
      memory: {
        rendererPeakWs: rp?.peakWs ?? null, rendererPeakPriv: rp?.peakPriv ?? null, totalPeakWs: s.peakWsSum, gpuProcessPeak: gpuPeak(s),
        baseline: snap(base), afterLoad: snap(afterLoad), steady: snap(steady), afterDispose: snap(afterDispose),
        jsHeap: heap.usedJSHeap, uaMemory: heap.ua,
      },
    };
  } finally { await mon?.stop(); await b.close(); }
}

/** Persistent profile: populate OPFS via the engine's URL loader, restart, load from OPFS, dispose + reload in the same page. */
async function opfsCycle(engine, model, ctx, origin) {
  const dir = profileDir(engine);
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const url = origin + modelUrl(model);
  const res = {};
  // 1) first visit: download (localhost) -> OPFS -> load
  let b = await launchBrowser({ ...launchOf(engine), userDataDir: dir });
  try {
    const page = await openHarness(b.context, origin, ENGINE_PAGES[engine]);
    await page.evaluate(() => window.benchClearStorage());
    const before = await page.evaluate(() => window.benchStorage());
    const load = await page.evaluate((o) => window.benchLoad(o), loadOf(engine, { source: url, threads: opts.threads, ctx }));
    const after = await page.evaluate(() => window.benchStorage());
    await page.evaluate(() => window.benchUnload());
    res.firstVisit = { loadMs: load.loadMs, timings: load.info?.timings ?? null };
    res.storage = {
      estimateDelta: after.usage != null && before.usage != null ? after.usage - before.usage : null,
      opfsBytes: after.opfsBytes, opfsFiles: after.opfsFiles, quota: after.quota, usageDetails: after.usageDetails,
    };
  } finally { await b.close(); }
  res.storage.profileFileSystemBytes = dirBytes(join(dir, 'Default', 'File System'));

  // 2) browser restart -> load from OPFS -> TTFT -> dispose -> reload in the same page
  b = await launchBrowser({ ...launchOf(engine), userDataDir: dir });
  let mon;
  try {
    const page = await openHarness(b.context, origin, ENGINE_PAGES[engine]);
    mon = await browserMonitor();
    const base = await settle(page, mon);
    const load = await page.evaluate((o) => window.benchLoad(o), loadOf(engine, { source: url, threads: opts.threads, ctx }));
    const gen = await page.evaluate((o) => window.benchGenerate(o), { prompt: shortPrompt, maxTokens: 16 });
    const steady = await settle(page, mon);
    const unload = await page.evaluate(() => window.benchUnload());
    const afterDispose = await settle(page, mon);
    const reload = await page.evaluate((o) => window.benchLoad(o), loadOf(engine, { source: url, threads: opts.threads, ctx }));
    const gen2 = await page.evaluate((o) => window.benchGenerate(o), { prompt: shortPrompt, maxTokens: 16 });
    const afterReload = await settle(page, mon);
    await page.evaluate(() => window.benchUnload());
    const afterDispose2 = await settle(page, mon);
    const s = await mon.stop();
    mon = null;
    const rp = rendererPeak(s);
    res.opfs = { loadMs: load.loadMs, timings: load.info?.timings ?? null, ttftMs: gen.ttftMs, unloadMs: unload.unloadMs };
    res.reload = { loadMs: reload.loadMs, timings: reload.info?.timings ?? null, ttftMs: gen2.ttftMs };
    res.memory = {
      rendererPeakWs: rp?.peakWs ?? null, totalPeakWs: s.peakWsSum, gpuProcessPeak: gpuPeak(s),
      baseline: snap(base), steady: snap(steady), afterDispose: snap(afterDispose), afterReload: snap(afterReload), afterDispose2: snap(afterDispose2),
    };
  } finally { await mon?.stop(); await b.close(); }
  return res;
}

const server = await startServer();
const natives = {
  llamacpp: opts.engines.includes('llamacpp') ? createLlamaCpp(process.platform === 'darwin' ? { ngl: 0 } : {}) : null,
  'llamacpp-metal': opts.engines.includes('llamacpp-metal') ? createLlamaCpp({ name: 'llamacpp-metal', label: 'llama.cpp (native Metal)', ngl: 99 }) : null,
  llmasm: opts.engines.includes('llmasm') ? createLlmAsm() : null,
};
const versions = {};
for (const e of opts.engines) {
  if (natives[e]) versions[e] = await natives[e].probe();
  else versions[e] = await createBrowserEngine(e, { origin: server.origin }).probe();
  log(`${e}: ${versions[e].available ? versions[e].version : 'UNAVAILABLE — ' + versions[e].reason}`);
}
const engines = opts.engines.filter((e) => versions[e].available);
const results = {
  date: new Date().toISOString(), machine: machineInfo(), versions,
  opts: { ...opts, models: opts.models.map((m) => basename(m)), shortPromptFile: basename(opts.shortPromptFile) },
  coldCache: process.platform === 'darwin' ? 'not measured: evicting the model from the macOS file cache needs sudo (purge); every load here has the file in the OS page cache'
    : 'not measured: evicting the model from the Windows file cache needs admin rights (standby-list purge requires SeProfileSingleProcessPrivilege); every load here has the file in the OS page cache',
  models: {},
};

try {
  for (const model of opts.models) {
    const M = results.models[basename(model)] = { file: basename(model), bytes: statSync(model).size, runs: [] };
    const src = await openSource(model);
    const promptIds = Tokenizer.fromGGUF((await readHeader(src)).metadata).encode(shortPrompt);
    await src.close();
    log(`\n== ${M.file} (${(M.bytes / MiB).toFixed(0)} MiB), ctx ${opts.ctx.join(',')}, ${opts.runs} runs`);
    for (let r = 0; r < opts.runs; r++) {
      for (const ctx of opts.ctx) {
        const order = engines.map((_, i) => engines[(i + r) % engines.length]);
        for (const engine of order) {
          const idle = await waitForIdle({ threshold: opts.idle });
          const row = { engine, ctx, run: r, idle, load1: +loadavg()[0].toFixed(2) };
          try {
            if (natives[engine]) {
              row.native = await natives[engine].load({ model, ctx, threads: opts.threads, promptFile: opts.shortPromptFile, promptIds });
            } else {
              row.cold = await coldFromFile(engine, model, ctx, server.origin);
              await waitForIdle({ threshold: opts.idle });
              Object.assign(row, await opfsCycle(engine, model, ctx, server.origin));
            }
          } catch (e) { row.error = String(e?.stack || e); }
          M.runs.push(row);
          log(`  run ${r + 1} [load ${row.load1}] ${engine.padEnd(8)} ctx ${String(ctx).padEnd(5)} ${row.error ? 'ERROR ' + row.error.split('\n')[0] : line(row)}`);
          mkdirSync(dirname(out), { recursive: true });
          writeFileSync(out, scrubbedJson(results, 1));
        }
      }
    }
    M.summary = summarize(M);
  }
} finally {
  server.close();
}

writeFileSync(out, scrubbedJson(results, 1));
const md = markdown(results);
writeFileSync(out.replace(/\.json$/, '.md'), md);
log('\n' + md);
log(`wrote ${out} (+ .md)`);

function line(r) {
  const m = (x) => (x == null ? '–' : (x / MiB).toFixed(0));
  if (r.native) return `load ${r.native.loadMs?.toFixed(0)} ms, ttft ${r.native.ttftMs?.toFixed(0)} ms, peak WS ${m(r.native.peakWs)} MiB / private ${m(r.native.peakPriv)} MiB`;
  return `file ${r.cold.loadMs.toFixed(0)} ms, first visit ${r.firstVisit.loadMs.toFixed(0)} ms, opfs ${r.opfs.loadMs.toFixed(0)} ms, reload ${r.reload.loadMs.toFixed(0)} ms, ttft ${r.cold.ttftMs?.toFixed(0)}/${r.opfs.ttftMs?.toFixed(0)} ms, `
    + `OPFS ${m(r.storage.opfsBytes)} MiB, renderer peak ${m(r.cold.memory.rendererPeakWs)} steady ${m(r.cold.memory.steady?.renderer?.ws)} after dispose ${m(r.cold.memory.afterDispose?.renderer?.ws)} MiB`;
}

function summarize(M) {
  const rows = [];
  for (const engine of engines) for (const ctx of opts.ctx) {
    const runs = M.runs.filter((x) => x.engine === engine && x.ctx === ctx && !x.error);
    if (!runs.length) continue;
    const S = (f) => stats(runs.map((x) => { try { return f(x); } catch { return null; } }));
    if (natives[engine]) {
      rows.push({ engine, ctx, n: runs.length, asmbinBytes: runs[0].native.asmbinBytes ?? null, fileLoadMs: S((x) => x.native.loadMs), ttftMs: S((x) => x.native.ttftMs), peakWs: S((x) => x.native.peakWs), peakPriv: S((x) => x.native.peakPriv), peakRssSampled: S((x) => x.native.peakRssSampled), buffers: runs[0].native.buffers });
      continue;
    }
    const T = (k) => S((x) => x.cold.info.timings?.[k]);
    rows.push({
      engine, ctx, n: runs.length,
      opfsBytes: S((x) => x.storage.opfsBytes), estimateDelta: S((x) => x.storage.estimateDelta), diskBytes: S((x) => x.storage.profileFileSystemBytes),
      fileLoadMs: S((x) => x.cold.loadMs), firstVisitMs: S((x) => x.firstVisit.loadMs), opfsLoadMs: S((x) => x.opfs.loadMs), reloadMs: S((x) => x.reload.loadMs),
      ttftMs: S((x) => x.cold.ttftMs), ttftOpfsMs: S((x) => x.opfs.ttftMs), unloadMs: S((x) => x.cold.unloadMs),
      peakWs: S((x) => x.cold.memory.rendererPeakWs), peakPriv: S((x) => x.cold.memory.rendererPeakPriv), totalPeakWs: S((x) => x.cold.memory.totalPeakWs), gpuProcessPeak: S((x) => x.cold.memory.gpuProcessPeak),
      steadyWs: S((x) => x.cold.memory.steady.renderer.ws), steadyPriv: S((x) => x.cold.memory.steady.renderer.priv), steadyTotalWs: S((x) => x.cold.memory.steady.total.ws),
      baselineWs: S((x) => x.cold.memory.baseline.renderer.ws), afterDisposeWs: S((x) => x.cold.memory.afterDispose.renderer.ws), afterDisposePriv: S((x) => x.cold.memory.afterDispose.renderer.priv),
      afterReloadWs: S((x) => x.memory.afterReload.renderer.ws), afterDispose2Ws: S((x) => x.memory.afterDispose2.renderer.ws),
      jsHeap: S((x) => x.cold.memory.jsHeap), uaBytes: S((x) => x.cold.memory.uaMemory?.bytes),
      wasm: engine.startsWith('llmwasm') && runs[0].cold.info?.weightBytes != null ? (({ memoryBytes, weightBytes, kvBytes, scratchBytes, ctx: c, threads, prefillThreads }) => ({ memoryBytes, weightBytes, kvBytes, scratchBytes, ctx: c, threads, prefillThreads }))(runs[0].cold.info) : null,
      wllama: engine === 'wllama' ? { threads: runs[0].cold.info?.threads, n_ctx: runs[0].cold.info?.n_ctx, buffers: runs[0].cold.info?.buffers } : null,
      breakdown: engine.startsWith('llmwasm') ? Object.fromEntries(['headerMs', 'compileMs', 'memoryMs', 'instantiateMs', 'workersMs', 'readMs', 'repackMs', 'tensorsMs', 'ropeMs', 'tuneMs', 'totalMs'].map((k) => [k, T(k)])) : null,
      opfsBreakdown: engine.startsWith('llmwasm') ? Object.fromEntries(['downloadMs', 'headerMs', 'tensorsMs', 'tuneMs', 'totalMs'].map((k) => [k, S((x) => x.opfs.timings?.[k])])) : null,
    });
  }
  return rows;
}

function markdown(R) {
  const L = [];
  const f = (s, d = 0) => fmtStat(s, d);
  const mb = (s) => fmtStat(s, 0, MiB);
  L.push(`### Model lifecycle — ${R.date.slice(0, 10)}`);
  L.push('');
  L.push(`${R.machine.cpu}, ${(R.machine.ramBytes / 2 ** 30).toFixed(0)} GB RAM, ${R.machine.os}. ${Object.entries(R.versions).map(([k, v]) => `${k}: ${v.version ?? v.reason}`).join('; ')}.`);
  L.push(`${R.opts.runs} run(s), median (min–max). Threads: ${R.opts.threads}. TTFT prompt: ${JSON.stringify(readFileSync(opts.shortPromptFile, 'utf8'))} (raw, 16 tokens generated). ${R.coldCache}.`);
  for (const M of Object.values(R.models)) {
    L.push('');
    L.push(`#### ${M.file} — ${(M.bytes / MiB).toFixed(0)} MiB on disk`);
    L.push('');
    L.push('| engine | ctx | OPFS bytes MiB | load from File ms | first visit (localhost download + load) ms | load from OPFS after restart ms | reload (same page) ms | TTFT after load ms |');
    L.push('|---|---:|---:|---:|---:|---:|---:|---:|');
    for (const r of M.summary) {
      if (r.engine.startsWith('llamacpp')) { L.push(`| ${r.engine === 'llamacpp-metal' ? 'llama.cpp (native Metal, mmap)' : 'llama.cpp (native, mmap)'} | ${r.ctx} | – (reads the .gguf) | ${f(r.fileLoadMs)} | – | – | – | ${f(r.ttftMs)} |`); continue; }
      if (r.engine === 'llmasm') { L.push(`| llm.asm (WSL2, mmap; exec + mmap + init) | ${r.ctx} | – (.asmbin ${r.asmbinBytes ? (r.asmbinBytes / MiB).toFixed(0) + ' MiB' : '?'} on disk) | ${f(r.fileLoadMs)} | – | – | – | ${f(r.ttftMs)} |`); continue; }
      L.push(`| ${r.engine} | ${r.ctx} | ${mb(r.opfsBytes)} | ${f(r.fileLoadMs)} | ${f(r.firstVisitMs)} | ${f(r.opfsLoadMs)} | ${f(r.reloadMs)} | ${f(r.ttftMs)} |`);
    }
    L.push('');
    const mac = process.platform === 'darwin';
    L.push(mac ? '| engine | ctx | peak footprint MiB | GPU process peak footprint MiB | steady RSS MiB | steady footprint MiB | RSS after dispose + GC MiB | after reload MiB | page baseline MiB | JS heap MiB | wasm memory (weights + KV + scratch) MiB |'
      : '| engine | ctx | peak RSS MiB | steady RSS MiB | steady private MiB | RSS after dispose + GC MiB | after reload MiB | page baseline MiB | JS heap MiB | wasm memory (weights + KV + scratch) MiB |');
    L.push(mac ? '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|' : '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|');
    for (const r of M.summary) {
      if (r.engine === 'llmasm') { L.push(`| llm.asm (process, WSL2) | ${r.ctx} | ${mb(r.peakWs)} (max RSS) | – | – | 0 (process exits) | – | – | – | – |`); continue; }
      if (r.engine.startsWith('llamacpp') && mac) { L.push(`| ${r.engine} (process) | ${r.ctx} | ${mb(r.peakWs)} (max RSS ${mb(r.peakRssSampled)}) | (in the process) | – | – | 0 (process exits) | – | – | – | ${r.buffers?.filter((b) => /buffer size/.test(b)).map((b) => b.replace(/^.*?(\w+)\s+(\w+) buffer size =\s*/, '$2 ').replace(/\s+/g, ' ')).join(', ') || '–'} |`); continue; }
      if (r.engine.startsWith('llamacpp')) { L.push(`| llama.cpp (process) | ${r.ctx} | ${mb(r.peakWs)} | – | ${mb(r.peakPriv)} (peak) | 0 (process exits) | – | – | – | ${r.buffers?.filter((b) => /buffer size/.test(b)).map((b) => b.replace(/^.*?(\w+)\s+(\w+) buffer size =\s*/, '$2 ').replace(/\s+/g, ' ')).join(', ') || '–'} |`); continue; }
      const w = r.wasm?.memoryBytes ? `${(r.wasm.memoryBytes / MiB).toFixed(0)} = ${(r.wasm.weightBytes / MiB).toFixed(0)} + ${(r.wasm.kvBytes / MiB).toFixed(0)} + ${(r.wasm.scratchBytes / MiB).toFixed(0)}` : (r.wllama?.buffers?.length ? r.wllama.buffers.filter((b) => /buffer size/.test(b)).map((b) => b.replace(/^.*?(\w+)\s+(\w+) buffer size =\s*/, '$2 ').replace(/\s+/g, ' ')).join(', ') : '–');
      if (mac) { L.push(`| ${r.engine} (renderer) | ${r.ctx} | ${mb(r.peakWs)} | ${mb(r.gpuProcessPeak)} | ${mb(r.steadyWs)} | ${mb(r.steadyPriv)} | ${mb(r.afterDisposeWs)} | ${mb(r.afterReloadWs)} | ${mb(r.baselineWs)} | ${fmtStat(r.jsHeap, 1, MiB)} | ${w} |`); continue; }
      L.push(`| ${r.engine} (renderer) | ${r.ctx} | ${mb(r.peakWs)} | ${mb(r.steadyWs)} | ${mb(r.steadyPriv)} | ${mb(r.afterDisposeWs)} | ${mb(r.afterReloadWs)} | ${mb(r.baselineWs)} | ${fmtStat(r.jsHeap, 1, MiB)} | ${w} |`);
    }
    const ours = M.summary.filter((r) => r.breakdown);
    if (ours.length) {
      L.push('');
      L.push('llm.wasm load breakdown (ms; read and repack overlap — they are sums over the streamed chunks):');
      L.push('');
      L.push('| source | ctx | OPFS lookup | header + tokenizer | compile | memory | instantiate | workers | read | repack | tensors (all) | RoPE | autotune | total |');
      L.push('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
      for (const r of ours) {
        const b = r.breakdown;
        L.push(`| File | ${r.ctx} | – | ${f(b.headerMs)} | ${f(b.compileMs)} | ${f(b.memoryMs)} | ${f(b.instantiateMs, 1)} | ${f(b.workersMs)} | ${f(b.readMs)} | ${f(b.repackMs)} | ${f(b.tensorsMs)} | ${f(b.ropeMs)} | ${f(b.tuneMs)} | ${f(b.totalMs)} |`);
        const o = r.opfsBreakdown;
        L.push(`| OPFS (after restart) | ${r.ctx} | ${f(o.downloadMs)} | ${f(o.headerMs)} | | | | | | | ${f(o.tensorsMs)} | | ${f(o.tuneMs)} | ${f(o.totalMs)} |`);
      }
    }
  }
  return L.join('\n');
}
