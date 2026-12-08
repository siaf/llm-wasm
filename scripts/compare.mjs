// M3: apples-to-apples engine comparison on the same GGUF file(s).
//
//   npm run bench:compare -- [--models models/Qwen3-0.6B-Q8_0.gguf,...] [--threads 1,4,8,auto] [--runs 3]
//     [--engines llmwasm,llmwasm-webgpu,wllama,llamacpp,llamacpp-vulkan,llmasm,llamacppwsl] [--gen 128] [--ctx 4096] [--prompt-file bench/prompts/prompt-128.txt]
//     [--compare-tokens 64] [--bench-reps 3] [--idle 0.1] [--out results/compare-<date>.json] [--headed]
//
// Every engine gets the same raw prompt (no chat template, no BOS: Qwen3 does not add one), greedy
// decoding, EOS ignored, the same thread counts. Runs are interleaved (run r: for each thread
// count: every engine, rotating the engine order per run) and each browser run is a fresh
// Chromium. Before every measurement the harness waits for the machine to be idle (< --idle CPU).
// Engines are adapters (scripts/lib/engines/*.mjs): {name, label, kind, probe(), sizes(), bench()}.
// GPU engines (llmwasm-webgpu: installed Chrome; llamacpp-vulkan: llama.cpp's Vulkan build, -ngl 99) run once
// per run, at the 'auto' thread setting (or the first one listed): CPU thread counts don't apply to them.
import { mkdirSync, readFileSync, writeFileSync, statSync, existsSync } from 'node:fs';
import { dirname, join, basename } from 'node:path';
import { root, parseArgs, list, stats, sleep, startServer, resolveModel, machineInfo, fmt, fmtStat, today, waitForIdle, modelParts } from './lib/common.mjs';
import { createBrowserEngine } from './lib/engines/browser.mjs';
import { createLlamaCpp } from './lib/engines/llamacpp.mjs';
import { createLlmAsm, createLlamaCppWsl } from './lib/engines/llmasm.mjs';
import { openSource, readHeader } from '../src/js/model.js';
import { Tokenizer } from '../src/js/tokenizer.js';

import { scrubbedJson } from './lib/scrub.mjs';
const a = parseArgs();
const opts = {
  models: list(a.models, ['models/Qwen3-0.6B-Q8_0.gguf']).map(resolveModel),
  threads: list(a.threads, ['1', '4', '8', 'auto']).map((t) => (t === 'auto' ? 'auto' : Number(t))),
  runs: Number(a.runs ?? 3),
  engines: list(a.engines, ['llmwasm', 'wllama', 'llamacpp', 'llmasm']),
  gen: Number(a.gen ?? 128),
  ctx: Number(a.ctx ?? 4096),
  promptFile: resolveModel(a['prompt-file'] ?? 'bench/prompts/prompt-128.txt'),
  compareTokens: Number(a['compare-tokens'] ?? 64),
  benchReps: Number(a['bench-reps'] ?? 3),
  idle: Number(a.idle ?? 0.1),
  headed: !!a.headed,
};
const out = resolveModel(a.out ?? `results/compare-${today()}.json`);
const prompt = readFileSync(opts.promptFile, 'utf8');
for (const m of opts.models) if (!existsSync(m)) { console.error(`model not found: ${m}`); process.exit(1); }
const log = (s) => console.log(s);

const server = await startServer();
const factories = {
  llmwasm: () => createBrowserEngine('llmwasm', { origin: server.origin, headed: opts.headed, onLog: (s) => a.verbose && log('    ' + s) }),
  wllama: () => createBrowserEngine('wllama', { origin: server.origin, headed: opts.headed, onLog: (s) => a.verbose && log('    ' + s) }),
  llamacpp: () => createLlamaCpp(),
  'llmwasm-webgpu': () => createBrowserEngine('llmwasm-webgpu', { origin: server.origin, headed: opts.headed, onLog: (s) => a.verbose && log('    ' + s) }),
  'llamacpp-vulkan': () => createLlamaCpp({ dir: process.env.LLAMA_CPP_VULKAN_DIR || join(root, 'tools', 'llama.cpp-b13041-vulkan'), name: 'llamacpp-vulkan', label: 'llama.cpp (native Vulkan, -ngl 99)', ngl: 99 }),
  llmasm: () => createLlmAsm(),
  llamacppwsl: () => createLlamaCppWsl(), // llama-bench inside WSL2: the VM overhead reference for llm.asm
};
const engines = [];
const probes = {};
for (const n of opts.engines) {
  if (!factories[n]) { console.error(`unknown engine ${n} (known: ${Object.keys(factories)})`); process.exit(1); }
  const e = factories[n]();
  probes[n] = await e.probe();
  log(`${e.label}: ${probes[n].available ? probes[n].version : 'UNAVAILABLE — ' + probes[n].reason}`);
  if (probes[n].available) engines.push(e);
}

const machine = machineInfo();
const results = { date: new Date().toISOString(), opts: { ...opts, models: opts.models.map((m) => basename(m)), promptFile: basename(opts.promptFile) }, machine, probes, sizes: {}, models: {} };

try {
  for (const model of opts.models) {
    const src = await openSource(model);
    const tok = Tokenizer.fromGGUF((await readHeader(src)).metadata);
    await src.close();
    const promptIds = tok.encode(prompt);
    const promptTokens = promptIds.length;
    const M = results.models[basename(model)] = { file: basename(model), bytes: modelParts(model).reduce((n, f) => n + statSync(f).size, 0), promptTokens, runs: [] };
    log(`\n== ${basename(model)} (${(M.bytes / 2 ** 20).toFixed(0)} MiB), prompt ${promptTokens} tokens, ${opts.gen} generated, threads ${opts.threads.join(',')}, ${opts.runs} runs`);
    for (let r = 0; r < opts.runs; r++) {
      for (const threads of opts.threads) {
        const gpuThreads = opts.threads.includes('auto') ? 'auto' : opts.threads[0];
        const order = engines.map((_, i) => engines[(i + r) % engines.length]).filter((e) => !e.gpu || threads === gpuThreads);
        for (const e of order) {
          const idle = await waitForIdle({ threshold: opts.idle });
          const t0 = Date.now();
          let res;
          try {
            res = await e.bench({ model, threads, prompt, promptIds, promptFile: opts.promptFile, gen: opts.gen, ctx: opts.ctx, benchReps: opts.benchReps, nPrompt: promptTokens });
          } catch (err) {
            res = { engine: e.name, error: String(err?.stack || err) };
          }
          res.run = r; res.threads = threads; res.idle = idle; res.wallMs = Date.now() - t0;
          if (res.text != null) res.retokIds = tok.encode(res.text);
          M.runs.push(res);
          log(`  run ${r + 1} ${e.name.padEnd(8)} t=${String(threads).padEnd(4)} ${res.error ? 'ERROR ' + res.error.split('\n')[0]
            : `prefill ${fmt(res.prefillTokS, 1)} tok/s, decode ${fmt(res.decodeTokS, 1)} tok/s, ttft ${fmt(res.ttftMs)} ms, load ${fmt(res.loadMs)} ms, peak ${fmt((res.memory?.rendererPeakWs ?? res.memory?.peakWs) / 2 ** 20)} MiB`}${idle.quiet ? '' : `  (machine busy ${(idle.busy * 100).toFixed(0)}%)`}`);
          writeFileSync(out, scrubbedJson(results, 1)); // partial results survive a crash/reboot
          await sleep(1000);
        }
      }
    }
    M.summary = summarize(M);
    M.outputs = compareOutputs(M, tok);
  }
  for (const e of engines) results.sizes[e.name] = e.sizes();
  results.engineInfo = Object.fromEntries(engines.filter((e) => e.info).map((e) => [e.name, e.info()]));
} finally {
  server.close();
}

mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, scrubbedJson(results, 1));
const md = markdown(results);
writeFileSync(out.replace(/\.json$/, '.md'), md);
log('\n' + md);
log(`wrote ${out} (+ .md)`);

function summarize(M) {
  const rows = [];
  for (const e of engines) {
    for (const threads of opts.threads) {
      if (e.gpu && !M.runs.some((x) => x.engine === e.name && x.threads === threads)) continue;
      const runs = M.runs.filter((x) => x.engine === e.name && x.threads === threads && !x.error);
      if (!runs.length) { rows.push({ engine: e.name, threads, error: M.runs.find((x) => x.engine === e.name && x.threads === threads)?.error ?? 'no runs' }); continue; }
      const pick = (f) => stats(runs.map(f));
      rows.push({
        engine: e.name, threads, n: runs.length,
        threadsUsed: [...new Set(runs.map((x) => x.prefillThreadsUsed && x.prefillThreadsUsed !== x.threadsUsed ? `${x.threadsUsed}/${x.prefillThreadsUsed}` : String(x.threadsUsed)))].join(','),
        decodeTokS: pick((x) => x.decodeTokS), prefillTokS: pick((x) => x.prefillTokS), ttftMs: pick((x) => x.ttftMs), loadMs: pick((x) => x.loadMs),
        decodeTokSWall: pick((x) => x.decodeTokSWall),
        genDecodeTokS: pick((x) => x.completionDecodeTokS ?? x.decodeTokS), genPrefillTokS: pick((x) => x.completionPrefillTokS ?? x.prefillTokS),
        peakWs: pick((x) => x.memory?.rendererPeakWs ?? x.memory?.peakWs), peakPriv: pick((x) => x.memory?.rendererPeakPriv ?? x.memory?.peakPriv),
        totalPeakWs: pick((x) => x.memory?.totalPeakWs ?? x.memory?.peakWs),
        busyRuns: runs.filter((x) => !x.idle?.quiet).length,
      });
    }
  }
  return rows;
}

function firstDiff(x, y, n) { for (let i = 0; i < n; i++) if (x[i] !== y[i]) return i; return n; }

function compareOutputs(M, tok) {
  const N = opts.compareTokens;
  const per = {};
  for (const e of engines) {
    const runs = M.runs.filter((x) => x.engine === e.name && !x.error && x.retokIds);
    if (!runs.length) continue;
    const ref = runs[0];
    per[e.name] = {
      ids: ref.retokIds.slice(0, N), text: tok.decode ? tok.decode(ref.retokIds.slice(0, N)) : ref.text,
      exactIds: ref.idsSource === 'exact' ? ref.ids.slice(0, N) : null,
      // greedy output identical for every run and thread count?
      stable: runs.every((x) => firstDiff(x.retokIds, ref.retokIds, Math.min(N, ref.retokIds.length)) === Math.min(N, ref.retokIds.length)),
      exactEqualsRetok: ref.idsSource === 'exact' ? firstDiff(ref.ids, ref.retokIds, N) === N : null,
    };
  }
  const names = Object.keys(per);
  const pairs = [];
  for (let i = 0; i < names.length; i++) for (let j = i + 1; j < names.length; j++) {
    const A = per[names[i]], B = per[names[j]];
    const exact = !!(A.exactIds && B.exactIds);
    const x = exact ? A.exactIds : A.ids, y = exact ? B.exactIds : B.ids;
    const n = Math.min(N, x.length, y.length);
    const d = firstDiff(x, y, n);
    pairs.push({ a: names[i], b: names[j], firstDivergence: d === n ? null : d, compared: n, basis: exact ? 'exact ids' : 're-tokenized text' });
  }
  return { compareTokens: N, idsNote: 'exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine\'s generated text (wllama and llama-completion expose text only)', per, pairs };
}

function markdown(R) {
  const L = [];
  const MiB = 2 ** 20;
  const label = Object.fromEntries(engines.map((e) => [e.name, e.label]));
  L.push(`### Engine comparison — ${R.date.slice(0, 10)}`);
  L.push('');
  L.push(`Machine: ${R.machine.cpu} (${R.machine.logicalCpus} logical CPUs), ${(R.machine.ramBytes / 2 ** 30).toFixed(0)} GB RAM, ${R.machine.os}; Node ${R.machine.node}.`);
  for (const [n, p] of Object.entries(R.probes)) L.push(`- ${n}: ${p.available ? p.version + (p.backend ? `, backend ${p.backend}` : '') : 'not run — ' + p.reason}`);
  const chromium = Object.values(R.models)[0]?.runs.find((x) => x.browser)?.browser;
  if (chromium) L.push(`- Chromium ${chromium} (Playwright, new headless mode)`);
  L.push(`- ${R.opts.runs} runs per config, interleaved; median (min–max). Prompt: ${R.opts.promptFile}, ${R.opts.gen} greedy tokens, EOS ignored, ctx ${R.opts.ctx}.`);
  for (const M of Object.values(R.models)) {
    L.push('');
    L.push(`#### ${M.file} (${(M.bytes / MiB).toFixed(0)} MiB, prompt ${M.promptTokens} tokens)`);
    L.push('');
    L.push('| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |');
    L.push('|---|---|---:|---:|---:|---:|---:|---:|');
    for (const r of M.summary) {
      if (r.error) { L.push(`| ${label[r.engine]} | ${r.threads} | error: ${r.error.split('\n')[0].slice(0, 80)} |||||`); continue; }
      const native = r.engine.startsWith('llamacpp'); // llama-bench numbers + [the llama-completion generation run]
      L.push(`| ${label[r.engine]} | ${r.threads} (${r.threadsUsed}) | ${fmtStat(r.decodeTokS, 1)}${native ? ` [gen ${fmtStat(r.genDecodeTokS, 1)}]` : ''} | ${fmtStat(r.prefillTokS)}${native ? ` [gen ${fmtStat(r.genPrefillTokS)}]` : ''} | ${fmtStat(r.ttftMs)} | ${fmtStat(r.loadMs)} | ${fmtStat(r.peakWs, 0, MiB)} | ${fmtStat(r.peakPriv, 0, MiB)} |`);
    }
    for (const [n, p] of Object.entries(R.probes)) if (!p.available) L.push(`| ${n} | – | ${p.reason} | | | | | |`);
    L.push('');
    const o = M.outputs;
    if (o) {
      L.push(`Greedy outputs (first ${o.compareTokens} tokens; ${o.idsNote}):`);
      for (const p of o.pairs) L.push(`- ${p.a} vs ${p.b} (${p.basis}): ${p.firstDivergence == null ? `identical for all ${p.compared} compared tokens` : `first divergence at generated token ${p.firstDivergence}`}`);
      for (const [n, v] of Object.entries(o.per)) L.push(`- ${n}${v.stable ? '' : ' (NOT stable across runs/threads)'}: ${JSON.stringify(v.text)}`);
    }
  }
  L.push('');
  L.push('Binary / download size (excluding the model):');
  L.push('');
  L.push('| engine | bytes | gzip -9 | what |');
  L.push('|---|---:|---:|---|');
  for (const [n, s] of Object.entries(R.sizes)) if (s) L.push(`| ${label[n] ?? n} | ${(s.bytes / 1024).toFixed(0)} KiB | ${(s.gzipBytes / 1024).toFixed(0)} KiB | ${s.note} |`);
  return L.join('\n');
}
