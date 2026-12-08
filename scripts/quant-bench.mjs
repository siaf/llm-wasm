// Quantization comparison: several GGUF files (e.g. one model in Q8_0 / Q6_K / Q4_K_M / Q4_0) in one
// table: quant, file size, wasm module, weights in memory, peak memory, prefill / decode tok/s,
// perplexity on a fixed text, tool-call eval.
//
//   npm run bench:quant -- --models models/Qwen3-0.6B-Q8_0.gguf,models/Qwen3-0.6B-Q4_K_M.gguf,...
//     [--threads 4,auto,gpu] [--runs 3] [--gen 128] [--ctx 4096] [--prompt-file bench/prompts/prompt-128.txt]
//     [--ppl-text bench/ppl/alice-ch1-2.txt] [--ppl-ctx 512] [--ppl-threads 8]
//     [--skip speed,ppl,llamappl,tools] [--idle 0.1] [--out results/quant-<date>.json] [--update earlier.json]
//
// - speed: Chromium, one fresh browser per run (scripts/lib/engines/browser.mjs, the compare.mjs
//   adapter: model from a local File, warm-up, raw 128-token prompt, greedy, EOS ignored); runs are
//   interleaved (run r: every model x every thread count) and wait for an idle machine; medians.
//   Thread count 'gpu' = the WebGPU backend in the installed Chrome (compare.mjs's llmwasm-webgpu engine; skipped
//   with a note when that browser has no hardware adapter).
//   Memory: the renderer's peak working set (holds the wasm memory and the workers) and the wasm
//   memory itself (weights + KV cache at --ctx + scratch).
// - ppl: our engine in Node, llama-perplexity's method (scripts/lib/perplexity.mjs): n_ctx-token
//   chunks, second half scored. Text: chapters I-II of Lewis Carroll's "Alice's Adventures in
//   Wonderland" (Project Gutenberg eBook #11, public domain), 5,741 Qwen3 tokens = 11 chunks of 512.
//   llamappl: llama.cpp's llama-perplexity (tools/llama.cpp, if present) on the same file and settings,
//   as a check of our number (differences: Q8_K vs per-32 activation quantization for K-quants, f16 vs
//   bf16 KV cache).
// - tools: scripts/tool-eval.mjs, 24 prompts, constrained decoding, thinking off, TOOL_SYSTEM_PROMPT.
import { readFileSync, writeFileSync, mkdirSync, statSync, existsSync, rmSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { dirname, join, basename } from 'node:path';
import { root, parseArgs, list, stats, sleep, startServer, resolveModel, machineInfo, fmt, fmtStat, today, waitForIdle } from './lib/common.mjs';
import { createBrowserEngine } from './lib/engines/browser.mjs';
import { perplexity } from './lib/perplexity.mjs';
import { openSource, readHeader, planMemory } from '../src/js/model.js';
import { modelConfig } from '../src/js/gguf.js';
import { quantSetFor, headerKinds, buildFileName } from '../src/js/quants.js';

import { scrubbedJson } from './lib/scrub.mjs';
const a = parseArgs();
const defaults = ['Qwen3-0.6B-Q8_0', 'Qwen3-0.6B-Q6_K', 'Qwen3-0.6B-Q4_K_M', 'Qwen3-0.6B-Q4_0', 'Qwen3-1.7B-Q8_0', 'Qwen3-1.7B-Q4_K_M']
  .map((m) => `models/${m}.gguf`).filter((m) => existsSync(resolveModel(m)));
const opts = {
  models: list(a.models, defaults).map(resolveModel),
  threads: list(a.threads, ['4', 'auto', 'gpu']).map((t) => (t === 'auto' || t === 'gpu' ? t : Number(t))),
  runs: Number(a.runs ?? 3), gen: Number(a.gen ?? 128), ctx: Number(a.ctx ?? 4096),
  promptFile: resolveModel(a['prompt-file'] ?? 'bench/prompts/prompt-128.txt'),
  pplText: resolveModel(a['ppl-text'] ?? 'bench/ppl/alice-ch1-2.txt'), pplCtx: Number(a['ppl-ctx'] ?? 512),
  pplThreads: Number(a['ppl-threads'] ?? 8), skip: list(a.skip, []), idle: Number(a.idle ?? 0.1),
};
// --update old.json: merge this run into an earlier result (see the report section); partial results go to old-partial.json
const OLD = a.update ? JSON.parse(readFileSync(resolveModel(a.update), 'utf8')) : null;
let out = resolveModel(a.out ?? (a.update ? a.update.replace(/\.json$/, '-partial.json') : `results/quant-${today()}.json`));
const log = (s) => console.log(s);
const save = () => { mkdirSync(dirname(out), { recursive: true }); writeFileSync(out, scrubbedJson(R, 1)); };
const R = { date: new Date().toISOString(), opts: { ...opts, models: opts.models.map((m) => basename(m)) }, machine: machineInfo(), models: {} };

// ---------------------------------------------------------------- file info
for (const model of opts.models) {
  const src = await openSource(model);
  const header = await readHeader(src);
  await src.close();
  const cfg = modelConfig(header.metadata, header.tensors);
  const mix = {};
  for (const t of header.tensors) if (t.dims.length >= 2) mix[t.typeName] = (mix[t.typeName] ?? 0) + t.nbytes;
  const plan = planMemory(cfg, { ctx: opts.ctx, threads: 16 });
  R.models[basename(model)] = {
    file: basename(model), bytes: statSync(model).size, quant: /-((?:UD-)?I?Q\d\w*?)\.gguf$/i.exec(basename(model))?.[1] ?? cfg.fileType, typeBytes: mix,
    module: buildFileName({ set: quantSetFor(headerKinds(header), cfg.arch), arch: cfg.arch }), weightBytes: plan.weights,
    params: header.tensors.reduce((s, t) => s + t.nelements, 0), runs: [],
  };
  log(`${basename(model)}: ${cfg.fileType}, ${(statSync(model).size / 2 ** 20).toFixed(0)} MiB, matrices ${Object.entries(mix).map(([k, v]) => `${k} ${(v / 2 ** 20).toFixed(0)} MiB`).join(', ')}`);
}

// ---------------------------------------------------------------- speed + memory (Chromium)
if (!opts.skip.includes('speed')) {
  const prompt = readFileSync(opts.promptFile, 'utf8');
  const server = await startServer();
  const eng = createBrowserEngine('llmwasm', { origin: server.origin, onLog: (s) => a.verbose && log('    ' + s) });
  const gpuEng = createBrowserEngine('llmwasm-webgpu', { origin: server.origin, onLog: (s) => a.verbose && log('    ' + s) });
  if (opts.threads.includes('gpu')) {
    const p = await gpuEng.probe();
    R.gpu = p;
    if (!p.available) { log(`  WebGPU skipped: ${p.reason}`); opts.threads = opts.threads.filter((t) => t !== 'gpu'); }
    else log(`  WebGPU: ${JSON.stringify(p.adapter)}`);
  }
  try {
    for (let r = 0; r < opts.runs; r++) {
      for (const model of opts.models) {
        for (const threads of opts.threads) {
          const idle = await waitForIdle({ threshold: opts.idle });
          let res;
          const E = threads === 'gpu' ? gpuEng : eng;
          try { res = await E.bench({ model, threads: threads === 'gpu' ? 'auto' : threads, prompt, gen: opts.gen, ctx: opts.ctx }); } catch (e) { res = { error: String(e?.stack || e) }; }
          const M = R.models[basename(model)];
          M.runs.push({ run: r, threads, idle, ...res, samples: undefined, memory: res.memory && { ...res.memory, samples: undefined } });
          log(`  run ${r + 1} ${basename(model).padEnd(24)} t=${String(threads).padEnd(4)} ${res.error ? 'ERROR ' + res.error.split('\n')[0]
            : `prefill ${fmt(res.prefillTokS, 1)}, decode ${fmt(res.decodeTokS, 1)} tok/s, peak ${fmt(res.memory?.rendererPeakWs / 2 ** 20)} MiB, ${res.info?.build ?? res.info?.backend}`}`);
          save();
          await sleep(1000);
        }
      }
    }
  } finally {
    server.close();
  }
}

// ---------------------------------------------------------------- perplexity (ours, Node)
const pplTextStr = readFileSync(opts.pplText, 'utf8');
if (!opts.skip.includes('ppl')) {
  const { createEngine } = await import('../src/js/engine.js');
  for (const model of opts.models) {
    const e = await createEngine({ model, threads: opts.pplThreads, ctx: opts.pplCtx, batch: 128 });
    try {
      const tokens = e.tokenizer.encode(pplTextStr);
      const p = await perplexity(e, tokens, { nCtx: opts.pplCtx });
      R.models[basename(model)].ppl = { ...p, tokens: tokens.length, build: e.info.build };
      log(`  PPL ${basename(model)}: ${p.ppl.toFixed(4)} +/- ${p.pplErr.toFixed(4)} (${p.chunks} chunks, ${(p.ms / 1000).toFixed(0)} s)`);
    } finally {
      await e.dispose();
    }
    save();
  }
}

// ---------------------------------------------------------------- llama-perplexity (native check)
const run = (cmd, args) => new Promise((resolve, reject) => {
  const p = spawn(cmd, args, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true, cwd: root });
  const o = [];
  p.stdout.on('data', (d) => o.push(d)); p.stderr.on('data', (d) => o.push(d));
  p.on('error', reject);
  p.on('close', (code) => resolve({ code, text: Buffer.concat(o).toString('utf8') }));
});
const llamaPpl = join(process.env.LLAMA_CPP_DIR || join(root, 'tools', 'llama.cpp'), process.platform === 'win32' ? 'llama-perplexity.exe' : 'llama-perplexity');
if (!opts.skip.includes('llamappl') && existsSync(llamaPpl)) {
  for (const model of opts.models) {
    const r = await run(llamaPpl, ['-m', model, '-f', opts.pplText, '-c', String(opts.pplCtx), '-b', String(opts.pplCtx), '-t', String(opts.pplThreads)]);
    const m = /Final estimate: PPL = ([\d.]+) \+\/- ([\d.]+)/.exec(r.text);
    R.models[basename(model)].llamaPpl = m ? { ppl: Number(m[1]), pplErr: Number(m[2]), chunks: Number(/over (\d+) chunks/.exec(r.text)?.[1]) } : { error: r.text.slice(-500) };
    log(`  llama-perplexity ${basename(model)}: ${m ? `${m[1]} +/- ${m[2]}` : 'failed'}`);
    save();
  }
}

// ---------------------------------------------------------------- tool-call eval
if (!opts.skip.includes('tools')) {
  for (const model of opts.models) {
    const json = out.replace(/\.json$/, `-tools-${basename(model, '.gguf')}.json`);
    const r = await run(process.execPath, [join(root, 'scripts', 'tool-eval.mjs'), '--model', model, '--configs', 'constrained', '--system', 'default', '--threads', '8', '--json', json]);
    if (r.code !== 0 || !existsSync(json)) { R.models[basename(model)].tools = { error: r.text.slice(-800) }; continue; }
    const s = JSON.parse(readFileSync(json, 'utf8')).results.constrained.summary;
    R.models[basename(model)].tools = { file: basename(json), ...s };
    log(`  tools ${basename(model)}: selection ${(100 * s.selectionAcc).toFixed(0)}%, args ${(100 * s.argsAcc).toFixed(0)}%, valid JSON ${(100 * s.validJsonRate).toFixed(0)}%, ${s.avgCallMs.toFixed(0)} ms/call`);
    save();
  }
}

// ---------------------------------------------------------------- report
// --update old.json: merge this run into an earlier result (its other models / thread counts / PPL are kept; the
// measured thread counts of the measured models replace the old runs) and re-render it
if (OLD) {
  const old = OLD;
  for (const [name, M] of Object.entries(R.models)) {
    const O = old.models[name];
    if (!O) { old.models[name] = M; continue; }
    O.runs = [...O.runs.filter((x) => !opts.threads.includes(x.threads)), ...M.runs];
    for (const k of ['ppl', 'llamaPpl', 'tools']) if (M[k]) O[k] = M[k];
  }
  Object.assign(R, old, { models: old.models });
  opts.threads = old.opts.threads;
  rmSync(out, { force: true });
  out = resolveModel(a.update);
}
for (const M of Object.values(R.models)) {
  M.summary = {};
  for (const t of opts.threads) {
    const runs = M.runs.filter((x) => x.threads === t && !x.error);
    M.summary[t] = runs.length ? {
      n: runs.length, decodeTokS: stats(runs.map((x) => x.decodeTokS)), prefillTokS: stats(runs.map((x) => x.prefillTokS)),
      ttftMs: stats(runs.map((x) => x.ttftMs)), loadMs: stats(runs.map((x) => x.loadMs)), rendererPeak: stats(runs.map((x) => x.memory?.rendererPeakWs)),
      threadsUsed: [...new Set(runs.map((x) => `${x.threadsUsed}/${x.prefillThreadsUsed}`))].join(','),
      wasmMemory: runs[0].info?.memoryBytes, build: runs[0].info?.build, wasmBytes: runs[0].info?.wasmBytes,
    } : null;
  }
}
save();
const md = markdown(R);
writeFileSync(out.replace(/\.json$/, '.md'), md);
log('\n' + md + `\nwrote ${out} (+ .md)`);

function modelName(file) { return file.replace(/-(?:UD-)?I?Q\d.*$/i, ''); }
function markdown(R) {
  const MiB = (b) => (b == null ? '–' : (b / 2 ** 20).toFixed(0));
  const T = opts.threads;
  const L = [];
  L.push(`# Quantization comparison (${R.date.slice(0, 10)})`, '');
  L.push(`Machine: ${R.machine.cpu} (${R.machine.logicalCpus} logical CPUs), ${(R.machine.ramBytes / 2 ** 30).toFixed(0)} GB RAM, ${R.machine.os}; Node ${R.machine.node}.`);
  L.push(`Speed: Chromium (fresh browser per run, model from a local File), \`${basename(opts.promptFile)}\` (raw, 128 tokens), ${opts.gen} greedy tokens, EOS ignored, ctx ${opts.ctx}, median of ${opts.runs} runs (min–max), threads ${T.join(' / ')} (auto = autotuned; used decode/prefill threads in the JSON${T.includes('gpu') ? `; gpu = the WebGPU backend in the installed Chrome, ${R.gpu?.adapter ? `adapter ${R.gpu.adapter.vendor} ${R.gpu.adapter.architecture}` : ''}` : ''}). `
    + `Peak = the Chromium renderer's peak working set; wasm = the engine's wasm memory (weights + KV cache at ctx ${opts.ctx} + scratch). `
    + `PPL: \`${basename(opts.pplText)}\` (Alice in Wonderland ch. I–II, public domain), n_ctx ${opts.pplCtx}, second half of each chunk scored, as llama-perplexity; ours in Node, llama.cpp = its llama-perplexity on the same file. `
    + 'Tools: scripts/tool-eval.mjs, 24 prompts, constrained, thinking off, tool system prompt (selection / args accuracy).', '');
  L.push(`| model | quant | file MiB | wasm module | weights in memory MiB | wasm memory MiB | renderer peak MiB | prefill tok/s ${T.join(' / ')} | decode tok/s ${T.join(' / ')} | PPL (ours) | PPL (llama.cpp) | tools: selection / args |`);
  L.push('|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|');
  for (const M of Object.values(R.models)) {
    const s = (t) => M.summary[t];
    const name = modelName(M.file);
    L.push(`| ${name} | ${M.quant} | ${MiB(M.bytes)} | \`${s(T[0])?.build ?? M.module}\` (${((s(T[0])?.wasmBytes ?? 0) / 1024).toFixed(1)} KB) | ${MiB(M.weightBytes)} | ${MiB(s(T[0])?.wasmMemory)} | ${fmtStat(s(T[0])?.rendererPeak, 0, 2 ** 20)} | ${T.map((t) => fmtStat(s(t)?.prefillTokS)).join(' / ')} | ${T.map((t) => fmtStat(s(t)?.decodeTokS, 1)).join(' / ')} | ${M.ppl ? `${M.ppl.ppl.toFixed(3)} ± ${M.ppl.pplErr.toFixed(2)}` : '–'} | ${M.llamaPpl?.ppl ? `${M.llamaPpl.ppl.toFixed(3)} ± ${M.llamaPpl.pplErr.toFixed(2)}` : '–'} | ${M.tools?.selectionAcc != null ? `${(100 * M.tools.selectionAcc).toFixed(0)}% / ${(100 * M.tools.argsAcc).toFixed(0)}%` : '–'} |`);
  }
  // relative to the Q8_0 file of the same model
  const base = (M) => Object.values(R.models).find((x) => x.quant === 'Q8_0' && modelName(x.file) === modelName(M.file));
  const rel = Object.values(R.models).filter((M) => M.quant !== 'Q8_0' && base(M));
  if (rel.length) {
    L.push('', `Relative to the same model's Q8_0 file (medians): file size, decode and prefill speed, PPL.`, '');
    L.push(`| model | quant | size | decode ${T.join(' / ')} | prefill ${T.join(' / ')} | PPL Δ |`);
    L.push('|---|---|---:|---:|---:|---:|');
    for (const M of rel) {
      const B = base(M), r = (f) => T.map((t) => { const x = f(M.summary[t]), y = f(B.summary[t]); return x && y ? (x / y).toFixed(2) + '×' : '–'; }).join(' / ');
      L.push(`| ${modelName(M.file)} | ${M.quant} | ${(M.bytes / B.bytes).toFixed(2)}× | ${r((s) => s?.decodeTokS?.median)} | ${r((s) => s?.prefillTokS?.median)} | ${M.ppl && B.ppl ? `${(100 * (M.ppl.ppl / B.ppl.ppl - 1)).toFixed(1)}%` : '–'} |`);
    }
  }
  L.push('', 'Weight bytes by type (matrices):', '');
  for (const M of Object.values(R.models)) L.push(`- ${M.file}: ${Object.entries(M.typeBytes).map(([k, v]) => `${k} ${MiB(v)} MiB`).join(', ')}`);
  return L.join('\n') + '\n';
}
