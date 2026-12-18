// Fidelity check against llama.cpp on the same GGUF: KL divergence, top-1 agreement and perplexity of llm.wasm's
// next-token distributions vs llama-perplexity's (--kl-divergence-base dump), position by position on the same token
// ids, over the perplexity texts (bench/ppl/*.txt). Also llama.cpp against itself (Metal / GPU -ngl 99 vs the CPU
// base) as the floor for "same model, different kernels".
//
//   node scripts/eval-kl.mjs --model models/Qwen3-0.6B-Q8_0.gguf [--texts bench/ppl/alice-ch1-2.txt,...] [--ctx 512]
//     [--chunks N] [--backend wasm|webgpu] [--threads 6] [--no-gpu-floor] [--keep-base] [--label m4] [--out ...json]
//
// Method as llama-perplexity: n_ctx-token chunks, the second half of each scored. The base is llama.cpp CPU (-ngl 0
// --device none: with -ngl 0 alone, a GPU build still runs large batches on the GPU).
// Ours: the first half prefilled, then every scored position through the decode path (forward). KL(llama.cpp || ours)
// excludes the entries at the dump's quantization floor (scripts/lib/kl-base.mjs). Bases are large (n positions x
// vocab x 2 bytes: ~0.3 MB per position) and deleted after use unless --keep-base. Output: results/eval-kl-*.json + .md.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { root, parseArgs, list, machineInfo, today } from './lib/common.mjs';
import { readKlBase, logSoftmax, compareLogProbs } from './lib/kl-base.mjs';
import { scrubbedJson } from './lib/scrub.mjs';

const a = parseArgs();
if (!a.model) { console.error('usage: node scripts/eval-kl.mjs --model <gguf> [--texts a.txt,b.txt] [--ctx 512] [--chunks N] [--backend wasm|webgpu]'); process.exit(1); }
const model = resolve(root, a.model);
const modelName = basename(model, '.gguf').replace(/-\d{5}-of-\d{5}$/, '');
const texts = list(a.texts, readdirSync(join(root, 'bench', 'ppl')).filter((f) => f.endsWith('.txt')).sort().map((f) => `bench/ppl/${f}`)).map((t) => resolve(root, t));
const nCtx = Number(a.ctx ?? 512), maxChunks = a.chunks ? Number(a.chunks) : null, threads = Number(a.threads ?? 6), backend = a.backend ?? 'wasm';
const work = resolve(root, 'tools', 'eval-out', 'kl');
const label = a.label ?? null;
const out = resolve(root, a.out ?? `results/eval-kl-${today()}-${label ? label + '-' : ''}${modelName.toLowerCase()}${backend === 'webgpu' ? '-webgpu' : ''}.json`);
mkdirSync(work, { recursive: true });

const perplexity = process.platform === 'win32' ? 'llama-perplexity.exe' : 'llama-perplexity';
function llamaDir() {
  // the release archives unpack into a llama-<build>/ folder on macOS / Linux, flat on Windows
  const holder = (d) => [d, ...(existsSync(d) ? readdirSync(d).map((x) => join(d, x)).filter((x) => statSync(x).isDirectory()) : [])].find((x) => existsSync(join(x, perplexity)));
  if (a['llama-dir']) return holder(resolve(root, a['llama-dir'])) ?? resolve(root, a['llama-dir']);
  const tools = join(root, 'tools');
  const d = (existsSync(tools) ? readdirSync(tools) : []).filter((x) => x.startsWith('llama.cpp-') && holder(join(tools, x))).sort().reverse()[0];
  if (!d) { console.error('llama-perplexity not found: node scripts/native-bench.mjs fetches tools/llama.cpp-<build>-<backend>/ (or --llama-dir)'); process.exit(1); }
  return holder(join(tools, d));
}
const ldir = llamaDir();
const run = (args) => new Promise((res, rej) => {
  const p = spawn(join(ldir, perplexity), args, { cwd: ldir, env: { ...process.env, DYLD_LIBRARY_PATH: ldir, LD_LIBRARY_PATH: ldir }, stdio: ['ignore', 'pipe', 'pipe'] });
  const o = [];
  p.stdout.on('data', (d) => o.push(d)); p.stderr.on('data', (d) => o.push(d));
  p.on('error', rej);
  p.on('close', (code) => res({ code, text: Buffer.concat(o).toString('utf8') }));
});
const chunkArgs = maxChunks ? ['--chunks', String(maxChunks)] : [];
const pplOf = (t) => { const m = /Final estimate: PPL = ([\d.]+) \+\/- ([\d.]+)/.exec(t); return m ? { ppl: +m[1], pplErr: +m[2] } : null; };
// llama-perplexity --kl-divergence summary lines ("Mean    KLD:   0.001234 ±   0.000056", "Same top p:  98.123 ± 0.123 %")
function llamaKlStats(t) {
  const g = (re) => { const m = re.exec(t); return m ? Number(m[1]) : null; };
  return {
    meanKl: g(/Mean\s+KLD:\s+(-?[\d.e+-]+)/), maxKl: g(/Maximum KLD:\s+(-?[\d.e+-]+)/), p99Kl: g(/99\.0%\s+KLD:\s+(-?[\d.e+-]+)/),
    medianKl: g(/Median\s+KLD:\s+(-?[\d.e+-]+)/), sameTop1: g(/Same top p:\s+([\d.]+)/) / 100, ppl: g(/Mean PPL\(Q\)\s+:\s+([\d.]+)/),
  };
}

let engine;
async function getEngine() {
  if (engine) return engine;
  if (backend === 'webgpu') {
    const { createRemoteGpuEngine } = await import('./lib/remote-gpu-engine.mjs');
    engine = await createRemoteGpuEngine({ model, ctx: nCtx });
  } else {
    const { createEngine } = await import('../src/js/engine.js');
    engine = await createEngine({ model, backend: 'wasm', ctx: nCtx, threads });
  }
  return engine;
}
const quantile = (xs, q) => { const s = [...xs].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };

const R = { kind: 'llm-wasm-eval-kl', date: new Date().toISOString(), label, model: modelName, file: basename(model), nCtx, backend, threads, machine: machineInfo(), texts: {} };
const save = () => { mkdirSync(dirname(out), { recursive: true }); writeFileSync(out, scrubbedJson(R, 1)); };
for (const text of texts) {
  const T = R.texts[basename(text)] = {};
  const base = join(work, `${modelName}-${basename(text, '.txt')}-c${nCtx}${maxChunks ? `-n${maxChunks}` : ''}.kld`);
  let t0 = performance.now();
  if (!existsSync(base)) {
    console.log(`[${basename(text)}] llama-perplexity -ngl 0 (base) ...`);
    const r = await run(['-m', model, '-f', text, '-c', String(nCtx), '-b', String(nCtx), '-ngl', '0', '--device', 'none', '-t', String(threads), ...chunkArgs, '--kl-divergence-base', base]);
    if (r.code !== 0) { T.error = r.text.slice(-1000); console.log(T.error); save(); continue; }
    T.llamaCpu = { ...pplOf(r.text), seconds: (performance.now() - t0) / 1000 };
  }
  if (!a['no-gpu-floor']) {
    t0 = performance.now();
    console.log(`[${basename(text)}] llama-perplexity -ngl 99 --kl-divergence (llama.cpp GPU vs CPU floor) ...`);
    const r = await run(['-m', model, '-c', String(nCtx), '-b', String(nCtx), '-ngl', '99', '-t', String(threads), ...chunkArgs, '--kl-divergence-base', base, '--kl-divergence']);
    T.llamaGpuVsCpu = r.code === 0 ? { ...llamaKlStats(r.text), seconds: (performance.now() - t0) / 1000 } : { error: r.text.slice(-800) };
  }
  const kb = readKlBase(base);
  const e = await getEngine();
  t0 = performance.now();
  const kls = [], dn = [];
  let same = 0, nll = 0, nllRef = 0;
  for (let c = 0; c < kb.nChunk; c++) {
    const toks = kb.chunkTokens(c);
    await e.raw.prefill(toks.slice(0, kb.first), 0);
    for (let j = 0; j < kb.nScored; j++) {
      const p = kb.first + j;
      await e.raw.forward(toks[p], p);
      const r = compareLogProbs(kb.logProbs(c, j), logSoftmax(e.raw.logits()), toks[p + 1]);
      kls.push(r.kl); dn.push(r.dNext); same += r.same; nll += r.nll; nllRef += r.nllRef;
    }
    process.stdout.write(`\r[${basename(text)}] llm.wasm ${backend}: chunk ${c + 1}/${kb.nChunk}, mean KL ${(kls.reduce((x, y) => x + y, 0) / kls.length).toExponential(2)}, top-1 ${(100 * same / kls.length).toFixed(2)}%   `);
  }
  const n = kls.length;
  T.positions = n; T.chunks = kb.nChunk;
  T.llmwasm = {
    meanKl: kls.reduce((x, y) => x + y, 0) / n, medianKl: quantile(kls, 0.5), p99Kl: quantile(kls, 0.99), maxKl: Math.max(...kls),
    sameTop1: same / n, meanAbsDLogpNext: dn.reduce((x, y) => x + y, 0) / n, ppl: Math.exp(nll / n), pplLlama: Math.exp(nllRef / n),
    seconds: (performance.now() - t0) / 1000,
  };
  console.log(`\n[${basename(text)}] ${JSON.stringify(T.llmwasm)}`);
  if (!a['keep-base']) rmSync(base, { force: true });
  save();
}
await engine?.dispose();

const f = (x, d = 4) => (x == null ? '–' : x.toFixed(d)), e3 = (x) => (x == null ? '–' : x.toExponential(2)), p = (x) => (x == null ? '–' : `${(100 * x).toFixed(2)}%`);
const L = [`# Fidelity vs llama.cpp: ${modelName} (${R.date.slice(0, 10)})`, '',
  `Same GGUF, same token ids (from llama-perplexity's dump), n_ctx ${nCtx}, second half of each chunk scored. Base: llama.cpp CPU (\`llama-perplexity -ngl 0 --device none\`, ${basename(ldir)}). `
  + `llm.wasm: ${backend} backend${backend === 'wasm' ? `, ${threads} threads` : ''}, scored positions through the decode path. Floor: llama.cpp GPU (-ngl 99) vs the same CPU base. `
  + 'KL = KL(llama.cpp CPU || other) per position (nats); top-1 = same argmax.', '',
  '| text | positions | comparison | mean KL | median KL | p99 KL | max KL | top-1 agree | PPL other | PPL llama.cpp CPU |', '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|'];
for (const [t, T] of Object.entries(R.texts)) {
  if (T.llmwasm) L.push(`| ${t} | ${T.positions} | llm.wasm ${backend} | ${e3(T.llmwasm.meanKl)} | ${e3(T.llmwasm.medianKl)} | ${e3(T.llmwasm.p99Kl)} | ${e3(T.llmwasm.maxKl)} | ${p(T.llmwasm.sameTop1)} | ${f(T.llmwasm.ppl)} | ${f(T.llmwasm.pplLlama)} |`);
  if (T.llamaGpuVsCpu?.meanKl != null) L.push(`| ${t} | ${T.positions} | llama.cpp GPU (floor) | ${e3(T.llamaGpuVsCpu.meanKl)} | ${e3(T.llamaGpuVsCpu.medianKl)} | ${e3(T.llamaGpuVsCpu.p99Kl)} | ${e3(T.llamaGpuVsCpu.maxKl)} | ${p(T.llamaGpuVsCpu.sameTop1)} | ${f(T.llamaGpuVsCpu.ppl)} | ${f(T.llmwasm?.pplLlama)} |`);
}
writeFileSync(out.replace(/\.json$/, '.md'), L.join('\n') + '\n');
console.log('\n' + L.join('\n') + `\nwrote ${out} (+ .md)`);
