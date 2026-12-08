// M3 regime benchmarks: the parts of inference that are NOT capped by streaming 670 MB of weights
// per decoded token (which pins every engine's batch-1 decode at ~55-65 tok/s on this machine).
//
//   kernel   in-cache kernel micro-bench: int8 GEMM / GEMV with the weights in L1-L3 (compute-bound);
//            llm.wasm: matmul_mt / bench_matvec; llama.cpp: test-backend-ops -o MUL_MAT -m perf (if a
//            build with it is available, see --tbo); wllama / llm.asm: no kernel-level entry point (N/A)
//   prefill  prompt processing at 32 / 128 / 512 / 2048 tokens from an empty cache (GEMM + attention)
//   depth    decode at context depth 2K / 8K / 16K (attention + KV-cache reads grow with depth)
//   batched  several sequences decoded together (weights read once per step for all of them):
//            llama-batched-bench only; llm.wasm / wllama / llm.asm decode one sequence (N/A)
//
// Same fixed token ids for every engine (bench/prompts/long.ids, the README tokenized and repeated),
// raw ids (no template), greedy, threads fixed (--threads, default 8; no autotune).
//
//   npm run bench:regimes -- [--engines llmwasm,wllama,llamacpp,llamacppwsl,llmasm] [--runs 3] [--threads 8]
//     [--prefill 32,128,512,2048] [--depths 2048,8192,16384] [--steps 32] [--sections kernel,prefill,depth,batched]
//     [--tbo "wsl:/root/llama.cpp-src/build/bin/test-backend-ops"] [--out results/regimes-<date>.json]
//     [--llmasm-model /root/models/X.asmbin]  (llm.asm caps the context at the .asmbin header's max_seq_len)
//     [--ids bench/prompts/long-qwen35.ids]  (token ids of the model's own vocabulary; engines also: llmwasm-webgpu, llamacpp-vulkan)
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync, existsSync, unlinkSync } from 'node:fs';
import { join, dirname, basename } from 'node:path';
import { root, parseArgs, list, stats, startServer, resolveModel, machineInfo, fmtStat, today, waitForIdle } from './lib/common.mjs';
import { launchBrowser, openHarness, ENGINE_PAGES, createBrowserEngine, GPU_CHANNEL } from './lib/engines/browser.mjs';
import { createLlamaCpp } from './lib/engines/llamacpp.mjs';
import { createLlmAsm, createLlamaCppWsl, wslShAsync, winToWsl, parseLlmAsm } from './lib/engines/llmasm.mjs';

import { scrubbedJson } from './lib/scrub.mjs';
const a = parseArgs();
const opts = {
  model: resolveModel(a.model ?? 'models/Qwen3-0.6B-Q8_0.gguf'),
  engines: list(a.engines, ['llmwasm', 'wllama', 'llamacpp', 'llamacppwsl', 'llmasm']),
  runs: Number(a.runs ?? 3),
  threads: Number(a.threads ?? 8),
  prefill: list(a.prefill, ['32', '128', '512', '2048']).map(Number),
  depths: list(a.depths, ['2048', '8192', '16384']).map(Number),
  steps: Number(a.steps ?? 32),
  sections: list(a.sections, ['kernel', 'prefill', 'depth', 'batched']),
  tbo: a.tbo ?? 'wsl:/root/llama.cpp-src/build/bin/test-backend-ops',
  idle: Number(a.idle ?? 0.1),
};
const out = resolveModel(a.out ?? `results/regimes-${today()}.json`);
const idsPath = resolveModel(a.ids ?? 'bench/prompts/long.ids'); // Qwen3.5: bench/prompts/long-qwen35.ids (its vocabulary)
const allIds = readFileSync(idsPath, 'utf8').split(',').map(Number);
const ctx = Math.max(...opts.depths, ...opts.prefill) + opts.steps + 128;
if (Math.max(...opts.depths, ...opts.prefill) > allIds.length) throw new Error(` is too short`);
const has = (s) => opts.sections.includes(s);
const log = (s) => console.log(s);
const LLAMA_DIR = process.env.LLAMA_CPP_DIR || join(root, 'tools', 'llama.cpp');
const VK_DIR = process.env.LLAMA_CPP_VULKAN_DIR || join(root, 'tools', 'llama.cpp-b13041-vulkan');
const exe = (n) => join(LLAMA_DIR, process.platform === 'win32' ? `${n}.exe` : n);

function run(cmd, args) {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, args, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    const o = [], e = [];
    p.stdout.on('data', (d) => o.push(d));
    p.stderr.on('data', (d) => e.push(d));
    p.on('error', reject);
    p.on('close', (code) => resolve({ code, stdout: Buffer.concat(o).toString('utf8'), stderr: Buffer.concat(e).toString('utf8') }));
  });
}
const parseBench = (s) => JSON.parse(s.slice(s.indexOf('[')));

// ---- engines -------------------------------------------------------------------------------------
async function browserSuite(engine, origin) {
  const res = { prefill: [], depth: [], kernel: null };
  const gpu = engine === 'llmwasm-webgpu';
  const b = await launchBrowser(gpu ? { channel: GPU_CHANNEL } : {});
  try {
    const page = await openHarness(b.context, origin, ENGINE_PAGES[engine], (s) => a.verbose && log(`    [${engine}] ${s}`));
    // The kernel micro-bench runs last: running it first depressed the following prefill numbers
    // in the same page by ~20-25 % (measured 2026-12-07).
    const kernel = async () => { if (has('kernel')) res.kernel = await page.evaluate((o) => window.benchKernel(o), { threads: [1, 4, opts.threads] }); };
    if (!has('prefill') && !has('depth')) { await kernel(); return res; }
    await page.setInputFiles('#file', opts.model);
    await page.evaluate((o) => window.benchLoad(o), { source: 'file', threads: opts.threads, ctx, ...(gpu ? { backend: 'webgpu' } : {}) });
    await page.evaluate((ids) => window.benchPrefillIds({ ids }), allIds.slice(0, 64)); // warm-up
    if (has('prefill')) {
      for (const n of opts.prefill) {
        const r = await page.evaluate((ids) => window.benchPrefillIds({ ids }), allIds.slice(0, n));
        res.prefill.push({ tokens: n, tokS: r.tokS, ms: r.ms });
      }
    }
    if (has('depth')) {
      for (const d of opts.depths) {
        const r = await page.evaluate((o) => window.benchDepthDecode(o), { ids: allIds.slice(0, d), steps: opts.steps });
        res.depth.push({ depth: d, tokS: r.tokS, ms: r.ms });
      }
    }
    await page.evaluate(() => window.benchUnload());
    await kernel();
  } finally { await b.close(); }
  return res;
}

async function llamaBenchSuite(wsl, { dir: winDir = LLAMA_DIR, ngl } = {}) {
  const res = { prefill: [], depth: [] };
  const t = String(opts.threads);
  const go = async (args) => {
    if (!wsl) return run(join(winDir, process.platform === 'win32' ? 'llama-bench.exe' : 'llama-bench'), ['-m', opts.model, ...(ngl != null ? ['-ngl', String(ngl)] : []), ...args]);
    const dir = process.env.LLAMACPP_WSL_DIR || '/root/llama.cpp/llama-b13041';
    const gguf = `/root/models/${basename(opts.model)}`;
    return wslShAsync(`cat '${gguf}' > /dev/null; cd '${dir}' && ./llama-bench -m '${gguf}' ${args.join(' ')}`);
  };
  if (has('prefill')) {
    const r = await go(['-p', opts.prefill.join(','), '-n', '0', '-t', t, '-r', '1', '-o', 'json']);
    for (const row of parseBench(r.stdout)) res.prefill.push({ tokens: row.n_prompt, tokS: row.avg_ts });
  }
  if (has('depth')) {
    const r = await go(['-p', '0', '-n', String(opts.steps), '-d', opts.depths.join(','), '-t', t, '-r', '1', '-o', 'json']);
    for (const row of parseBench(r.stdout)) res.depth.push({ depth: row.n_depth, tokS: row.avg_ts });
  }
  return res;
}

async function llmAsmSuite(asm) {
  const res = { prefill: [], depth: [] };
  const asmbin = a['llmasm-model'] ?? `/root/models/${basename(opts.model).replace(/\.gguf$/i, '')}.asmbin`;
  // the id list goes through a file: 16K ids do not fit on a Windows command line
  const idsFile = join(root, 'results', '.regimes-ids.txt');
  const go = async (ids, gen) => {
    writeFileSync(idsFile, ids.join(','));
    const r = await wslShAsync(`cat '${asmbin}' > /dev/null; /root/llm.asm/build/asm-llm -m '${asmbin}' --tokens "$(cat '${winToWsl(idsFile)}')" -n ${gen} -t ${opts.threads} --temp 0 -c ${ctx} 2>&1 >/dev/null`);
    const p = parseLlmAsm('', r.stdout + r.stderr);
    if (p.prefillMs == null) return { error: (r.stdout + r.stderr).slice(-300).trim() };
    // asm-llm silently keeps only the first MAX_PROMPT_TOKENS (8192) ids of --tokens
    if (p.promptTokens !== ids.length) return { error: `prompt truncated to ${p.promptTokens} tokens (llm.asm MAX_PROMPT_TOKENS)` };
    return p;
  };
  try {
    if (has('prefill')) {
      for (const n of opts.prefill) {
        const p = await go(allIds.slice(0, n), 1);
        res.prefill.push(p.error ? { tokens: n, error: p.error } : { tokens: n, tokS: p.prefillTokS, ms: p.prefillMs });
      }
    }
    if (has('depth')) {
      for (const d of opts.depths) {
        const p = await go(allIds.slice(0, d), opts.steps + 1);
        res.depth.push(p.error ? { depth: d, error: p.error } : { depth: d, tokS: p.decodeTokS, ms: p.decodeMs });
      }
    }
  } finally { if (existsSync(idsFile)) unlinkSync(idsFile); }
  return res;
}

async function batchedBench() {
  const r = await run(exe('llama-batched-bench'), ['-m', opts.model, '-c', '8192', '-b', '2048', '-ub', '512', '-npp', '128', '-ntg', '128', '-npl', '1,2,4,8,16', '-t', String(opts.threads), '--output-format', 'jsonl']);
  const rows = r.stdout.split(/\r?\n/).filter((l) => l.startsWith('{')).map((l) => JSON.parse(l));
  if (!rows.length) return { error: r.stderr.slice(-800) };
  return { rows: rows.map((x) => ({ sequences: x.pl, promptTokens: x.pp, genTokens: x.tg, tgTokS: x.speed_tg, ppTokS: x.speed_pp, totalTokS: x.speed })) };
}

/** test-backend-ops perf for MUL_MAT (q8_0 weights): GFLOPS per shape (n = 1 GEMV, n > 1 GEMM). */
async function nativeKernel() {
  const [where, path] = opts.tbo.startsWith('wsl:') ? ['wsl', opts.tbo.slice(4)] : ['win', opts.tbo];
  const r = where === 'wsl'
    ? await wslShAsync(`test -x '${path}' && '${path}' perf -o MUL_MAT -b CPU -p 'type_a=q8_0,type_b=f32' 2>&1`)
    : (existsSync(path) ? await run(path, ['perf', '-o', 'MUL_MAT', '-b', 'CPU', '-p', 'type_a=q8_0,type_b=f32']) : { code: 1, stdout: '' });
  const lines = (r.stdout ?? '').split(/\r?\n/).filter((l) => /type_a=q8_0/.test(l) && /[GT]FLOPS/.test(l));
  if (!lines.length) return { available: false, reason: `no test-backend-ops at ${opts.tbo} (llama.cpp release builds do not ship it; build it from source)` };
  return {
    available: true, where, threads: 'test-backend-ops default (CPU backend picks the thread count)',
    note: 'fixed shapes m=4096 k=14336 (62 MB of q8_0 weights: n=1..8 stream from DRAM; n=512 reuses each weight 512x = compute-bound GEMM); built from source at the same commit with GGML_NATIVE=ON (GCC, WSL2)',
    results: lines.map((l) => ({
      m: Number(/\bm=(\d+)/.exec(l)?.[1]), n: Number(/\bn=(\d+)/.exec(l)?.[1]), k: Number(/\bk=(\d+)/.exec(l)?.[1]),
      gflops: Number(/([\d.]+) [GT]FLOPS/.exec(l)?.[1]) * (/TFLOPS/.test(l) ? 1000 : 1), line: l.trim().replace(/\s+/g, ' '),
    })),
  };
}

// ---- main ----------------------------------------------------------------------------------------
const server = await startServer();
const probes = {};
const avail = [];
for (const e of opts.engines) {
  const p = e === 'llamacpp' ? await createLlamaCpp().probe() : e === 'llamacpp-vulkan' ? await createLlamaCpp({ dir: VK_DIR, name: e, ngl: 99 }).probe() : e === 'llmasm' ? await createLlmAsm().probe() : e === 'llamacppwsl' ? await createLlamaCppWsl().probe() : await createBrowserEngine(e, { origin: server.origin }).probe();
  probes[e] = p;
  log(`${e}: ${p.available ? p.version : 'UNAVAILABLE — ' + p.reason}`);
  if (p.available) avail.push(e);
}
const R = { date: new Date().toISOString(), machine: machineInfo(), probes, opts: { ...opts, model: basename(opts.model), ctx }, runs: [], batched: null, nativeKernel: null };
const save = () => { mkdirSync(dirname(out), { recursive: true }); writeFileSync(out, scrubbedJson(R, 1)); };
try {
  if (has('kernel') && (avail.includes('llamacpp') || avail.includes('llamacppwsl'))) {
    await waitForIdle({ threshold: opts.idle });
    R.nativeKernel = await nativeKernel();
    log(`native kernel: ${R.nativeKernel.available ? R.nativeKernel.results.length + ' shapes' : R.nativeKernel.reason}`);
  }
  if (has('batched') && avail.includes('llamacpp')) {
    await waitForIdle({ threshold: opts.idle });
    R.batched = await batchedBench();
    log(`batched: ${R.batched.error ? 'ERROR ' + R.batched.error : R.batched.rows.map((r) => `${r.sequences} seq ${r.tgTokS.toFixed(0)} tok/s`).join(', ')}`);
  }
  save();
  for (let r = 0; r < opts.runs; r++) {
    const order = avail.map((_, i) => avail[(i + r) % avail.length]);
    for (const e of order) {
      if (!has('prefill') && !has('depth') && !(has('kernel') && e === 'llmwasm')) continue;
      await waitForIdle({ threshold: opts.idle });
      let res;
      try {
        res = e === 'llamacpp' ? await llamaBenchSuite(false) : e === 'llamacppwsl' ? await llamaBenchSuite(true)
          : e === 'llamacpp-vulkan' ? await llamaBenchSuite(false, { dir: VK_DIR, ngl: 99 })
          : e === 'llmasm' ? await llmAsmSuite() : await browserSuite(e, server.origin);
      } catch (err) { res = { error: String(err?.stack || err) }; }
      R.runs.push({ engine: e, run: r, ...res });
      const pf = (res.prefill ?? []).map((x) => `${x.tokens}:${x.tokS?.toFixed(0) ?? 'err'}`).join(' ');
      const dp = (res.depth ?? []).map((x) => `${x.depth}:${x.tokS?.toFixed(1) ?? 'err'}`).join(' ');
      log(`  run ${r + 1} ${e.padEnd(11)} ${res.error ? 'ERROR ' + res.error.split('\n')[0] : `prefill ${pf} | depth decode ${dp}${res.kernel ? ' | kernel ok' : ''}`}`);
      save();
    }
  }
} finally { server.close(); }

// ---- summary -------------------------------------------------------------------------------------
const label = { llmwasm: 'llm.wasm', 'llmwasm-webgpu': 'llm.wasm (WebGPU)', wllama: 'wllama', llamacpp: 'llama.cpp (Win)', 'llamacpp-vulkan': 'llama.cpp (Vulkan, -ngl 99)', llamacppwsl: 'llama.cpp (WSL2)', llmasm: 'llm.asm (WSL2)' };
R.summary = { prefill: {}, depth: {}, kernel: {} };
for (const e of avail) {
  const runs = R.runs.filter((x) => x.engine === e && !x.error);
  R.summary.prefill[e] = Object.fromEntries(opts.prefill.map((n) => [n, stats(runs.map((x) => x.prefill?.find((p) => p.tokens === n)?.tokS))]));
  R.summary.depth[e] = Object.fromEntries(opts.depths.map((d) => [d, stats(runs.map((x) => x.depth?.find((p) => p.depth === d)?.tokS))]));
  if (e === 'llmwasm') {
    const ks = runs.map((x) => x.kernel).filter(Boolean);
    const keys = ks[0]?.results.map((k) => `${k.shape}|${k.threads}`) ?? [];
    R.summary.kernel.llmwasm = keys.map((k) => {
      const [shape, threads] = k.split('|');
      const pick = (f) => stats(ks.map((x) => f(x.results.find((y) => `${y.shape}|${y.threads}` === k))));
      return { shape, threads: Number(threads), gemmGmacs: pick((y) => y?.gemmGmacs), gemvGmacs: pick((y) => y?.gemvGmacs) };
    });
  }
}
save();
const L = [];
L.push(`### Regimes — ${R.date.slice(0, 10)} (${basename(opts.model)}, ${opts.threads} threads, ${opts.runs} runs, median (min–max))`, '');
if (has('prefill')) {
  L.push('Prefill tok/s from an empty cache:', '', `| engine | ${opts.prefill.map((n) => `${n} tok`).join(' | ')} |`, `|---|${opts.prefill.map(() => '---:').join('|')}|`);
  for (const e of avail) L.push(`| ${label[e]} | ${opts.prefill.map((n) => fmtStat(R.summary.prefill[e][n])).join(' | ')} |`);
  L.push('');
}
if (has('depth')) {
  L.push(`Decode tok/s at context depth (${opts.steps} tokens after the prefilled context):`, '', `| engine | ${opts.depths.map((d) => `depth ${d}`).join(' | ')} |`, `|---|${opts.depths.map(() => '---:').join('|')}|`);
  for (const e of avail) {
    L.push(`| ${label[e]} | ${opts.depths.map((d) => {
      const s = R.summary.depth[e][d];
      const err = R.runs.find((x) => x.engine === e)?.depth?.find((p) => p.depth === d)?.error;
      return s ? fmtStat(s, 1) : err ? `n/a (${err.split('\n')[0].slice(0, 40)})` : '–';
    }).join(' | ')} |`);
  }
  L.push('');
}
if (has('kernel')) {
  L.push('In-cache kernel throughput, GMAC/s (1 MAC = one int8 multiply-add):', '');
  if (R.summary.kernel.llmwasm) {
    L.push('| llm.wasm kernel | threads | GEMM (128 tokens) | GEMV (weights in L2/L3) |', '|---|---:|---:|---:|');
    for (const k of R.summary.kernel.llmwasm) L.push(`| ${k.shape} | ${k.threads} | ${fmtStat(k.gemmGmacs)} | ${fmtStat(k.gemvGmacs)} |`);
  }
  if (R.nativeKernel?.available) {
    L.push('', `llama.cpp test-backend-ops MUL_MAT q8_0 x f32 (${R.nativeKernel.where}; ${R.nativeKernel.note}): ` + R.nativeKernel.results.map((x) => `m=${x.m} n=${x.n} k=${x.k}: ${(x.gflops / 2).toFixed(0)} GMAC/s`).join('; '));
  } else if (R.nativeKernel) L.push('', `llama.cpp kernel: ${R.nativeKernel.reason}`);
  L.push('');
}
if (R.batched?.rows) {
  L.push(`llama-batched-bench (native Windows, ${opts.threads} threads, 128 prompt + 128 generated tokens per sequence):`, '', '| sequences | decode tok/s (all sequences) | per sequence |', '|---:|---:|---:|');
  for (const r of R.batched.rows) L.push(`| ${r.sequences} | ${r.tgTokS.toFixed(1)} | ${(r.tgTokS / r.sequences).toFixed(1)} |`);
}
writeFileSync(out.replace(/\.json$/, '.md'), L.join('\n'));
log('\n' + L.join('\n'));
log(`wrote ${out} (+ .md)`);
