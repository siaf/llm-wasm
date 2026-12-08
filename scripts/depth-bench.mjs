// Decode speed at depth + greedy agreement for Qwen4 (QSA sparse attention vs dense), llm.wasm WebGPU / wasm vs llama.cpp.
//   node scripts/depth-bench.mjs [--backends webgpu,wasm] [--modes qsa,dense] [--depths 2048,4096,8192,16384] [--n 32]
//     [--greedy 4096,8192] [--llama cpu,vulkan,metal] [--model <part 1>] [--text bench/ppl/beagle-ch1-3.txt] [--out results/qsa-depth-<date>.json]
//     [--browser] [--threads n] [--spec 0]
// Prompt = the first `depth` token ids of --text (round-trip checked: decode(ids) re-encodes to the same ids, so llama.cpp
// gets the same prompt as text). Per backend and mode one engine (ctx = max depth + n + 64): for each depth a fresh
// generate() (greedy, ignoreEos) -> prefill and decode tok/s; at --greedy depths the n generated tokens are compared with
// llama-completion (CPU, --temp 0). llama.cpp speed: llama-bench -p 0 -n n -d <depths> (CPU -t 8; Vulkan -ngl 99).
// Backends run one after the other (each needs ~23 GB). wasm runs in Node (same V8 wasm engine as Chromium); --browser:
// both backends in the installed Chrome with the whole generate loop in the page (no per-token CDP round trip).
// llama.cpp metal: tools/llama.cpp-b13041-metal (scripts/native-bench.mjs --backend metal), -ngl 99.
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { root, parseArgs, list, resolveModel, machineInfo, today } from './lib/common.mjs';
import { scrubbedJson } from './lib/scrub.mjs';
import { openSource, readHeader } from '../src/js/model.js';
import { Tokenizer } from '../src/js/tokenizer.js';

const a = parseArgs();
const model = resolveModel(a.model ?? 'models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
const backends = list(a.backends, ['webgpu', 'wasm']), modes = list(a.modes, ['qsa', 'dense']);
const depths = list(a.depths, ['2048', '4096', '8192', '16384']).map(Number), N = Number(a.n ?? 32);
const greedyAt = list(a.greedy, ['4096', '8192']).map(Number), llamaKinds = list(a.llama, ['cpu', 'vulkan']);
const out = resolveModel(a.out ?? `results/qsa-depth-${today()}.json`);
const LLAMA = { cpu: process.env.LLAMA_CPP_DIR || join(root, 'tools', 'llama.cpp'), vulkan: join(root, 'tools', 'llama.cpp-b13041-vulkan'), metal: join(root, 'tools', 'llama.cpp-b13041-metal') };
const inBrowser = a.browser != null && a.browser !== 'false', threads = a.threads ? Number(a.threads) : undefined;
// --spec 0: no MTP speculative decoding (llama-bench decodes without a draft model)
const speculative = a.spec === '0' ? false : undefined;
const log = (s) => console.log(s);

const src = await openSource(model), header = await readHeader(src);
await src.close();
const tok = Tokenizer.fromGGUF(header.metadata);
const ids = tok.encode(readFileSync(resolveModel(a.text ?? 'bench/ppl/beagle-ch1-3.txt'), 'utf8'));
const prompts = {};
for (const d of [...new Set([...depths, ...greedyAt])]) {
  let k = d;
  // the largest prefix <= d tokens whose text re-encodes to the same ids
  while (k > d - 64 && tok.encode(tok.decode(ids.slice(0, k))).join() !== ids.slice(0, k).join()) k--;
  prompts[d] = { ids: ids.slice(0, k), text: tok.decode(ids.slice(0, k)) };
}
const ctx = Math.max(...Object.values(prompts).map((p) => p.ids.length)) + N + 64;
const res = { date: new Date().toISOString(), machine: machineInfo(), model, n: N, ctx, speculative: speculative ?? 'default', browser: inBrowser, runs: [], llama: {} };
const save = () => { mkdirSync(dirname(out), { recursive: true }); writeFileSync(out, scrubbedJson(res)); };

function run(cmd, args) {
  return new Promise((r, j) => {
    const p = spawn(cmd, args, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    const o = [], e = [];
    p.stdout.on('data', (d) => o.push(d)); p.stderr.on('data', (d) => e.push(d));
    p.on('error', j);
    p.on('close', (code) => r({ code, stdout: Buffer.concat(o).toString('utf8'), stderr: Buffer.concat(e).toString('utf8') }));
  });
}

/** --browser: an engine in the installed Chrome (test/fixtures/webgpu.html); gen() runs one whole greedy generation in the page. */
async function browserEngine(backend, qsa) {
  const { chromium } = await import('playwright');
  const { startServer, modelParts } = await import('./lib/common.mjs');
  const server = await startServer(), browser = await chromium.launch({ channel: process.env.LLM_WASM_GPU_CHANNEL || 'chrome' });
  const page = await browser.newPage();
  await page.goto(`${server.origin}/test/fixtures/webgpu.html`);
  await page.waitForFunction(() => window.ready === true);
  await page.setInputFiles('#file', modelParts(model));
  const info = await page.evaluate(([o]) => window.load('e', o), [{ backend, ctx, qsa, speculative, ...(backend === 'wasm' && threads ? { threads } : {}) }]);
  return {
    info, reset() {},
    gen: (ids) => page.evaluate(([p, n]) => window.gen('e', p, { temperature: 0, maxTokens: n, ignoreEos: true, raw: true }), [ids, N]),
    dispose: async () => { await page.evaluate(() => window.unload('e')).catch(() => {}); await browser.close(); server.close(); },
  };
}

for (const backend of backends) {
  for (const mode of modes) {
    const qsa = mode === 'dense' ? false : undefined;
    let e;
    if (inBrowser) e = await browserEngine(backend, qsa);
    else if (backend === 'webgpu') {
      const { createRemoteGpuEngine } = await import('./lib/remote-gpu-engine.mjs');
      e = await createRemoteGpuEngine({ model, ctx, qsa, speculative });
    } else {
      const { createEngine } = await import('../src/js/engine.js');
      e = await createEngine({ model, backend: 'wasm', ctx, qsa, threads, speculative });
    }
    log(`${backend} ${mode}: ctx ${e.info.ctx}`);
    for (const d of [...new Set([...depths, ...greedyAt])].sort((x, y) => x - y)) {
      const p = prompts[d];
      e.reset();
      const gen = [];
      let stats;
      if (e.gen) {
        const g = await e.gen(p.ids);
        gen.push(...g.ids);
        stats = g.stats;
      } else {
        for await (const ev of e.generate(p.ids, { temperature: 0, maxTokens: N, ignoreEos: true, raw: true })) {
          if (ev.type === 'token') gen.push(ev.id); else if (ev.type === 'done') stats = ev.stats;
        }
      }
      const r = { backend: inBrowser ? `${backend} (Chrome)` : backend, mode, depth: p.ids.length, prefillTokS: stats.prefillTokS, decodeTokS: stats.decodeTokS, text: tok.decode(gen), ids: gen };
      res.runs.push(r);
      log(`  depth ${r.depth}: prefill ${r.prefillTokS?.toFixed(1)} tok/s, decode ${r.decodeTokS?.toFixed(2)} tok/s  ${JSON.stringify(r.text.slice(0, 60))}`);
      save();
    }
    await e.dispose();
  }
}

// llama.cpp: decode at depth (llama-bench) and the greedy continuations (llama-completion, CPU)
const exe = (dir, name) => join(dir, process.platform === 'win32' ? `${name}.exe` : name);
for (const kind of llamaKinds) {
  const r = await run(exe(LLAMA[kind], 'llama-bench'), ['-m', model, '-p', '0', '-n', String(N), '-d', depths.join(','), '-r', '2', '-o', 'json',
    ...(kind === 'cpu' ? ['-t', String(threads ?? 8), '-ngl', '0'] : ['-ngl', '99'])]);
  try {
    res.llama[kind] = JSON.parse(r.stdout).map((x) => ({ depth: x.n_depth, decodeTokS: x.avg_ts }));
    for (const x of res.llama[kind]) log(`llama.cpp ${kind} depth ${x.depth}: decode ${x.decodeTokS.toFixed(2)} tok/s`);
  } catch { log(`llama-bench ${kind} failed: ${r.stderr.slice(-400)}`); }
  save();
}
if (greedyAt.length) {
  res.llama.greedy = [];
  for (const d of greedyAt) {
    const p = prompts[d], f = join(root, 'results', `depth-prompt-${d}.txt`);
    writeFileSync(f, p.text);
    const r = await run(exe(LLAMA.cpu, 'llama-completion'), ['-m', model, '-f', f, '-n', String(N), '--temp', '0', '-c', String(p.ids.length + N + 64),
      '-t', '8', '--no-display-prompt', '-no-cnv', '--ignore-eos']);
    const text = r.stdout.replace(/\r/g, '');
    res.llama.greedy.push({ depth: p.ids.length, text });
    for (const x of res.runs.filter((y) => y.depth === p.ids.length)) {
      let k = 0;
      while (k < x.text.length && x.text[k] === text[k]) k++;
      x.llamaMatchChars = k;
      x.llamaMatch = text.startsWith(x.text) || x.text.startsWith(text.trimEnd());
    }
    log(`llama.cpp greedy at ${p.ids.length}: ${JSON.stringify(text.slice(0, 80))}`);
    save();
  }
}
save();
log(`-> ${out}`);
