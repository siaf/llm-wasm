// End-to-end benchmark: Qwen3-0.6B Q8_0, fixed prompt (~128 tokens), greedy, N generated tokens,
// for each thread count; in headless Chromium (Playwright, COOP/COEP server) and/or Node.
// Reports prefill tok/s, time to first token, decode tok/s and the greedy token ids / text
// (for comparing outputs with wllama / llama.cpp / llm.asm on the same GGUF).
//
// Usage: node scripts/bench-e2e.mjs [--target chromium|node|both] [--threads 1,2,4,8] [--gen 128]
//          [--reps 3] [--prompt "text" | --prompt-file f] [--chat] [--ctx 4096] [--chunk 0] [--prefill-chunk 1]
//          [--build llm] [--model models/Qwen3-0.6B-Q8_0.gguf] [--headed] [--json out.json]
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join, dirname, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { formatE2E, DEFAULT_PROMPT } from '../src/js/bench-e2e.js';

import { scrubbedJson } from './lib/scrub.mjs';
const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const arg = (name, def) => { const i = process.argv.indexOf(name); return i >= 0 ? process.argv[i + 1] : def; };
const flag = (name) => process.argv.includes(name);
const target = arg('--target', 'both');
const model = arg('--model', join(root, 'models', 'Qwen3-0.6B-Q8_0.gguf'));
if (!existsSync(model)) { console.error(`model not found: ${model}`); process.exit(1); }
const opts = {
  threads: arg('--threads', '1,2,4,8').split(',').map(Number),
  genTokens: Number(arg('--gen', 128)),
  reps: Number(arg('--reps', 3)),
  prompt: arg('--prompt-file') ? readFileSync(arg('--prompt-file'), 'utf8') : arg('--prompt', DEFAULT_PROMPT),
  chat: flag('--chat'),
  ctx: arg('--ctx') ? Number(arg('--ctx')) : undefined,
  chunk: Number(arg('--chunk', 0)),
  prefillChunk: Number(arg('--prefill-chunk', 1)),
  build: arg('--build'),
};
const results = {};

function printResult(name, res) {
  console.log('\n' + formatE2E(res, name));
  if (res.loadMs) console.log(`load ${res.loadMs.toFixed(0)} ms, memory ${(res.info.memoryBytes / 2 ** 20).toFixed(0)} MiB, wasm ${res.info.wasmBytes} B`);
  console.log(`greedy ids: ${JSON.stringify(res.ids)}`);
  console.log(`greedy text: ${JSON.stringify(res.text)}`);
}

if (target === 'node' || target === 'both') {
  const { createEngine } = await import('../src/js/engine.js');
  const { benchE2E } = await import('../src/js/bench-e2e.js');
  const t0 = performance.now();
  const engine = await createEngine({ model, threads: Math.max(...opts.threads), ctx: opts.ctx, chunk: opts.chunk, prefillChunk: opts.prefillChunk, build: opts.build });
  const loadMs = performance.now() - t0;
  try {
    const res = await benchE2E(engine, { ...opts, onLog: (s) => console.log('  [node]', s) });
    res.loadMs = loadMs;
    res.env = `node ${process.versions.node} (V8 ${process.versions.v8})`;
    results.node = res;
    printResult(`Node ${process.versions.node}`, res);
  } finally {
    await engine.dispose();
  }
}

if (target === 'chromium' || target === 'both') {
  const { chromium } = await import('playwright');
  const port = await new Promise((resolve) => {
    const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => resolve(p)); });
  });
  const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((resolve, reject) => {
    server.stdout.on('data', (d) => { if (String(d).includes('http://')) resolve(); });
    server.on('exit', (c) => reject(new Error(`server exited ${c}`)));
  });
  const browser = await chromium.launch({ headless: !flag('--headed') });
  try {
    const page = await browser.newPage();
    page.on('console', (m) => { if (m.text().startsWith('[e2e]')) console.log('  [chromium]', m.text().slice(6)); });
    page.on('pageerror', (e) => console.error('  [page error]', e.message));
    await page.goto(`http://localhost:${port}/web/bench-e2e.html`);
    if (!(await page.evaluate(() => crossOriginIsolated))) throw new Error('page is not cross-origin isolated');
    await page.waitForFunction(() => window.e2eReady === true);
    const modelUrl = '/' + relative(root, model).replaceAll('\\', '/');
    const res = await page.evaluate((o) => window.runE2E(o), { ...opts, model: modelUrl });
    res.env = `Chromium ${browser.version()} (headless, Playwright)`;
    results.chromium = res;
    printResult(res.env, res);
  } finally {
    await browser.close();
    server.kill();
  }
}

if (results.node && results.chromium) {
  const same = results.node.ids.join() === results.chromium.ids.join();
  console.log(`\nNode and Chromium greedy outputs ${same ? 'are identical' : 'DIFFER'}`);
}
const out = arg('--json', join(root, 'results', 'bench-e2e.json'));
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, scrubbedJson({ date: new Date().toISOString(), opts, results }, 2));
console.log(`wrote ${out}`);
