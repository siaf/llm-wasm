// Code-generation task set (web/code-tasks.js) through the chat UI's Code mode with a real model: the model writes
// each app in the page (llm.wasm), the app runs in the sandboxed preview and its checks decide pass / fail; failures
// go back to the model for up to --rounds rounds. Writes results/codegen-<date>-<label>.json and .md.
//
//   node scripts/code-bench.mjs --model /models/Qwen3.5-0.8B-Q8_0.gguf [--backend webgpu|wasm|auto] [--gpu-memory none|auto|<GB>]
//     [--tasks all|smoke|<id>,<id>] [--rounds 3] [--channel chrome] [--headed] [--label <name>] [--models-dir <dir>]
//     [--out <dir> (default results/)] [--video <dir>] [--screenshots <dir>] [--ctx <tokens>|auto (default 16384: a round is up to 4,096 generated tokens)]
//
// --model is a URL path the dev server serves (models/ or --models-dir; e.g. the first part of a split GGUF).
// Qwen4-35B-A3B: --backend webgpu --gpu-memory none (the GPU n-gram table needs "No limit") --channel chrome.
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { chromium } from 'playwright';
import { parseArgs, root, today, machineInfo } from './lib/common.mjs';
import { CODE_TASKS } from '../web/code-tasks.js';
import { suiteMarkdown } from '../web/code-gen.js';

const a = parseArgs();
const modelUrl = a.model ?? '/models/Qwen3.5-0.8B-Q8_0.gguf';
const backend = a.backend ?? 'auto', gpuMemory = a['gpu-memory'] ?? 'auto', rounds = Number(a.rounds ?? 3);
const ids = a.tasks == null || a.tasks === 'all' ? CODE_TASKS.map((t) => t.id) : a.tasks === 'smoke' ? CODE_TASKS.filter((t) => t.smoke).map((t) => t.id) : String(a.tasks).split(',');
const name = decodeURIComponent(modelUrl.split('/').pop()).replace(/-\d{5}-of-\d{5}\.gguf$|\.gguf$/i, '');
const label = a.label ?? `${name}-${backend}`;
const outDir = a.out ? resolve(a.out) : join(root, 'results');
mkdirSync(outDir, { recursive: true });

const port = await new Promise((r) => { const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => r(p)); }); });
const env = { ...process.env, ...(a['models-dir'] ? { LLM_WASM_MODELS: resolve(root, a['models-dir']) } : {}) };
const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'], env });
await new Promise((res, rej) => {
  server.stdout.on('data', (d) => { if (String(d).includes('dev server')) res(); });
  server.on('exit', (c) => rej(new Error(`server exited ${c}`)));
});

const browser = await chromium.launch({ headless: !a.headed, channel: a.channel });
let code = 1;
try {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, ...(a.video ? { recordVideo: { dir: resolve(a.video), size: { width: 1440, height: 900 } } } : {}) });
  const page = await ctx.newPage();
  page.on('console', (m) => { if (m.type() === 'error' && !/sandbox|about:srcdoc/.test(m.location()?.url ?? '')) console.log('[page]', m.text()); });
  await page.addInitScript(([url, be, gm, c]) => {
    if (window !== window.top || localStorage.getItem('llmwasm.settings.v1')) return; // init scripts also run in the preview frames
    const key = new URL(url, location.href).href;
    localStorage.setItem('llmwasm.settings.v1', JSON.stringify({ modelUrl: url, backend: be, gpuMemory: gm, ...(c ? { ctxByModel: { [key]: String(c) } } : {}) }));
  }, [modelUrl, backend, gpuMemory, a.ctx === 'auto' ? null : Number(a.ctx ?? 16384)]);
  const t0 = Date.now();
  await page.goto(`http://localhost:${port}/`);
  await page.waitForSelector('body[data-ready="1"]');
  if (await page.evaluate(() => window.llmUI.backend.mock)) throw new Error('the UI fell back to the mock engine');
  if (await page.isVisible('#load-btn')) await page.click('#load-btn');
  await page.waitForFunction(() => window.llmUI.engine || !document.querySelector('#load-error').hidden, null, { timeout: 15 * 60e3 });
  if (await page.isVisible('#load-error')) throw new Error('load failed: ' + await page.textContent('#error-text'));
  const info = await page.evaluate(() => { const { config, features, ...i } = window.llmUI.engine.info; return { ...i, arch: config?.arch }; });
  console.log(`${name} loaded in ${((Date.now() - t0) / 1000).toFixed(1)} s: ${info.backend}${info.threads ? `, ${info.threads} threads` : ''}, ctx ${info.ctx}`);
  await page.evaluate(() => window.llmUI.setMode('code'));
  await page.selectOption('#code-rounds', String(rounds));
  const shots = a.screenshots ? resolve(a.screenshots) : null;
  if (shots) mkdirSync(shots, { recursive: true });
  // progress: one line per finished task, a screenshot of each task's final state
  let seen = 0;
  const poll = setInterval(async () => {
    const rows = await page.$$eval('.code-suite-table tbody tr', (trs) => trs.map((tr) => [tr.dataset.task, ...[...tr.cells].map((c) => c.textContent)])).catch(() => []);
    for (; seen < rows.length && rows[seen][2] && rows[seen][2] !== 'running…'; seen++) {
      console.log(`  ${rows[seen][0].padEnd(12)} ${rows[seen].slice(2).join(' | ')}`);
      if (shots) await page.screenshot({ path: join(shots, `codegen-${label}-${rows[seen][0]}.png`) }).catch(() => {});
    }
  }, 1000);
  const run = await page.evaluate((list) => window.llmUI.code.runTests({ ids: list }).then((r) => JSON.parse(JSON.stringify(r))), ids);
  clearInterval(poll);
  if (!run) throw new Error('the test suite did not run');
  for (const r of run.results.slice(seen)) console.log(`  ${r.id.padEnd(12)} ${r.passed ? 'pass' : 'fail'} | ${r.rounds} | ${r.checks.filter((c) => c.ok).length} / ${r.checks.length} | ${r.totals.genTokens} tokens | ${(r.totals.taskMs / 1000).toFixed(1)} s`);
  if (shots) await page.screenshot({ path: join(shots, `codegen-${label}-final.png`) });
  const { markdown, ...rest } = run;
  const out = {
    date: new Date().toISOString(), label, model: name, modelUrl: modelUrl.replace(/^.*\/models\//, '/models/'), backend, gpuMemory, rounds,
    engine: { backend: info.backend, ctx: info.ctx, threads: info.threads ?? null, arch: info.arch, gpu: info.gpu?.adapter ?? null },
    browser: `${a.channel ?? 'chromium'} ${browser.version()}`, machine: machineInfo(), ...rest,
  };
  const base = join(outDir, `codegen-${today()}-${label}`);
  writeFileSync(`${base}.json`, JSON.stringify(out, null, 2));
  writeFileSync(`${base}.md`, `${suiteMarkdown(run, { title: `${name} (${info.backend}), up to ${rounds} rounds` })}\n${out.browser}; greedy; ${new Date().toISOString().slice(0, 10)}.\n`);
  console.log(`\npassed ${run.passed} / ${run.total} (${Math.round(run.passRate * 100)} %) in ${(run.wallMs / 1000).toFixed(1)} s → ${base}.json`);
  code = 0;
  await ctx.close();
} catch (e) {
  console.error(e);
} finally {
  await browser.close();
  server.kill();
}
process.exit(code);
