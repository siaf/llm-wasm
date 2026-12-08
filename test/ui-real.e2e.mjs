// Real end-to-end check of the chat UI with the actual engine (not part of `npm test`: needs the
// model in models/ and ~1 GB RAM). Usage: node test/ui-real.e2e.mjs [--thinking] [--headed] [--model /models/<file>]
// [--channel chrome] [--backend auto|wasm|webgpu] [--gpu-memory <GB>|auto|none] (Settings -> GPU memory budget; Qwen4 under
// a small budget runs with expert offload: the picker's fit, engine.info.offload and the System panel are printed)
// Loads /models/Qwen3-0.6B-Q8_0.gguf (or --model, e.g. the first part of a split model:
// /models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf with --channel chrome for a real GPU) through
// web/index.html, asks a question greedily and prints the answer + stats. Exits non-zero if the answer doesn't
// mention Paris.
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const thinking = process.argv.includes('--thinking');
const opt = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 && process.argv[i + 1] ? process.argv[i + 1] : d; };
const modelUrl = opt('model', '/models/Qwen3-0.6B-Q8_0.gguf'), channel = opt('channel', undefined), backend = opt('backend', 'auto'), gpuMemory = opt('gpu-memory', 'auto');
const question = 'What is the capital of France?';
mkdirSync(join(root, 'results'), { recursive: true });

const port = await new Promise((resolve) => {
  const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => resolve(p)); });
});
const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((resolve, reject) => {
  server.stdout.on('data', (d) => { if (String(d).includes('dev server')) resolve(); });
  server.on('exit', (c) => reject(new Error(`server exited ${c}`)));
});

const browser = await chromium.launch({ headless: !process.argv.includes('--headed'), channel });
let ok = false;
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 860 } });
  page.on('pageerror', (e) => console.error('[page error]', e.message));
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.log(`[${m.type()}]`, m.text()); });
  await page.addInitScript(([thinkingOn, url, be, gm]) => {
    localStorage.setItem('llmwasm.settings.v1', JSON.stringify({
      modelUrl: url, // the page's default is Qwen3.5-0.8B
      backend: be,
      gpuMemory: gm,
      thinking: thinkingOn,
      sampling: { normal: { temperature: 0 }, thinking: { temperature: 0 } },
      maxTokens: thinkingOn ? 1024 : 128,
    }));
  }, [thinking, modelUrl, backend, gpuMemory]);
  const t0 = Date.now();
  await page.goto(`http://localhost:${port}/`);
  await page.waitForSelector('body[data-ready="1"]');
  if (await page.evaluate(() => window.llmUI.backend.mock)) throw new Error('UI fell back to the mock engine');
  if (gpuMemory !== 'auto') { // the picker's verdict for this model under the budget
    await page.click('#choose-model');
    await page.waitForSelector('#picker[open]');
    await page.waitForTimeout(1500);
    const name = decodeURIComponent(modelUrl.split('/').pop()).replace(/-\d{5}-of-\d{5}\.gguf$|\.gguf$/, '').replace(/-UD-.*|-Q\d.*|-IQ.*/, '');
    console.log('picker:', (await page.textContent(`#pk-catalog .family-row:has-text("${name}") .variant`).catch(() => '(not in the catalog)')).slice(0, 400));
    await page.screenshot({ path: join(root, 'results', 'ui-real-picker.png') });
    await page.keyboard.press('Escape');
  }
  if (await page.isVisible('#load-btn')) await page.click('#load-btn');
  let lastLabel = '';
  const poll = setInterval(async () => {
    const l = await page.textContent('#progress-label').catch(() => '');
    const d = await page.textContent('#progress-detail').catch(() => '');
    if (l && l !== lastLabel) { console.log(`  ${l} ${d}`); lastLabel = l; }
  }, 500);
  try {
    await page.waitForFunction(() => !document.querySelector('#empty').hidden || !document.querySelector('#load-error').hidden, null, { timeout: 10 * 60e3 });
  } finally { clearInterval(poll); }
  if (await page.isVisible('#load-error')) throw new Error('load failed: ' + await page.textContent('#error-text'));
  console.log(`model ready in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  const info = await page.evaluate(() => { const i = window.llmUI.engine.info; return { backend: i.backend, variant: i.variant, build: i.build, threads: i.threads, prefillThreads: i.prefillThreads, poolSize: i.poolSize, ctx: i.ctx, memoryBytes: i.memoryBytes, wasmBytes: i.wasmBytes }; });
  console.log('engine.info', info);
  await page.screenshot({ path: join(root, 'results', 'ui-real-ready.png') });

  await page.fill('#prompt', question);
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 5 * 60e3 });
  const answer = await page.textContent('.msg.assistant:last-child .body');
  const reasoning = await page.textContent('.msg.assistant:last-child .think');
  const stats = await page.evaluate(() => window.llmUI.chat.at(-1).stats);
  const statsLine = await page.textContent('.msg.assistant:last-child .msg-stats');
  console.log(`\nQ: ${question}  (thinking ${thinking ? 'on' : 'off'}, temperature 0)`);
  if (reasoning) console.log(`reasoning: ${reasoning.slice(0, 300)}${reasoning.length > 300 ? '…' : ''}`);
  console.log(`A: ${answer}`);
  console.log('stats', stats);
  console.log('UI:', statsLine, '|', await page.textContent('#stats'));
  const off = await page.evaluate(() => window.llmUI.engine.info.offload);
  if (off) console.log('offload', JSON.stringify(off));
  if (off?.active) {
    await page.click('#open-system');
    await page.waitForSelector('#system[open]');
    console.log('System panel:', (await page.textContent('#engine-list')).match(/Expert offload.*?(?=Context|Model|$)/s)?.[0]);
    await page.screenshot({ path: join(root, 'results', 'ui-real-system-offload.png') });
    await page.keyboard.press('Escape');
  }
  await page.screenshot({ path: join(root, 'results', `ui-real-answer${thinking ? '-thinking' : ''}.png`) });
  ok = /paris/i.test(answer);
  console.log(ok ? '\nPASS: answer mentions Paris' : '\nFAIL: answer does not mention Paris');
} finally {
  await browser.close();
  server.kill();
}
process.exit(ok ? 0 : 1);
