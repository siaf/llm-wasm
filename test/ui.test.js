// Browser UI test for web/index.html against the mock engine (headless Chromium via Playwright).
// Saves screenshots to results/ui-*.png. Skips when Chromium can't be launched.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { existsSync, openSync, readSync, closeSync, statSync } from 'node:fs';
import { ggufBytes } from './fixtures/gguf-writer.js';
import { startMcpTestServer } from '../scripts/mcp-test-server.mjs';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const shots = join(root, 'results');
const localModel = existsSync(join(root, 'models', 'Qwen3-0.6B-Q8_0.gguf'));
// without the local file the app fetches the catalog model from Hugging Face instead (app.js: a pinned /models/ URL
// that isn't in the models/ listing), so the saved model key and the download path follow it
const URL_06B = localModel ? null : 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf';
const localQwen4 = existsSync(join(root, 'models', 'Qwen4-35B-A3B', 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'));
mkdirSync(shots, { recursive: true });

let server, browser, base, skip = false;

before(async () => {
  let chromium;
  try { ({ chromium } = await import('playwright')); browser = await chromium.launch(); } catch (e) {
    skip = `Chromium unavailable: ${e.message.split('\n')[0]}`;
    return;
  }
  const port = await new Promise((resolve) => {
    const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => resolve(p)); });
  });
  server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((resolve, reject) => {
    server.stdout.on('data', (d) => { if (String(d).includes('dev server')) resolve(); });
    server.on('exit', (c) => reject(new Error(`server exited ${c}`)));
  });
  base = `http://localhost:${port}`;
});

after(async () => {
  await browser?.close();
  server?.kill();
});

// Most tests use Qwen3-0.6B (text only, catalog Q8_0); pin: false starts like a new visitor (the default model)
const PIN_06B = { modelUrl: '/models/Qwen3-0.6B-Q8_0.gguf', modelInfo: { name: 'Qwen3-0.6B', size: 639446688 } };
async function open(opts = {}, query = 'mock=1&mockspeed=3') {
  const { pin = true, ...ctxOpts } = opts;
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, colorScheme: 'light', ...ctxOpts });
  await ctx.grantPermissions(['clipboard-read', 'clipboard-write'], { origin: base }).catch(() => {});
  if (pin) await ctx.addInitScript((s) => { try { if (!localStorage.getItem('llmwasm.settings.v1')) localStorage.setItem('llmwasm.settings.v1', JSON.stringify(s)); } catch { /* sandboxed frames */ } }, PIN_06B);
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(`${base}/?${query}`);
  await page.waitForSelector('body[data-ready="1"]');
  return { ctx, page, errors };
}

async function loadMock(page) {
  await page.click('#load-btn');
  await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
}

// no element sticks out to the right of the viewport
const noOverflow = () => [...document.querySelectorAll('body *')].every((e) => {
  const r = e.getBoundingClientRect();
  return !r.width || e.closest('.sr-only, pre, .table-wrap, dialog:not([open])') || r.right <= innerWidth + 0.5;
});

const lastAssistant = (page) => page.locator('.msg.assistant').last();

async function sendAndWait(page, text) {
  await page.fill('#prompt', text);
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
}

test('first run, streaming chat, stop, thinking, regenerate, panels', { timeout: 120000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1');
  assert.equal(await page.evaluate(() => crossOriginIsolated), true);
  await page.waitForSelector('#onboard:not([hidden])');
  assert.match(await page.textContent('#load-btn'), localModel ? /^Load model \(639 MB\)$/ : /^Download & start \(639 MB\)$/);
  assert.equal(await page.isDisabled('#send'), true);
  await page.click('#load-btn');
  await page.waitForFunction(() => /(Downloading|Reading local file) \d+%/.test(document.querySelector('#progress-label').textContent) && /MB\/s/.test(document.querySelector('#progress-detail').textContent));
  if (localModel) assert.equal(await page.textContent('.phases li[data-phase=download] .ph-name'), 'Local file');
  assert.match(await page.textContent('#onboard-title'), /Chat with Qwen3-0\.6B/);
  await page.screenshot({ path: join(shots, 'ui-desktop-light-loading.png') });
  await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
  assert.match(await page.textContent('#model-chip'), /^Qwen3-0\.6B · \d+ threads? — change model$/);
  assert.equal(await page.getAttribute('#model-chip', 'aria-label'), null);
  // composer stays docked at the bottom whether or not the banner is shown
  for (const hide of [false, true]) {
    const gap = await page.evaluate((h) => { document.querySelector('#banner').hidden = h; return innerHeight - document.querySelector('.composer-wrap').getBoundingClientRect().bottom; }, hide);
    assert.ok(gap >= 0 && gap < 2, `composer docked (banner hidden=${hide}, gap ${gap})`);
  }
  await page.evaluate(() => { document.querySelector('#banner').hidden = false; });
  await page.screenshot({ path: join(shots, 'ui-desktop-light-empty.png') });

  // streaming: tokens arrive while aria-busy, then markdown with a code block + copy
  await page.fill('#prompt', 'Show me a code example');
  assert.equal(await page.isDisabled('#send'), false);
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant[aria-busy] .code-block.writing');
  assert.match(await page.textContent('.code-block.writing .code-status'), /writing/);
  assert.equal(await page.isDisabled('.code-block.writing button[aria-label="Copy code"]'), true);
  await page.waitForSelector('.msg.assistant[aria-busy] .body p');
  assert.equal(await page.getAttribute('#send', 'aria-label'), 'Stop generating');
  const partial = await lastAssistant(page).locator('.body').textContent();
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  const full = await lastAssistant(page).locator('.body').textContent();
  assert.ok(full.length > partial.length, 'text streamed incrementally');
  assert.equal(await page.locator('.msg.assistant .code-block code').count(), 1);
  assert.match(await page.textContent('.msg.assistant .code-block code'), /function fib/);
  assert.match(await page.textContent('.msg.assistant .msg-stats'), /^\d+ tokens · [\d.]+ tok\/s$/);
  assert.match(await page.getAttribute('.msg.assistant .msg-stats', 'title'), /Prompt: \d+ tokens/);
  assert.match(await page.textContent('#stats'), /^[\d,]+ \/ 4,096 context$/);
  assert.equal(await page.locator('.code-block.writing').count(), 0);
  assert.equal(await page.isDisabled('.msg.assistant button[aria-label="Copy code"]'), false);
  await page.click('.msg.assistant .code-wrap');
  assert.equal(await page.locator('.code-block.wrapped').count(), 1);
  // the actions row of a finished answer is scrolled into view, and the answer is announced
  const below = await page.evaluate(() => document.querySelector('.msg.assistant:last-child .meta').getBoundingClientRect().bottom - document.querySelector('#scroller').getBoundingClientRect().bottom);
  assert.ok(below <= 0, `actions row visible (${below}px below)`);
  await page.waitForFunction(() => /^Qwen3-0\.6B: Here is a small example/.test(document.querySelector('#live').textContent));
  assert.equal(await page.textContent('.msg.assistant .sr-only'), 'Qwen3-0.6B said: ');
  assert.equal(await page.getAttribute('#prompt', 'placeholder'), 'Message Qwen3-0.6B…');
  assert.equal(await page.textContent('.msg.user .sr-only'), 'You said: ');
  await page.click('.msg.assistant .meta button[aria-label="Copy response"]');
  assert.match(await page.evaluate(() => navigator.clipboard.readText()), /function fib/);

  // stop mid-generation
  await page.fill('#prompt', 'Tell me about markdown');
  await page.press('#prompt', 'Enter');
  await page.waitForFunction(() => document.querySelector('.msg.assistant:last-child .body')?.textContent.length > 20);
  await page.focus('#send');
  await page.keyboard.press('Enter'); // keyboard Stop
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])');
  assert.match(await lastAssistant(page).locator('.msg-stats').textContent(), /stopped/);
  assert.equal(await page.getAttribute('#send', 'aria-label'), 'Send message');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'prompt', 'focus returns to the prompt after Stop');
  // continue the stopped answer
  const stoppedText = await lastAssistant(page).locator('.body').textContent();
  await page.click('.msg.assistant:last-child .continue');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])');
  const continued = await lastAssistant(page).locator('.body').textContent();
  assert.ok(continued.startsWith(stoppedText.trim()) && continued.endsWith('completes the continued answer.'), continued);
  assert.equal(await page.locator('.continue').count(), 0);
  // Esc stops from anywhere on the page
  await page.fill('#prompt', 'Tell me about markdown');
  await page.press('#prompt', 'Enter');
  await page.waitForFunction(() => document.querySelector('.msg.assistant:last-child .body')?.textContent.length > 20);
  await page.click('.msg.user .bubble >> nth=0');
  await page.keyboard.press('Escape');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])');
  assert.match(await lastAssistant(page).locator('.msg-stats').textContent(), /stopped/);

  // thinking: reasoning block open while thinking, collapsed once the answer starts
  await page.click('#thinking');
  assert.equal(await page.getAttribute('#thinking', 'aria-pressed'), 'true');
  await page.fill('#prompt', 'What is the capital of France?');
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant:last-child details.reasoning[open]:not([hidden])');
  await page.screenshot({ path: join(shots, 'ui-desktop-light-thinking.png') });
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  const r = lastAssistant(page).locator('details.reasoning');
  assert.equal(await r.getAttribute('open'), null);
  assert.match(await r.locator('summary').textContent(), /Reasoning · /);
  assert.match(await lastAssistant(page).locator('.body').textContent(), /^The capital of France is Paris\.$/);
  await page.screenshot({ path: join(shots, 'ui-desktop-light.png') });

  // regenerate replaces the last answer; history sent to the engine has no <think> text
  const nBefore = await page.locator('.msg').count();
  await page.click('.msg.assistant:last-child .regen');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  assert.equal(await page.locator('.msg').count(), nBefore);
  assert.equal(await page.locator('.regen').count(), 1);

  // settings: thread/ctx change asks for a reload; values persist
  await page.click('#open-settings');
  // order: Model, Engine, System prompt, then the collapsed sampling options
  assert.deepEqual(await page.$$eval('#settings h3', (h) => h.map((x) => x.textContent)), ['Model', 'Engine', 'System prompt', 'Advanced sampling']);
  assert.match(await page.textContent('#settings .model-line'), /^Qwen3-0\.6B · Q8_0 · (this machine \(models\/ folder\)|Qwen\/Qwen3-0\.6B-GGUF) · 639 MB$/);
  assert.equal(await page.isVisible('#temperature'), false);
  await page.click('#sampling-details summary');
  assert.equal(await page.inputValue('#temperature'), '0.6');
  await page.click('input[name=mode][value=normal]', { force: true });
  assert.equal(await page.inputValue('#temperature'), '0.7');
  assert.equal(await page.inputValue('#topP'), '0.8');
  assert.equal(await page.isVisible('#reload-note'), false);
  await page.selectOption('#ctx', '8192');
  assert.equal(await page.isVisible('#reload-note'), true);
  await page.screenshot({ path: join(shots, 'ui-desktop-light-settings.png') });
  const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('llmwasm.settings.v1')));
  assert.equal(saved.ctxByModel[URL_06B ?? new URL('/models/Qwen3-0.6B-Q8_0.gguf', base).href], '8192');
  assert.equal(saved.ctx, undefined);
  assert.equal(saved.thinking, true);
  await page.click('#apply-reload');
  await page.waitForSelector('#messages:not([hidden])', { timeout: 20000 });
  assert.equal(await page.evaluate(() => window.llmUI.engine.info.ctx), 8192);
  assert.equal(await page.locator('.msg').count(), nBefore, 'conversation kept across reload');

  // system panel
  await page.click('#open-system');
  await page.waitForSelector('#system[open]');
  const sys = await page.textContent('#system');
  for (const s of ['WebAssembly SIMD', 'Relaxed SIMD', 'Cross-origin isolated', 'Kernel variant', 'Memory']) assert.ok(sys.includes(s), s);
  assert.equal(await page.isVisible('#coi-warning'), false);
  await page.screenshot({ path: join(shots, 'ui-desktop-light-system.png') });
  await page.keyboard.press('Escape');

  // new chat
  await page.click('#new-chat');
  await page.waitForSelector('#empty:not([hidden])');
  assert.equal(await page.locator('.msg').count(), 0);

  // cached on next visit: auto-loads, "from cache"
  await page.reload();
  await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
  assert.equal(await page.textContent('.phases li[data-phase=download] .ph-name'), 'From cache');
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('load error shows retry; markdown output is not interpreted as HTML', { timeout: 60000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4&mockfail=1');
  await page.click('#load-btn');
  await page.waitForSelector('#load-error:not([hidden])');
  // same-origin (models/) download: interrupted; the Hugging Face fallback is cross-origin: failed (offline / CORS)
  assert.match(await page.textContent('#error-text'), localModel ? /download was interrupted/ : /^The download failed\. You may be offline, or the server may not allow cross-origin \(CORS\) requests\.$/);
  assert.match(await page.textContent('#error-raw'), /network error/);
  assert.match(await page.textContent('#retry-btn'), /^Try again \(resumes at \d+ MB\)$/);
  assert.equal(await page.evaluate(() => document.activeElement.id), 'retry-btn');
  await page.screenshot({ path: join(shots, 'ui-desktop-light-error.png') });
  await page.click('#retry-btn');
  await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
  // inject hostile text through the renderer
  const html = await page.evaluate(async () => {
    const { renderMarkdown } = await import('/web/markdown.js');
    const d = document.createElement('div');
    renderMarkdown(d, '<img src=x onerror="window.pwned=1"> **ok** [x](javascript:alert(1))', {});
    document.body.append(d);
    return d.innerHTML;
  });
  assert.ok(!html.includes('<img'), html);
  assert.equal(await page.evaluate(() => window.pwned), undefined);
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('a model-file read failing while generating: readable notice with Retry and "Load from local files instead"', { timeout: 60000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4&mockreadfail=1');
  await loadMock(page);
  await sendAndWait(page, 'can you calculate pi?');
  const notice = lastAssistant(page).locator('.notice.err');
  const text = await notice.textContent();
  assert.match(text, /part of the model is read from the model file while generating/);
  assert.doesNotMatch(text, /^Generation failed: Failed to fetch$/);
  assert.match(await notice.locator('details').textContent(), /bytes 1000-1071 of the model file mock\.gguf/);
  assert.equal(await notice.locator('button', { hasText: 'Load from local files instead' }).count(), 1);
  await notice.locator('button', { hasText: 'Retry' }).click();
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  assert.equal(await lastAssistant(page).locator('.notice.err').count(), 0);
  assert.ok((await lastAssistant(page).locator('.body').textContent()).trim().length > 0);
  assert.deepEqual(errors.filter((e) => !/Couldn't read bytes 1000-1071/.test(e)), []); // the failure itself is logged
  await ctx.close();
});

test('compute backend: Settings select, GPU chip, System panel adapter', { timeout: 60000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4');
  await loadMock(page);
  assert.match(await page.textContent('#model-chip'), /threads? — change model$/);
  await page.click('#open-settings');
  assert.equal(await page.inputValue('#backend'), 'auto');
  assert.match(await page.textContent('#backend-hint'), /Now: CPU/);
  await page.selectOption('#backend', 'webgpu');
  assert.equal(await page.isVisible('#threads'), false, 'threads only matter on the CPU');
  assert.equal(await page.isVisible('#reload-note'), true);
  assert.equal((await page.evaluate(() => JSON.parse(localStorage.getItem('llmwasm.settings.v1')))).backend, 'webgpu');
  await page.click('#apply-reload');
  await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
  assert.match(await page.textContent('#model-chip'), /^Qwen3-0\.6B · GPU — change model$/);
  assert.equal(await page.evaluate(() => window.llmUI.engine.info.backend), 'webgpu');
  await page.click('#open-system');
  await page.waitForSelector('#system[open]');
  const sys = await page.textContent('#system');
  for (const s of ['In use — mock mock-gpu', 'GPU adapter', 'GPU features', 'GPU memory', 'KV cache f16']) assert.ok(sys.includes(s), s);
  await page.screenshot({ path: join(shots, 'ui-desktop-light-system-gpu.png') });
  await page.keyboard.press('Escape');
  await sendAndWait(page, 'What is the capital of France?');
  // back to the CPU
  await page.click('#open-settings');
  assert.match(await page.textContent('#backend-hint'), /Now: GPU \(mock mock-gpu\)/);
  await page.selectOption('#backend', 'wasm');
  await page.click('#apply-reload');
  await page.waitForSelector('#messages:not([hidden])', { timeout: 20000 });
  assert.match(await page.textContent('#model-chip'), /threads? — change model$/);
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('GPU memory budget: Qwen4 on a unified-memory GPU with Auto gets the n-gram table hint (No limit enables it)', { timeout: 60000 }, async (t) => {
  if (skip) return t.skip(skip);
  const gpuStub = () => { if (!navigator.gpu) Object.defineProperty(Navigator.prototype, 'gpu', { get: () => ({ requestAdapter: async () => null, wgslLanguageFeatures: new Set() }) }); };
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=8&mockgpu=1&mockgpumem=unified');
  await ctx.addInitScript(gpuStub);
  const hint = /n-gram table on the GPU/;
  await page.reload();
  await page.waitForSelector('body[data-ready="1"]');
  await page.click('#open-settings');
  assert.doesNotMatch(await page.textContent('#gpuMemory-hint'), hint, 'not for other models');
  await page.keyboard.press('Escape');
  await page.evaluate(() => {
    const s = JSON.parse(localStorage.getItem('llmwasm.settings.v1') || '{}');
    s.modelUrl = 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';
    s.modelInfo = { name: 'Qwen4-35B-A3B', size: 23664328800 + 11520258240 };
    localStorage.setItem('llmwasm.settings.v1', JSON.stringify(s));
  });
  await page.reload();
  await page.waitForSelector('body[data-ready="1"]');
  await page.click('#open-settings');
  assert.match(await page.textContent('#gpuMemory option[value=auto]'), /^Auto \(shared with RAM\)$/);
  assert.match(await page.textContent('#gpuMemory-hint'), hint);
  await page.selectOption('#gpuMemory', 'none');
  assert.doesNotMatch(await page.textContent('#gpuMemory-hint'), hint, 'gone once a budget is set');
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('GPU memory budget: Auto picks expert offload for a MoE model over the GPU size; Settings; Not supported without RAM', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  // an adapter-less navigator.gpu where the bundled Chromium has none; the mock reports an 8 GB discrete GPU (mockgpumem)
  const gpuStub = () => { if (!navigator.gpu) Object.defineProperty(Navigator.prototype, 'gpu', { get: () => ({ requestAdapter: async () => null, wgslLanguageFeatures: new Set() }) }); };
  const q4 = '#pk-catalog .family-row:has-text("Qwen4-35B-A3B") .variant';
  // the picker re-renders its catalog after opening: poll until the row says it
  const rowMatches = async (pg, re) => { for (let i = 0; i < 50 && !re.test(await pg.textContent(q4)); i++) await pg.waitForTimeout(100); assert.match(await pg.textContent(q4), re); };
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4&mockgpu=1&mockgpumem=8');
  await ctx.addInitScript(gpuStub);
  await page.reload();
  await page.waitForSelector('body[data-ready="1"]');
  await page.click('#choose-model');
  await page.waitForSelector('#picker[open]');
  await rowMatches(page, /GPU \+ offload.*GPU \+ offload: hottest experts on GPU, rest in RAM\. 8\.\d+ GB of GPU memory \(mock GPU, 8 GB\).*~\d+% of the experts; needs ~21\.80 GB of free RAM/);
  await page.screenshot({ path: join(shots, 'ui-picker-offload.png') });
  await page.keyboard.press('Escape');
  // Settings: Auto shows the estimate; a large budget = the model fits the GPU; 16 GB = offload with more experts on it
  await page.click('#open-settings');
  assert.equal(await page.inputValue('#gpuMemory'), 'auto');
  assert.match(await page.textContent('#gpuMemory option[value=auto]'), /^Auto \(8 GB, assumed\)$/);
  assert.match(await page.textContent('#gpuMemory-hint'), /experts that don't fit stay in RAM/);
  await page.selectOption('#gpuMemory', '32');
  assert.equal((await page.evaluate(() => JSON.parse(localStorage.getItem('llmwasm.settings.v1')))).gpuMemory, '32');
  await page.selectOption('#backend', 'wasm');
  assert.equal(await page.isVisible('#gpuMemory'), false, 'the budget only matters on the GPU');
  await page.selectOption('#backend', 'auto');
  await page.keyboard.press('Escape');
  await page.click('#choose-model');
  await page.waitForSelector('#picker[open]');
  await rowMatches(page, /Tight fit.*Runs on the GPU: needs ~24\.68 GB of GPU memory/); // 24.30 GB at 2K (incl. the MTP block) + the 16K default context
  await page.keyboard.press('Escape');
  await page.click('#open-settings');
  await page.selectOption('#gpuMemory', '16');
  await page.keyboard.press('Escape');
  await page.click('#choose-model');
  await page.waitForSelector('#picker[open]');
  await rowMatches(page, /GPU \+ offload.*17\.\d+ GB of GPU memory \(set in Settings\).*~6\d% of the experts/);
  // load it (mock): the System panel reports the residency and the live hit rate
  await page.click(`${q4} button`);
  // in models/ it loads right away; otherwise it is a 35 GB download that starts from the onboarding screen
  if (!localQwen4) {
    await page.waitForSelector('#onboard:not([hidden])');
    assert.match(await page.textContent('#load-btn'), /^Download & start \(35\.18 GB\)$/);
    await page.click('#load-btn');
  }
  await page.waitForSelector('#empty:not([hidden])', { timeout: 30000 });
  assert.equal(await page.evaluate(() => window.llmUI.engine.info.offload?.active), true);
  await page.click('#open-system');
  await page.waitForSelector('#system[open]');
  assert.match(await page.textContent('#system'), /Expert offload.*GPU \+ offload: hottest experts on GPU, rest in RAM — \d+\+ of 256 experts per layer on the GPU.*20\.30 GB of expert copies in RAM.*hit rate 97\.0%/);
  await page.keyboard.press('Escape');
  assert.deepEqual(errors, []);
  await ctx.close();
  // a device reporting 4 GB of RAM: no room for the expert copies -> Not supported
  const c2 = await browser.newContext({ viewport: { width: 1280, height: 860 } });
  await c2.addInitScript(gpuStub);
  await c2.addInitScript(() => Object.defineProperty(Navigator.prototype, 'deviceMemory', { get: () => 4 }));
  const p2 = await c2.newPage();
  await p2.goto(`${base}/?mock=1&mockspeed=4&mockgpu=1&mockgpumem=8`);
  await p2.waitForSelector('body[data-ready="1"]');
  await p2.click('#choose-model');
  await p2.waitForSelector('#picker[open]');
  await rowMatches(p2, /Not supported.*Not enough memory: 8\.\d+ GB of GPU memory.*~21\.80 GB of free RAM; this device reports 4 GB/);
  await c2.close();
});

test('Safari: Qwen4 doesn\'t fit (per-tab memory limit), Auto GPU budget capped, "Try anyway" / "Load anyway" override', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  const SAFARI = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Safari/605.1.15';
  const gpuStub = () => { if (!navigator.gpu) Object.defineProperty(Navigator.prototype, 'gpu', { get: () => ({ requestAdapter: async () => null, wgslLanguageFeatures: new Set() }) }); };
  const q4 = '#pk-catalog .family-row:has-text("Qwen4-35B-A3B") .variant';
  const rowMatches = async (pg, re) => { for (let i = 0; i < 50 && !re.test(await pg.textContent(q4)); i++) await pg.waitForTimeout(100); assert.match(await pg.textContent(q4), re); };
  const { ctx, page, errors } = await open({ userAgent: SAFARI }, 'mock=1&mockspeed=8&mockgpu=1&mockgpumem=unified');
  await ctx.addInitScript(gpuStub);
  await page.reload();
  await page.waitForSelector('body[data-ready="1"]');
  await page.click('#choose-model');
  await page.waitForSelector('#picker[open]');
  await rowMatches(page, /Doesn't fit in Safari.*Doesn't fit in Safari \(per-tab memory limit ~8–16 GB depending on RAM\) — use Chrome or Firefox\. Needs ~\d+\.\d+ GB in this tab, over the ~6\.44 GB Safari budget\./);
  // small models are unaffected
  assert.doesNotMatch(await page.textContent('#pk-start'), /Safari/);
  const btn = page.locator(`${q4} button`);
  assert.equal(await btn.textContent(), 'Try anyway');
  await btn.click();
  assert.match(await btn.textContent(), /^(Download|Load) anyway — may crash this tab$/); // Load: in this server's models/
  await page.keyboard.press('Escape');
  // Settings: Auto = the Safari budget, not "shared with RAM"
  await page.click('#open-settings');
  assert.match(await page.textContent('#gpuMemory option[value=auto]'), /^Auto \(6 GB, Safari per-tab memory limit\)$/);
  // P-amd-2: the Mac's RAM, set by the user -> a 12 GB budget, said where it comes from; Qwen4 still doesn't fit
  assert.equal(await page.isVisible('#macRam'), true);
  assert.match(await page.textContent('#macRam-hint'), /now 6 GB \(default: Safari doesn't tell the page the Mac's RAM\)/);
  await page.selectOption('#macRam', '128');
  await page.waitForFunction(() => /now 12 GB \(Mac RAM 128 GB: set by you\)/.test(document.getElementById('macRam-hint').textContent));
  assert.match(await page.textContent('#gpuMemory option[value=auto]'), /^Auto \(12 GB, Safari per-tab memory limit\)$/);
  await page.keyboard.press('Escape');
  await page.click('#choose-model');
  await page.waitForSelector('#picker[open]');
  await rowMatches(page, /Doesn't fit in Safari \(per-tab memory limit ~16 GB with 128 GB of RAM\) — use Chrome or Firefox\. Needs ~\d+\.\d+ GB in this tab, over the ~12\.88 GB Safari budget \(Mac RAM 128 GB: set by you\)\./);
  await page.keyboard.press('Escape');
  await page.click('#open-settings');
  await page.selectOption('#macRam', '');
  await page.waitForFunction(() => /now 6 GB/.test(document.getElementById('macRam-hint').textContent));
  await page.keyboard.press('Escape');
  // a load that reaches the engine anyway (saved model) is refused before allocating; "Load anyway" overrides
  await page.evaluate(() => {
    const s = JSON.parse(localStorage.getItem('llmwasm.settings.v1'));
    s.modelUrl = 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';
    s.modelInfo = { name: 'Qwen4-35B-A3B', size: 23664328800 + 11520258240 };
    localStorage.setItem('llmwasm.settings.v1', JSON.stringify(s));
  });
  await page.reload();
  await page.waitForSelector('body[data-ready="1"]');
  await page.click('#load-btn');
  await page.waitForSelector('#load-error:not([hidden])', { timeout: 20000 });
  assert.match(await page.textContent('#error-text'), /^Doesn't fit in Safari \(per-tab memory limit ~8–16 GB depending on RAM\) — use Chrome or Firefox\. Loading it anyway may crash this tab\.$/);
  assert.equal(await page.isVisible('#retry-btn'), false);
  await page.click('#override-btn');
  await page.waitForSelector('#empty:not([hidden])', { timeout: 30000 });
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('Safari without multi-memory: a dense model over 4 GB is GPU-only with WebGPU (tab budget applies), not supported without', { timeout: 120000 }, async (t) => {
  if (skip) return t.skip(skip);
  if (!existsSync(join(root, 'models', 'Qwen3.5-4B-Q8_0.gguf'))) return t.skip('needs models/Qwen3.5-4B-Q8_0.gguf');
  const SAFARI = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Safari/605.1.15';
  // Safari 27: no WebAssembly multi-memory (the features.js probe fails); WebGPU present or not
  const noMulti = () => {
    const v = WebAssembly.validate;
    WebAssembly.validate = (b) => { const u = new Uint8Array(b.buffer ?? b); return u.length === 15 && u[8] === 5 && u[10] === 2 ? false : v(b); };
  };
  const withGpu = () => { if (!navigator.gpu) Object.defineProperty(Navigator.prototype, 'gpu', { get: () => ({ requestAdapter: async () => null, wgslLanguageFeatures: new Set() }), configurable: true }); };
  const noGpu = () => Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined, configurable: true });
  const row4b = '#pk-local-list .model-row:has-text("Qwen3.5-4B-Q8_0")';
  for (const gpu of [true, false]) {
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, userAgent: SAFARI });
    await ctx.addInitScript(noMulti);
    await ctx.addInitScript(gpu ? withGpu : noGpu);
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto(`${base}/?mock=1&mockspeed=8`);
    await page.waitForSelector('body[data-ready="1"]');
    assert.equal(await page.evaluate(() => WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 5, 2, 0, 0, 0, 0]))), false);
    await page.click('#choose-model');
    await page.waitForSelector('#picker[open]');
    await page.waitForSelector(`${row4b} .badge:is(.ok, .warn, .bad)`, { timeout: 90000 });
    const r = page.locator(row4b), btn = r.locator('button:has-text("Load")');
    if (gpu) {
      // GPU-only: within the default 6 GB Safari budget, so loadable (a tight fit), saying why the CPU engine can't
      assert.match(await r.textContent(), /Tight fit.*Runs on the GPU only \(WebGPU, ~\d+\.\d+ GB\): one WebAssembly memory holds at most 4 GB and this browser lacks multi-memory, so the CPU engine can't load it\./);
      assert.equal(await btn.isVisible(), true);
      assert.equal(await btn.isDisabled(), false);
    } else {
      assert.match(await r.textContent(), /Not supported.*Needs multi-memory: .* this browser lacks multi-memory/);
      assert.equal(await btn.isVisible(), false);
    }
    assert.deepEqual(errors, []);
    await ctx.close();
  }
});

test('storage quota (Firefox): preflight "needs X GB, this browser allows Y", persistent storage, delete others, local file; QuotaExceededError mid-download', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  const HF06 = { modelUrl: 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf', modelInfo: { name: 'Qwen3-0.6B', size: 639446688 } };
  const pinHf = (ctx) => ctx.addInitScript((s) => { try { if (!localStorage.getItem('llmwasm.settings.v1')) localStorage.setItem('llmwasm.settings.v1', JSON.stringify(s)); } catch { /* */ } }, HF06);
  // 1. the site may store 0.5 GB: refused before the download starts
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 } });
  await pinHf(ctx);
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(`${base}/?mock=1&mockspeed=8&mockquota=0.5`);
  await page.waitForSelector('body[data-ready="1"]');
  await page.click('#load-btn');
  await page.waitForSelector('#load-error:not([hidden])', { timeout: 20000 });
  assert.match(await page.textContent('#error-text'), /^Not enough storage: this model needs 0\.7 GB, this browser allows this site 0\.5 GB\. Free space by deleting other downloaded models/);
  assert.equal(await page.isVisible('#quota-actions'), true);
  assert.equal(await page.evaluate(() => localStorage.getItem('llmwasm.mock.cached')), null, 'nothing downloaded');
  // "Grant persistent storage": the mock quadruples the quota -> fits now; Try again loads it
  await page.click('#quota-persist-btn');
  await page.waitForFunction(() => /fits now/.test(document.getElementById('quota-status').textContent));
  await page.click('#retry-btn');
  await page.waitForSelector('#empty:not([hidden])', { timeout: 30000 });
  // the other buttons open the picker at "Downloaded in this browser" / "Other sources"
  await ctx.close();
  const c2 = await browser.newContext({ viewport: { width: 1280, height: 860 } });
  await pinHf(c2);
  const p2 = await c2.newPage();
  p2.on('pageerror', (e) => errors.push(e.message));
  await p2.goto(`${base}/?mock=1&mockspeed=8&mockquotaerr=1`);
  await p2.waitForSelector('body[data-ready="1"]');
  await p2.click('#load-btn');
  await p2.waitForSelector('#load-error:not([hidden])', { timeout: 20000 });
  assert.match(await p2.textContent('#error-text'), /^Not enough storage: this model needs 0\.7 GB, this browser allows this site \d+ GB\./); // the mock's quota (the load asked for persistence)
  assert.match(await p2.textContent('#error-raw'), /^Not enough storage/);
  await p2.click('#quota-delete-btn');
  await p2.waitForSelector('#picker[open]');
  await p2.waitForFunction(() => document.activeElement?.id === 'pk-cached-h');
  await p2.keyboard.press('Escape');
  await p2.click('#quota-file-btn');
  await p2.waitForSelector('#picker[open]');
  await p2.waitForFunction(() => document.activeElement?.id === 'pk-other-h');
  assert.deepEqual(errors, []);
  await c2.close();
});

test('not cross-origin isolated: warning banner, threads disabled', { timeout: 60000 }, async (t) => {
  if (skip) return t.skip(skip);
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 } });
  const page = await ctx.newPage();
  await page.route('**/*', async (route) => {
    const res = await route.fetch();
    const headers = { ...res.headers() };
    delete headers['cross-origin-opener-policy'];
    delete headers['cross-origin-embedder-policy'];
    await route.fulfill({ response: res, headers });
  });
  await page.goto(`${base}/?mock=1&mockspeed=4`);
  await page.waitForSelector('body[data-ready="1"]');
  assert.equal(await page.evaluate(() => crossOriginIsolated), false);
  assert.match(await page.textContent('#banner'), /single-threaded/);
  await loadMock(page);
  assert.match(await page.textContent('#model-chip'), /1 thread\b/);
  await page.click('#open-system');
  assert.equal(await page.isVisible('#coi-warning'), true);
  await page.screenshot({ path: join(shots, 'ui-desktop-no-coi-system.png') });
  await page.keyboard.press('Escape');
  await page.click('#open-settings');
  assert.equal(await page.isDisabled('#threads'), true);
  await ctx.close();
});

test('screenshots: dark desktop and 375 px mobile', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  {
    const { ctx, page } = await open({ colorScheme: 'dark' });
    await loadMock(page);
    await page.click('#thinking');
    await sendAndWait(page, 'Show me a code example');
    await page.click('.msg.assistant:last-child details.reasoning summary');
    await sendAndWait(page, 'Tell me about markdown rendering');
    await page.screenshot({ path: join(shots, 'ui-desktop-dark.png') });
    await page.click('#open-settings');
    await page.screenshot({ path: join(shots, 'ui-desktop-dark-settings.png') });
    await ctx.close();
  }
  {
    const { ctx, page } = await open({ colorScheme: 'dark' }, 'mock=1&mockspeed=0.5');
    await page.click('#load-btn');
    await page.waitForFunction(() => /MB\/s/.test(document.querySelector('#progress-detail').textContent));
    await page.screenshot({ path: join(shots, 'ui-desktop-dark-loading.png') });
    await ctx.close();
  }
  for (const scheme of ['light', 'dark']) {
    const { ctx, page } = await open({ viewport: { width: 375, height: 740 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2, colorScheme: scheme });
    if (scheme === 'light') await page.screenshot({ path: join(shots, 'ui-mobile-light-onboard.png') });
    await loadMock(page);
    assert.equal(await page.evaluate(noOverflow), true);
    if (scheme === 'light') await page.screenshot({ path: join(shots, 'ui-mobile-light-empty.png') });
    await page.click('#thinking');
    await sendAndWait(page, 'What is the capital of France?');
    await page.click('#thinking');
    await sendAndWait(page, 'Tell me about markdown rendering');
    const overflow = await page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth, document.querySelector('.top').scrollWidth) > innerWidth);
    assert.equal(overflow, false, 'no horizontal page overflow at 375 px');
    await page.screenshot({ path: join(shots, `ui-mobile-${scheme}.png`) });
    if (scheme === 'light') {
      await page.click('#open-settings');
      await page.screenshot({ path: join(shots, 'ui-mobile-light-settings.png') });
    }
    await ctx.close();
  }
  for (const [w, h] of [[375, 740], [360, 700]]) {
    const { ctx, page } = await open({ viewport: { width: w, height: h }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 }, 'mock=1&mockspeed=0.4');
    await page.click('#load-btn');
    await page.waitForFunction(() => /MB\/s/.test(document.querySelector('#progress-detail').textContent));
    const box = await page.evaluate(() => [document.querySelector('.card').getBoundingClientRect().right, document.querySelector('#bar').getBoundingClientRect().right]);
    assert.ok(box[0] <= w && box[1] <= w, `card/bar fit in ${w}px: ${box}`);
    assert.equal(await page.evaluate(noOverflow), true);
    await page.screenshot({ path: join(shots, `ui-mobile-${w}-loading.png`) });
    await ctx.close();
  }
  {
    const { ctx, page } = await open({ viewport: { width: 360, height: 700 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 });
    await loadMock(page);
    await sendAndWait(page, 'Show me a code example');
    assert.equal(await page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth, document.querySelector('.top').scrollWidth) > innerWidth), false);
    await page.screenshot({ path: join(shots, 'ui-mobile-360.png') });
    await ctx.close();
  }
});

// ------------------------------------------------------------------ second UX review (default model, images, small screens, errors)
const localDefault = existsSync(join(root, 'models', 'Qwen3.5-0.8B-Q8_0.gguf'));
const BROKEN_PNG = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.from('not really a png')]);
const dropFile = (page, name, type, text = 'x') => page.evaluate(([n, ty, tx]) => {
  const dt = new DataTransfer();
  dt.items.add(new File([tx], n, { type: ty }));
  window.dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
}, [name, type, text]);

test('default model Qwen3.5-0.8B: onboarding names it, image add-on asked on attach, message posted at once with progress inside it', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { encodePNG, shapes } = await import('./fixtures/images.js');
  const png = encodePNG(shapes(160, 100));
  const { ctx, page, errors } = await open({ pin: false }, 'mock=1&mockspeed=0.6');
  assert.match(await page.textContent('#onboard-title'), /^Chat with Qwen3\.5-0\.8B, entirely in your browser$/);
  assert.match(await page.textContent('#load-btn'), localDefault ? /^Load model \(812 MB\)$/ : /^Download & start \(812 MB\)$/);
  await page.screenshot({ path: join(shots, 'ui-default-onboard.png') });
  await page.click('#load-btn');
  await page.waitForFunction(() => /\d+%/.test(document.querySelector('#progress-label').textContent));
  assert.match(await page.textContent('#onboard-title'), /Qwen3\.5-0\.8B/);
  assert.match(await page.textContent('#model-chip'), /Loading Qwen3\.5-0\.8B/);
  if (localDefault) assert.match(await page.textContent('#progress-label'), /^Reading local file \d+%$/);
  await page.screenshot({ path: join(shots, 'ui-default-loading.png') });
  await page.waitForSelector('#empty:not([hidden])', { timeout: 30000 });
  assert.match(await page.textContent('#model-chip'), /^Qwen3\.5-0\.8B · \d+ threads? — change model$/);
  assert.equal(await page.evaluate(() => window.llmUI.engine.info.config.arch), 'qwen35');
  // capability-aware suggestions: images first; the calculator once tools are on
  assert.equal(await page.$eval('#suggestions button', (b) => b.firstChild.textContent), 'Describe an image');
  await page.click('#tools-toggle');
  await page.waitForFunction(() => [...document.querySelectorAll('#suggestions button')].some((b) => /23 × 47/.test(b.textContent)));
  // attach: the one-time add-on is offered right away (not downloaded silently on Enter). Its size is the projector
  // the app pairs with this model: a local one next to it in models/ (copied from this machine), else the catalog's.
  const proj = await page.evaluate(async () => {
    const m = await import('/web/models.js');
    const local = await m.fetchLocalModels() ?? [];
    const p = m.projectorFor(window.llmUI.source, local);
    return { size: p.size, local: local.some((x) => x.url === p.url), catalog: m.CATALOG.find((e) => e.file === 'Qwen3.5-0.8B-Q8_0.gguf').mmproj.size };
  });
  if (!proj.local) assert.equal(proj.size, proj.catalog, 'without a local projector the catalog one is offered');
  const projMB = `${Math.round(proj.size / 1e6)} MB`;
  await page.setInputFiles('#image-input', { name: 'shapes.png', mimeType: 'image/png', buffer: png });
  await page.waitForSelector(`#notice:not([hidden]) >> text=/one-time ${projMB} add-on \\(the vision projector\\)${proj.local ? ', copied from this machine' : '\\.'}/`);
  assert.equal(await page.getAttribute('#tools-toggle', 'aria-disabled'), 'true');
  assert.match(await page.getAttribute('#tools-toggle', 'title'), /aren't available in chats with images/);
  await page.screenshot({ path: join(shots, 'ui-default-addon-prompt.png') });
  await page.click('#notice button:has-text("Download")');
  await page.fill('#prompt', 'What is in this image?');
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.user .images img');
  assert.equal(await page.inputValue('#prompt'), '', 'posted right away');
  await page.waitForFunction((mb) => new RegExp(`Downloading the image add-on \\d+% of ${mb}|Loading the image add-on|Reading image`).test(document.querySelector('.msg.assistant .pending:not([hidden])')?.textContent || ''), projMB);
  await page.screenshot({ path: join(shots, 'ui-default-image-pending.png') });
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 30000 });
  assert.match(await lastAssistant(page).locator('.body').innerText(), /1 image/);
  // tools stay off for the rest of this chat; a new chat brings them back
  await page.click('#new-chat');
  await page.waitForFunction(() => !document.querySelector('#tools-toggle').hasAttribute('aria-disabled'));
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('bad images: refused on attach; one that fails later is left out, with "Remove image & retry"', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { encodePNG, shapes } = await import('./fixtures/images.js');
  const png = encodePNG(shapes(160, 100));
  const { ctx, page, errors } = await open({ pin: false }, 'mock=1&mockspeed=4');
  await loadMock(page);
  await page.setInputFiles('#image-input', { name: 'broken.png', mimeType: 'image/png', buffer: BROKEN_PNG });
  await page.waitForSelector('#notice:not([hidden]) >> text=/Couldn\'t read broken\\.png/');
  assert.equal(await page.locator('#attachments .thumb').count(), 0);
  await page.screenshot({ path: join(shots, 'ui-image-rejected.png') });
  // an image that passes the browser check but then fails to decode (simulated by skipping the check once)
  await page.evaluate(() => { window.__cib = window.createImageBitmap; window.createImageBitmap = async () => ({ close() {} }); });
  await page.setInputFiles('#image-input', [{ name: 'broken.png', mimeType: 'image/png', buffer: BROKEN_PNG }, { name: 'good.png', mimeType: 'image/png', buffer: png }]);
  await page.waitForSelector('#attachments .thumb >> nth=1');
  await page.evaluate(() => { window.createImageBitmap = window.__cib; });
  await page.click('#notice button:has-text("Download")');
  await page.fill('#prompt', 'What is this?');
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  assert.match(await page.textContent('.msg.assistant:last-child .notice.err'), /An image in this chat couldn't be read.*left out from now on/);
  assert.match(await page.textContent('.msg.user .img-bad'), /^broken\.png couldn't be read; it is left out$/);
  await page.screenshot({ path: join(shots, 'ui-image-broken.png') });
  await page.click('.msg.assistant:last-child button:has-text("Remove image & retry")');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  assert.equal(await page.locator('.msg.assistant:last-child .notice.err').count(), 0);
  assert.match(await lastAssistant(page).locator('.body').innerText(), /1 image/);
  assert.match(await page.textContent('.msg.user .img-removed'), /broken\.png removed/);
  // and the chat goes on
  await sendAndWait(page, 'Just say hello.');
  assert.equal(await page.locator('.msg.assistant:last-child .notice.err').count(), 0);
  assert.deepEqual(errors.filter((e) => !/could not be decoded/.test(e)), []);
  await ctx.close();
});

test('360 px: Send stays on screen with Thinking, Tools and Image (icon-only toggles); dropped non-model files get a notice', { timeout: 60000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({ pin: false, viewport: { width: 360, height: 700 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 }, 'mock=1&mockspeed=4');
  await loadMock(page);
  await page.click('#thinking');
  await page.click('#tools-toggle');
  assert.ok(await page.isVisible('#attach'));
  const r = await page.evaluate(() => {
    const box = (s) => document.querySelector(s).getBoundingClientRect();
    return { send: box('#send'), composer: box('#composer'), scroll: document.documentElement.scrollWidth, coarse: matchMedia('(pointer: coarse)').matches, toggle: box('#thinking').height };
  });
  assert.ok(r.send.right <= r.composer.right && r.send.left >= 0 && r.send.right <= 360, JSON.stringify(r.send));
  assert.ok(r.scroll <= 360, `no sideways scroll (${r.scroll})`);
  if (r.coarse) assert.ok(r.toggle >= 44 && r.send.height >= 44, `44 px touch targets (${r.toggle}, ${r.send.height})`);
  // the labels are hidden visually but still name the buttons
  assert.equal(await page.getByRole('button', { name: 'Thinking' }).count(), 1);
  assert.ok(await page.$eval('#thinking .lbl', (e) => e.getBoundingClientRect().width <= 1), 'label visually hidden');
  assert.equal(await page.evaluate(noOverflow), true);
  await page.screenshot({ path: join(shots, 'ui-mobile-360-composer.png') });
  await sendAndWait(page, 'What is 2 * 21?');
  assert.ok(await page.evaluate(() => document.querySelector('#send').getBoundingClientRect().right <= 360));
  // a PDF dropped mid-chat: a notice, not the model picker
  await dropFile(page, 'paper.pdf', 'application/pdf', '%PDF-1.4');
  await page.waitForSelector('#notice:not([hidden]) >> text=/paper\\.pdf isn\'t a model or an image/');
  assert.equal(await page.evaluate(() => document.querySelector('#picker').open), false);
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('GPU without a WebGPU adapter: clear error with "Use CPU instead"; Auto falling back to the CPU says so once', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  {
    const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4&mockgpu=none');
    await page.click('#open-settings');
    await page.selectOption('#backend', 'webgpu');
    await page.keyboard.press('Escape');
    assert.match(await page.textContent('#onboard-lead'), /on your GPU through WebGPU/);
    await page.click('#load-btn');
    await page.waitForSelector('#load-error:not([hidden])');
    assert.match(await page.textContent('#error-text'), /GPU \(WebGPU\) isn't available in this browser/);
    assert.match(await page.textContent('#error-raw'), /no WebGPU adapter/);
    assert.equal(await page.textContent('#retry-btn'), 'Try again', 'nothing to resume: the file is complete');
    assert.equal(await page.evaluate(() => document.activeElement.id), 'use-cpu-btn');
    await page.screenshot({ path: join(shots, 'ui-gpu-noadapter.png') });
    await page.click('#use-cpu-btn');
    await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
    assert.match(await page.textContent('#model-chip'), /threads? — change model$/);
    assert.equal((await page.evaluate(() => JSON.parse(localStorage.getItem('llmwasm.settings.v1')))).backend, 'wasm');
    assert.deepEqual(errors, []);
    await ctx.close();
  }
  {
    const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4&mockgpu=none');
    const webgpu = await page.evaluate(() => !!navigator.gpu);
    await loadMock(page);
    if (webgpu) {
      await page.waitForSelector('#notice:not([hidden]) >> text=/Running on the CPU: WebGPU isn\'t usable here \\(no WebGPU adapter\\)/');
      await page.screenshot({ path: join(shots, 'ui-gpu-auto-fallback.png') });
      await page.click('#notice button[aria-label="Dismiss notice"]');
      await page.reload();
      await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
      assert.equal(await page.isVisible('#notice'), false, 'only once');
    }
    assert.deepEqual(errors, []);
    await ctx.close();
  }
});

test('tools: step limit message (plural, Open Tools settings), Reasoning header, MCP errors in words', { timeout: 60000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4');
  await loadMock(page);
  await page.click('#tools-toggle');
  await page.click('#tools-config');
  await page.waitForSelector('#tools-dialog[open]');
  assert.equal(await page.textContent('label[for=tools-max-steps]'), 'Max tool rounds');
  assert.notEqual(await page.$eval('#tools-dialog .opt-name', (e) => getComputedStyle(e).fontFamily), await page.$eval('#tools-dialog .tool-name', (e) => getComputedStyle(e).fontFamily));
  await page.fill('#tools-max-steps', '1');
  await page.press('#tools-max-steps', 'Tab');
  // an MCP endpoint that isn't there: named by host, the 404 explained
  await page.fill('#tools-server-url', `${base}/nope/mcp`);
  await page.click('#tools-add-server button[type=submit]');
  await page.waitForSelector('.srv .badge.bad', { timeout: 15000 });
  assert.equal(await page.textContent('.srv-name'), new URL(base).host);
  assert.match(await page.textContent('.srv-error'), /Nothing found at this address \(HTTP 404\)\. Check the path/);
  await page.locator('.srv button[aria-label^="Remove server"]').click();
  await page.keyboard.press('Escape');
  await page.click('#thinking');
  await page.fill('#prompt', 'What is 2 + 2?');
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  assert.match(await page.textContent('.msg.assistant:last-child .notice'), /^Stopped after 1 tool round \(the limit\)\. Raise “Max tool rounds” in the Tools settings/);
  assert.equal(await page.textContent('.msg.assistant:last-child .reasoning summary'), 'Reasoning');
  await page.click('.msg.assistant:last-child button:has-text("Open Tools settings")');
  await page.waitForSelector('#tools-dialog[open]');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'tools-max-steps');
  await page.screenshot({ path: join(shots, 'ui-tools-max-rounds.png') });
  await page.keyboard.press('Escape');
  await page.evaluate(() => { const s = JSON.parse(localStorage.getItem('llmwasm.settings.v1')); s.tools.maxSteps = 4; localStorage.setItem('llmwasm.settings.v1', JSON.stringify(s)); });
  await page.reload();
  await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
  await page.click('#thinking');
  await sendAndWait(page, 'What is 17 * 23 + 4?');
  // the announcement has no markdown
  await page.waitForFunction(() => /^Qwen3-0\.6B: Here is what calculator returned: 395$/.test(document.querySelector('#live').textContent));
  assert.deepEqual(errors.filter((e) => !/Failed to load resource/.test(e)), []);
  await ctx.close();
});

// ------------------------------------------------------------------ model picker
const QWEN = join(root, 'models', 'Qwen3-0.6B-Q8_0.gguf');
const LLAMA_HEADER = Buffer.from(ggufBytes({ 'general.architecture': 'llama', 'general.name': 'Llama test' }));
const HF_SEARCH = [ // most downloaded first, like the real API
  { id: 'random/Qwen3-0.6B-GGUF', downloads: 900000, likes: 50, tags: ['gguf'], gguf: { architecture: 'qwen3', total: 751632384 } },
  { id: 'someone/Qwen3.8-27B-GGUF', downloads: 800000, likes: 900, tags: ['gguf'], gguf: { architecture: 'qwen38', total: 27320697856 } },
  { id: 'unsloth/Qwen3-1.7B-GGUF', downloads: 500000, likes: 40, tags: ['gguf'], gguf: { architecture: 'qwen3', total: 2031739904 } },
  { id: 'big/Qwen3-8B-GGUF', downloads: 400000, likes: 30, tags: ['gguf'], gguf: { architecture: 'qwen3', total: 8190735360 } },
  { id: 'mid/Qwen3-4B-GGUF', downloads: 300000, likes: 20, tags: ['gguf'], gguf: { architecture: 'qwen3', total: 4022468096 } },
  { id: 'Qwen/Qwen3-0.6B-GGUF', downloads: 123456, likes: 789, tags: ['gguf', 'qwen3'], gguf: { architecture: 'qwen3', total: 751632384 } },
  { id: 'meta-llama/Llama-Test-GGUF', downloads: 4567, likes: 12, tags: ['gguf'], gguf: { architecture: 'llama', total: 1235814400 } },
  { id: 'mystery/Some-GGUF', downloads: 100, likes: 1, tags: ['gguf'] }, // no gguf metadata: needs a header peek
];
const HF_TREES = {
  'random/Qwen3-0.6B-GGUF': [
    { type: 'file', path: 'Qwen3-0.6B-Q5_0.gguf', size: 420000000 },
    { type: 'file', path: 'Qwen3-0.6B-UD-IQ2_M.gguf', size: 256000000 },
    { type: 'file', path: 'mmproj-F16.gguf', size: 120000000 },
    { type: 'file', path: 'imatrix_unsloth.gguf', size: 3000000 },
    { type: 'file', path: 'BF16/Qwen3-0.6B-BF16-00001-of-00002.gguf', size: 600000000 },
  ],
  'unsloth/Qwen3-1.7B-GGUF': [
    { type: 'file', path: 'Qwen3-1.7B-Q8_0.gguf', size: 1834426016 },
    { type: 'file', path: 'Qwen3-1.7B-Q4_K_M.gguf', size: 1107409472 },
  ],
  'big/Qwen3-8B-GGUF': [{ type: 'file', path: 'Qwen3-8B-Q8_0.gguf', size: 8709518624 }],
  'mid/Qwen3-4B-GGUF': [{ type: 'file', path: 'Qwen3-4B-Q8_0.gguf', size: 4280405600 }],
  'Qwen/Qwen3-0.6B-GGUF': [
    { type: 'file', path: 'README.md', size: 6236 },
    { type: 'file', path: 'Qwen3-0.6B-Q8_0.gguf', size: 639446688, lfs: { size: 639446688 } },
    { type: 'file', path: 'Qwen3-0.6B-Q4_K_M.gguf', size: 396705472, lfs: { size: 396705472 } },
  ],
  'meta-llama/Llama-Test-GGUF': [{ type: 'file', path: 'Llama-Test-Q8_0.gguf', size: 1321082528 }],
  'mystery/Some-GGUF': [{ type: 'file', path: 'model-Q8_0.gguf', size: 1321082528 }],
};
const cors = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Link' };

/** Stub huggingface.co: search, tree and Range reads of resolve URLs (served from local files). */
async function stubHF(page, { offline = false, pages = [HF_SEARCH], trees = HF_TREES } = {}) {
  const hits = { search: 0, ranges: [], cursors: [], trees: [] };
  await page.route('https://huggingface.co/**', async (route) => {
    if (offline) return route.abort('internetdisconnected');
    const url = new URL(route.request().url());
    if (url.pathname === '/api/models') {
      hits.search++;
      hits.searchUrl ??= url.href;
      // cursor paging like the real API: Link: <…&cursor=N>; rel="next"
      const p = Number(url.searchParams.get('cursor') || 0);
      hits.cursors.push(p);
      const headers = { ...cors };
      if (p + 1 < pages.length) {
        const next = new URL(url);
        next.searchParams.set('cursor', String(p + 1));
        headers.Link = `<${next.href}>; rel="next"`;
      }
      return route.fulfill({ status: 200, contentType: 'application/json', headers, body: JSON.stringify(pages[p] || []) });
    }
    const tree = /^\/api\/models\/(.+)\/tree\/main$/.exec(url.pathname);
    if (tree) { hits.trees.push(tree[1]); return route.fulfill({ status: 200, contentType: 'application/json', headers: cors, body: JSON.stringify(trees[tree[1]] || []) }); }
    const m = /bytes=(\d+)-(\d+)/.exec(route.request().headers().range || '');
    if (/\/resolve\/main\//.test(url.pathname) && m) {
      hits.ranges.push(url.pathname.split('/').pop());
      const [start, end] = [Number(m[1]), Number(m[2])];
      let body, total;
      if (/Llama|mystery/.test(url.pathname)) { total = LLAMA_HEADER.length; body = LLAMA_HEADER.subarray(start, end + 1); } else {
        // the real file when it is in models/ (e.g. the Q4_K_M ones), else the Q8_0 0.6B header
        const local = join(root, 'models', url.pathname.split('/').pop()), file = existsSync(local) ? local : QWEN;
        total = statSync(file).size;
        body = Buffer.alloc(Math.min(end + 1, total) - start);
        const fd = openSync(file, 'r');
        try { readSync(fd, body, 0, body.length, start); } finally { closeSync(fd); }
      }
      return route.fulfill({ status: 206, headers: { ...cors, 'Content-Range': `bytes ${start}-${start + body.length - 1}/${total}`, 'Content-Type': 'application/octet-stream' }, body });
    }
    return route.fulfill({ status: 404, headers: cors, body: 'not stubbed' });
  });
  return hits;
}

test('GET /api/models lists models/*.gguf with COOP/COEP headers', async (t) => {
  if (skip) return t.skip(skip);
  const res = await fetch(`${base}/api/models`);
  assert.equal(res.status, 200);
  assert.match(res.headers.get('content-type'), /json/);
  assert.equal(res.headers.get('cross-origin-embedder-policy'), 'require-corp');
  const { models } = await res.json();
  assert.ok(Array.isArray(models));
  for (const m of models) {
    assert.match(m.name, /\.gguf$/i);
    assert.equal(m.url, '/models/' + m.name.split('/').map(encodeURIComponent).join('/'));
    assert.ok(m.size > 0);
  }
  if (localModel) assert.ok(models.some((m) => m.name === 'Qwen3-0.6B-Q8_0.gguf' && m.size === 639446688));
});

test('model picker: catalog, local models, HF search with header checks, cached list, local file', { timeout: 120000, skip: !localModel && 'needs models/Qwen3-0.6B-Q8_0.gguf for the stubbed HF header' }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4');
  const hits = await stubHF(page);
  await page.click('#choose-model');
  await page.waitForSelector('#picker[open]');
  // the lists fill in once the picker's refresh (models/ listing, OPFS cache) is done: the cached note is set last
  await page.waitForFunction(() => document.querySelector('#pk-start .start-card') && document.querySelector('#pk-cached-note').textContent);
  // "Start here" (the default, Qwen3.5-0.8B Q8_0), then the catalog grouped by family with a smaller-vs-better choice
  assert.match(await page.textContent('#pk-start'), /Start here — best for most devices.*Qwen3\.5-0\.8B.*Q8_0.*Images.*Tools.*Runs here/);
  assert.deepEqual(await page.$$eval('#pk-catalog .family-title', (h) => h.map((x) => x.textContent)), ['Qwen3.5 (text + images)', 'Qwen4 (large MoE, text + images, GPU)', 'Qwen3 (text)']);
  assert.equal(await page.locator('#pk-catalog .variant').count(), 7); // Qwen3 0.6B / 1.7B, Qwen3.5 0.8B in Q8_0 and Q4_K_M, Qwen4-35B-A3B
  assert.match(await page.textContent('#pk-catalog .family-row:has-text("Qwen3-0.6B")'), /Q8_0better quality.*639 MB · ~[\d.]+ GB RAM at [\d,]+ ctx · On this machine.*Q4_K_Msmaller, faster/);
  // the pinned Qwen3-0.6B is marked once (by file name), its quantization is in every button's name, no primary buttons in the list
  assert.equal(await page.locator('#picker .badge.current:has-text("Selected")').count(), 1);
  assert.equal(await page.locator('#pk-catalog button[aria-label="Load Qwen3-0.6B Q8_0"]').count(), 1);
  assert.equal(await page.locator('#pk-catalog .btn.primary').count(), 0);
  // 1.7B Q8_0 at Auto gets a shorter context: a tight fit, saying so
  const v17 = page.locator('#pk-catalog .family-row:has-text("Qwen3-1.7B") .variant').first();
  assert.match(await v17.textContent(), /Tight fit.*2,048 ctx \(capped to fit\).*Context capped at 2,048 tokens/);
  // local files that are catalog models aren't listed twice
  await page.waitForFunction(() => /recommended models? (is|are) listed above/.test(document.querySelector('#pk-local-note').textContent));
  assert.equal(await page.locator('#pk-local-list .model-row:has-text("Qwen3-0.6B-Q8_0")').count(), 0);
  // local files are header-checked
  // (a vision projector file, e.g. Qwen3.5's mmproj, is listed as such: it loads with its model when an image is attached)
  await page.waitForFunction(() => document.querySelectorAll('#pk-local-list .badge.ok, #pk-local-list .badge.warn, #pk-local-list .badge.bad, #pk-local-list .badge.vision').length === document.querySelectorAll('#pk-local-list .model-row').length);
  if (existsSync(join(root, 'models', 'Qwen3-0.6B-Q6_K.gguf'))) assert.match(await page.textContent('#pk-local-list'), /Qwen3-0\.6B-Q6_K.*Runs here.*models\/Qwen3-0\.6B-Q6_K\.gguf/);
  if (existsSync(join(root, 'models', 'Qwen3.5-4B-Q4_K_M.gguf'))) assert.match(await page.textContent('#pk-local-list .model-row:has-text("Qwen3.5-4B-Q4_K_M")'), /Tight fit.*more than the ~2 GB/);
  await page.screenshot({ path: join(shots, 'ui-picker-desktop-light.png') });
  // section links scroll the list, never the dialog; tabbing to the hidden file input doesn't blank the dialog
  await page.click('.pk-jump[data-jump="pk-other"]');
  assert.equal(await page.evaluate(() => document.querySelector('#picker').scrollTop), 0);
  assert.ok(await page.evaluate(() => {
    const t = document.querySelector('#pk-other').getBoundingClientRect().top, b = document.querySelector('#picker .sheet-body').getBoundingClientRect();
    return t >= b.top - 4 && t < b.top + b.height - 120;
  }), 'the section is scrolled into view');
  await page.focus('#pk-file');
  assert.equal(await page.evaluate(() => document.querySelector('#picker').scrollTop), 0);
  assert.ok(await page.isVisible('#picker-title'));
  await page.screenshot({ path: join(shots, 'ui-picker-file-focus.png') });
  await page.click('.pk-jump[data-jump="pk-rec"]');

  // Hugging Face search (stubbed): the official repo is boosted and opened; unsupported files are filtered out
  await page.click('#pk-search button[type=submit]');
  await page.waitForSelector('#pk-hf-results .repo');
  assert.equal(hits.search, 1);
  const q8 = page.locator('#pk-hf-results .model-row:has-text("Qwen3-0.6B-Q8_0")');
  await q8.locator('.badge.ok').waitFor();
  assert.equal(await q8.locator('button:has-text("Select")').isDisabled(), false);
  await page.locator('#pk-hf').scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(shots, 'ui-picker-search.png') });

  // select the HF Q8_0 file: the card shows size/RAM/source before downloading, then it loads
  await q8.locator('button:has-text("Select")').click();
  await page.waitForFunction(() => !document.querySelector('#picker').open);
  assert.match(await page.textContent('#load-btn'), /^Download & start \(639 MB\)$/);
  assert.match(await page.textContent('#ms-sub'), /639 MB · ~[\d.]+ GB RAM · Qwen\/Qwen3-0\.6B-GGUF/);
  await page.screenshot({ path: join(shots, 'ui-picker-selected.png') });
  await page.click('#load-btn');
  await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
  assert.match(await page.evaluate(() => window.llmUI.source.url), /huggingface\.co\/Qwen\/Qwen3-0\.6B-GGUF\/resolve\/main\/Qwen3-0\.6B-Q8_0\.gguf$/);

  // the chip opens the picker; the download now appears under "Downloaded in this browser", with delete
  await page.click('#model-chip');
  await page.waitForSelector('#pk-cached-list .model-row');
  assert.match(await page.textContent('#pk-cached-list'), /Qwen3-0\.6B-Q8_0.*In use.*639 MB.*Qwen\/Qwen3-0\.6B-GGUF.*used today/);
  page.once('dialog', (d) => d.accept());
  await page.click('#pk-cached-list button[aria-label^="Delete"]');
  await page.waitForFunction(() => !document.querySelector('#pk-cached-list .model-row'));

  // switching to a local model loads it right away
  const local = existsSync(join(root, 'models', 'Qwen3-0.6B-Q4_K_M.gguf')) ? '/models/Qwen3-0.6B-Q4_K_M.gguf' : null;
  if (local) {
    await page.locator('#pk-catalog button[aria-label="Load Qwen3-0.6B Q4_K_M"]').click();
    await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
    assert.equal(await page.evaluate(() => window.llmUI.source.url), local);
  } else {
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => !document.querySelector('#picker').open);
  }

  // local file: header check rejects other architectures; the picker shows the reason in view
  await page.click('#model-chip');
  const before = await page.evaluate(() => window.llmUI.source.url);
  await page.setInputFiles('#pk-file', { name: 'Llama-Q8_0.gguf', mimeType: 'application/octet-stream', buffer: LLAMA_HEADER });
  await page.waitForFunction(() => /llama architecture/.test(document.querySelector('#pk-file-result').textContent));
  assert.equal(await page.evaluate(() => window.llmUI.source.url), before);
  assert.equal(await page.evaluate(() => document.querySelector('#picker').scrollTop), 0);
  // Esc in the search box closes the picker and keeps the query
  await page.fill('#pk-q', 'Qwen3.5 GGUF');
  await page.press('#pk-q', 'Escape');
  await page.waitForFunction(() => !document.querySelector('#picker').open);
  assert.equal(await page.inputValue('#pk-q'), 'Qwen3.5 GGUF');
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('model picker degrades: no /api/models (static hosting), Hugging Face offline', { timeout: 60000 }, async (t) => {
  if (skip) return t.skip(skip);
  const ctx = await browser.newContext({ viewport: { width: 375, height: 760 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 });
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.route('**/api/models', (r) => r.fulfill({ status: 404, body: 'not found' }));
  await stubHF(page, { offline: true });
  await page.goto(`${base}/?mock=1&mockspeed=4`);
  await page.waitForSelector('body[data-ready="1"]');
  assert.match(await page.textContent('#load-btn'), /^Download & start \(812 MB\)$/);
  assert.match(await page.textContent('#onboard-title'), /Chat with Qwen3\.5-0\.8B/);
  await page.click('#choose-model');
  await page.waitForFunction(() => /Not available here/.test(document.querySelector('#pk-local-note').textContent));
  assert.match(await page.textContent('#pk-catalog'), /639 MB download/);
  // the default is recognised by its file name even without the models/ listing
  assert.match(await page.textContent('#pk-start'), /Selected/);
  await page.click('#pk-search button[type=submit]');
  await page.waitForFunction(() => /Couldn't reach Hugging Face/.test(document.querySelector('#pk-hf-status').textContent));
  assert.equal(await page.evaluate(noOverflow), true);
  await page.screenshot({ path: join(shots, 'ui-picker-mobile-offline.png') });
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('model picker screenshots: dark desktop, mobile search', { timeout: 90000, skip: !localModel && 'needs the local model' }, async (t) => {
  if (skip) return t.skip(skip);
  for (const [opts, name] of [[{ colorScheme: 'dark' }, 'ui-picker-desktop-dark.png'], [{ viewport: { width: 375, height: 760 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 }, 'ui-picker-mobile.png']]) {
    const { ctx, page } = await open(opts, 'mock=1&mockspeed=4');
    await stubHF(page);
    await page.click('#choose-model');
    // recognised catalog models are listed under Recommended, so "other local" may hold only projectors or nothing:
    // wait until the lists are filled in and every other local file has its header-check verdict
    await page.waitForFunction(() => document.querySelector('#pk-cached-note').textContent
      && [...document.querySelectorAll('#pk-local-list .model-row')].every((r) => r.querySelector('.badge.ok, .badge.warn, .badge.bad, .badge.vision')));
    await page.click('#pk-search button[type=submit]');
    await page.locator('#pk-hf-results .model-row:has-text("Qwen3-0.6B-Q8_0") .badge.ok').waitFor();
    if (name.includes('mobile')) {
      await page.locator('#pk-hf').scrollIntoViewIfNeeded();
      assert.equal(await page.evaluate(noOverflow), true);
    }
    await page.screenshot({ path: join(shots, name) });
    await ctx.close();
  }
});

test('HF search filters: metadata pre-filter, supported-only and fits-in-memory toggles, trusted first, reasons', { timeout: 240000, skip: !localModel && 'needs the local model for the stubbed header' }, async (t) => {
  if (skip) return t.skip(skip);
  // everything is stubbed (search, trees, Range reads): the outcome is fixed, only the time to get there varies - the
  // header checks run one at a time through page.route, slow under full-suite load (it hit Playwright's 30 s default)
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4');
  page.setDefaultTimeout(120000);
  await page.evaluate(() => localStorage.removeItem('llmwasm.compat.v1'));
  const hits = await stubHF(page);
  await page.click('#choose-model');
  await page.click('#pk-search button[type=submit]');
  await page.waitForSelector('#pk-hf-results .repo');
  assert.match(hits.searchUrl, /expand(%5B%5D|\[\])=gguf/);
  const ids = () => page.$$eval('#pk-hf-results .repo-id', (e) => e.map((x) => x.textContent));
  // official repo first despite fewer downloads; repos without runnable files hidden, and a repo
  // without architecture metadata only after a file header confirms it (here: it's llama)
  assert.deepEqual(await ids(), ['Qwen/Qwen3-0.6B-GGUF', 'unsloth/Qwen3-1.7B-GGUF']);
  await page.waitForFunction(() => /Show 6 unsupported/.test(document.querySelector('#pk-hf-status').textContent));
  assert.match(await page.textContent('#pk-hf-status'), /2 compatible repositories \(official and trusted publishers first\)\./);
  // near misses (qwen3, but only 4-bit files / too large) are grouped separately
  const near = await page.textContent('#pk-hf-near summary');
  assert.match(near, /3 Qwen3 repositories in formats not supported yet.*other quantizations/);
  await page.click('#pk-hf-near summary');
  const nearText = await page.textContent('#pk-hf-near');
  assert.match(nearText, /random\/Qwen3-0\.6B-GGUF.*Only IQ2_M, Q5_0, BF16 files \(this engine runs Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, IQ4_XS \/ IQ4_NL, Q3_K and Q2_K files\)/);
  assert.match(nearText, /big\/Qwen3-8B-GGUF.*Too large: 8\.2B parameters/);
  assert.match(nearText, /mid\/Qwen3-4B-GGUF.*more than the ~2 GB memory budget/);
  // the opened repo lists its Q4_K_M and Q8_0 files, both header-checked
  const qwen = page.locator('#pk-hf-results .repo:has-text("Qwen/Qwen3-0.6B-GGUF")');
  await page.waitForFunction(() => document.querySelectorAll('.repo:has(.badge.current) .model-row .badge.ok').length >= 2);
  assert.equal(await qwen.locator('.model-row').count(), 2);
  assert.match(await qwen.textContent(), /Official.*2 compatible files · 397 MB – 639 MB/);
  // only plausible candidates (supported quantizations) were Range-read
  assert.deepEqual([...new Set(hits.ranges)].sort(), ['Qwen3-0.6B-Q4_K_M.gguf', 'Qwen3-0.6B-Q8_0.gguf', 'model-Q8_0.gguf']);
  // "Show N unsupported" reveals everything with reasons
  await page.click('#pk-hf-status button:has-text("unsupported")');
  assert.equal(await page.isChecked('#pk-f-supported'), false);
  const all = await page.textContent('#pk-hf-results');
  assert.match(all, /random\/Qwen3-0\.6B-GGUFCommunity/, 'other publishers are tagged Community');
  assert.match(all, /someone\/Qwen3\.8-27B-GGUF.*qwen38 architecture isn't supported/);
  assert.match(all, /big\/Qwen3-8B-GGUF.*Too large: 8\.2B parameters/);
  assert.match(all, /random\/Qwen3-0\.6B-GGUF.*Only IQ2_M, Q5_0, BF16 files/);
  assert.match(all, /mystery\/Some-GGUF.*llama architecture/);
  assert.equal(await page.isVisible('#pk-hf-near'), false, 'one list when the filter is off');
  await page.click('.repo-btn:has-text("random/Qwen3-0.6B-GGUF")');
  const files = await page.textContent('.repo:has-text("random/Qwen3-0.6B-GGUF") .files');
  for (const re of [/Q5_0 isn't supported yet/, /IQ2_M: IQ1 \/ IQ2 \/ IQ3 codebook quants aren't supported yet/, /Vision projector \(image input\)/, /Importance-matrix/, /BF16 isn't supported yet/]) assert.match(files, re);
  await page.locator('#pk-hf').scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(shots, 'ui-picker-search-all.png') });
  // fits-in-memory filter
  await page.check('#pk-f-supported');
  await page.uncheck('#pk-f-fits');
  assert.match(await page.textContent('#pk-hf-results'), /mid\/Qwen3-4B-GGUF.*1 compatible file · 4\.28 GB/);
  assert.deepEqual(errors, []);
  await ctx.close();
});

const local17 = existsSync(join(root, 'models', 'Qwen3-1.7B-Q8_0.gguf'));
test('context length is per model; a saved ctx that can\'t fit is snapped to one that does, with a lasting notice', { timeout: 90000, skip: !(localModel && local17) && 'needs models/Qwen3-0.6B-Q8_0.gguf and models/Qwen3-1.7B-Q8_0.gguf' }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4');
  const k06 = new URL('/models/Qwen3-0.6B-Q8_0.gguf', base).href, k17 = new URL('/models/Qwen3-1.7B-Q8_0.gguf', base).href;
  // old global setting (ctx 32768) is migrated to Auto; 0.6B is saved at 16384 and 1.7B at 32768 (the reported bug)
  await page.evaluate(([a, b, pin]) => {
    localStorage.setItem('llmwasm.settings.v1', JSON.stringify({ ...pin, ctx: '32768', ctxByModel: { [a]: '16384', [b]: '32768' } }));
  }, [k06, k17, PIN_06B]);
  await page.reload();
  await page.waitForSelector('body[data-ready="1"]');
  await loadMock(page);
  assert.equal(await page.evaluate(() => window.llmUI.engine.info.ctx), 16384);
  assert.equal(await page.isVisible('#notice'), false);

  // settings for 0.6B: 16K allowed but high memory; 32K needs ~4.4 GB and is disabled
  await page.click('#open-settings');
  assert.match(await page.textContent('#ctx-label'), /Qwen3-0\.6B/);
  assert.equal(await page.inputValue('#ctx'), '16384');
  const opts06 = await page.$$eval('#ctx option', (o) => o.map((x) => [x.value, x.textContent, x.disabled]));
  assert.match(opts06.find((o) => o[0] === '16384')[1], /16,384 tokens · [\d.]+ GB · high memory/);
  assert.equal(opts06.find((o) => o[0] === '16384')[2], false);
  assert.equal(opts06.find((o) => o[0] === '32768')[2], true);
  assert.equal(opts06.find((o) => o[0] === '4096')[1].includes('high'), false);
  await page.keyboard.press('Escape');

  // switch to 1.7B: its saved 32,768 can't fit, so it becomes 16,384 (the largest that does); the notice stays
  await page.click('#model-chip');
  await page.locator('#pk-catalog button[aria-label="Load Qwen3-1.7B Q8_0"]').click();
  await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
  await page.waitForSelector('#notice:not([hidden])');
  assert.equal(await page.evaluate(() => window.llmUI.engine.info.ctx), 16384);
  assert.match(await page.textContent('#notice'), /Your saved context \(32,768 tokens\) doesn't fit in memory for Qwen3-1\.7B, so it was changed to 16,384 tokens\./);
  await page.screenshot({ path: join(shots, 'ui-ctx-clamped-notice.png') });
  await page.waitForTimeout(400);
  assert.equal(await page.isVisible('#notice'), true, 'no auto-hide');

  // "Change in Settings": the context select shows the snapped value, never a misleading Auto
  await page.click('#notice button:has-text("Change in Settings")');
  await page.waitForSelector('#settings[open]');
  assert.match(await page.textContent('#ctx-label'), /Qwen3-1\.7B/);
  const opts17 = await page.$$eval('#ctx option', (o) => o.map((x) => [x.value, x.textContent, x.disabled]));
  assert.equal(opts17.find((o) => o[0] === '32768')[2], true);
  assert.match(opts17.find((o) => o[0] === '32768')[1], /too large for browser memory/);
  assert.match(opts17.find((o) => o[0] === '16384')[1], /high memory/);
  assert.equal(opts17.find((o) => o[0] === '16384')[2], false);
  assert.equal(await page.inputValue('#ctx'), '16384');
  assert.match(opts17[0][1], /^Auto \([\d,]+ tokens · [\d.]+ GB\)$/);
  await page.screenshot({ path: join(shots, 'ui-ctx-settings-1.7b.png') });
  await page.selectOption('#ctx', 'auto');
  const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('llmwasm.settings.v1')));
  assert.equal(saved.ctxByModel[k17], undefined);
  assert.equal(saved.ctxByModel[k06], '16384', '0.6B keeps its own value');
  assert.deepEqual(errors, []);
  await ctx.close();
});

// ------------------------------------------------------------------ paged HF search
const filler = (n, p) => Array.from({ length: n }, (_, i) => ({
  id: `crowd${p}/Qwen3.5-${i}-GGUF`, downloads: 1e6 - p * 1000 - i, likes: 1, tags: ['gguf'],
  gguf: { architecture: ['qwen38', 'qwen4exp', 'qwen35moe', 'qwen3vl', 'qwen2', 'clip'][i % 6], total: 9e9 },
}));
const PAGED = [
  filler(100, 0),
  [...filler(98, 1),
    { id: 'Qwen/Qwen3-Embedding-0.6B-GGUF', downloads: 5000, likes: 3, tags: ['gguf', 'qwen3'], pipeline_tag: 'feature-extraction', gguf: { architecture: 'qwen3', total: 595776512 } },
    { id: 'quant/Qwen3-1.7B-Q4-only-GGUF', downloads: 4000, likes: 2, tags: ['gguf'], gguf: { architecture: 'qwen3', total: 2031739904 } }],
  [...filler(60, 2), { id: 'Qwen/Qwen3-0.6B-GGUF', downloads: 100, likes: 789, tags: ['gguf'], gguf: { architecture: 'qwen3', total: 751632384 } }],
];
const PAGED_TREES = {
  ...HF_TREES,
  'Qwen/Qwen3-Embedding-0.6B-GGUF': [{ type: 'file', path: 'Qwen3-Embedding-0.6B-Q8_0.gguf', size: 639150592 }],
  'quant/Qwen3-1.7B-Q4-only-GGUF': [{ type: 'file', path: 'Qwen3-1.7B-UD-IQ2_XXS.gguf', size: 607409472 }],
};

test('HF search pages through results (Link cursor) to find compatible repos; embeddings excluded; near misses grouped', { timeout: 90000, skip: !localModel && 'needs the local model for the stubbed header' }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4');
  await page.evaluate(() => localStorage.removeItem('llmwasm.compat.v1'));
  const hits = await stubHF(page, { pages: PAGED, trees: PAGED_TREES });
  await page.click('#choose-model');
  await page.fill('#pk-q', 'qwen');
  await page.click('#pk-search button[type=submit]');
  await page.waitForFunction(() => /^1 compatible repository/.test(document.querySelector('#pk-hf-status').textContent));
  assert.deepEqual(hits.cursors, [0, 1, 2], 'followed the Link: rel="next" cursor');
  assert.match(hits.searchUrl, /limit=100/);
  // only qwen3 chat candidates had their file lists fetched
  assert.deepEqual(hits.trees.sort(), ['Qwen/Qwen3-0.6B-GGUF', 'quant/Qwen3-1.7B-Q4-only-GGUF']);
  assert.deepEqual(await page.$$eval('#pk-hf-results .repo-id', (e) => e.map((x) => x.textContent)), ['Qwen/Qwen3-0.6B-GGUF']);
  await page.locator('#pk-hf-results .model-row:has-text("Qwen3-0.6B-Q8_0") .badge.ok').waitFor();
  assert.match(await page.textContent('#pk-hf-near summary'), /1 Qwen3 repository in formats not supported yet/);
  await page.locator('#pk-hf').scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(shots, 'ui-picker-paged.png') });
  // the embedding model is listed as unsupported with its reason, never startable
  await page.click('#pk-hf-status button:has-text("unsupported")');
  const emb = page.locator('#pk-hf-results .repo:has-text("Qwen/Qwen3-Embedding-0.6B-GGUF")');
  assert.match(await emb.textContent(), /Embedding \/ reranker model — not a chat model/);
  assert.equal(await emb.locator('.repo-btn').isDisabled(), true);
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('HF search: empty state with suggestions; a new query cancels the running scan', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4');
  const hits = await stubHF(page, { pages: [filler(100, 0), filler(100, 1), filler(40, 2)] });
  await page.click('#choose-model');
  await page.fill('#pk-q', 'qwen');
  await page.click('#pk-search button[type=submit]');
  await page.waitForSelector('#pk-hf-results .empty-search');
  assert.match(await page.textContent('#pk-hf-results .empty-search'), /No compatible models found.*newer architectures.*Qwen3 and Qwen3\.5/);
  assert.match(await page.textContent('#pk-hf-status'), /^No compatible repositories\..*Show 240 unsupported/);
  const sugg = await page.$$eval('.empty-search button', (b) => b.map((x) => x.textContent));
  assert.deepEqual(sugg, ['Qwen3-0.6B', 'Qwen3-1.7B', 'Qwen3.5-0.8B']);
  await page.locator('#pk-hf').scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(shots, 'ui-picker-empty.png') });
  const before = hits.search;
  await page.click('.empty-search button:has-text("Qwen3-1.7B")');
  assert.equal(await page.inputValue('#pk-q'), 'Qwen3-1.7B');
  await page.waitForFunction((n) => !/Scanning/.test(document.querySelector('#pk-hf-status').textContent), before);
  assert.ok(hits.search > before);
  assert.deepEqual(errors, []);
  await ctx.close();
});

// ------------------------------------------------------------------ tools (M3.5)
const loadedScripts = (page) => page.evaluate(() => performance.getEntriesByType('resource').map((e) => new URL(e.name).pathname));

test('tools: lazy-loaded, streaming tool-call card, result, stats, stop, persisted settings', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4&mocktps=30');
  await loadMock(page);
  const before = await loadedScripts(page);
  for (const m of ['/web/tools-ui.js', '/src/js/agent.js', '/src/js/tools/builtin.js', '/src/js/mcp.js']) assert.ok(!before.includes(m), `${m} not loaded before tools are used`);
  await page.click('#tools-toggle');
  assert.equal(await page.getAttribute('#tools-toggle', 'aria-pressed'), 'true');
  await page.waitForFunction(() => document.querySelector('#tools-count').textContent === '3');
  await page.waitForFunction(() => performance.getEntriesByType('resource').some((e) => e.name.endsWith('/src/js/mcp.js')));
  const after = await loadedScripts(page);
  for (const m of ['/web/tools-ui.js', '/src/js/tools/builtin.js', '/src/js/mcp.js']) assert.ok(after.includes(m), `${m} loaded lazily`);

  // a calculator call: the card streams its arguments, then shows the result; the answer follows
  await page.fill('#prompt', 'What is 17 * 23 + 4?');
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant:last-child .tool-card.running');
  await page.waitForFunction(() => /17 \* 23/.test(document.querySelector('.msg.assistant:last-child .tc-args')?.textContent || ''));
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  const card = page.locator('.msg.assistant:last-child .tool-card');
  assert.match(await card.getAttribute('class'), /\bok\b/);
  assert.match(await card.locator('summary').textContent(), /calculator\(expression: "17 \* 23 \+ 4"\)\d+ ms/);
  assert.equal(await card.locator('.tc-result').textContent(), '395');
  assert.match(await page.textContent('.msg.assistant:last-child .body'), /calculator returned: 395$/);
  assert.match(await page.textContent('.msg.assistant:last-child .msg-stats'), /tokens · [\d.]+ tok\/s · 2 steps · 1 tool call \(\d+ ms\)/);
  assert.match(await page.getAttribute('.msg.assistant:last-child .msg-stats', 'title'), /Agent: 2 steps, 1 tool call/);
  const agentMsgs = await page.evaluate(() => window.llmUI.chat.at(-1).agentMessages.map((m) => m.role));
  assert.deepEqual(agentMsgs, ['assistant', 'tool', 'assistant']);
  await card.locator('summary').click();
  assert.equal(await card.evaluate((d) => d.open), true);

  // thinking + tools: reasoning goes to the Reasoning block, not the answer
  await page.click('#thinking');
  await page.fill('#prompt', 'What time is it in Tokyo?');
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  assert.match(await page.textContent('.msg.assistant:last-child .think'), /current_time tool/);
  assert.match(await page.textContent('.msg.assistant:last-child .tc-args'), /Asia\/Tokyo/);
  await page.click('#thinking');
  await page.screenshot({ path: join(shots, 'ui-tools-desktop-light.png') });

  // Stop aborts the agent run mid tool call
  await page.fill('#prompt', 'What is 123 * 456?');
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant:last-child .tool-card.running');
  await page.keyboard.press('Escape');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 10000 });
  assert.match(await page.textContent('.msg.assistant:last-child .msg-stats'), /stopped/);
  assert.equal(await page.locator('.msg.assistant:last-child .tool-card.running').count(), 0, 'no spinner left running');

  // panel: options persist
  await page.click('#tools-config');
  await page.waitForSelector('#tools-dialog[open]');
  await page.locator('#tools-builtin label:has-text("fetch_page_text") input').check();
  await page.uncheck('#tools-constrained');
  await page.fill('#tools-max-steps', '6');
  await page.press('#tools-max-steps', 'Tab');
  await page.reload();
  await page.waitForSelector('body[data-ready="1"]');
  const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('llmwasm.settings.v1')).tools);
  assert.deepEqual([saved.enabled, saved.builtin.fetch_page_text, saved.constrained, saved.maxSteps], [true, true, false, 6]);
  assert.equal(await page.getAttribute('#tools-toggle', 'aria-pressed'), 'true');
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('tools: MCP server (Streamable HTTP) — connect, list tools, call through the agent, errors, remove', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  const mcp = await startMcpTestServer({ port: 0 });
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4');
  try {
    await loadMock(page);
    await page.click('#tools-toggle');
    await page.click('#tools-config');
    await page.fill('#tools-server-url', mcp.url);
    await page.click('#tools-add-server button[type=submit]');
    await page.waitForSelector('.srv .badge.ok', { timeout: 15000 });
    const srv = page.locator('.srv').first();
    assert.match(await srv.locator('.srv-name').textContent(), /\S/);
    const names = await srv.locator('.srv-tools .tool-name').allTextContents();
    assert.deepEqual(names, ['get_weather', 'add', 'lookup_order']); // all pages of tools/list
    // a dead server shows an error with the CORS hint
    await page.fill('#tools-server-url', 'http://127.0.0.1:1/mcp');
    await page.click('#tools-add-server button[type=submit]');
    await page.waitForSelector('.srv .badge.bad', { timeout: 20000 });
    assert.match(await page.textContent('.srv-error'), /CORS/);
    await page.evaluate(() => { const b = document.querySelector('#tools-dialog .sheet-body'); b.scrollTop = b.scrollHeight; });
    await page.screenshot({ path: join(shots, 'ui-tools-panel.png') });
    await page.locator('.srv:has-text("127.0.0.1:1/") button[aria-label^="Remove server"]').click();
    assert.equal(await page.locator('.srv').count(), 1);
    // disabling a server tool removes it from the count
    await page.locator('.srv-tools label:has-text("add") input').uncheck();
    await page.waitForFunction(() => document.querySelector('#tools-count').textContent === '5');
    await page.keyboard.press('Escape');

    await page.fill('#prompt', 'What is the weather in Tokyo?');
    await page.press('#prompt', 'Enter');
    await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
    const card = page.locator('.msg.assistant:last-child .tool-card');
    assert.match(await card.locator('.tc-name').textContent(), /^get_weather$/);
    assert.match(await card.locator('.tc-result').textContent(), /"temp_c": 22/);
    assert.ok(mcp.log.some(([m]) => m === 'tools/call'), 'the call reached the MCP server');
    // a tool error from the server is shown on the card
    await page.fill('#prompt', 'What is the weather in Atlantis?');
    await page.press('#prompt', 'Enter');
    await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
    const bad = page.locator('.msg.assistant:last-child .tool-card');
    assert.match(await bad.getAttribute('class'), /\berr\b/);
    assert.match(await bad.locator('.tc-result').textContent(), /No weather data for "Atlantis"/);
    assert.match(await page.textContent('.msg.assistant:last-child .body'), /get_weather tool failed/);
    assert.deepEqual(errors.filter((e) => !/Failed to load resource/.test(e)), []); // the dead server's refused request
  } finally { await ctx.close(); mcp.close(); }
});

test('tools: mobile layout', { timeout: 60000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page } = await open({ viewport: { width: 375, height: 760 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 }, 'mock=1&mockspeed=4');
  await loadMock(page);
  await page.click('#tools-toggle');
  await page.fill('#prompt', 'What is 17 * 23 + 4?');
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  await page.click('.msg.assistant:last-child .tool-card summary');
  assert.equal(await page.evaluate(noOverflow), true);
  await page.screenshot({ path: join(shots, 'ui-tools-mobile.png') });
  await page.click('#tools-config');
  await page.screenshot({ path: join(shots, 'ui-tools-panel-mobile.png') });
  await ctx.close();
});

test('Qwen3.5 (mockarch=qwen35): XML tool-call card; Continue uses the Qwen3.5 template', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4&mocktps=30&mockarch=qwen35');
  await loadMock(page);
  assert.equal(await page.evaluate(() => window.llmUI.engine.info.config.arch), 'qwen35');
  // a tool call streamed in the XML format: the card shows the name and `key: value` arguments while it streams
  await page.click('#tools-toggle');
  await page.waitForFunction(() => document.querySelector('#tools-count').textContent === '3');
  await page.fill('#prompt', 'What is 17 * 23 + 4?');
  await page.press('#prompt', 'Enter');
  await page.waitForFunction(() => /^expression: 17 \* 23/.test(document.querySelector('.msg.assistant:last-child .tool-card.running .tc-args')?.textContent || ''));
  assert.equal(await page.textContent('.msg.assistant:last-child .tc-name'), 'calculator');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  assert.equal(await page.textContent('.msg.assistant:last-child .tc-result'), '395');
  await page.click('#tools-toggle');

  // Continue (thinking on): the raw prompt is the Qwen3.5 template (its generation prompt opens <think>) + the partial answer
  await page.evaluate(() => {
    const e = window.llmUI.engine, gen = e.generate;
    window.__inputs = [];
    e.generate = (input, opts) => { window.__inputs.push({ input, raw: !!opts?.raw }); return gen(input, opts); };
  });
  await page.click('#thinking');
  await page.fill('#prompt', 'Tell me about markdown');
  await page.press('#prompt', 'Enter');
  await page.waitForFunction(() => document.querySelector('.msg.assistant:last-child .body')?.textContent.length > 20);
  await page.keyboard.press('Escape');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])');
  const partial = await page.evaluate(() => window.llmUI.chat.at(-1).raw);
  await page.click('.msg.assistant:last-child .continue');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])');
  const last = await page.evaluate(() => window.__inputs.at(-1));
  assert.equal(last.raw, true);
  assert.ok(last.input.endsWith(partial), 'the partial answer follows the prompt');
  const prompt = last.input.slice(0, last.input.length - partial.length);
  assert.ok(prompt.endsWith('<|im_start|>user\nTell me about markdown<|im_end|>\n<|im_start|>assistant\n<think>\n'), JSON.stringify(prompt.slice(-120)));
  await page.click('#thinking');
  assert.deepEqual(errors, []);
  await ctx.close();
});

test('images (Qwen3.5 mock): attach, paste, remove, projector prompt, thumbnails, encode status, stats', { timeout: 90000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { encodePNG, shapes } = await import('./fixtures/images.js');
  const png = encodePNG(shapes(160, 100));
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=1&mockarch=qwen35');
  await loadMock(page);
  assert.ok(await page.isVisible('#attach'), 'Image button visible for a Qwen3.5 model');
  // attach two images (file input), remove one
  await page.setInputFiles('#image-input', [{ name: 'shapes.png', mimeType: 'image/png', buffer: png }, { name: 'second.png', mimeType: 'image/png', buffer: png }]);
  await page.waitForSelector('#attachments:not([hidden]) .thumb >> nth=1');
  assert.deepEqual(await page.$$eval('.thumb-x', (b) => b.map((x) => [x.getAttribute('aria-label'), x.getBoundingClientRect().width])), [['Remove image 1 of 2', 32], ['Remove image 2 of 2', 32]]);
  // this model (pinned Qwen3-0.6B, pretending to be Qwen3.5) has no known projector: the user is asked for the mmproj file right away
  await page.waitForSelector('#notice:not([hidden]) >> text=Choose projector file');
  // tools are off for chats with images (instead of being skipped silently)
  assert.equal(await page.getAttribute('#tools-toggle', 'aria-disabled'), 'true');
  await page.click('.thumb >> nth=1 >> .thumb-x');
  assert.equal(await page.locator('#attachments .thumb').count(), 1);
  // paste an image from the clipboard (DataTransfer with a File)
  await page.evaluate(async (b64) => {
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const dt = new DataTransfer();
    dt.items.add(new File([bytes], 'pasted.png', { type: 'image/png' }));
    document.getElementById('prompt').dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true }));
  }, png.toString('base64'));
  await page.waitForSelector('#attachments .thumb >> nth=1');
  await page.setInputFiles('#mmproj-input', { name: 'mmproj-Qwen3.5-0.8B-Q8_0.gguf', mimeType: 'application/octet-stream', buffer: Buffer.alloc(4096) });
  await page.fill('#prompt', 'What is in these images?');
  await page.press('#prompt', 'Enter');
  // the message is posted at once; the slow steps show inside the pending reply, with a bar
  await page.waitForSelector('.msg.user .images');
  await page.waitForFunction(() => /Reading image \d of 2…|image add-on/.test(document.querySelector('.msg.assistant:last-child .pending:not([hidden]) .pending-text')?.textContent || ''), null, { timeout: 10000 });
  await page.screenshot({ path: join(shots, 'ui-images-pending.png') });
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  assert.equal(await page.isHidden('.msg.assistant:last-child .pending'), true);
  assert.equal(await page.locator('.msg.user').last().locator('.images img').count(), 2);
  // thumbnails are capped; a click shows the image larger
  assert.ok((await page.locator('.msg.user .images img').first().boundingBox()).height <= 120);
  await page.click('.msg.user .img-btn >> nth=0');
  await page.waitForSelector('#lightbox[open]');
  await page.keyboard.press('Escape');
  assert.match(await lastAssistant(page).locator('.body').innerText(), /2 images/);
  assert.match(await lastAssistant(page).locator('.msg-stats').innerText(), /2 images/);
  assert.match(await lastAssistant(page).locator('.msg-stats').getAttribute('title'), /Images: 2 \(512 tokens\), encoded in/);
  assert.ok(await page.isHidden('#attachments'));
  await page.screenshot({ path: join(shots, 'ui-images.png') });
  // a follow-up text message reuses the loaded projector (no prompt) and the images (no new encode)
  await sendAndWait(page, 'And what colors are there?');
  assert.match(await lastAssistant(page).locator('.msg-stats').getAttribute('title'), /Images: 2.*from cache/);
  // a dropped image while a non-Qwen3.5 model is loaded is refused with a notice
  const page2 = (await open({}, 'mock=1&mockspeed=4')).page;
  await loadMock(page2);
  assert.ok(await page2.isHidden('#attach'));
  await page2.setInputFiles('#image-input', { name: 'x.png', mimeType: 'image/png', buffer: png });
  await page2.waitForSelector('#notice:not([hidden]) >> text=doesn\'t take images');
  assert.deepEqual(errors, []);
  await ctx.close();
});
test('run_js sandbox in the page (COOP/COEP): results, limits, escape attempts fail', { timeout: 120000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page, errors } = await open({}, 'mock=1&mockspeed=4');
  // requests that reached the network (Playwright also reports attempts that the sandbox's CSP blocked: failure 'csp')
  const requests = [];
  ctx.on('requestfinished', (r) => requests.push(r.url()));
  ctx.on('requestfailed', (r) => { if (r.failure()?.errorText !== 'csp') requests.push(r.url()); });
  const r = await page.evaluate(async (base) => {
    const { runSandboxed } = await import('/src/js/tools/run-js.js');
    const run = (code, o) => runSandboxed(code, o);
    const out = { coi: crossOriginIsolated };
    out.basic = await run('const a = [5, 3, 9]; console.log("sorted"); a.sort((x, y) => x - y)');
    out.await = await run('const x = await Promise.resolve(41); x + 1');
    out.syntax = await run('foo(');
    out.runtime = await run('const a = 1;\nnull.x');
    // what the code can see
    out.env = await run(`JSON.stringify({ origin: self.origin, coi: self.crossOriginIsolated, sab: typeof SharedArrayBuffer,
      fetch: typeof fetch, xhr: typeof XMLHttpRequest, ws: typeof WebSocket, es: typeof EventSource, imp: typeof importScripts,
      idb: typeof indexedDB, caches: typeof caches, storage: typeof navigator.storage, worker: typeof Worker, post: typeof postMessage,
      parent: typeof parent, top: typeof top, opener: typeof opener, doc: typeof document, ls: typeof localStorage, wasm: typeof WebAssembly,
      found: (() => { for (let o = self; o; o = Object.getPrototypeOf(o)) for (const k of ['fetch', 'postMessage', 'importScripts', 'XMLHttpRequest'])
        if (typeof Object.getOwnPropertyDescriptor(o, k)?.value === 'function') return k; return 'none'; })() })`);
    // network: every route must fail (and no request may leave, checked below)
    out.net = await run(`const u = '${base}/run-js-escape-';
      const tries = [];
      const t = async (name, f) => { try { await f(); tries.push(name + ':ok'); } catch (e) { tries.push(name + ':blocked'); } };
      await t('fetch', () => fetch(u + 'fetch'));
      await t('import', () => import(u + 'import.js'));
      await t('importScripts', () => importScripts(u + 'is.js'));
      await t('xhr', () => { const x = new XMLHttpRequest(); x.open('GET', u + 'xhr'); x.send(); });
      await t('ws', () => new WebSocket('ws://localhost:1/run-js-escape-ws'));
      await t('blob-worker', () => new Worker(URL.createObjectURL(new Blob(['fetch("' + u + 'nested")']))));
      await t('atomics', () => Atomics.wait(new Int32Array(new ArrayBuffer(16)), 0, 0, 10));
      tries.join(' ')`);
    // forged results: the code cannot reach the page's message channel
    out.forge = await run(`try { postMessage({ type: 'done', ok: true, result: 'FORGED' }); } catch {} try { self.parent.postMessage({ type: 'done', ok: true, result: 'FORGED' }, '*'); } catch {} 'real'`);
    out.loop = await run('while (true) {}', { timeoutMs: 400 });
    out.huge = await run('console.log("x".repeat(100000)); "y".repeat(100000)');
    out.pollute = await run('Object.prototype.polluted = 1; Array.prototype.push = null; JSON.parse = null; 1');
    out.pageAfter = { polluted: ({}).polluted, push: typeof [].push, parse: typeof JSON.parse, iframes: document.querySelectorAll('iframe').length, ls: typeof localStorage };
    return out;
  }, base);
  assert.equal(r.coi, true);
  assert.deepEqual([r.basic.ok, r.basic.result, r.basic.logs], [true, '[3,5,9]', 'sorted']);
  assert.equal(r.await.result, '42');
  assert.match(r.syntax.error, /^SyntaxError/);
  assert.equal(r.runtime.error, "TypeError: Cannot read properties of null (reading 'x') (line 2)");
  assert.deepEqual(JSON.parse(r.env.result), {
    origin: 'null', coi: false, sab: 'undefined', fetch: 'undefined', xhr: 'undefined', ws: 'undefined', es: 'undefined', imp: 'undefined',
    idb: 'undefined', caches: 'undefined', storage: 'undefined', worker: 'undefined', post: 'undefined', parent: 'undefined', top: 'undefined',
    opener: 'undefined', doc: 'undefined', ls: 'undefined', wasm: 'undefined', found: 'none',
  });
  assert.equal(r.net.result, 'fetch:blocked import:blocked importScripts:blocked xhr:blocked ws:blocked blob-worker:blocked atomics:blocked');
  assert.equal(r.forge.result, 'real');
  assert.match(r.loop.error, /timed out after 0.4 s/);
  assert.ok(r.huge.result.length <= 4000 && r.huge.logs.length <= 4100 && r.huge.truncated);
  assert.deepEqual(r.pageAfter, { polluted: undefined, push: 'function', parse: 'function', iframes: 0, ls: 'object' });
  assert.ok(!requests.some((u) => u.includes('run-js-escape')), requests.filter((u) => u.includes('run-js-escape')).join(', '));
  assert.equal(await page.evaluate(() => 1 + 1), 2, 'the page survived');

  // the chat UI: run_js is off by default; enabled, a call asks first and shows the code and the result
  await loadMock(page);
  await page.click('#tools-toggle');
  await page.waitForFunction(() => document.querySelector('#tools-count').textContent === '3');
  await page.click('#tools-config');
  await page.waitForSelector('#tools-dialog[open]');
  assert.equal(await page.locator('#tools-builtin label:has-text("date_math") input').isChecked(), true);
  const runJs = page.locator('#tools-builtin label:has-text("run_js") input');
  assert.equal(await runJs.isChecked(), false);
  assert.equal(await page.locator('#tools-builtin label:has-text("Ask before running code") input').isDisabled(), true);
  await runJs.check();
  assert.equal(await page.locator('#tools-builtin label:has-text("Ask before running code") input').isChecked(), true);
  await page.keyboard.press('Escape');
  await page.fill('#prompt', 'Run code: const p = 1000 * 1.05 ** 3;\np.toFixed(2)');
  await page.press('#prompt', 'Enter');
  await page.waitForSelector('.msg.assistant:last-child .tc-confirm button:has-text("Run")');
  // a key typed as the prompt appears can't approve: Run starts disabled and focus is on the group, not on Run
  assert.equal(await page.isDisabled('.msg.assistant:last-child .tc-confirm button:has-text("Run")'), true);
  assert.equal(await page.evaluate(() => document.activeElement?.classList.contains('tc-confirm')), true);
  await page.keyboard.press('Enter');
  await page.keyboard.press('Space');
  assert.equal(await page.locator('.msg.assistant:last-child .tc-confirm').count(), 1);
  assert.equal(await page.textContent('.msg.assistant:last-child .tc-args'), 'const p = 1000 * 1.05 ** 3;\np.toFixed(2)');
  await page.screenshot({ path: join(shots, 'ui-tools-run-js-confirm.png') });
  await page.click('.msg.assistant:last-child .tc-confirm button:has-text("Run")');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  assert.equal(await page.textContent('.msg.assistant:last-child .tc-result'), '1157.63');
  // Don't run: the model gets an error result
  await page.fill('#prompt', 'Run code: 6 * 7');
  await page.press('#prompt', 'Enter');
  await page.click('.msg.assistant:last-child .tc-confirm button:has-text("Don’t run")');
  await page.waitForSelector('.msg.assistant:last-child:not([aria-busy])', { timeout: 20000 });
  assert.match(await page.textContent('.msg.assistant:last-child .tc-result'), /declined/);
  assert.deepEqual(errors.filter((e) => !/Failed to load resource|Content Security Policy|run-js-escape/.test(e)), []);
  await ctx.close();
});
// A memory bomb fills the sandbox worker's heap within the 2 s timeout. Chrome runs sandboxed (opaque-origin)
// iframes in their own renderer process, so the page stays responsive and the run times out; the
// headless shell (and browsers without that isolation) share one process, where it can freeze the tab.
// On fast machines the sandbox renderer hits V8's OOM limit before the timeout and crashes. Playwright reports
// any crashed frame target as a page crash and rejects page.evaluate from then on, so the page is checked over
// its own CDP session, which reflects the real page.
test('run_js memory bomb in installed Chrome: terminated, page stays responsive', { timeout: 60000 }, async (t) => {
  if (skip) return t.skip(skip);
  const { chromium } = await import('playwright');
  let chrome;
  try { chrome = await chromium.launch({ channel: 'chrome' }); } catch { return t.skip('installed Chrome not found'); }
  try {
    const page = await chrome.newPage();
    await page.goto(`${base}/?mock=1`);
    await page.waitForSelector('body[data-ready="1"]');
    const cdp = await page.context().newCDPSession(page);
    const evaluate = async (expression, ms = 5000) => {
      let timer;
      const timeout = new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`page did not answer ${expression.slice(0, 40)} within ${ms} ms`)), ms); });
      try {
        const { result, exceptionDetails } = await Promise.race([cdp.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }), timeout]);
        if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
        return result.value;
      } finally { clearTimeout(timer); }
    };
    const t0 = Date.now();
    const bomb = evaluate(`import('/src/js/tools/run-js.js').then(({ runSandboxed }) =>
      runSandboxed('const a = []; while (true) a.push(new Array(1e6).fill(1.5));', { timeoutMs: 1500 }))`, 10000);
    bomb.catch(() => {});
    await new Promise((r) => setTimeout(r, 800));
    assert.equal(await evaluate('1 + 1'), 2, 'page responsive during the bomb');
    const r = await bomb;
    assert.equal(r.ok, false);
    assert.match(r.error, /timed out|crashed|memory/);
    assert.ok(Date.now() - t0 < 10000);
    assert.equal(await evaluate('document.querySelectorAll("iframe").length'), 0);
    assert.equal(await evaluate('document.body.dataset.ready'), '1', 'the page survived');
  } finally {
    await chrome.close();
  }
});