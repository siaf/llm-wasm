// Browser UI test for web/index.html against the mock engine (headless Chromium via Playwright).
// Saves screenshots to results/ui-*.png. Skips when Chromium can't be launched.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const shots = join(root, 'results');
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

async function open(opts = {}, query = 'mock=1&mockspeed=3') {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, colorScheme: 'light', ...opts });
  await ctx.grantPermissions(['clipboard-read', 'clipboard-write'], { origin: base }).catch(() => {});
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
  assert.match(await page.textContent('#load-btn'), /Download & start \(640 MB\)/);
  assert.equal(await page.isDisabled('#send'), true);
  await page.click('#load-btn');
  await page.waitForFunction(() => /Downloading \d+%/.test(document.querySelector('#progress-label').textContent) && /MB\/s/.test(document.querySelector('#progress-detail').textContent));
  await page.screenshot({ path: join(shots, 'ui-desktop-light-loading.png') });
  await page.waitForSelector('#empty:not([hidden])', { timeout: 20000 });
  assert.match(await page.textContent('#model-chip'), /^Qwen3-0\.6B · \d+ threads? — details$/);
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
  await page.waitForFunction(() => /^Qwen3: Here is a small example/.test(document.querySelector('#live').textContent));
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
  assert.equal(await page.inputValue('#temperature'), '0.6');
  await page.click('input[name=mode][value=normal]', { force: true });
  assert.equal(await page.inputValue('#temperature'), '0.7');
  assert.equal(await page.inputValue('#topP'), '0.8');
  assert.equal(await page.isVisible('#reload-note'), false);
  await page.selectOption('#ctx', '8192');
  assert.equal(await page.isVisible('#reload-note'), true);
  await page.screenshot({ path: join(shots, 'ui-desktop-light-settings.png') });
  const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('llmwasm.settings.v1')));
  assert.equal(saved.ctx, '8192');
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
  assert.match(await page.textContent('#error-text'), /download was interrupted/);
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
