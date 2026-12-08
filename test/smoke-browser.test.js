// Browser path of the real engine: web/smoke.html in headless Chromium (Playwright) loads the
// model through fetchModel (download -> OPFS), streams a greedy answer; a reload must hit the
// OPFS cache. Skipped when the model or Chromium is unavailable.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
let skip = existsSync(join(root, 'models', 'Qwen3-0.6B-Q8_0.gguf')) ? false : 'model not downloaded';
let server, browser, base;

before(async () => {
  if (skip) return;
  try { const { chromium } = await import('playwright'); browser = await chromium.launch(); } catch (e) {
    skip = `Chromium unavailable: ${e.message.split('\n')[0]}`;
    return;
  }
  const port = await new Promise((resolve) => {
    const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => resolve(p)); });
  });
  server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((resolve, reject) => {
    server.stdout.on('data', (d) => { if (String(d).includes('http://')) resolve(); });
    server.on('exit', (c) => reject(new Error(`server exited ${c}`)));
  });
  base = `http://localhost:${port}`;
});

after(async () => {
  await browser?.close();
  server?.kill();
});

test('web/smoke.html: download -> OPFS -> greedy answer; reload uses the OPFS cache', { timeout: 300e3 }, async (t) => {
  if (skip) return t.skip(skip);
  const ctx = await browser.newContext();
  try {
    const page = await ctx.newPage();
    page.on('pageerror', (e) => console.error('[page error]', e.message));
    const run = async (threads = '4', backend = 'auto') => {
      await page.goto(`${base}/web/smoke.html?threads=${threads}&backend=${backend}`);
      await page.waitForFunction(() => window.smokeResult !== null && window.smokeResult !== undefined, null, { timeout: 240e3, polling: 250 });
      return page.evaluate(() => window.smokeResult);
    };
    const first = await run();
    assert.equal(first.error, undefined, first.error);
    assert.equal(await page.evaluate(() => crossOriginIsolated), true);
    console.log(`first load ${first.loadMs.toFixed(0)} ms (cached=${first.cached}), ${JSON.stringify(first.info)}: ${JSON.stringify(first.text)}`);
    assert.match(first.text, /Paris/);
    assert.equal(first.stats.stopReason, 'eos');
    // backend 'auto' picks WebGPU when the browser has a hardware adapter (installed Chrome on most machines),
    // else the per-model wasm module for a Q8_0 file (e.g. the headless shell, which has no GPU)
    const hardwareGpu = await page.evaluate(async () => {
      const r = await (await import('/src/js/webgpu.js')).requestAdapter();
      return !!r.adapter && !r.reason;
    });
    if (hardwareGpu) assert.deepEqual([first.info.backend, first.info.build], ['webgpu', 'webgpu'], `auto with a hardware adapter: ${JSON.stringify(first.info)}`);
    else assert.deepEqual([first.info.backend, first.info.build], ['wasm', 'llm-qwen3-q8'], `auto without a hardware adapter: ${JSON.stringify(first.info)}`);
    const second = await run();
    assert.equal(second.error, undefined, second.error);
    console.log(`reload ${second.loadMs.toFixed(0)} ms (cached=${second.cached})`);
    assert.equal(second.cached, true, 'second load must come from OPFS');
    assert.equal(second.text, first.text);
    // wasm threads=auto: the first load tunes the thread counts, the next one reuses them (localStorage)
    const tuned = await run('auto', 'wasm'), reused = await run('auto', 'wasm');
    console.log(`auto: tuned in ${tuned.info.tuneMs?.toFixed(0)} ms (load ${tuned.loadMs.toFixed(0)}), cached tuning ${reused.info.tuneMs?.toFixed(0)} ms (load ${reused.loadMs.toFixed(0)})`);
    assert.equal(tuned.info.build, 'llm-qwen3-q8'); // the per-model module for a Q8_0 file
    assert.equal(tuned.info.tuneCached, false);
    assert.equal(reused.info.tuneCached, true);
    assert.equal(reused.info.threads, tuned.info.threads);
    assert.match(tuned.text, /Paris/);
    assert.equal(reused.text, tuned.text);
  } finally {
    await ctx.close();
  }
});
