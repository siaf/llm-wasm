// The engine in a dedicated Worker (Chromium, headless): it loads and answers, and the thread-count autotune is cached
// in IndexedDB there (Workers have no localStorage), so a second Worker reuses it instead of tuning again.
// Skipped when the model or Chromium is unavailable.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startServer } from '../scripts/lib/common.mjs';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const MODEL = join(root, 'models', 'Qwen3-0.6B-Q8_0.gguf');
let skip = existsSync(MODEL) ? false : 'model not downloaded';
let server, browser;

before(async () => {
  if (skip) return;
  try { const { chromium } = await import('playwright'); browser = await chromium.launch(); } catch (e) {
    skip = `Chromium unavailable: ${e.message.split('\n')[0]}`;
    return;
  }
  server = await startServer();
});
after(async () => { await browser?.close(); server?.close(); });

test('engine in a dedicated Worker: answers; the thread tuning is cached in IndexedDB and reused by the next Worker', { timeout: 600e3 }, async (t) => {
  if (skip) return t.skip(skip);
  const ctx = await browser.newContext();
  try {
    const page = await ctx.newPage();
    page.on('pageerror', (e) => console.error('[page error]', e.message));
    await page.goto(`${server.origin}/test/fixtures/engine-worker.html`);
    await page.waitForFunction(() => window.ready === true);
    assert.equal(await page.evaluate(() => crossOriginIsolated), true);
    await page.setInputFiles('#file', MODEL);
    const a = await page.evaluate(() => window.run());
    assert.ok(a.ok, a.error);
    assert.match(a.text, /Paris/);
    assert.equal(a.hasLocalStorage, false);
    assert.equal(a.cached, false, 'a fresh profile tunes');
    const b = await page.evaluate(() => window.run());
    assert.ok(b.ok, b.error);
    assert.equal(b.cached, true, 'the second Worker reuses the tuning (IndexedDB)');
    assert.deepEqual([b.threads, b.prefillThreads], [a.threads, a.prefillThreads]);
    console.log(`Worker: tuned in ${a.tuneMs.toFixed(0)} ms -> ${a.threads} / ${a.prefillThreads} threads; second Worker: cached`);
  } finally { await ctx.close(); }
});
