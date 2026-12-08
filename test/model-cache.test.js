// Browser test for src/js/model-cache.js (OPFS chunked cache + resume) in headless Chromium.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, rmSync, readFileSync } from 'node:fs';
import { createHash, randomBytes } from 'node:crypto';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
let chromium;
try { ({ chromium } = await import('playwright')); } catch {}

const sha = (buf) => createHash('sha256').update(buf).digest('hex');

test('OPFS model cache: abort, resume, verify, cached reload, changed file', { skip: !chromium, timeout: 120_000 }, async () => {
  const dir = join(root, 'results');
  mkdirSync(dir, { recursive: true });
  const file = join(dir, 'cache-test.bin');
  writeFileSync(file, randomBytes(80 * 1024 * 1024 + 12345));

  const port = 18000 + Math.floor(Math.random() * 1000);
  const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((res, rej) => {
    server.stdout.on('data', (d) => { if (String(d).includes('dev server')) res(); });
    server.on('exit', (c) => rej(new Error(`server exited ${c}`)));
  });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    await page.goto(`http://localhost:${port}/scripts/serve.mjs`); // any same-origin page
    const run = (opts) => page.evaluate(async ({ opts }) => {
      const m = await import('/src/js/model-cache.js');
      const url = '/results/cache-test.bin';
      const ac = new AbortController();
      let first = -1, last = 0, cached = false;
      const p = m.fetchModel(url, {
        signal: ac.signal,
        verify: async (b) => b.size > 0,
        onProgress: ({ loaded, cached: c }) => {
          if (first < 0) first = loaded;
          last = loaded; cached = c;
          if (opts.abortAt && loaded >= opts.abortAt) ac.abort();
        },
      });
      try {
        const blob = await p;
        const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', await blob.arrayBuffer()))]
          .map((x) => x.toString(16).padStart(2, '0')).join('');
        return { ok: true, size: blob.size, hash, first, last, cached };
      } catch (e) { return { ok: false, err: String(e), first, last }; }
    }, { opts });

    const expected = sha(readFileSync(file));
    const a = await run({ abortAt: 50 * 1024 * 1024 });
    assert.equal(a.ok, false, 'first download should abort');

    const b = await run({});
    assert.ok(b.ok, b.err);
    assert.equal(b.hash, expected);
    assert.ok(b.first >= 32 * 1024 * 1024, `resumed from committed chunk (first progress ${b.first})`);

    const c = await run({});
    assert.ok(c.ok && c.cached, 'third call served from OPFS');
    assert.equal(c.hash, expected);

    // Partial download, then the file changes on the server: must restart, not splice.
    await page.evaluate(async () => (await import('/src/js/model-cache.js')).deleteCachedModel('/results/cache-test.bin'));
    const d = await run({ abortAt: 40 * 1024 * 1024 });
    assert.equal(d.ok, false);
    await new Promise((r) => setTimeout(r, 1100)); // ensure a new mtime-based ETag
    writeFileSync(file, randomBytes(80 * 1024 * 1024 + 999));
    const e = await run({});
    assert.ok(e.ok, e.err);
    assert.equal(e.hash, sha(readFileSync(file)));
  } finally {
    await browser.close();
    server.kill();
    rmSync(file, { force: true });
  }
});

// Safari (WebKit 27) writes the whole underlying buffer of a typed-array view to an OPFS writable stream, ignoring
// its offset and length: a download whose size isn't a multiple of the chunk size must still come out exact.
test('OPFS model cache: partial last chunk with WebKit-style view writes', { skip: !chromium, timeout: 60_000 }, async () => {
  const dir = join(root, 'results');
  mkdirSync(dir, { recursive: true });
  const file = join(dir, 'cache-webkit-test.bin');
  writeFileSync(file, randomBytes(3 * 1024 * 1024 + 4321));
  const port = 19000 + Math.floor(Math.random() * 1000);
  const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((res, rej) => {
    server.stdout.on('data', (d) => { if (String(d).includes('dev server')) res(); });
    server.on('exit', (c) => rej(new Error(`server exited ${c}`)));
  });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    await page.addInitScript(() => {
      const write = FileSystemWritableFileStream.prototype.write;
      FileSystemWritableFileStream.prototype.write = function (data) { return write.call(this, ArrayBuffer.isView(data) ? data.buffer : data); };
    });
    await page.goto(`http://localhost:${port}/scripts/serve.mjs`);
    const r = await page.evaluate(async () => {
      const m = await import('/src/js/model-cache.js');
      const url = '/results/cache-webkit-test.bin';
      try {
        const blob = await m.fetchModel(url);
        const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', await blob.arrayBuffer()))].map((x) => x.toString(16).padStart(2, '0')).join('');
        return { ok: true, size: blob.size, hash };
      } catch (e) { return { ok: false, err: String(e) }; } finally { await m.deleteCachedModel(url); }
    });
    assert.ok(r.ok, r.err);
    assert.equal(r.hash, sha(readFileSync(file)));
  } finally {
    await browser.close();
    server.kill();
    rmSync(file, { force: true });
  }
});
