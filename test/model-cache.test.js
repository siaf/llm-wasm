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

test('storage quota: verdict, preflight error message, QuotaExceededError recognized', async () => {
  const { quotaVerdict, checkQuota, quotaError, isQuotaError } = await import('../src/js/storage-quota.js');
  const GB = 1e9;
  // unknown quota: never blocks
  assert.equal(quotaVerdict(5 * GB, {}).ok, true);
  // fits / doesn't fit, with a margin (64 MiB + 2 %)
  assert.equal(quotaVerdict(4 * GB, { quota: 10 * GB, usage: 5 * GB }).ok, true);
  const v = quotaVerdict(4.8 * GB, { quota: 10 * GB, usage: 5.2 * GB });
  assert.equal(v.ok, false);
  assert.equal(v.need, Math.ceil(4.8 * GB + 64 * 2 ** 20 + 0.02 * 4.8 * GB));
  assert.equal(v.available, 4.8 * GB);
  // a partial download of this model is in the usage: only the rest has to fit
  assert.equal(quotaVerdict(4.8 * GB, { quota: 10 * GB, usage: 7.2 * GB }, { have: 3 * GB }).ok, true);
  await assert.rejects(checkQuota(4.8 * GB, { estimate: async () => ({ quota: 10 * GB, usage: 6.8 * GB }) }), (e) => {
    assert.equal(e.code, 'quota');
    assert.equal(e.message, 'Not enough storage: this model needs 5.0 GB, this browser allows this site 10 GB (6.8 GB already used by other downloaded models).');
    assert.equal(e.quota.quota, 10 * GB);
    return true;
  });
  assert.equal((await checkQuota(1 * GB, { estimate: async () => ({ quota: 10 * GB, usage: 0 }) })).ok, true);
  assert.equal(await checkQuota(1 * GB, { estimate: async () => { throw new Error('no estimate'); } }), null);
  assert.equal(quotaError(quotaVerdict(36 * GB, { quota: 10.7 * GB, usage: 0 })).message, 'Not enough storage: this model needs 37 GB, this browser allows this site 11 GB.');
  assert.equal(isQuotaError(new DOMException('The current transaction exceeded its quota limitations.', 'QuotaExceededError')), true);
  assert.equal(isQuotaError(new Error('network error')), false);
});

test('OPFS model cache: quota preflight refuses the download; a QuotaExceededError while writing becomes the same error', { skip: !chromium, timeout: 120_000 }, async () => {
  const dir = join(root, 'results');
  mkdirSync(dir, { recursive: true });
  const file = join(dir, 'cache-quota-test.bin');
  writeFileSync(file, randomBytes(40 * 1024 * 1024 + 12345)); // 2 chunks (32 MiB + the rest): the second write fails
  const port = 20000 + Math.floor(Math.random() * 1000);
  const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((res, rej) => {
    server.stdout.on('data', (d) => { if (String(d).includes('dev server')) res(); });
    server.on('exit', (c) => rej(new Error(`server exited ${c}`)));
  });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    await page.goto(`http://localhost:${port}/scripts/serve.mjs`);
    const r = await page.evaluate(async () => {
      const m = await import('/src/js/model-cache.js');
      const url = '/results/cache-quota-test.bin', est = navigator.storage.estimate.bind(navigator.storage);
      // every phase has a deadline (a call that never settles fails with its name) and is timed (slow vs hung under load)
      const out = { ms: {} };
      const phase = async (name, p) => {
        const t = performance.now();
        let timer;
        try { return await Promise.race([p, new Promise((_, rej) => { timer = setTimeout(() => rej(new Error(`phase ${name} did not settle in 50 s`)), 50e3); })]); } finally { clearTimeout(timer); out.ms[name] = Math.round(performance.now() - t); }
      };
      // 1. the site allows 50 MB: refused before anything is written
      navigator.storage.estimate = async () => ({ quota: 50e6, usage: 1e6 });
      let progress = 0;
      try { await phase('preflight', m.fetchModel(url, { onProgress: () => progress++ })); } catch (e) { out.pre = { code: e.code, msg: e.message, progress }; }
      out.preCached = (await phase('list', m.listCachedModels())).filter((c) => c.url.endsWith('cache-quota-test.bin')).map((c) => c.downloaded);
      // 2. the estimate passes (the real one), the second chunk write throws QuotaExceededError
      navigator.storage.estimate = est;
      const write = FileSystemWritableFileStream.prototype.write;
      let n = 0;
      FileSystemWritableFileStream.prototype.write = function (d) {
        if (d?.byteLength > 1e6 && ++n === 2) return Promise.reject(new DOMException('The current transaction exceeded its quota limitations.', 'QuotaExceededError'));
        return write.call(this, d);
      };
      try { await phase('write-error', m.fetchModel(url)); } catch (e) { out.write = { code: e.code, msg: e.message, cause: e.cause?.name }; }
      FileSystemWritableFileStream.prototype.write = write;
      // 3. after that, a normal download resumes and completes
      const b = await phase('resume', m.fetchModel(url));
      out.size = b.size;
      await phase('delete', m.deleteCachedModel(url));
      return out;
    });
    console.log(`quota test phases (ms): ${JSON.stringify(r.ms)}`);
    assert.equal(r.pre.code, 'quota', r.pre.msg);
    assert.equal(r.pre.progress, 0, 'no byte downloaded');
    assert.match(r.pre.msg, /^Not enough storage: this model needs 0\.1 GB, this browser allows this site 0\.1 GB\.$/);
    assert.deepEqual(r.preCached, [], 'nothing written');
    assert.equal(r.write.code, 'quota', r.write.msg);
    assert.equal(r.write.cause, 'QuotaExceededError');
    assert.match(r.write.msg, /^Not enough storage: this model needs 0\.1 GB, this browser allows this site/);
    assert.equal(r.size, 40 * 1024 * 1024 + 12345);
  } finally {
    await browser.close();
    server.kill();
    rmSync(file, { force: true });
  }
});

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
