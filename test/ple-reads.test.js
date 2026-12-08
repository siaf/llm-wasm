// Regression: Qwen4's per-token PLE row reads used to fire 16 x prompt-length reads at once (one HTTP Range request
// each on a URL source); browsers reject such bursts with a bare "Failed to fetch". Reads must stay bounded, be
// retried when transient, and fail with an error that names the file and range.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import net from 'node:net';
import { createPleReader, checkPleTable } from '../src/js/ple.js';
import { httpSource } from '../src/js/model.js';
import { GGML_TYPE, pleRows } from '../src/js/gguf.js';
import { ggufRowBytes, dequantRow } from '../src/js/quants-ref.js';

const HEADS = 16, HD = 128, VOCAB = 1000;
const ple = {
  layer: 0, nGram: 3, perGram: 8, heads: HEADS, headDim: HD, conv: 4, eos: 7, image: 7,
  mult: [0x9e3779b97f4a7c15n, 0xc2b2ae3d27d4eb4fn, 0x165667b19e3779f9n],
  offsets: Array.from({ length: HEADS }, (_, h) => BigInt(h * VOCAB)), vocabs: Array(HEADS).fill(BigInt(VOCAB)),
};
const rb = ggufRowBytes(GGML_TYPE.Q8_0, HD), rows = HEADS * VOCAB, base = 4096;
const file = new Uint8Array(base + rows * rb);
for (let r = 0; r < rows; r++) {
  for (let b = 0; b < HD / 32; b++) {
    const o = base + r * rb + b * 34;
    file[o] = 0x00; file[o + 1] = 0x2c; // f16 scale 0.0625
    for (let i = 0; i < 32; i++) file[o + 2 + i] = (r * 31 + b * 7 + i * 13) & 0xff;
  }
}
const header = { tensorMap: new Map([['per_layer_token_embd.weight', { type: GGML_TYPE.Q8_0, offset: base }]]) };
const cfg = { ple };

test('PLE prefill reads are bounded, deduplicated and correct', async () => {
  let inFlight = 0, peak = 0, calls = 0;
  const src = {
    size: file.length,
    async readInto(offset, dst) {
      calls++; inFlight++; peak = Math.max(peak, inFlight);
      try {
        if (inFlight > 6) throw new TypeError('Failed to fetch'); // what a browser does with a request burst
        await new Promise((r) => setTimeout(r, 1));
        dst.set(file.subarray(offset, offset + dst.length));
      } finally { inFlight--; }
    },
  };
  const reader = createPleReader(src, header, cfg, 2048);
  const tokens = Array.from({ length: 700 }, (_, i) => (i * 7919) % 5000 + 10);
  const E = await reader.embed(tokens, 0);
  assert.ok(peak <= 6, `peak concurrent reads ${peak}`);
  assert.ok(calls < tokens.length * HEADS, `${calls} reads for ${tokens.length * HEADS} rows`);
  // spot-check against direct dequantization
  for (const i of [0, 1, 2, 350, 699]) {
    const prev = [i - 1, i - 2].map((p) => (p >= 0 ? tokens[p] : -1));
    pleRows(ple, tokens[i], prev).forEach((r, h) => {
      const want = dequantRow(GGML_TYPE.Q8_0, file, base + r * rb, HD);
      assert.deepEqual(E.subarray(i * HEADS * HD + h * HD, i * HEADS * HD + (h + 1) * HD), want);
    });
  }
  // a second turn with the same prefix is served from the cache
  const before = calls;
  await reader.embed(tokens.slice(0, 50), 0);
  assert.equal(calls, before);
});

test('PLE prefetch (next batch, while this one computes) reads the rows embed then needs', async () => {
  let calls = 0;
  const src = { size: file.length, async readInto(offset, dst) { calls++; await new Promise((r) => setTimeout(r, 1)); dst.set(file.subarray(offset, offset + dst.length)); } };
  const tokens = Array.from({ length: 256 }, (_, i) => (i * 104729) % 5000 + 10);
  const ref = await createPleReader(src, header, cfg, 2048).embed(tokens, 0);
  const reader = createPleReader(src, header, cfg, 2048);
  const a = await reader.embed(tokens.slice(0, 128), 0);
  reader.prefetch(tokens.slice(128), 128);
  const n = calls;
  await new Promise((r) => setTimeout(r, 0)); // the reads start right away
  const b = await reader.embed(tokens.slice(128), 128);
  assert.ok(calls > n);
  const after = calls;
  assert.deepEqual([...a, ...b], [...ref]);
  await reader.embed(tokens.slice(128), 128); // all cached
  assert.equal(calls, after);
});

function mockServer({ failFirst = 0, alwaysFail = false } = {}) {
  let inFlight = 0, peak = 0, failures = failFirst;
  const fetch = async (url, opts = {}) => {
    if (opts.method === 'HEAD') return new Response(null, { status: 200, headers: { 'Content-Length': String(file.length), 'Accept-Ranges': 'bytes' } });
    inFlight++; peak = Math.max(peak, inFlight);
    try {
      await new Promise((r) => setTimeout(r, 1));
      if (alwaysFail || inFlight > 6 || failures-- > 0) throw new TypeError('Failed to fetch');
      const [, a, b] = /bytes=(\d+)-(\d+)/.exec(opts.headers.Range);
      return new Response(file.slice(Number(a), Number(b) + 1), { status: 206 });
    } finally { inFlight--; }
  };
  return { fetch, peak: () => peak };
}

test('httpSource caps concurrency and retries transient failures', async () => {
  const srv = mockServer({ failFirst: 3 });
  const src = await httpSource('http://127.0.0.1:1/models/x/model.gguf', { fetch: srv.fetch, backoffMs: 1 });
  const bufs = Array.from({ length: 40 }, () => new Uint8Array(rb));
  await Promise.all(bufs.map((b, i) => src.readInto(base + i * 97 * rb, b)));
  assert.ok(srv.peak() <= 6, `peak ${srv.peak()}`);
  bufs.forEach((b, i) => assert.deepEqual(b, file.subarray(base + i * 97 * rb, base + i * 97 * rb + rb)));
});

test('httpSource read errors name the file and range (no bare "Failed to fetch")', async () => {
  const srv = mockServer({ alwaysFail: true });
  const src = await httpSource('http://127.0.0.1:1/models/x/model.gguf', { fetch: srv.fetch, backoffMs: 1, retries: 1 });
  await assert.rejects(src.readInto(base, new Uint8Array(rb)), (e) => {
    assert.equal(e.code, 'model-read');
    assert.match(e.message, /model\.gguf/);
    assert.match(e.message, new RegExp(`bytes ${base}-${base + rb - 1}`));
    return true;
  });
});

// A decode token's 16 PLE rows used to be 16 HTTP Range requests, queued 6 at a time by the browser (~4-7 ms per token
// on localhost, serial with the forward): one multi-range request (multipart/byteranges) per token instead.
test('httpSource.readMany: one multi-range request against the dev server; PLE decode rows in one request', { timeout: 30_000 }, async () => {
  const dir = mkdtempSync(join(tmpdir(), 'llmwasm-ranges-'));
  writeFileSync(join(dir, 'm.gguf'), file);
  const port = await new Promise((r) => { const s = net.createServer().listen(0, () => { const p = s.address().port; s.close(() => r(p)); }); });
  const server = spawn(process.execPath, [join(import.meta.dirname, '..', 'scripts', 'serve.mjs'), String(port), '--models-dir', dir], { stdio: ['ignore', 'pipe', 'inherit'] });
  try {
    await new Promise((r) => server.stdout.on('data', (d) => { if (String(d).includes('http://')) r(); }));
    let gets = 0;
    const counted = (u, o) => { if (o?.method !== 'HEAD') gets++; return fetch(u, o); };
    const src = await httpSource(`http://127.0.0.1:${port}/models/m.gguf`, { fetch: counted });
    const offs = [base, base + 7 * rb + 3, base + 900 * rb, file.length - 5];
    const reqs = offs.map((offset, i) => ({ offset, dst: new Uint8Array(i === 3 ? 5 : rb) }));
    await src.readMany(reqs);
    assert.equal(gets, 1);
    for (const q of reqs) assert.deepEqual(q.dst, file.subarray(q.offset, q.offset + q.dst.length));
    const plain = { size: file.length, async readInto(o, d) { d.set(file.subarray(o, o + d.length)); } };
    const want = await createPleReader(plain, header, cfg, 2048).embed([4321], 9);
    gets = 0;
    const got = await createPleReader(src, header, cfg, 2048).embed([4321], 9);
    assert.equal(gets, 1);
    assert.deepEqual(got, want);
  } finally { server.kill(); rmSync(dir, { recursive: true, force: true }); }
});

test('httpSource.readMany falls back to single ranges when the server ignores multi-range requests (HTTP 200)', async () => {
  let multi = 0, aborted = 0;
  const fetch = async (url, opts = {}) => {
    if (opts.method === 'HEAD') return new Response(null, { status: 200, headers: { 'Content-Length': String(file.length), 'Accept-Ranges': 'bytes' } });
    const r = opts.headers.Range;
    if (r.includes(',')) { multi++; opts.signal?.addEventListener('abort', () => aborted++); return new Response(file.slice(), { status: 200 }); }
    const [, a, b] = /bytes=(\d+)-(\d+)/.exec(r);
    return new Response(file.slice(Number(a), Number(b) + 1), { status: 206 });
  };
  const src = await httpSource('http://127.0.0.1:1/models/x/model.gguf', { fetch });
  for (let k = 0; k < 2; k++) {
    const reqs = [base + k, base + 50 * rb, base + 400 * rb].map((offset) => ({ offset, dst: new Uint8Array(rb) }));
    await src.readMany(reqs);
    for (const q of reqs) assert.deepEqual(q.dst, file.subarray(q.offset, q.offset + rb));
  }
  assert.equal(multi, 1, 'multi-range requests stop after the server ignored one');
  assert.equal(aborted, 1, 'the whole-file response is aborted');
});

test('gpu.pleTable auto: on only when the whole GPU footprint fits a known budget; never offloading or in Safari', async () => {
  const { pleTableDecision: d } = await import('../src/js/webgpu-ple.js');
  const GB = 2 ** 30, q4 = { bytes: 11.5 * GB, fixedBytes: 24 * GB }; // Qwen4: ~24 GB resident + the table
  assert.equal(d({ ...q4, budgetBytes: 48 * GB, budgetKnown: true }).on, true); // fits with headroom
  assert.equal(d({ ...q4, budgetBytes: 38 * GB, budgetKnown: true }).on, false); // 35.5 GB > 90 % of 38
  assert.equal(d({ ...q4, budgetBytes: Infinity, budgetKnown: true }).on, true); // explicit "no limit"
  assert.equal(d({ ...q4, budgetBytes: Infinity, budgetKnown: false }).on, false); // unified / unknown estimate
  assert.equal(d({ ...q4, budgetBytes: 15 * GB, budgetKnown: true, offload: true }).on, false); // 4090: expert offload
  assert.equal(d({ ...q4, budgetBytes: Infinity, budgetKnown: true, webkit: true }).on, false); // Safari
  assert.equal(d({ ...q4, mode: true, budgetBytes: 30 * GB, budgetKnown: true }).on, true); // explicit true wins
  assert.equal(d({ ...q4, mode: true, budgetBytes: 15 * GB, budgetKnown: true, offload: true }).on, false); // but not offloading
  assert.equal(d({ ...q4, mode: false, budgetBytes: Infinity, budgetKnown: true }).on, false); // explicit false wins
});

test('gpu.pleTable: an explicit false is reported as such; the buffer cap follows the device limit', async () => {
  const { setupPleTable } = await import('../src/js/webgpu-ple.js');
  const P = { heads: 16, headDim: 128, offsets: Array.from({ length: 16 }, (_, h) => BigInt(h * 10_000_000)), vocabs: Array(16).fill(10_000_000n) };
  const header = { tensorMap: new Map([['per_layer_token_embd.weight', { type: 20, offset: 0 }]]) }; // 11.5 GB of IQ4_NL rows
  const base = { header, P, ctx: 1024, buf: () => { throw new Error('no allocation expected'); }, budgetBytes: Infinity, budgetKnown: true, fixedBytes: 0 };
  const twoGiB = 2 ** 31 - 4; // D3D12's binding limit: 6 chunks
  assert.equal((await setupPleTable({ ...base, maxChunk: twoGiB, maxBuffers: 7, mode: false })).info.reason, 'gpu.pleTable: false');
  assert.equal((await setupPleTable({ ...base, maxChunk: twoGiB, maxBuffers: 4, mode: true })).info.reason, '6 buffers (max 4)');
});

test('unsupported n-gram table types fail before any read, with the type named; Q5_1 tables are read', async () => {
  let reads = 0;
  const src = { size: file.length, async readInto() { reads++; } };
  const q50 = { tensorMap: new Map([['per_layer_token_embd.weight', { type: 6, offset: base }]]) }; // Q5_0: no dequantRow
  assert.throws(() => checkPleTable(q50), /Q5_0 n-gram tables are not supported \(supported: .*Q5_1/);
  assert.throws(() => createPleReader(src, q50, cfg, 64), /Q5_0 n-gram tables are not supported/);
  assert.equal(reads, 0);
  // Q5_1 (UD-Q5_K_XL): rows of 24-byte blocks, d = 1, m = -16, q = 5-bit index -> y = q - 16
  const rb51 = ggufRowBytes(7, HD), f51 = new Uint8Array(rows * rb51);
  for (let r = 0; r < rows; r++) for (let b = 0; b < HD / 32; b++) {
    const o = r * rb51 + b * 24;
    f51.set([0x00, 0x3c, 0x00, 0xcc, (r + b) & 0xff, 0x0f, 0xf0, 0x5a], o); // d 1.0, m -16.0, qh
    for (let i = 0; i < 16; i++) f51[o + 8 + i] = (r * 7 + b + i * 3) & 0xff;
  }
  const src51 = { size: f51.length, async readInto(offset, dst) { dst.set(f51.subarray(offset, offset + dst.length)); } };
  const h51 = { tensorMap: new Map([['per_layer_token_embd.weight', { type: 7, offset: 0 }]]) };
  assert.equal(checkPleTable(h51).type, 7);
  const tokens = [5, 9, 3];
  const got = await createPleReader(src51, h51, cfg, 64).embed(tokens, 0);
  for (let i = 0; i < tokens.length; i++) {
    const prev = [i - 1, i - 2].map((p) => (p >= 0 ? tokens[p] : -1));
    pleRows(ple, tokens[i], prev).forEach((r, h) => {
      const row = dequantRow(7, f51, r * rb51, HD);
      assert.ok(row.every((v) => Number.isInteger(v) && v >= -16 && v <= 15));
      assert.deepEqual(got.subarray((i * HEADS + h) * HD, (i * HEADS + h + 1) * HD), row);
    });
  }
});
