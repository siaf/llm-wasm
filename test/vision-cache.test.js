// Image embedding cache of src/js/vision.js ImageContext (no model: a fake encoder counts encodes): an unchanged image
// (same pixels, any object) is encoded once while cached; crops and per-image token caps are their own entries; the
// cache keeps the cacheImages most recently used; the content hash is 64-bit.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ImageContext, imageHash, cropImage, IMG_STRIDE } from '../src/js/vision.js';

const PAD = 99;
function fakeEncoder() {
  const calls = [];
  return {
    calls,
    grid: (w, h, o = {}) => { const n = Math.min(o.maxTokens ?? 1e9, Math.ceil(w / 32) * Math.ceil(h / 32)); return { nx: n, ny: 1 }; },
    async encode(img, o = {}) { calls.push({ w: img.width, h: img.height, maxTokens: o.maxTokens }); const n = Math.min(o.maxTokens ?? 1e9, Math.ceil(img.width / 32) * Math.ceil(img.height / 32)); return { embeddings: new Float32Array(n * 4), ms: 1 }; },
  };
}
const shot = (w, h, seed) => ({ width: w, height: h, data: Uint8Array.from({ length: w * h * 3 }, (_, i) => (i * 31 + seed) & 255) });
async function step(ctx, items) {
  const toks = await ctx.expand([1, ...items.map(() => PAD), 2], items);
  const stats = { imageEncodeMs: 0, imageTokens: 0 };
  for await (const ev of ctx.prepare(toks, 0, { stats, writeRope: () => {}, ctx: 4096 })) void ev;
  return { toks, stats };
}

test('an unchanged screenshot (a new object with the same pixels) is not encoded again; a changed one is', async () => {
  const enc = fakeEncoder(), ctx = new ImageContext(enc, { padId: PAD, config: { dim: 4 } });
  const a = await step(ctx, [shot(64, 64, 1)]);
  const b = await step(ctx, [shot(64, 64, 1)]);
  assert.equal(enc.calls.length, 1);
  assert.deepEqual(b.toks, a.toks, 'same placeholder ids: prefix reuse covers the image');
  await step(ctx, [shot(64, 64, 2)]);
  assert.equal(enc.calls.length, 2);
});

test('crop and maxTokens items: only the region / at most that many tokens, cached separately', async () => {
  const enc = fakeEncoder(), ctx = new ImageContext(enc, { padId: PAD, config: { dim: 4 } });
  const img = shot(128, 96, 3);
  const r = await step(ctx, [{ src: img, crop: { x: 64, y: 32, width: 64, height: 64 } }]);
  assert.deepEqual(enc.calls[0], { w: 64, h: 64, maxTokens: undefined });
  assert.equal(r.toks.length, 2 + 4);
  await step(ctx, [{ src: img, maxTokens: 3 }]);
  assert.deepEqual(enc.calls[1], { w: 128, h: 96, maxTokens: 3 });
  await step(ctx, [{ src: img, maxTokens: 3 }]);
  assert.equal(enc.calls.length, 2, 'cached');
  const c = cropImage(img, { x: 120, y: 90, width: 50, height: 50 });
  assert.deepEqual([c.width, c.height], [8, 6], 'clamped to the image');
  assert.deepEqual([...c.data.subarray(0, 3)], [...img.data.subarray((90 * 128 + 120) * 3, (90 * 128 + 120) * 3 + 3)]);
});

test('cacheImages bounds the kept embeddings (LRU); evicted images are encoded again', async () => {
  const enc = fakeEncoder(), ctx = new ImageContext(enc, { padId: PAD, config: { dim: 4 }, cacheImages: 2 });
  for (const s of [1, 2, 3]) await step(ctx, [shot(32, 32, s)]);
  await step(ctx, [shot(32, 32, 3)]);
  assert.equal(enc.calls.length, 3, 'the most recent is cached');
  await step(ctx, [shot(32, 32, 1)]);
  assert.equal(enc.calls.length, 4, 'the oldest was evicted');
  assert.ok(IMG_STRIDE > 0);
});

test('imageHash: 64-bit, depends on size and every pixel', () => {
  const a = shot(16, 16, 1), b = shot(16, 16, 1);
  assert.match(imageHash(a), /^[0-9a-f]{16}$/);
  assert.equal(imageHash(a), imageHash(b));
  b.data[b.data.length - 1] ^= 1;
  assert.notEqual(imageHash(a), imageHash(b));
  assert.notEqual(imageHash(shot(16, 32, 1)), imageHash({ ...shot(32, 16, 1) }));
});
