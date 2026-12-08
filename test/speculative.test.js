// MTP speculative decoding loop (src/js/speculative.js) on a mock backend: the adaptive mode keeps the trunk's greedy
// tokens, drafts while a cycle is worth it, and stops drafting for good once a cycle costs 2 plain steps or more.
// The mock's costs advance an injected clock (c.clock): the decisions don't depend on the machine's load.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { specDecode } from '../src/js/speculative.js';

const V = 16, next = (t) => (t * 5 + 3) % V; // the trunk's greedy successor
let t = 0;
const clock = () => t, spin = (ms) => { t += ms; }; // virtual time: each mock call costs exactly ms
const oneHot = (id) => { const l = new Float32Array(V).fill(-10); l[id] = 10; return l; };

// costs in ms: plain step, draft, verification; the draft is wrong at every `miss`-th position
function mockBackend({ plain, draft, verify, miss = 3, stallEvery = 0, stall = 40 }) {
  let last = 1, verifies = 0;
  return {
    logits: () => oneHot(next(last)),
    async forward(tok, pos) { spin(plain); last = tok; },
    async prefill(toks, pos) { spin(plain); last = toks.at(-1); },
    async mtpDraft(toks, pos0) { spin(draft); const p = pos0 + toks.length; return oneHot(p % miss ? next(toks.at(-1)) : (next(toks.at(-1)) + 1) % V); },
    async verify([x, d]) { spin(verify + (stallEvery && ++verifies % stallEvery === 0 ? stall : 0)); last = d; return [oneHot(next(x)), oneHot(next(d))]; },
    async rollback() {},
  };
}
async function decode(be, adaptive, maxTokens = 200) {
  const stats = { genTokens: 0, decodeMs: 0 }, generated = [];
  const c = { be, stats, decoder: { push: () => '' }, generated, stops: new Set(), maxTokens, ctxLen: 4096, signal: null, rng: () => 0.5,
    onDevice: false, kvTokens: [], pos: 10, sampling: { temperature: 0 }, adaptive, clock };
  for await (const ev of specDecode(c)) void ev;
  return { ids: generated, spec: stats.spec };
}
const want = (n) => { const ids = [next(1)]; while (ids.length < n) ids.push(next(ids.at(-1))); return ids; };

test('adaptive MTP: same tokens; stops drafting when a cycle costs >= 2 plain steps (WebGPU-like)', async () => {
  const r = await decode(mockBackend({ plain: 2, draft: 2, verify: 3 }), true); // cycle 5 ms > 2 x 2 ms
  assert.deepEqual(r.ids, want(200));
  assert.equal(r.spec.mode, 'plain');
  assert.equal(r.spec.hopeless, true);
  assert.ok(r.spec.drafts < 20, `drafts ${r.spec.drafts}`);
});

test('adaptive MTP: keeps drafting when it beats plain decoding (wasm-like)', async () => {
  const r = await decode(mockBackend({ plain: 4, draft: 0.5, verify: 4.5, miss: 10 }), true); // ~5 ms per ~1.9 tokens
  assert.deepEqual(r.ids, want(200));
  assert.equal(r.spec.mode, 'mtp');
  assert.ok(r.spec.drafts > 60, `drafts ${r.spec.drafts}`);
});

test("speculative 'always' (adaptive false) drafts every step", async () => {
  const r = await decode(mockBackend({ plain: 1, draft: 1, verify: 2 }), false, 60);
  assert.deepEqual(r.ids, want(60));
  assert.equal(r.spec.mode, undefined);
  assert.equal(r.spec.drafts + r.spec.accepted, 60 - 1);
});

test('adaptive MTP: occasional stalls (GC, another process) do not switch drafting off', async () => {
  const r = await decode(mockBackend({ plain: 4, draft: 0.5, verify: 4.5, miss: 10, stallEvery: 7 }), true); // +40 ms every 7th cycle
  assert.deepEqual(r.ids, want(200));
  assert.equal(r.spec.hopeless, false);
  assert.equal(r.spec.mode, 'mtp');
});
