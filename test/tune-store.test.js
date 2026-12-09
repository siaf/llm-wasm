// src/js/tune-store.js: autotune results persist in localStorage on a page and in IndexedDB where there is no
// localStorage (a Web Worker). Node has neither: reads return null. The IndexedDB path runs on a minimal in-memory fake.
import { test } from 'node:test';
import assert from 'node:assert/strict';

function fakeIndexedDB() {
  const data = new Map();
  const later = (r, v) => setTimeout(() => { r.result = v; r.onsuccess?.(); }, 0);
  const store = { get: (k) => { const r = {}; later(r, data.has(k) ? structuredClone(data.get(k)) : undefined); return r; }, put: (v, k) => { const r = {}; data.set(k, structuredClone(v)); later(r, k); return r; } };
  const db = { transaction: () => ({ objectStore: () => store }), createObjectStore: () => store };
  return { data, open: () => { const r = {}; setTimeout(() => { r.result = db; r.onupgradeneeded?.(); r.onsuccess?.(); }, 0); return r; } };
}

test('tune store: none in Node, IndexedDB without localStorage (Worker), localStorage on a page', async () => {
  const m1 = await import('../src/js/tune-store.js?node');
  assert.equal(await m1.readTuneStore('k'), null);
  await m1.writeTuneStore('k', { decode: 4 }); // no-op
  const idb = fakeIndexedDB();
  globalThis.indexedDB = idb;
  try {
    const m2 = await import('../src/js/tune-store.js?worker');
    assert.equal(await m2.readTuneStore('llm-wasm:tune:x'), null);
    await m2.writeTuneStore('llm-wasm:tune:x', { decode: 4, prefill: 8 });
    assert.deepEqual(await m2.readTuneStore('llm-wasm:tune:x'), { decode: 4, prefill: 8 });
    assert.ok(idb.data.has('llm-wasm:tune:x'));
    const ls = new Map();
    globalThis.localStorage = { getItem: (k) => ls.get(k) ?? null, setItem: (k, v) => ls.set(k, v) };
    const m3 = await import('../src/js/tune-store.js?page');
    await m3.writeTuneStore('k2', { a: 1 });
    assert.equal(ls.get('k2'), '{"a":1}');
    assert.deepEqual(await m3.readTuneStore('k2'), { a: 1 });
  } finally { delete globalThis.indexedDB; delete globalThis.localStorage; }
});
