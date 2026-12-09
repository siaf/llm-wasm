// Persistent store of autotune results (thread counts: engine.js; WebGPU kernel configs: webgpu.js): localStorage on a
// page, IndexedDB where there is none (a dedicated Worker running the engine), nothing in Node.
const local = () => { try { return globalThis.localStorage ?? null; } catch { return null; } };
let dbp = null;
function db() {
  if (!globalThis.indexedDB) return Promise.resolve(null);
  dbp ??= new Promise((res) => {
    try {
      const r = indexedDB.open('llm-wasm', 1);
      r.onupgradeneeded = () => r.result.createObjectStore('kv');
      r.onsuccess = () => res(r.result);
      r.onerror = r.onblocked = () => res(null);
    } catch { res(null); }
  });
  return dbp;
}
const req = (d, mode, f) => new Promise((res) => {
  try { const q = f(d.transaction('kv', mode).objectStore('kv')); q.onsuccess = () => res(q.result ?? null); q.onerror = () => res(null); } catch { res(null); }
});

export async function readTuneStore(key) {
  const ls = local();
  if (ls) { try { return JSON.parse(ls.getItem(key) ?? 'null'); } catch { return null; } }
  const d = await db();
  return d ? req(d, 'readonly', (s) => s.get(key)) : null;
}
export async function writeTuneStore(key, value) {
  const ls = local();
  if (ls) { try { ls.setItem(key, JSON.stringify(value)); } catch { /* storage unavailable */ } return; }
  const d = await db();
  if (d) await req(d, 'readwrite', (s) => s.put(value, key));
}
