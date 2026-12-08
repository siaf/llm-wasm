// Model download + OPFS cache.
//
// The download is stored as fixed-size chunk files. Each chunk is written with its own
// writable and committed on close, so a reload/tab-close mid-download loses at most one
// chunk, and resuming never copies the existing data (createWritable({keepExistingData})
// would copy the whole partial file into a swap file on every reopen). The cached model is
// returned as a Blob composed of the chunk Files; slicing it is lazy, so the loader never
// holds the whole model in a JS ArrayBuffer.

const DIR = 'llm-wasm-models';
const CHUNK = 32 * 1024 * 1024;

function fnv1a(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) h = Math.imul(h ^ str.charCodeAt(i), 0x01000193) >>> 0;
  return h.toString(16).padStart(8, '0');
}

export function cacheKey(url) {
  const abs = new URL(url, globalThis.location?.href).href;
  const name = abs.split(/[?#]/)[0].split('/').pop().replace(/[^\w.-]/g, '_').slice(0, 80);
  return `${name}.${fnv1a(abs)}`;
}

async function opfsDir() {
  if (!globalThis.navigator?.storage?.getDirectory) return null;
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle(DIR, { create: true });
    // Probe for createWritable (missing on some Safari versions); without it we don't cache.
    const probe = await dir.getFileHandle('.probe', { create: true });
    if (typeof probe.createWritable !== 'function') return null;
    return dir;
  } catch { return null; }
}

const chunkName = (key, i) => `${key}.c${String(i).padStart(4, '0')}`;

async function readMeta(dir, key) {
  try {
    const f = await (await dir.getFileHandle(key + '.meta.json')).getFile();
    return JSON.parse(await f.text());
  } catch { return null; }
}

async function writeMeta(dir, key, meta) {
  const w = await (await dir.getFileHandle(key + '.meta.json', { create: true })).createWritable();
  await w.write(JSON.stringify(meta));
  await w.close();
}

async function chunkFiles(dir, key, meta) {
  const n = Math.ceil(meta.size / meta.chunk);
  const files = [];
  for (let i = 0; i < n; i++) {
    let f;
    try { f = await (await dir.getFileHandle(chunkName(key, i))).getFile(); } catch { break; }
    const want = i === n - 1 ? meta.size - i * meta.chunk : meta.chunk;
    if (f.size !== want) break;
    files.push(f);
  }
  return files;
}

async function removeAll(dir, key) {
  const names = [];
  for await (const name of dir.keys()) if (name.startsWith(key + '.')) names.push(name);
  await Promise.all(names.map((n) => dir.removeEntry(n).catch(() => {})));
}

/** Complete cached copy as a Blob (composed of OPFS chunk Files), or null. touch: record lastUsed. */
export async function getCachedModel(url, { touch = true } = {}) {
  const dir = await opfsDir();
  if (!dir) return null;
  const key = cacheKey(url);
  const meta = await readMeta(dir, key);
  if (!meta?.complete || meta.url !== new URL(url, globalThis.location?.href).href) return null;
  const files = await chunkFiles(dir, key, meta);
  if (files.length !== Math.ceil(meta.size / meta.chunk)) return null;
  const blob = new Blob(files);
  if (blob.size !== meta.size) return null;
  if (touch) writeMeta(dir, key, { ...meta, lastUsed: Date.now() }).catch(() => {}); // for listCachedModels
  return blob;
}

/**
 * Models in the OPFS cache (complete and partial downloads), most recently used first:
 * [{ url, size, downloaded, complete, date, lastUsed }]. size = full file size in bytes,
 * downloaded = bytes committed so far (== size when complete).
 */
export async function listCachedModels() {
  const dir = await opfsDir();
  if (!dir) return [];
  const out = [];
  for await (const name of dir.keys()) {
    if (!name.endsWith('.meta.json')) continue;
    const key = name.slice(0, -'.meta.json'.length);
    const meta = await readMeta(dir, key);
    if (!meta?.url || !meta.size) continue;
    const files = await chunkFiles(dir, key, meta);
    const downloaded = files.reduce((n, f) => n + f.size, 0);
    const complete = !!meta.complete && downloaded === meta.size;
    out.push({ url: meta.url, size: meta.size, downloaded, complete, date: meta.date ?? null, lastUsed: meta.lastUsed ?? meta.date ?? null });
  }
  return out.sort((a, b) => (b.lastUsed ?? 0) - (a.lastUsed ?? 0));
}

export async function deleteCachedModel(url) {
  const dir = await opfsDir();
  if (dir) await removeAll(dir, cacheKey(url));
}

function parseContentRange(h) {
  const m = /^bytes (\d+)-(\d+)\/(\d+|\*)$/.exec(h || '');
  return m ? { start: Number(m[1]), end: Number(m[2]), total: m[3] === '*' ? 0 : Number(m[3]) } : null;
}

/**
 * Fetches the model (or returns the OPFS copy). onProgress({loaded, total, cached}).
 * Interrupted downloads resume from the last committed chunk, guarded by If-Range.
 * verify(blob) (optional, async) must return true before the copy is marked complete.
 */
export async function fetchModel(url, { onProgress = () => {}, signal, verify } = {}) {
  const absUrl = new URL(url, globalThis.location?.href).href;
  const cached = await getCachedModel(absUrl);
  if (cached) { onProgress({ loaded: cached.size, total: cached.size, cached: true }); return cached; }

  const dir = await opfsDir();
  const key = cacheKey(absUrl);
  let meta = dir ? await readMeta(dir, key) : null;
  let files = [];
  if (dir && meta && meta.url === absUrl && meta.chunk === CHUNK && !meta.complete) {
    files = await chunkFiles(dir, key, meta);
  } else if (dir) {
    await removeAll(dir, key);
    meta = null;
  }
  let start = files.length * CHUNK;

  const headers = {};
  if (start > 0) {
    headers.Range = `bytes=${start}-`;
    const validator = meta.etag && !meta.etag.startsWith('W/') ? meta.etag : meta.lastModified;
    if (validator) headers['If-Range'] = validator;
  }
  let res = await fetch(absUrl, { signal, headers });
  // storage preflight once the size is known: nothing is written when the model can't fit
  const preflight = async (have) => { try { await checkQuota(total, { have }); } catch (e) { res.body?.cancel().catch(() => {}); throw e; } };
  let total;
  if (start > 0 && res.status === 206) {
    const cr = parseContentRange(res.headers.get('Content-Range'));
    if (!cr || cr.start !== start || (cr.total && cr.total !== meta.size)) {
      res.body?.cancel();
      start = 0;
    } else total = meta.size;
  } else if (start > 0) {
    // 200 (resource changed or Range unsupported) or 416: start over.
    if (res.status !== 200) { res.body?.cancel(); res = await fetch(absUrl, { signal }); }
    start = 0;
  }
  if (start === 0) {
    if (files.length && dir) { await removeAll(dir, key); files = []; }
    if (res.status === 206) res = await fetch(absUrl, { signal });
    if (!res.ok) throw new Error(`model download failed: HTTP ${res.status}`);
    total = Number(res.headers.get('Content-Length') || 0);
    meta = {
      url: absUrl, size: total, chunk: CHUNK, complete: false,
      etag: res.headers.get('ETag') || '', lastModified: res.headers.get('Last-Modified') || '',
    };
    if (dir && total) await preflight(0);
    if (dir && total) await writeMeta(dir, key, meta).catch(async (e) => { throw await (await SQ()).asQuota(e, total, 0); });
  }
  if (!res.ok) throw new Error(`model download failed: HTTP ${res.status}`);

  // Without OPFS (or unknown size) keep chunks in memory.
  const useOpfs = !!dir && total > 0;
  if (useOpfs && start > 0) await preflight(start);
  const mem = [];
  let loaded = start;
  let idx = files.length;
  let buf = new Uint8Array(CHUNK);
  let fill = 0;
  const flush = async () => {
    if (!fill) return;
    if (useOpfs) {
      const w = await (await dir.getFileHandle(chunkName(key, idx), { create: true })).createWritable();
      // a partial chunk is written as a copy: Safari's OPFS write() ignores a view's offset / length and writes its
      // whole buffer (the reused 32 MiB one here)
      try { await w.write(fill === CHUNK ? buf : buf.slice(0, fill)); await w.close(); }
      catch (e) { await w.abort().catch(() => {}); throw e; }
      files.push(await (await dir.getFileHandle(chunkName(key, idx))).getFile());
    } else {
      mem.push(fill === CHUNK ? buf : buf.slice(0, fill));
      buf = new Uint8Array(CHUNK);
    }
    idx++;
    fill = 0;
  };

  const reader = res.body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      let off = 0;
      while (off < value.length) {
        const n = Math.min(CHUNK - fill, value.length - off);
        buf.set(value.subarray(off, off + n), fill);
        fill += n; off += n;
        if (fill === CHUNK) await flush();
      }
      loaded += value.byteLength;
      onProgress({ loaded, total: total || 0, cached: false });
    }
    await flush();
  } catch (e) {
    reader.cancel().catch(() => {});
    // the estimate passed but a write hit the quota (other tabs, browser overhead): the same actionable error
    throw useOpfs ? await (await SQ()).asQuota(e, total, files.reduce((n, f) => n + f.size, 0)) : e;
  }

  const blob = new Blob(useOpfs ? files : mem);
  if (total && blob.size !== total) throw new Error(`model download incomplete: ${blob.size}/${total} bytes`);
  if (verify && !(await verify(blob))) {
    if (useOpfs) await removeAll(dir, key);
    throw new Error('downloaded model failed verification');
  }
  if (useOpfs) await writeMeta(dir, key, { ...meta, size: blob.size, complete: true, date: Date.now() });
  return blob;
}

/** Storage estimate for UI ("x GB free"). */
export async function storageInfo() {
  try {
    const e = await navigator.storage.estimate();
    const persisted = await navigator.storage.persisted?.();
    return { usage: e.usage, quota: e.quota, persisted };
  } catch { return null; }
}

// storage quota checks (src/js/storage-quota.js): loaded only when a download starts
const SQ = () => import('./storage-quota.js');
/** Preflight: throws error.code 'quota' ("needs X GB, this browser allows Y") when a download of `bytes` can't fit. */
export const checkQuota = async (...a) => (await SQ()).checkQuota(...a);

/** Ask the browser not to evict the cached model under storage pressure. */
export async function requestPersistence() {
  try { return await navigator.storage.persist(); } catch { return false; }
}
