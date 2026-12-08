// Shared page side of the M3 comparison / lifecycle harnesses (web/compare-*.html).
//
// Each engine page implements an adapter {name, version, load(source, o), generate(prompt, o),
// unload(), info()} and calls installHarness(adapter). The Node drivers (scripts/compare.mjs,
// scripts/lifecycle.mjs) then call the same window.bench* functions for every engine, so timing,
// warm-up and memory sampling are identical across engines.
//
// TTFT here = wall time from calling generate() with the untokenized prompt string (engine loaded,
// no cached prefix) to the first generated token arriving in page JS: tokenization + prefill of
// the whole prompt + first sampling + worker->page messaging.

const now = () => performance.now();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function log(s) {
  const el = document.getElementById('log');
  if (el) el.textContent += s + '\n';
  console.log('[cmp] ' + s);
}

export async function memory({ ua = false, gc = true } = {}) {
  if (gc && typeof globalThis.gc === 'function') { globalThis.gc(); await sleep(50); globalThis.gc(); }
  const m = performance.memory;
  const out = { usedJSHeap: m?.usedJSHeapSize ?? null, totalJSHeap: m?.totalJSHeapSize ?? null, ua: null };
  if (ua && typeof performance.measureUserAgentSpecificMemory === 'function') {
    try {
      const r = await Promise.race([performance.measureUserAgentSpecificMemory(), sleep(60000).then(() => null)]);
      if (r) {
        const types = {};
        for (const b of r.breakdown) for (const t of b.types.length ? b.types : ['(none)']) types[t] = (types[t] ?? 0) + b.bytes / (b.types.length || 1);
        out.ua = { bytes: r.bytes, byType: types };
      }
    } catch (e) { out.ua = { error: String(e) }; }
  }
  return out;
}

export async function opfsUsage() {
  try {
    const e = await navigator.storage.estimate();
    let files = 0, bytes = 0;
    const walk = async (dir, depth) => {
      for await (const [, h] of dir.entries()) {
        if (h.kind === 'file') { files++; bytes += (await h.getFile()).size; } else if (depth < 4) await walk(h, depth + 1);
      }
    };
    await walk(await navigator.storage.getDirectory(), 0);
    return { usage: e.usage, quota: e.quota, opfsFiles: files, opfsBytes: bytes, usageDetails: e.usageDetails ?? null };
  } catch (err) { return { error: String(err) }; }
}

export async function clearOpfs() {
  const root = await navigator.storage.getDirectory();
  for await (const name of root.keys()) await root.removeEntry(name, { recursive: true }).catch(() => {});
}

export function installHarness(adapter) {
  const fileInput = document.getElementById('file');
  window.benchEngine = { name: adapter.name, version: adapter.version };
  // split GGUF (name-00001-of-0000N.gguf): every part is selected; the engine takes the list
window.benchFile = () => (fileInput?.files?.length > 1 ? [...fileInput.files] : fileInput?.files?.[0] ?? null);

  /** source: 'file' (the <input type=file>, i.e. a local File) or a URL (engine's own fetch + OPFS cache). */
  window.benchLoad = async (o = {}) => {
    const source = o.source === 'file' || !o.source ? window.benchFile() : o.source;
    if (!source) throw new Error('no model source (set the file input first)');
    const t0 = now();
    const extra = await adapter.load(source, o);
    const loadMs = now() - t0;
    log(`${adapter.name}: loaded in ${loadMs.toFixed(0)} ms`);
    return { loadMs, ...extra, info: adapter.info() };
  };

  /** One generation; returns wall-clock and engine-reported metrics + ids/text. */
  window.benchGenerate = async ({ prompt, maxTokens = 128, chat = false } = {}) => {
    const times = [], ids = [];
    let text = '';
    const t0 = now();
    const r = await adapter.generate(prompt, { maxTokens, chat }, (piece, id) => {
      times.push(now());
      text += piece;
      if (id != null && id >= 0) ids.push(id);
    });
    const tEnd = now();
    const n = times.length;
    // token arrival in bursts on a fixed interval (the gaps between bursts all ~equal and >= 40 ms; Firefox resolved
    // WebGPU readbacks on a 100 ms device poll before the map poller): the decode rate is the timer's, not the engine's
    const gaps = times.slice(1).map((t, i) => t - times[i]).filter((g) => g > 5).sort((x, y) => x - y);
    const gMed = gaps.length ? gaps[gaps.length >> 1] : 0;
    const timerBound = gaps.length >= 8 && gMed >= 40 && gaps.filter((g) => Math.abs(g - gMed) <= 0.05 * gMed).length >= 0.9 * gaps.length;
    return {
      ttftMs: n ? times[0] - t0 : null,
      totalMs: tEnd - t0,
      genTokens: r.genTokens ?? n,
      // wall decode rate from token arrival times (first..last), same method for every engine
      decodeTokSWall: n > 1 ? ((n - 1) * 1000) / (times[n - 1] - times[0]) : null,
      burstGapMs: gaps.length ? +gMed.toFixed(1) : null, timerBound,
      chunks: n,
      prefillTokS: r.prefillTokS ?? null, decodeTokS: r.decodeTokS ?? null, promptTokens: r.promptTokens ?? null,
      cachedTokens: r.cachedTokens ?? null, ids: r.ids ?? ids, text: r.text ?? text, engineStats: r.raw ?? null,
    };
  };

  /** Warm-up (8 tokens, same prompt) + one measured generation. */
  window.benchRun = async ({ prompt, maxTokens = 128, warmupTokens = 8 } = {}) => {
    if (warmupTokens) await window.benchGenerate({ prompt, maxTokens: warmupTokens });
    const res = await window.benchGenerate({ prompt, maxTokens });
    log(`${adapter.name}: ttft ${res.ttftMs?.toFixed(0)} ms, prefill ${res.prefillTokS?.toFixed(1)} tok/s, decode ${res.decodeTokS?.toFixed(1)} tok/s (wall ${res.decodeTokSWall?.toFixed(1)})`);
    return res;
  };

  window.benchUnload = async () => {
    const t0 = now();
    await adapter.unload();
    return { unloadMs: now() - t0 };
  };
  // Regime benchmarks (scripts/regimes.mjs). prefillIds: time to process `ids` from an empty
  // cache -> {ms, tokS}. depthDecode: fill the cache with `ids` (untimed), then decode `steps`
  // tokens -> {ms, tokS}. kernel: engine-specific in-cache kernel micro-bench (optional).
  window.benchPrefillIds = async (o) => {
    if (!adapter.prefillIds) throw new Error(`${adapter.name}: prefillIds not supported`);
    const r = await adapter.prefillIds(o.ids);
    return { ...r, tokS: (o.ids.length * 1000) / r.ms };
  };
  window.benchDepthDecode = async (o) => {
    if (!adapter.depthDecode) throw new Error(`${adapter.name}: depthDecode not supported`);
    return adapter.depthDecode(o.ids, o.steps ?? 32);
  };
  window.benchKernel = async (o) => {
    if (!adapter.kernel) return null;
    return adapter.kernel(o);
  };
  window.benchMemory = memory;
  window.benchStorage = opfsUsage;
  window.benchClearStorage = clearOpfs;
  window.benchInfo = () => adapter.info();
  window.benchReady = true;
}
