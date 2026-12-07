// Mock of src/js/engine.js (same contract) + model-cache helpers, for UI development and tests.
// URL params: mockspeed=<multiplier> (default 1), mockfail=1 (first load fails), mocktps=<tok/s>.

const params = new URLSearchParams(globalThis.location?.search || '');
const SPEED = Number(params.get('mockspeed')) || 1;
const TPS = Number(params.get('mocktps')) || 40;
const CACHE_KEY = 'llmwasm.mock.cached';
const SIZE = 639446688;
let failNext = params.get('mockfail') === '1';

const sleep = (ms, signal) => new Promise((resolve) => {
  const t = setTimeout(resolve, ms / SPEED);
  signal?.addEventListener('abort', () => { clearTimeout(t); resolve(); }, { once: true });
});

export async function detectFeatures() {
  try { return (await import('../src/js/features.js')).detectFeatures(); } catch {
    return { simd: true, relaxedSimd: true, threads: globalThis.crossOriginIsolated === true, crossOriginIsolated: globalThis.crossOriginIsolated === true, multiMemory: false, webgpu: !!navigator.gpu, hardwareConcurrency: navigator.hardwareConcurrency || 1, relaxedDot: 'unsigned-b' };
  }
}

// fake OPFS cache: { [absolute url]: { size, date, lastUsed } } in localStorage
const abs = (url) => new URL(url, location.href).href;
const cache = () => { try { return JSON.parse(localStorage.getItem(CACHE_KEY) || '{}'); } catch { return {}; } };
const saveCache = (c) => localStorage.setItem(CACHE_KEY, JSON.stringify(c));
const isCached = (url) => typeof url === 'string' && !!cache()[abs(url)];
export async function getCachedModel(url) { return isCached(url) ? new Blob([], { type: 'application/octet-stream' }) : null; }
export async function deleteCachedModel(url) { const c = cache(); delete c[abs(url)]; saveCache(c); }
export async function listCachedModels() {
  return Object.entries(cache()).map(([url, m]) => ({ url, size: m.size, downloaded: m.size, complete: true, date: m.date, lastUsed: m.lastUsed }))
    .sort((a, b) => b.lastUsed - a.lastUsed);
}
export async function storageInfo() { return { usage: Object.values(cache()).reduce((n, m) => n + m.size, 1.2e6), quota: 120e9, persisted: false }; }
export async function requestPersistence() { return true; }

export async function createEngine({ model, threads = 'auto', ctx, onProgress = () => {} } = {}) {
  const features = await detectFeatures();
  const isFile = typeof model !== 'string';
  const total = isFile ? model.size || SIZE : /1\.7B/i.test(String(model)) ? 1834426016 : SIZE;
  if (isFile || isCached(model)) {
    onProgress({ phase: 'download', loaded: total, total, cached: !isFile });
  } else {
    const steps = 40;
    for (let k = 1; k <= steps; k++) {
      await sleep(40);
      if (failNext && k === 12) { failNext = false; throw new Error('model download failed: network error (mock)'); }
      onProgress({ phase: 'download', loaded: Math.round(total * k / steps), total, cached: false });
    }
    const c = cache();
    c[abs(model)] = { size: total, date: Date.now(), lastUsed: Date.now() };
    saveCache(c);
  }
  // same phase order as engine.js: compile -> load -> tune
  onProgress({ phase: 'compile', loaded: 0, total: 1 });
  await sleep(200);
  onProgress({ phase: 'compile', loaded: 1, total: 1 });
  for (let k = 1; k <= 10; k++) { await sleep(40); onProgress({ phase: 'load', loaded: Math.round(total * k / 10), total }); }
  if (threads === 'auto' && features.threads) {
    for (let k = 0; k <= 2; k++) { onProgress({ phase: 'tune', loaded: k, total: 2 }); await sleep(120); }
  }

  const hc = features.hardwareConcurrency || 1;
  const nThreads = !features.threads ? 1 : threads === 'auto' ? Math.min(4, hc) : Math.max(1, Math.min(hc, Number(threads)));
  // like the engine: Auto fits the context to memory; a requested ctx that doesn't fit is reduced
  const { CATALOG, estimateMemory } = await import('./models.js');
  const fname = typeof model === 'string' ? model.split(/[?#]/)[0].split('/').pop() : model?.name || '';
  const est = estimateMemory((CATALOG.find((e) => e.file === fname) || CATALOG[0]).cfg, Number(ctx) || undefined);
  const nCtx = est.ctx, requested = Number(ctx) || null;
  let disposed = false;
  let past = 0;

  const info = {
    mock: true,
    features: { ...features, relaxedDotSemantics: features.relaxedDot },
    variant: features.relaxedSimd ? 'relaxed' : features.simd ? 'simd' : 'scalar',
    build: features.threads ? 'llm' : 'llm-st',
    threads: nThreads,
    prefillThreads: nThreads,
    poolSize: features.threads ? Math.min(16, hc) : 1,
    ctx: nCtx,
    requestedCtx: requested,
    ctxClamped: est.clamped,
    config: { arch: 'qwen3', n_layer: 28, n_embd: 1024, n_head: 16, n_head_kv: 8, n_ff: 3072, n_vocab: 151936 },
    memoryBytes: 812 * 2 ** 20,
    weightBytes: 604 * 2 ** 20,
    kvBytes: 112 * 2 ** 20,
    wasmBytes: 4071,
  };

  function* tokenize(text) {
    const re = /\s*\S+|\s+/g;
    let m;
    while ((m = re.exec(text))) yield m[0];
  }

  async function* generate(messages, opts = {}) {
    if (disposed) throw new Error('engine disposed');
    const { maxTokens = 512, enableThinking = false, signal, raw = false } = opts;
    const conv = typeof messages === 'string' ? [{ role: 'user', content: messages }] : messages;
    const last = [...conv].reverse().find((m) => m.role === 'user')?.content || '';
    const promptTokens = Math.max(8, Math.round(conv.reduce((n, m) => n + m.content.length, 0) / 3.6) + 6 * conv.length);
    const t0 = performance.now();
    await sleep(Math.min(600, 60 + promptTokens * 2), signal);
    const tPrefill = performance.now();
    // raw prompts are continuations (chat template + partial answer): just finish the thought
    const text = raw ? ' — and that completes the continued answer.'
      : (enableThinking ? `<think>\n${thinkingFor(last)}\n</think>\n\n` : '') + answerFor(last);
    let gen = 0;
    let stopReason = 'eos';
    for (const piece of tokenize(text)) {
      if (signal?.aborted) { stopReason = 'abort'; break; }
      if (gen >= maxTokens) { stopReason = 'length'; break; }
      if (promptTokens + gen >= nCtx) { stopReason = 'ctx'; break; }
      await sleep(1000 / TPS, signal);
      if (signal?.aborted) { stopReason = 'abort'; break; }
      gen++;
      yield { type: 'token', text: piece, id: gen };
    }
    const t1 = performance.now();
    const cachedTokens = Math.min(past, promptTokens - 1);
    past = promptTokens + gen;
    const prefillMs = tPrefill - t0, decodeMs = t1 - tPrefill;
    yield {
      type: 'done',
      stats: {
        promptTokens, cachedTokens, genTokens: gen, prefillMs, decodeMs,
        prefillTokS: (promptTokens - cachedTokens) / (prefillMs / 1000), decodeTokS: gen ? gen / (decodeMs / 1000) : 0, stopReason,
      },
    };
  }

  return {
    info,
    generate,
    reset() { past = 0; },
    async dispose() { disposed = true; },
  };
}

function thinkingFor(q) {
  return `The user asks: "${q.slice(0, 80)}". Let me think about what a good answer looks like.\n`
    + 'I should be concise, use a short list where it helps, and include a small code example if relevant. '
    + 'Double-checking the facts before answering.';
}

function answerFor(q) {
  if (/capital of france/i.test(q)) return 'The capital of France is **Paris**.';
  if (/code|function|javascript|js|python|example/i.test(q)) {
    return 'Here is a small example in JavaScript:\n\n```js\nfunction fib(n) {\n  let a = 0, b = 1;\n  for (let i = 0; i < n; i++) [a, b] = [b, a + b];\n  return a;\n}\nconsole.log(fib(10)); // 55\n```\n\n'
      + 'It runs in **O(n)** time and uses `O(1)` memory.';
  }
  return 'This is a **mock response** streamed by `mock-engine.js`, so the interface can be tested without downloading the model.\n\n'
    + 'Markdown that the renderer supports:\n\n'
    + '1. **Bold**, *italic* and `inline code`\n2. Lists, including nested ones:\n   - like this item\n   - and this one\n3. Links such as https://webassembly.org\n\n'
    + '```wat\n(func $add (param i32 i32) (result i32)\n  local.get 0\n  local.get 1\n  i32.add)\n```\n\n'
    + '| Kernel | Speed |\n|---|---:|\n| relaxed | 1.4× |\n| simd | 1.0× |\n\n'
    + '> Everything runs locally in your browser.';
}
