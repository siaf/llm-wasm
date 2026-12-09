// Mock of src/js/engine.js (same contract) + model-cache helpers, for UI development and tests.
// URL params: mockspeed=<multiplier> (default 1), mockfail=1 (first load fails), mocktps=<tok/s>,
// mockgpu=1 (backend 'auto' picks the mock WebGPU backend; 'webgpu' always does), mockgpu=none (no WebGPU adapter:
// 'webgpu' fails, 'auto' falls back to the CPU), mockarch=qwen3|qwen35 (default: from the model file name),
// mockreadfail=<n> (the first n generations fail like a failed model-file read while generating).

const params = new URLSearchParams(globalThis.location?.search || '');
const SPEED = Number(params.get('mockspeed')) || 1;
const TPS = Number(params.get('mocktps')) || 40;
const CACHE_KEY = 'llmwasm.mock.cached';
const SIZE = 639446688;
let failNext = params.get('mockfail') === '1';
let readFails = Number(params.get('mockreadfail')) || 0;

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
// mockquota=<GB>: the site's storage quota (estimate()); persistent storage (requestPersistence) multiplies it by 4;
// mockquotaerr=1: the first download fails like a write hitting the quota (QuotaExceededError)
const QUOTA = params.get('mockquota') ? Number(params.get('mockquota')) * 1e9 : 120e9;
const persisted = () => sessionStorage.getItem('llmwasm.mock.persisted') === '1';
const estimate = async () => ({ usage: Object.values(cache()).reduce((n, m) => n + m.size, 1.2e6), quota: QUOTA * (persisted() ? 4 : 1) });
let quotaErrNext = params.get('mockquotaerr') === '1';
export async function storageInfo() { return { ...(await estimate()), persisted: persisted() }; }
export async function requestPersistence() { sessionStorage.setItem('llmwasm.mock.persisted', '1'); return true; }
export async function checkQuota(bytes, opts = {}) { return (await import('../src/js/model-cache.js')).checkQuota(bytes, { ...opts, estimate }); }

/** GPU memory estimate (app.js: Settings -> GPU memory budget 'Auto'): mockgpumem=<GB> (a discrete GPU of that size) | unified. */
export async function gpuMemory() {
  const m = params.get('mockgpumem');
  if (!m) return null;
  const { estimateGpuMemory } = await import('../src/js/gpu-memory.js');
  const { tabMemoryLimit } = await import('../src/js/tab-memory.js');
  const tab = tabMemoryLimit();
  if (m === 'unified') return estimateGpuMemory({ vendor: 'apple' }, { tab });
  return { bytes: Number(m) * 2 ** 30, unified: false, source: 'assumed', note: `mock GPU, ${m} GB` };
}

export async function createEngine({ model, backend = 'auto', threads = 'auto', ctx, onProgress = () => {}, gpu: gpuOpt = {}, tabMemory = 'auto' } = {}) {
  const features = await detectFeatures();
  const noAdapter = params.get('mockgpu') === 'none';
  const gpu = !noAdapter && (backend === 'webgpu' || (backend === 'auto' && params.get('mockgpu') === '1'));
  const isFile = typeof model !== 'string';
  const { CATALOG, estimateMemory } = await import('./models.js');
  const fname = typeof model === 'string' ? decodeURIComponent(model.split(/[?#]/)[0].split('/').pop()) : model?.name || '';
  const entry = CATALOG.find((e) => e.file === fname);
  const total = isFile ? model.size || SIZE : entry?.size || SIZE;
  if (isFile || isCached(model)) {
    onProgress({ phase: 'download', loaded: total, total, cached: !isFile });
  } else {
    const steps = 40;
    for (let k = 1; k <= steps; k++) {
      await sleep(40);
      if (failNext && k === 12) { failNext = false; throw new Error('model download failed: network error (mock)'); }
      if (quotaErrNext && k === 20) {
        quotaErrNext = false;
        const { quotaVerdict, quotaError } = await import('../src/js/storage-quota.js');
        throw quotaError({ ...quotaVerdict(total, await estimate()), ok: false }, new DOMException('The current transaction exceeded its quota limitations.', 'QuotaExceededError'));
      }
      onProgress({ phase: 'download', loaded: Math.round(total * k / steps), total, cached: false });
    }
    const c = cache();
    c[abs(model)] = { size: total, date: Date.now(), lastUsed: Date.now() };
    saveCache(c);
  }
  // same phase order as engine.js: compile -> load -> tune
  // like engine.js: a model over a per-tab memory limit (Safari) is refused unless tabMemory: false
  const tab = tabMemory === false ? null : (await import('../src/js/tab-memory.js')).tabMemoryLimit({ bytes: +tabMemory || 0 });
  if (tab && (entry?.cfg?.gpuBytes ?? total) > tab.bytes) {
    const { tabLimitText } = await import('../src/js/tab-memory.js');
    throw Object.assign(new Error(`${tabLimitText(tab)}: this model needs ~${((entry?.cfg?.gpuBytes ?? total) / 1e9).toFixed(1)} GB in the tab (mock)`), { code: 'tab-memory' });
  }
  if (noAdapter && backend === 'webgpu') {
    onProgress({ phase: 'compile', loaded: 0, total: 1, backend: 'webgpu' });
    await sleep(100);
    throw new Error('no WebGPU adapter');
  }
  const be = gpu ? { backend: 'webgpu' } : {};
  onProgress({ phase: 'compile', loaded: 0, total: 1, ...be });
  await sleep(200);
  onProgress({ phase: 'compile', loaded: 1, total: 1, ...be });
  for (let k = 1; k <= 10; k++) { await sleep(40); onProgress({ phase: 'load', loaded: Math.round(total * k / 10), total, ...be }); }
  if (threads === 'auto' && features.threads && !gpu) {
    for (let k = 0; k <= 2; k++) { onProgress({ phase: 'tune', loaded: k, total: 2 }); await sleep(120); }
  }

  const hc = features.hardwareConcurrency || 1;
  const nThreads = !features.threads ? 1 : threads === 'auto' ? Math.min(4, hc) : Math.max(1, Math.min(hc, Number(threads)));
  // like the engine: Auto fits the context to memory; a requested ctx that doesn't fit is reduced
  const est = estimateMemory((entry || CATALOG[0]).cfg, Number(ctx) || undefined);
  const arch = params.get('mockarch') || (/qwen3\.5|qwen35/i.test(fname) ? 'qwen35' : 'qwen3');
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
    config: { arch, n_layer: 28, n_embd: 1024, n_head: 16, n_head_kv: 8, n_ff: 3072, n_vocab: 151936 },
    memoryBytes: 812 * 2 ** 20,
    weightBytes: 604 * 2 ** 20,
    kvBytes: 112 * 2 ** 20,
    wasmBytes: 4071,
    backend: 'wasm',
  };
  if (gpu) {
    Object.assign(info, {
      backend: 'webgpu', build: 'webgpu', variant: 'webgpu', threads: null, prefillThreads: null, poolSize: 0, memoryBytes: 0, wasmBytes: 0,
      gpuBytes: 740 * 2 ** 20,
      gpu: {
        adapter: { vendor: 'mock', architecture: 'mock-gpu', description: 'Mock GPU', features: ['shader-f16', 'timestamp-query'] },
        deviceFeatures: ['timestamp-query'], kernels: { weights: ['q8_0'], kv: 'f16 (packed)' },
      },
    });
    // a MoE model over the GPU memory budget: expert offload (src/js/webgpu-offload.js)
    const budget = gpuOpt.budgetBytes === 'auto' ? (await gpuMemory())?.bytes ?? Infinity : Number(gpuOpt.budgetBytes ?? Infinity);
    if (entry?.cfg?.arch === 'qwen4exp' && budget < entry.cfg.gpuBytes) {
      const slots = Math.max(16, Math.min(255, Math.floor(((budget - 3.7e9) / 20.3e9) * 256)));
      info.offload = info.gpu.offload = { active: true, budgetBytes: budget, slotsPerLayer: slots, expertsResident: slots * 40, expertsTotal: 10240, hostBytes: 20.3e9,
        policy: 'lfu', decode: 'resume', stats: { hits: 9700, misses: 300, hitRate: 0.97, uploadBytes: 6.1e8 } };
      info.gpuBytes = budget - 0.3e9;
    }
  } else if (backend === 'auto' && noAdapter) info.gpuFallback = 'no WebGPU adapter';

  function* tokenize(text) {
    const re = /\s*\S+|\s+/g;
    let m;
    while ((m = re.exec(text))) yield m[0];
  }

  const textOf = (c) => (typeof c === 'string' ? c : Array.isArray(c) ? c.map((x) => x.text ?? '').join('') : '');
  const encoded = new WeakSet(); // images "encoded" before (the real engine caches their embeddings)

  async function* generate(messages, opts = {}) {
    if (disposed) throw new Error('engine disposed');
    if (readFails > 0) {
      readFails--;
      const e = new Error("Couldn't read bytes 1000-1071 of the model file mock.gguf from 127.0.0.1:8080 (Failed to fetch)");
      e.code = 'model-read';
      throw e;
    }
    const { maxTokens = 512, enableThinking = false, signal, raw = false } = opts;
    const conv = typeof messages === 'string' ? [{ role: 'user', content: messages }] : messages;
    const lastMsg = [...conv].reverse().find((m) => m.role === 'user');
    const last = textOf(lastMsg?.content || '');
    const images = opts.images ?? conv.flatMap((m) => (Array.isArray(m.content) ? m.content.filter((x) => x.type === 'image').map((x) => x.image) : []));
    if (images.length && !info.vision) throw new Error('image input needs a vision projector: engine.loadVision(mmproj) (or createEngine({ mmproj }))');
    const promptTokens = Math.max(8, Math.round(conv.reduce((n, m) => n + textOf(m.content).length, 0) / 3.6) + 6 * conv.length) + 256 * images.length;
    const t0 = performance.now();
    let imageEncodeMs = 0;
    for (const [i, img] of images.entries()) {
      if (encoded.has(img)) continue;
      // like the engine: an image the browser can't decode fails the turn ("The source image could not be decoded.")
      (await createImageBitmap(img)).close?.();
      yield { type: 'image', status: 'encoding', index: i + 1, count: images.length, tokens: 256 };
      const te = performance.now();
      for (let k = 1; k <= 13; k++) { await sleep(25, signal); opts.onImage?.({ index: i + 1, count: images.length, phase: 'encode', done: k, total: 13 }); }
      encoded.add(img);
      imageEncodeMs += performance.now() - te;
      yield { type: 'image', status: 'encoded', index: i + 1, count: images.length, tokens: 256, ms: performance.now() - te };
    }
    await sleep(Math.min(600, 60 + promptTokens * 2), signal);
    const tPrefill = performance.now();
    const seen = Array.isArray(lastMsg?.content) ? lastMsg.content.filter((x) => x.type === 'image').length : 0;
    // raw prompts are continuations (chat template + partial answer): just finish the thought
    const codeMode = conv.some((m) => m.role === 'system' && /```html code block/.test(textOf(m.content)));
    const text = raw ? ' — and that completes the continued answer.'
      : codeMode ? mockCode(conv)
      : (enableThinking ? `<think>\n${thinkingFor(last)}\n</think>\n\n` : '')
        + (seen ? `I can see **${seen} image${seen > 1 ? 's' : ''}** here. (Mock engine: image input is simulated; load the real Qwen3.5 model to have the picture described.)` : answerFor(last));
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
        promptTokens, cachedTokens, genTokens: gen, prefillMs, decodeMs, ...(images.length && { images: images.length, imageTokens: 256 * images.length, imageEncodeMs }),
        prefillTokS: (promptTokens - cachedTokens) / (prefillMs / 1000), decodeTokS: gen ? gen / (decodeMs / 1000) : 0, stopReason,
      },
    };
  }

  // Qwen3.5 mock (mockarch=qwen35): a simulated vision projector (engine.loadVision)
  const loadVision = async (mmproj, { onProgress = () => {} } = {}) => {
    const remote = typeof mmproj === 'string', total = remote ? 115923616 : mmproj?.size || 1;
    for (let k = 1; k <= 12; k++) { await sleep(30); onProgress({ phase: remote && k <= 8 ? 'download' : 'vision-load', loaded: Math.round((total * k) / 12), total }); }
    info.vision = { backend: info.backend, mock: true, projector: remote ? mmproj.split('/').pop() : mmproj?.name };
    return info.vision;
  };
  return {
    info,
    generate,
    ...(info.config.arch === 'qwen35' && { loadVision }),
    reset() { past = 0; },
    async dispose() { disposed = true; },
  };
}

// Code mode (web/code-gen.js): a canned app. The counter's first version has a bug (a misspelled id) so the UI tests
// see a failed check and a fix round; the answer to a fix request is the corrected file.
function mockCode(conv) {
  const textOf = (c) => (typeof c === 'string' ? c : Array.isArray(c) ? c.map((x) => x.text ?? '').join('') : '');
  const request = textOf(conv.find((m) => m.role === 'user')?.content ?? '');
  const fixing = conv.filter((m) => m.role === 'user').length > 1;
  const page = (body, script = '') => `<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>App</title>\n<style>\n  body { font-family: system-ui, sans-serif; display: grid; place-items: center; min-height: 100vh; margin: 0; background: #111111; color: #fff; }\n  button { font-size: 1.25rem; margin: .25rem; padding: .5rem 1rem; }\n</style>\n</head>\n<body>\n${body}\n${script ? `<script>\n${script}\n</script>\n` : ''}</body>\n</html>`;
  let code;
  if (/id="count"/.test(request)) {
    const resetId = fixing ? 'reset' : 'rest';
    code = page('<main>\n  <span id="count">0</span>\n  <button id="inc">+1</button>\n  <button id="dec">-1</button>\n  <button id="reset">Reset</button>\n</main>',
      `  let n = 0;\n  const show = () => { document.getElementById('count').textContent = n; };\n  document.getElementById('inc').addEventListener('click', () => { n++; show(); });\n  document.getElementById('dec').addEventListener('click', () => { n--; show(); });\n  document.getElementById('${resetId}').addEventListener('click', () => { n = 0; show(); });`);
  } else code = page('<h1 id="title">Hello, world!</h1>');
  return `${fixing ? 'The reset button was looked up by a misspelled id; fixed.' : 'A single file with inline CSS and JavaScript.'}\n\n\`\`\`html\n${code}\n\`\`\``;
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

// ---------------------------------------------------------------- mock agent loop (tools)
// Same event protocol as src/js/agent.js runAgent(). Picks a tool from keywords in the last user
// message, streams the call JSON, really calls the tool (built-in or MCP), then answers with it.
export function prepareConstraint() {}

function pickCall(question, tools) {
  const has = (n) => tools.find((t) => t.name === n || t.name.endsWith('_' + n));
  const q = question;
  let m;
  if ((m = /^run (?:js|code):\s*([\s\S]+)$/i.exec(q.trim())) && has('run_js')) return { tool: has('run_js'), args: { code: m[1] } };
  if (/weather/i.test(q) && has('get_weather')) {
    const city = (/weather (?:in|for) ([A-Z][\w ]*?)(?:[?.!,]|$)/i.exec(q) || [, 'Paris'])[1];
    return { tool: has('get_weather'), args: { city } };
  }
  if ((m = /order\s+([A-Z]-\d+)/i.exec(q)) && has('lookup_order')) return { tool: has('lookup_order'), args: { order_id: m[1] } };
  if ((m = /([\d.]+\s*(?:[-+*/^x×]\s*[\d.]+\s*)+)/.exec(q)) && has('calculator')) return { tool: has('calculator'), args: { expression: m[1].replace(/[x×]/g, '*').trim() } };
  if (/time/i.test(q) && has('current_time')) {
    const tz = /in (Tokyo|Paris|London|New York)/i.exec(q);
    const zones = { tokyo: 'Asia/Tokyo', paris: 'Europe/Paris', london: 'Europe/London', 'new york': 'America/New_York' };
    return { tool: has('current_time'), args: tz ? { timezone: zones[tz[1].toLowerCase()] } : {} };
  }
  if ((m = /(https?:\/\/\S+)/.exec(q)) && has('fetch_page_text')) return { tool: has('fetch_page_text'), args: { url: m[1] } };
  return null;
}

export async function* runAgent(engine, messages, { tools = [], maxSteps = 4, enableThinking = false, signal, toolTimeoutMs = 30000 } = {}) {
  const transcript = [...messages];
  const question = [...messages].reverse().find((m) => m.role === 'user')?.content || '';
  const steps = [];
  let stopReason = 'answer', finalText = '', seq = 0;
  const tokens = (text) => text.match(/\s*\S+|\s+/g) || [];
  const wait = (ms) => sleep(ms, signal);
  let pending = pickCall(question, tools);
  for (let step = 1; step <= maxSteps; step++) {
    const t0 = performance.now();
    yield { type: 'step_start', step, promptTokens: 120 * step };
    await wait(80);
    let gen = 0, content = '';
    const aborted = () => signal?.aborted;
    if (enableThinking && step === 1) {
      for (const w of tokens(pending ? `I should use the ${pending.tool.name} tool for this.` : 'I can answer this directly.')) {
        if (aborted()) break;
        await wait(1000 / TPS); gen++;
        yield { type: 'text', step, text: w, thinking: true };
      }
    }
    const calls = [];
    if (pending && !aborted()) {
      const call = pending;
      pending = null;
      yield { type: 'tool_call_start', step, index: 0 };
      const json = JSON.stringify({ name: call.tool.name, arguments: call.args }).replace(/":/g, '": ').replace(/,"/g, ', "');
      // Qwen3.5 models (mockarch=qwen35) write XML-style calls
      const body = engine?.info?.config?.arch === 'qwen35'
        ? `\n<function=${call.tool.name}>\n` + Object.entries(call.args).map(([k, v]) => `<parameter=${k}>\n${typeof v === 'object' ? JSON.stringify(v) : v}\n</parameter>\n`).join('') + '</function>\n'
        : json;
      for (const piece of body.match(/[\s\S]{1,6}/g)) {
        if (aborted()) break;
        await wait(1000 / TPS); gen++;
        yield { type: 'tool_call_delta', step, index: 0, text: piece };
      }
      if (!aborted()) {
        const ev = { type: 'tool_call', step, index: 0, id: `call_${++seq}`, name: call.tool.name, arguments: call.args, raw: body };
        calls.push(ev);
        yield ev;
      }
    } else if (!aborted()) {
      const last = transcript.at(-1);
      finalText = last?.role === 'tool'
        ? (last.content.startsWith('Error:') ? `Sorry, the ${last.name} tool failed: ${last.content.slice(7)}` : `Here is what **${last.name}** returned: \`${last.content.length > 120 ? last.content.slice(0, 117) + '…' : last.content}\``)
        : 'No tool was needed for this one. ' + answerFor(question).split('\n')[0];
      for (const w of tokens(finalText)) {
        if (aborted()) break;
        await wait(1000 / TPS); gen++; content += w;
        yield { type: 'text', step, text: w, thinking: false };
      }
    }
    const decodeMs = performance.now() - t0;
    const st = { step, promptTokens: 120 * step, cachedTokens: step > 1 ? 100 * step : 0, genTokens: gen, prefillMs: 40, decodeMs,
      prefilledTokens: step > 1 ? 20 * step : 120, calls: calls.length, stopReason: aborted() ? 'abort' : 'eos',
      constraint: { ms: calls.length ? 1.2 : 0, maxMs: 0.4, steps: gen, constrainedSteps: calls.length ? gen : 0, masksBuilt: 3, cacheHits: 5 } };
    steps.push(st);
    yield { type: 'step', step, stats: st };
    const assistant = { role: 'assistant', content: content.trim() };
    if (calls.length) assistant.tool_calls = calls.map((c) => ({ type: 'function', id: c.id, function: { name: c.name, arguments: c.arguments } }));
    transcript.push(assistant);
    if (aborted()) { stopReason = 'abort'; finalText = content; break; }
    if (!calls.length) { stopReason = 'answer'; finalText = content.trim(); break; }
    if (step === maxSteps) { stopReason = 'max_steps'; break; }
    for (const c of calls) {
      const t1 = performance.now();
      let ok = false, output, error;
      try {
        const tool = tools.find((t) => t.name === c.name);
        const ms = tool.callTimeoutMs ?? toolTimeoutMs;
        output = await Promise.race([tool.call(c.arguments, { signal }), new Promise((_, rej) => setTimeout(() => rej(new Error(`tool timed out after ${ms} ms`)), ms))]);
        ok = true;
      } catch (e) { error = e?.message || String(e); }
      if (aborted()) { stopReason = 'abort'; break; }
      const text = ok ? (typeof output === 'string' ? output : JSON.stringify(output)) : `Error: ${error}`;
      transcript.push({ role: 'tool', tool_call_id: c.id, name: c.name, content: text });
      yield { type: 'tool_result', step, id: c.id, name: c.name, ok, output: text, ...(ok ? {} : { error }), durationMs: performance.now() - t1 };
    }
    if (stopReason === 'abort') break;
  }
  const sum = (k) => steps.reduce((a, x) => a + (x[k] ?? 0), 0);
  yield { type: 'done', stopReason, text: finalText, messages: transcript, steps,
    totals: { steps: steps.length, promptTokens: steps.at(-1)?.promptTokens ?? 0, prefilledTokens: sum('prefilledTokens'), genTokens: sum('genTokens'),
      prefillMs: sum('prefillMs'), decodeMs: sum('decodeMs'), toolCalls: sum('calls'), constraintMs: steps.reduce((a, x) => a + (x.constraint?.ms ?? 0), 0) } };
}
