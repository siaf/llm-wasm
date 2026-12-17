// llm.wasm chat UI. Plain ES module; talks to src/js/engine.js (or web/mock-engine.js with ?mock=1).
import { renderMarkdown, splitThink, hooks } from './markdown.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
// The default model: Qwen3.5-0.8B Q8_0 takes images and calls tools most reliably of the small models (see docs/technical-notes.md),
// fits ~1 GB of memory and runs on CPU and GPU (web/models.js DEFAULT_ID).
const DEFAULT_MODEL = '/models/Qwen3.5-0.8B-Q8_0.gguf';
const DEFAULT_SIZE = 811843840;
const DEFAULT_NAME = 'Qwen3.5-0.8B';
const STORE = 'llmwasm.settings.v1';

const SAMPLING = {
  normal: { temperature: 0.7, topP: 0.8, topK: 20, minP: 0 },
  thinking: { temperature: 0.6, topP: 0.95, topK: 20, minP: 0 },
};
const DEFAULTS = {
  thinking: false,
  sampling: structuredClone(SAMPLING),
  repetitionPenalty: 1,
  maxTokens: 2048,
  seed: '',
  backend: 'auto', // 'auto' | 'wasm' | 'webgpu' (engine.js createEngine({ backend }))
  threads: 'auto',
  gpuMemory: 'auto', // GPU memory budget: 'auto' | GB (string) | 'none' (createEngine({ gpu: { budgetBytes } }); MoE expert offload)
  ctxByModel: {}, // { [model key]: '1024' | ... }; missing = Auto (the engine fits it to memory)
  // tool calling (M3.5); the modules load only when used (web/tools-ui.js)
  tools: { enabled: false, builtin: { calculator: true, current_time: true, fetch_page_text: false }, constrained: true, maxSteps: 4, servers: [] },
  systemPrompt: '',
  modelUrl: DEFAULT_MODEL,
  modelInfo: null, // { name, size, cfg } of the selected URL model (for size / RAM before loading)
};

// ---------- settings ----------
function loadSettings() {
  try {
    // `ctx` used to be one global value; it is now per model and the old value is treated as Auto
    const { ctx: _legacyCtx, ...s } = JSON.parse(localStorage.getItem(STORE) || '{}');
    return {
      ...structuredClone(DEFAULTS), ...s,
      ctxByModel: { ...(s.ctxByModel || {}) },
      tools: { ...DEFAULTS.tools, ...s.tools, builtin: { ...DEFAULTS.tools.builtin, ...s.tools?.builtin }, servers: Array.isArray(s.tools?.servers) ? s.tools.servers : [] },
      sampling: { normal: { ...SAMPLING.normal, ...s.sampling?.normal }, thinking: { ...SAMPLING.thinking, ...s.sampling?.thinking } },
    };
  } catch { return structuredClone(DEFAULTS); }
}
const settings = loadSettings();
const saveSettings = () => { try { localStorage.setItem(STORE, JSON.stringify(settings)); } catch { /* private mode */ } };

// ---------- formatting ----------
const nf = (n, d = 0) => Number(n).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
function fmtBytes(n) {
  if (!(n >= 0)) return '—';
  if (n >= 1e9) return nf(n / 1e9, 2) + ' GB';
  if (n >= 1e6) return nf(n / 1e6, n >= 1e8 ? 0 : 1) + ' MB';
  if (n >= 1e3) return nf(n / 1e3, 1) + ' kB';
  return nf(n) + ' B';
}
function fmtDur(s) {
  if (!isFinite(s) || s < 0) return '';
  if (s < 60) return Math.ceil(s) + ' s';
  const m = Math.floor(s / 60);
  if (m >= 5 && m < 60) return `${Math.round(s / 60)} min`;
  return m < 60 ? `${m} min ${Math.floor(s % 60)} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
}
const fmtRate = (r) => (isFinite(r) && r > 0 ? nf(r, r < 10 ? 2 : 1) : '—');
const modelName = (src) => {
  if (src.name) return src.name;
  const raw = src.kind === 'file' ? src.file.name : decodeURIComponent(src.url.split(/[?#]/)[0].split('/').pop() || 'model');
  return raw.replace(/\.gguf$/i, '');
};
const shortName = (src) => modelName(src).replace(/[-_.]Q8_0$/i, '');

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  e.append(...children.filter((c) => c != null));
  return e;
}
function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'ico');
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', '#i-' + name);
  svg.append(use);
  return svg;
}

let liveTimer;
function announce(msg) {
  clearTimeout(liveTimer);
  $('live').textContent = '';
  liveTimer = setTimeout(() => { $('live').textContent = msg; }, 50);
}
/** Markdown source as plain text for screen-reader announcements. */
const plainText = (md) => String(md || '')
  .replace(/```[^\n]*\n?/g, '').replace(/`([^`]*)`/g, '$1')
  .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
  .replace(/(?<![\w*])(\*\*|__|\*|_|~~)(?=\S)([^\n]*?\S)\1(?![\w*])/g, '$2')
  .replace(/^\s{0,3}(#{1,6}\s+|>\s?|[-*+]\s+|\d+[.)]\s+)/gm, '')
  .replace(/\|/g, ' ').replace(/\s+/g, ' ').trim();

// ---------- clipboard ----------
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch {
    const ta = el('textarea', { class: 'sr-only' });
    ta.value = text;
    document.body.append(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch { /* ignore */ }
    ta.remove();
    return ok;
  }
}
function copyButton(getText, label = 'Copy') {
  const b = el('button', { type: 'button', class: 'btn ghost icon', title: label, 'aria-label': label }, icon('copy'));
  b.addEventListener('click', async () => {
    const ok = await copyText(getText());
    b.replaceChildren(icon(ok ? 'check' : 'copy'));
    b.classList.toggle('copied', ok);
    announce(ok ? 'Copied to clipboard' : 'Copy failed');
    setTimeout(() => { b.replaceChildren(icon('copy')); b.classList.remove('copied'); }, 1500);
  });
  return b;
}
hooks.makeCopyButton = copyButton;
hooks.makeIcon = icon;

// ---------- backend ----------
let backend;
async function loadBackend() {
  const mock = params.has('mock') && params.get('mock') !== '0';
  if (!mock) {
    try {
      const [eng, cache, feat] = await Promise.all([
        import('../src/js/engine.js'), import('../src/js/model-cache.js'), import('../src/js/features.js'),
      ]);
      if (typeof eng.createEngine !== 'function') throw new Error('engine.js has no createEngine export');
      return {
        mock: false, createEngine: eng.createEngine, detectFeatures: feat.detectFeatures,
        getCachedModel: cache.getCachedModel, deleteCachedModel: cache.deleteCachedModel, listCachedModels: cache.listCachedModels,
        storageInfo: cache.storageInfo, requestPersistence: cache.requestPersistence, checkQuota: cache.checkQuota,
        // GPU memory estimate of the adapter (src/js/gpu-memory.js): Settings -> GPU memory budget 'Auto' and the picker's fit
        async gpuMemory() {
          const a = await navigator.gpu?.requestAdapter?.().catch(() => null);
          if (!a) return null;
          const tab = (await import('../src/js/tab-memory.js')).tabMemoryLimit({ multiMemory: feat.hasMultiMemory(), gpuVendor: a.info?.vendor });
          return (await import('../src/js/gpu-memory.js')).estimateGpuMemory(a.info, { tab });
        },
      };
    } catch (e) {
      console.warn('Real engine unavailable, falling back to the mock engine:', e);
      return { ...(await import('./mock-engine.js')), mock: true, fallbackError: e };
    }
  }
  return { ...(await import('./mock-engine.js')), mock: true };
}

// ---------- state ----------
let features = {};
let engine = null;
let loadedWith = null; // {threads, ctx, source}
let source = settings.modelUrl && settings.modelUrl !== DEFAULT_MODEL
  ? { kind: 'url', url: settings.modelUrl, ...(settings.modelInfo || {}) }
  : { kind: 'url', url: DEFAULT_MODEL, name: DEFAULT_NAME, size: DEFAULT_SIZE };
let models = null; // web/models.js (loaded at boot; optional)
let picker = null;
let localModels = null; // GET /api/models (null: endpoint missing)
let loading = false;
let isCached = false;
let gen = null; // {controller, entry, done: Promise}
const chat = []; // {role, content, node} | {role:'assistant', raw, node, ...}
let ctxUsed = 0;
let attachments = []; // images for the next message: {blob, url, name}
let visionLoad = null; // {phase, loaded, total, name} while the vision projector downloads / loads

const scroller = $('scroller');
const prompt = $('prompt');
const sendBtn = $('send');

// ---------- banner ----------
function updateBanner() {
  const parts = [];
  if (backend?.mock) {
    parts.push(backend.fallbackError
      ? `Demo mode: the inference engine could not be loaded (${backend.fallbackError.message}), so replies come from a mock engine.`
      : 'Demo mode: replies come from a mock engine, not the model.');
  }
  if (features && features.crossOriginIsolated === false) {
    parts.push('Running single-threaded: this page is not cross-origin isolated, so worker threads are unavailable and generation is slower.');
  }
  const b = $('banner');
  const key = parts.join(' ');
  let dismissed = false;
  try { dismissed = sessionStorage.getItem('llmwasm.banner.dismissed') === key; } catch { /* ignore */ }
  b.hidden = !parts.length || dismissed;
  if (b.hidden) return;
  const more = el('button', { type: 'button', class: 'link-btn', text: 'Details' });
  more.addEventListener('click', openSystem);
  const close = el('button', { type: 'button', class: 'btn ghost icon banner-close', title: 'Dismiss', 'aria-label': 'Dismiss notice' }, icon('x'));
  close.addEventListener('click', () => {
    try { sessionStorage.setItem('llmwasm.banner.dismissed', key); } catch { /* ignore */ }
    b.hidden = true;
    prompt.focus();
  });
  b.replaceChildren(icon('warn'), el('p', {}, parts.join(' ') + ' '), more, close);
}

// ---------- view switching ----------
function showView() {
  const ready = !!engine && !loading && !$('onboard').dataset.forced;
  $('onboard').hidden = ready;
  $('messages').hidden = !ready;
  $('empty').hidden = !ready || chat.length > 0;
  updateComposer();
}

function setOnboardMode(mode) { // 'intro' | 'progress' | 'error'
  $('load-intro').hidden = mode !== 'intro';
  $('load-progress').hidden = mode !== 'progress';
  $('load-error').hidden = mode !== 'error';
  $('back-btn').hidden = !(mode === 'intro' && engine);
}

async function refreshCacheState() {
  snapCtx();
  isCached = false;
  if (source.kind === 'url') {
    try {
      const abs = new URL(source.url, location.href).href;
      if (backend.listCachedModels) isCached = (await backend.listCachedModels()).some((c) => c.complete && c.url === abs);
      else isCached = !!(await backend.getCachedModel(source.url));
    } catch { isCached = false; }
  }
  updateModelSummary();
  updateRequirements();
  await refreshStorage();
}

// served from the dev server's models/ folder (listed by GET /api/models)
const isLocalUrl = (src) => src.kind === 'url' && !!localModels?.some((m) => new URL(m.url, location.href).href === new URL(src.url, location.href).href);
const sizeText = (src) => (src.size ? fmtBytes(src.size) : '');

/** Where the model runs: 'webgpu' | 'wasm' when known (loaded engine, the load in progress, a forced backend), else null. */
function expectedBackend() {
  if (engine?.info && !loading) return engine.info.backend === 'webgpu' ? 'webgpu' : 'wasm';
  if (loading && prog.backend) return prog.backend;
  if (settings.backend === 'wasm' || (settings.backend === 'auto' && features.webgpu === false)) return 'wasm';
  return settings.backend === 'webgpu' ? 'webgpu' : null;
}
function updateLead() {
  const b = expectedBackend();
  const where = b === 'webgpu' ? 'on your GPU through WebGPU'
    : b === 'wasm' ? 'on your CPU through hand‑written WebAssembly kernels'
      : 'on your GPU through WebGPU when it works here, otherwise on your CPU through hand‑written WebAssembly kernels';
  $('onboard-lead').textContent = `A small language model running ${where}. Your messages never leave this device.`;
}

/** Name, size and RAM of the selected model on the onboarding card; load button label. */
function updateModelSummary() {
  const name = shortName(source);
  $('onboard-model').textContent = name;
  updateLead();
  $('ms-name').textContent = modelName(source);
  const mem = memoryFor(source);
  const where = source.kind === 'file' ? 'local file' : isCached ? 'downloaded' : isLocalUrl(source) ? 'on this machine' : models?.sourceLabel(source.url) || '';
  $('ms-sub').textContent = [sizeText(source), mem && `~${fmtBytes(mem.bytes)} RAM`, where].filter(Boolean).join(' · ');
  const size = sizeText(source);
  $('load-btn').textContent = isCached || source.kind === 'file' ? 'Load model'
    : isLocalUrl(source) ? `Load model${size ? ` (${size})` : ''}` : `Download & start${size ? ` (${size})` : ''}`;
  $('cache-note').replaceChildren(...(source.kind === 'file'
    ? ['The file is read directly from your disk; nothing is downloaded or copied into browser storage.']
    : isCached
      ? ['The model is already stored in this browser — loading takes a few seconds and needs no network.']
      : isLocalUrl(source)
        ? ['This model file is on this machine. On first load it is copied into the browser\'s private storage (OPFS), so later visits load it from there.']
        : ['The model', size ? [' (', el('strong', { text: `≈ ${size}` }), ')'] : '', ' downloads once and is kept in this browser\'s private storage (OPFS), so later visits load it in seconds without the network.'].flat()));
}

const lowMemDevice = () => navigator.deviceMemory > 0 && navigator.deviceMemory <= 4;
/** Key for per-model settings: absolute URL, or name + size for local files. */
// a split GGUF picked as files: src.file is the list of its parts (the first part names it)
const fileOf = (src) => (Array.isArray(src.file) ? src.file[0] : src.file);
const modelKey = (src) => (src.kind === 'file' ? `file:${fileOf(src).name}:${src.size ?? src.file.size}` : new URL(src.url, location.href).href);
/** Saved context length for a model: a number string or 'auto'. */
const ctxSetting = (src = source) => settings.ctxByModel[modelKey(src)] ?? 'auto';
/** ctx to request from the engine (undefined = let it fit the context to memory). */
const effectiveCtx = (src = source) => (ctxSetting(src) !== 'auto' ? Number(ctxSetting(src)) : lowMemDevice() ? 2048 : undefined);
const ctxForUrl = (url) => effectiveCtx({ kind: 'url', url });

/** Memory plan (weights + KV cache + scratch) for a source: { bytes, ctx } or null if dims are unknown. */
function cfgFor(src) {
  if (!models) return null;
  const cat = models.CATALOG.find((e) => e.file === (src.kind === 'file' ? fileOf(src).name : models.fileName(src.url || '')) && (!src.size || src.size === e.size));
  return src.cfg || cat?.cfg || null;
}
function memoryFor(src) {
  const cfg = cfgFor(src);
  return cfg ? models.estimateMemory(cfg, effectiveCtx(src)) : null;
}

function updateRequirements() {
  const items = [];
  const mem = memoryFor(source);
  if (mem) items.push(el('li', {}, `Uses about ${fmtBytes(mem.bytes)} of memory while running (${nf(mem.ctx)}-token context; adjustable in Settings).`));
  const conn = navigator.connection;
  if (!isCached && source.kind === 'url' && !isLocalUrl(source) && source.size) {
    const mbps = conn?.downlink;
    const at = (r) => fmtDur((source.size * 8) / (r * 1e6));
    // Chrome caps navigator.connection.downlink at 10 Mbps, so only trust clearly slower values
    if (mbps > 0 && mbps < 9) items.push(el('li', {}, `Download: about ${at(mbps)} on your connection (${nf(mbps, 1)} Mbps).`));
    else items.push(el('li', {}, `Download: about ${at(100)} at 100 Mbps, ${at(10)} at 10 Mbps.`));
    if (conn?.saveData || conn?.type === 'cellular') {
      items.push(el('li', { class: 'warn' }, `You seem to be on a cellular or data-saver connection — the download is ${sizeText(source)}.`));
    }
  }
  const snapped = ctxSnapText();
  if (snapped) items.push(el('li', { class: 'warn' }, snapped + ' ', el('button', { type: 'button', class: 'link-btn', text: 'Change in Settings', onclick: () => openSettingsAt('ctx') })));
  else if (mem?.clamped) items.push(el('li', { class: 'warn' }, `The saved context (${nf(effectiveCtx())} tokens) doesn't fit in memory for this model; it will be reduced to ${nf(mem.ctx)}.`));
  if (lowMemDevice() && ctxSetting() === 'auto') items.push(el('li', {}, 'This device reports 4 GB of memory or less, so a shorter 2,048-token context is used.'));
  $('requirements').replaceChildren(...items);
  $('requirements').hidden = !items.length;
}

/** Picker callback: remember the choice; load right away unless it needs a download (then confirm on the card). */
function chooseModel(src, { download }) {
  source = src;
  if (src.kind === 'url') {
    settings.modelUrl = src.url;
    settings.modelInfo = { name: src.name, size: src.size, cfg: models?.slimCfg(src.cfg), ...(src.mmproj && { mmproj: src.mmproj }) };
    saveSettings();
  }
  if (!download) { loadModel(src); return; }
  $('onboard').dataset.forced = '1';
  setOnboardMode('intro');
  showView();
  refreshCacheState();
  $('load-btn').focus();
  announce(`${modelName(src)} selected. Review the download size and press ${$('load-btn').textContent}.`);
}

async function refreshStorage() {
  let info = null;
  try { info = await backend.storageInfo(); } catch { /* unsupported */ }
  const line = $('storage-line');
  const text = info?.quota
    ? `Site storage: ${fmtBytes(info.usage)} used of ${fmtBytes(info.quota)} available${info.persisted ? ' (persistent)' : ''}.`
    : 'Storage information is unavailable in this browser.';
  line.hidden = false;
  $('storage-text').textContent = text;
  $('clear-cache-onboard').hidden = !isCached;
  $('storage-settings').textContent = text + (isCached ? ' The model is cached.' : source.kind === 'file' ? ' Local files are not cached.' : ' The model is not cached.');
  $('clear-cache').disabled = !isCached;
}

// ---------- model loading ----------
// Engine order: download (skipped for local files) -> compile -> load -> tune (threads: 'auto' only)
const PHASES = ['download', 'compile', 'load', 'tune'];
const PHASE_ANNOUNCE = { compile: 'Compiling WebAssembly', load: 'Loading weights', tune: 'Tuning thread count' };
let prog = { phase: null, samples: [], cached: false, raf: 0, last: null };

function onProgress(p) {
  prog.last = p;
  if (p.phase === 'download' && p.cached) prog.cached = true;
  if (p.phase === 'download' && p.total > 0 && p.loaded >= p.total) prog.downloadDone = true;
  if (['compile', 'load', 'tune'].includes(p.phase)) {
    prog.downloadDone = true;
    const b = p.backend === 'webgpu' ? 'webgpu' : 'wasm';
    if (b !== prog.backend) { prog.backend = b; updateLead(); }
  }
  if (p.phase === 'download' && !p.cached) {
    const t = performance.now();
    prog.samples.push({ t, loaded: p.loaded });
    while (prog.samples.length > 2 && t - prog.samples[0].t > 4000) prog.samples.shift();
  }
  if (!prog.raf) prog.raf = requestAnimationFrame(drawProgress);
}

function drawProgress() {
  prog.raf = 0;
  const p = prog.last;
  if (!p) return;
  const phase = PHASES.includes(p.phase) ? p.phase : 'download';
  const idx = PHASES.indexOf(phase);
  const skipDone = phase === 'download' && p.cached;
  const gpu = p.backend === 'webgpu';
  // the dev server's models/ folder: a local copy into browser storage, not a download
  const local = source.kind === 'url' && isLocalUrl(source);
  document.querySelectorAll('.phases li').forEach((li, k) => {
    li.classList.toggle('done', k < idx || (k === idx && skipDone));
    li.classList.toggle('active', k === idx && !skipDone);
    if (k === idx) li.setAttribute('aria-current', 'step'); else li.removeAttribute('aria-current');
    if (k === 0) li.querySelector('.ph-name').textContent = prog.cached ? 'From cache' : source.kind === 'file' || local ? 'Local file' : 'Download';
    if (k === 1) li.querySelector('.ph-name').textContent = gpu ? 'Set up GPU' : 'Compile';
  });
  if (phase !== prog.phase) {
    prog.phase = phase;
    announce(phase === 'download' ? (p.cached ? 'Model found in browser cache' : local ? 'Reading the local model file' : 'Downloading model')
      : gpu ? { compile: 'Setting up the GPU', load: 'Uploading weights to the GPU', tune: 'Tuning GPU kernels' }[phase] : PHASE_ANNOUNCE[phase]);
  }
  // one overall bar that only moves forward: phases get fixed slices of 0..100%
  let frac = p.total > 0 ? Math.min(1, p.loaded / p.total) : null;
  if (phase === 'compile' && frac < 1) frac = null;
  const slices = prog.cached || source.kind === 'file'
    ? { download: [0, 0], compile: [0, 0.1], load: [0.1, 0.85], tune: [0.85, 1] }
    : { download: [0, 0.8], compile: [0.8, 0.83], load: [0.83, 0.95], tune: [0.95, 1] };
  const [a, b] = slices[phase];
  prog.overall = Math.max(prog.overall || 0, a + (b - a) * (frac ?? 0));
  const bar = $('bar');
  bar.firstElementChild.style.width = (prog.overall * 100).toFixed(1) + '%';
  bar.setAttribute('aria-valuenow', Math.round(prog.overall * 100));
  if (phase === 'download' && !p.cached && p.loaded > 0) prog.downloaded = p.loaded;
  let label, detail = '';
  const pct = frac == null ? '…' : ` ${Math.floor(frac * 100)}%`;
  if (phase === 'download') {
    if (p.cached) {
      label = 'Loaded from cache';
      detail = `· ${fmtBytes(p.total)}, no download needed`;
    } else {
      label = (local ? 'Reading local file' : 'Downloading') + pct;
      const s = prog.samples;
      const dt = s.length > 1 ? (s.at(-1).t - s[0].t) / 1000 : 0;
      const speed = dt > 0.3 ? (s.at(-1).loaded - s[0].loaded) / dt : 0;
      detail = p.total ? `${fmtBytes(p.loaded)} of ${fmtBytes(p.total)}` : fmtBytes(p.loaded);
      if (local) detail += ' · copying into browser storage';
      if (speed > 0) {
        detail += ` · ${fmtBytes(speed)}/s`;
        const eta = p.total ? (p.total - p.loaded) / speed : NaN;
        if (eta >= 1) detail += ` · about ${fmtDur(eta)} left`; else if (eta >= 0) detail += ' · almost done';
      }
    }
  } else if (phase === 'compile') {
    label = gpu ? 'Setting up the GPU…' : 'Compiling WebAssembly…';
    detail = gpu ? '· creating the WebGPU device and compiling the shaders' : '· allocating memory and starting worker threads';
  } else if (phase === 'load') {
    label = (gpu ? 'Uploading weights' : 'Loading weights') + pct;
    detail = gpu ? '· copying the weights into GPU memory' : '· repacking the weights for the SIMD kernels';
  } else {
    label = 'Tuning' + pct;
    detail = gpu ? '· measuring which GPU kernel variants are fastest (once per device)' : '· measuring which thread count is fastest on this device';
  }
  $('progress-label').textContent = label;
  $('progress-detail').textContent = detail;
  $('progress-hint').hidden = phase !== 'download' || p.cached || source.kind === 'file' || local;
}

// non-blocking, dismissible notice at the top of the chat (role=status); actions: [[label, onClick]]
let noticeTimer = 0;
function showNotice(text, { actions = [], sticky = false } = {}) {
  const n = $('notice');
  const close = el('button', { type: 'button', class: 'btn ghost icon', title: 'Dismiss', 'aria-label': 'Dismiss notice', onclick: hideNotice }, icon('x'));
  const btns = actions.map(([label, fn]) => el('button', { type: 'button', class: 'btn', text: label, onclick: () => { hideNotice(); fn(); } }));
  n.replaceChildren(icon('warn'), el('p', { text }), ...btns, close);
  n.hidden = false;
  clearTimeout(noticeTimer);
  if (!sticky && !actions.length) noticeTimer = setTimeout(hideNotice, 15000);
}
function hideNotice() { clearTimeout(noticeTimer); $('notice').hidden = true; }
const openSettingsAt = (id) => { openSettings(); requestAnimationFrame(() => $(id)?.focus()); };

// A saved context length that can't fit this model (e.g. an old global 32,768) is changed to the largest that does.
let ctxSnap = null; // { key, from, to }
function snapCtx(src = source) {
  const saved = ctxSetting(src), cfg = cfgFor(src);
  if (saved === 'auto' || !cfg) return;
  const n = Number(saved);
  if (!models.estimateMemory(cfg, n).clamped && !(cfg.ctxLen && n > cfg.ctxLen)) return;
  const best = models.ctxOptions(cfg).filter((o) => o.fits && !o.overMax && o.ctx <= n).at(-1);
  const key = modelKey(src);
  if (best) settings.ctxByModel[key] = String(best.ctx); else delete settings.ctxByModel[key];
  saveSettings();
  ctxSnap = { key, from: n, to: best?.ctx ?? null };
}
const ctxSnapText = (src = source) => (ctxSnap?.key === modelKey(src)
  ? `Your saved context (${nf(ctxSnap.from)} tokens) doesn't fit in memory for ${shortName(src)}, so it was changed to ${ctxSnap.to ? `${nf(ctxSnap.to)} tokens` : 'Auto'}.` : '');

async function loadModel(src = source) {
  if (loading) return;
  if (gen) await stopGeneration();
  codeUi?.stop();
  loading = true;
  source = src;
  delete $('onboard').dataset.forced;
  visionPromise = null;
  snapCtx(src);
  prog = { phase: null, samples: [], cached: false, raf: 0, overall: 0, downloaded: 0, downloadDone: false, backend: null, last: { phase: 'download', loaded: 0, total: 0 } };
  updateModelSummary();
  drawProgress();
  $('progress-label').textContent = 'Starting…';
  $('progress-detail').textContent = '';
  setOnboardMode('progress');
  showView();
  updateChip();
  $('onboard').scrollIntoView({ block: 'start' });
  try {
    if (engine) { const old = engine; engine = null; await old.dispose?.(); }
    const opts = { model: src.kind === 'file' ? src.file : src.url, backend: settings.backend, threads: settings.threads === 'auto' ? 'auto' : Number(settings.threads), onProgress, gpu: { budgetBytes: gpuBudget() } };
    if (src.tabOverride) opts.tabMemory = false; // "Load anyway" over Safari's per-tab memory limit
    if (effectiveCtx()) opts.ctx = effectiveCtx();
    // storage preflight before a download starts (the whole model, split parts included; fetchModel checks each file too)
    if (src.kind === 'url' && !isCached && !isLocalUrl(src) && src.size && backend.checkQuota) {
      const abs = new URL(src.url, location.href).href;
      const have = (await backend.listCachedModels?.().catch(() => []) ?? []).find((c) => c.url === abs)?.downloaded ?? 0;
      await backend.checkQuota(src.size, { have });
    }
    if (src.kind === 'url') backend.requestPersistence?.().catch?.(() => {});
    engine = await backend.createEngine(opts);
    loadedWith = { backend: settings.backend, threads: settings.threads, gpuMemory: settings.gpuMemory, ctx: ctxSetting(src), source: src };
    const toSettings = ['Change in Settings', () => openSettingsAt('ctx')];
    if (engine.info?.ctxClamped) {
      showNotice(`Context reduced to ${nf(engine.info.ctx)} tokens (from ${nf(engine.info.requestedCtx)}) so ${shortName(src)} fits in memory.`, { actions: [toSettings] });
    } else if (ctxSnapText(src)) {
      showNotice(ctxSnapText(src), { actions: [toSettings] });
    } else if (engine.info?.gpuFallback && settings.backend === 'auto' && features.webgpu && !gpuFallbackNoticed()) {
      // once: Auto wanted the GPU but runs on the CPU
      try { localStorage.setItem(GPU_NOTICE_KEY, '1'); } catch { /* private mode */ }
      showNotice(`Running on the CPU: WebGPU isn't usable here (${engine.info.gpuFallback}). Replies are slower than on a GPU.`, { actions: [['Details', openSystem]] });
    } else hideNotice();
    ctxSnap = null;
    loading = false;
    announce(`${shortName(src)} loaded${engine.info?.backend === 'webgpu' ? ', running on the GPU' : engine.info?.threads ? `, ${engine.info.threads} thread${engine.info.threads > 1 ? 's' : ''}` : ''}. Ready to chat.`);
    showView();
    updateChip();
    updateStats();
    updateReloadNote();
    updateSuggestions();
    refreshCacheState();
    if (settings.tools.enabled) getToolsUi().then((tu) => tu.prepare()).catch((e) => console.warn(e));
    codeUi?.update();
    prompt.focus();
    stickToBottom(true);
  } catch (e) {
    console.warn('Model load failed:', e);
    loading = false;
    engine = null;
    const raw = String(e?.message || e);
    const noGpu = isGpuError(raw) && settings.backend === 'webgpu';
    const overTab = e?.code === 'tab-memory';
    const quota = e?.code === 'quota';
    $('error-text').textContent = overTab ? `${raw.split(':')[0]}. Loading it anyway may crash this tab.`
      : quota ? `${raw} Free space by deleting other downloaded models, let the browser keep more (persistent storage), or load the model from a file on your disk.`
        : describeLoadError(raw, src);
    $('error-raw').textContent = raw;
    $('quota-actions').hidden = !quota;
    $('quota-status').textContent = '';
    // the cache commits 32 MiB chunks, so an interrupted download resumes from the last full chunk
    const resumeAt = src.kind === 'url' && !prog.cached && !prog.downloadDone ? Math.floor(prog.downloaded / (32 * 2 ** 20)) * 32 * 2 ** 20 : 0;
    $('retry-btn').textContent = resumeAt > 0 ? `Try again (resumes at ${fmtBytes(resumeAt)})` : 'Try again';
    $('retry-btn').hidden = overTab;
    $('override-btn').hidden = !overTab;
    $('use-cpu-btn').hidden = !noGpu;
    $('retry-btn').classList.toggle('primary', !noGpu);
    setOnboardMode('error');
    showView();
    updateChip();
    announce('Loading the model failed. ' + $('error-text').textContent);
    refreshCacheState();
    (noGpu ? $('use-cpu-btn') : overTab ? $('override-btn') : $('retry-btn')).focus();
  }
}

const GPU_NOTICE_KEY = 'llmwasm.gpuFallbackNoticed';
const gpuFallbackNoticed = () => { try { return localStorage.getItem(GPU_NOTICE_KEY) === '1'; } catch { return true; } };
const isGpuError = (msg) => /webgpu|adapter|gpu device|requestDevice/i.test(msg);

function describeLoadError(msg, src) {
  if (isGpuError(msg)) {
    return /no WebGPU adapter|navigator\.gpu/i.test(msg)
      ? 'The GPU (WebGPU) isn\'t available in this browser — no usable graphics adapter was found. The CPU works everywhere: switch Compute to CPU and load again.'
      : 'The GPU (WebGPU) couldn\'t run this model here. The CPU works everywhere: switch Compute to CPU and load again.';
  }
  if (/HTTP 404/.test(msg)) return 'The model file was not found at this address.';
  if (/HTTP \d/.test(msg)) return 'The server refused to send the model file.';
  if (/memory|allocat|RangeError/i.test(msg)) return 'The browser could not reserve enough memory. Close other tabs, or pick a shorter context length in Settings, then try again.';
  if (src.kind === 'url' && /fetch|network|cors|load failed|abort|incomplete/i.test(msg)) {
    const cross = new URL(src.url, location.href).origin !== location.origin;
    return cross
      ? 'The download failed. You may be offline, or the server may not allow cross-origin (CORS) requests.'
      : 'The download was interrupted. Check your connection and try again.';
  }
  if (/gguf|magic|tensor|arch|unsupported/i.test(msg)) return 'This file doesn\'t look like a supported Qwen3 / Qwen3.5 / Qwen4 GGUF model (Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, IQ4_XS / IQ4_NL, Q3_K or Q2_K).';
  return 'Something went wrong while loading the model.';
}

function updateChip() {
  const chip = $('model-chip');
  if (!engine && !loading) { chip.hidden = true; return; }
  chip.hidden = false;
  chip.classList.toggle('busy', loading || !!gen);
  const info = engine?.info || {};
  const text = loading ? `Loading ${shortName(source)}…`
    : [shortName(source), info.backend === 'webgpu' ? 'GPU' : info.threads ? `${info.threads} thread${info.threads > 1 ? 's' : ''}` : null].filter(Boolean).join(' · ');
  chip.replaceChildren(el('span', { class: 'led', 'aria-hidden': 'true' }), el('span', { text }), el('span', { class: 'sr-only', text: ' — change model' }));
  chip.title = 'Change model';
}

// ---------- chat rendering ----------
function addUserMessage(text, images = []) {
  const bubble = el('div', { class: 'bubble' });
  if (images.length) {
    bubble.append(el('div', { class: 'images' }, ...images.map((a, i) => {
      const alt = images.length > 1 ? `Image ${i + 1} of ${images.length}${a.name ? ` (${a.name})` : ''}` : a.name || 'Image';
      const img = el('img', { src: a.url, alt });
      a.img = img;
      return el('button', { type: 'button', class: 'img-btn', title: 'View larger', 'aria-label': `View ${alt} larger`, onclick: () => openLightbox(a.url, alt) }, img);
    })));
  }
  if (text) bubble.append(text);
  const said = images.length ? `You sent ${images.length} image${images.length > 1 ? 's' : ''}${text ? ' and said' : ''}: ` : 'You said: ';
  const node = el('li', { class: 'msg user' }, el('span', { class: 'sr-only', text: said }), bubble);
  $('messages').append(node);
  // with images the message is a content list: the images, then the text (the Qwen3.5 template renders each image as vision tokens)
  const content = images.length ? [...images.map((a) => ({ type: 'image', image: a.blob })), ...(text ? [{ type: 'text', text }] : [])] : text;
  const entry = { role: 'user', content, node, images };
  chat.push(entry);
  return entry;
}
function openLightbox(url, alt) {
  const d = $('lightbox');
  $('lightbox-img').src = url;
  $('lightbox-img').alt = alt;
  d.setAttribute('aria-label', alt);
  d.showModal();
}

function addAssistantMessage() {
  const summaryText = el('span', { text: 'Thinking…' });
  const reasoning = el('details', { class: 'reasoning', hidden: true }, el('summary', {}, summaryText), el('div', { class: 'think' }));
  const body = el('div', { class: 'body' });
  const waiting = el('div', { class: 'waiting', 'aria-hidden': 'true' }, el('i'), el('i'), el('i'));
  const pending = el('div', { class: 'pending', hidden: true }, el('span', { class: 'pending-text' }), el('span', { class: 'mini-bar', 'aria-hidden': 'true' }, el('span')));
  const meta = el('div', { class: 'meta', hidden: true });
  const node = el('li', { class: 'msg assistant', 'aria-busy': 'true' }, el('span', { class: 'sr-only', text: `${shortName(source)} said: ` }), reasoning, waiting, pending, body, meta);
  $('messages').append(node);
  const entry = {
    role: 'assistant', raw: '', node, reasoning, summaryText, body, meta, waiting, pending,
    md: {}, userToggled: false, tokens: 0, thinkTokens: 0, thinkClosed: false, enableThinking: false,
    t0: 0, tFirst: 0, tThinkEnd: 0, raf: 0,
  };
  reasoning.querySelector('summary').addEventListener('click', () => { entry.userToggled = true; });
  chat.push(entry);
  $('empty').hidden = true;
  return entry;
}

function renderEntry(entry, final = false) {
  entry.raf = 0;
  if (entry.agent) return; // tool turns render themselves (web/tools-ui.js)
  const { reasoning, answer, thinking } = splitThink(entry.raw);
  entry.content = answer;
  if (reasoning !== null) {
    const d = entry.reasoning;
    d.hidden = !reasoning && !thinking;
    d.querySelector('.think').textContent = reasoning;
    if (!thinking && !entry.tThinkEnd) entry.tThinkEnd = performance.now();
    if (!entry.userToggled) d.open = thinking && !final;
    d.classList.toggle('live', thinking && !final);
    const secs = ((entry.tThinkEnd || performance.now()) - (entry.tFirst || entry.t0)) / 1000;
    entry.summaryText.textContent = thinking && !final ? 'Thinking…' : `Reasoning · ${secs < 1 ? '<1' : nf(secs, secs < 10 ? 1 : 0)} s`;
  }
  renderMarkdown(entry.body, answer, entry.md, { streaming: !final });
  entry.waiting.hidden = final || !!entry.raw.trim();
  // blinking cursor at the end of the last text block while streaming
  entry.body.querySelector('.cursor')?.classList.remove('cursor');
  if (!final && answer) {
    let last = entry.body.lastElementChild;
    const container = (n) => /^(UL|OL|BLOCKQUOTE)$/.test(n.tagName) || (n.tagName === 'LI' && /^(UL|OL)$/.test(n.lastElementChild?.tagName));
    while (last && container(last) && last.lastElementChild) last = last.lastElementChild;
    if (last && /^(P|LI|H\d)$/.test(last.tagName)) last.classList.add('cursor');
  }
  if (gen?.entry === entry) updateStats();
  stickToBottom();
}

function scheduleRender(entry) {
  if (!entry.raf) entry.raf = requestAnimationFrame(() => renderEntry(entry));
}

const STOP_TEXT = { eos: 'finished', length: 'hit the max-token limit', ctx: 'context full', abort: 'stopped by you', max_steps: 'reached the max number of tool rounds' };
const fmtMs = (ms) => (ms >= 1000 ? `${nf(ms / 1000, 1)} s` : `${Math.round(ms || 0)} ms`);

function statsTitle(s) {
  const lines = [`Generated ${nf(s.genTokens)} tokens at ${fmtRate(s.decodeTokS)} tok/s (${nf(s.decodeMs / 1000, 1)} s)`];
  if (s.promptTokens) {
    const fresh = s.promptTokens - (s.cachedTokens || 0);
    lines.push(`Prompt: ${nf(s.promptTokens)} tokens${s.cachedTokens ? `, ${nf(s.cachedTokens)} reused from cache` : ''}; processed ${nf(fresh)} at ${fmtRate(s.prefillTokS)} tok/s (${nf(s.prefillMs / 1000, 2)} s)`);
  }
  if (s.images) lines.push(`Images: ${s.images}${s.imageTokens ? ` (${nf(s.imageTokens)} tokens)` : ''}${s.imageEncodeMs ? `, encoded in ${fmtMs(s.imageEncodeMs)}` : ', from cache'}`);
  if (s.steps) lines.push(`Agent: ${s.steps} step${s.steps === 1 ? '' : 's'}, ${s.toolCalls} tool call${s.toolCalls === 1 ? '' : 's'} taking ${fmtMs(s.toolMs)}${s.constraintMs ? `, constrained decoding ${fmtMs(s.constraintMs)}` : ''}`);
  if (STOP_TEXT[s.stopReason]) lines.push(`Stop: ${STOP_TEXT[s.stopReason]}`);
  return lines.join('\n');
}

function finishEntry(entry, stats, error) {
  entry.node.removeAttribute('aria-busy');
  entry.stats = stats;
  document.querySelectorAll('.msg .regen, .msg .continue').forEach((b) => b.remove());
  cancelAnimationFrame(entry.raf);
  renderEntry(entry, true);
  const meta = entry.meta;
  meta.hidden = false;
  const isLast = chat.at(-1) === entry;
  const items = [copyButton(() => entry.content || entry.raw, 'Copy response')];
  if (isLast) {
    items.push(el('button', { type: 'button', class: 'btn ghost icon regen', title: 'Regenerate response', 'aria-label': 'Regenerate response', onclick: regenerate }, icon('redo')));
    if (!error && !entry.agent && entry.tokens > 0 && (stats?.stopReason === 'abort' || stats?.stopReason === 'length')) {
      items.push(el('button', { type: 'button', class: 'btn ghost continue', title: 'Continue this response', onclick: () => continueEntry(entry) }, icon('play'), el('span', { text: 'Continue' })));
    }
  }
  if (stats && stats.genTokens > 0) {
    const tools = stats.toolCalls ? ` · ${stats.toolCalls} tool call${stats.toolCalls === 1 ? '' : 's'} (${fmtMs(stats.toolMs)})` : '';
    const imgs = stats.images ? ` · ${stats.images} image${stats.images > 1 ? 's' : ''}${stats.imageEncodeMs ? ` (${fmtMs(stats.imageEncodeMs)})` : ''}` : '';
    const text = `${nf(stats.genTokens)} tokens · ${fmtRate(stats.decodeTokS)} tok/s${stats.steps > 1 ? ` · ${stats.steps} steps` : ''}${tools}${imgs}` + (stats.stopReason === 'abort' ? ' · stopped' : '');
    items.push(el('span', { class: 'msg-stats', title: statsTitle(stats), text }));
  }
  meta.replaceChildren(...items);
  entry.node.querySelector('.notice')?.remove();
  entry.pending.hidden = true;
  let notice = null;
  if (error) {
    notice = el('p', { class: 'notice err', role: 'alert' }, `Generation failed: ${error.message || error}`);
    const msg = String(error.message || error);
    if (error.code === 'model-read' || /failed to fetch|networkerror|network error|load failed/i.test(msg)) {
      // weights read from the model file while generating (e.g. Qwen4's n-gram table over HTTP) couldn't be read
      const detail = error.code === 'model-read' ? msg : `a request to the server failed (${msg})`;
      notice = el('p', { class: 'notice err', role: 'alert' },
        `Generation stopped: part of the model is read from the model file while generating, and ${error.code === 'model-read' ? 'that read failed' : 'a read failed'}. `,
        el('details', {}, el('summary', { text: 'Technical details' }), el('span', { text: detail })),
        isLast ? el('button', { type: 'button', class: 'btn', text: 'Retry', onclick: regenerate }) : null,
        source.kind === 'url' ? el('button', { type: 'button', class: 'btn ghost', text: 'Load from local files instead', onclick: () => openPicker('pk-other') }) : null);
    }
    if (entry.badImages?.length) {
      const n = entry.badImages.length;
      notice = el('p', { class: 'notice err', role: 'alert' },
        `${n === 1 ? 'An image' : `${n} images`} in this chat couldn't be read (${String(error.message || error).replace(/\.$/, '')}). ${n === 1 ? 'It is' : 'They are'} left out from now on.`,
        isLast ? el('button', { type: 'button', class: 'btn', text: n === 1 ? 'Remove image & retry' : 'Remove images & retry', onclick: () => removeBadImagesAndRetry(entry) }) : null);
    }
  } else if (stats?.stopReason === 'length') {
    notice = el('p', { class: 'notice' }, `Reached the max‑token limit (${nf(settings.maxTokens)}). Continue, or raise “Max new tokens” in Settings.`);
  } else if (stats?.stopReason === 'max_steps') {
    const n = stats.steps || 0;
    notice = el('p', { class: 'notice' }, `Stopped after ${n} tool round${n === 1 ? '' : 's'} (the limit). Raise “Max tool rounds” in the Tools settings, or ask again.`,
      el('button', { type: 'button', class: 'btn', text: 'Open Tools settings', onclick: async () => { (await getToolsUi()).openPanel(); $('tools-max-steps')?.focus(); } }));
  } else if (stats?.stopReason === 'ctx') {
    notice = el('p', { class: 'notice' }, 'The context window is full. Start a new chat to continue (or reload with a longer context in Settings).');
  }
  if (notice) entry.body.after(notice);
  if (!entry.raw.trim() && !error) entry.body.replaceChildren(el('p', { class: 'muted', text: stats?.stopReason === 'abort' ? '(stopped before any output)' : '(empty response)' }));
  stickToBottom();
}

// ---------- generation ----------
const brokenImages = new WeakSet(); // image blobs the engine couldn't decode: left out of later turns
const withoutBroken = (content) => {
  if (!Array.isArray(content)) return content;
  const kept = content.filter((x) => x.type !== 'image' || !brokenImages.has(x.image));
  return kept.some((x) => x.type === 'image') ? kept : kept.map((x) => x.text ?? '').join('');
};
function buildMessages(uptoIndex) {
  const msgs = [];
  if (settings.systemPrompt.trim()) msgs.push({ role: 'system', content: settings.systemPrompt.trim() });
  for (let k = 0; k < uptoIndex; k++) {
    const m = chat[k];
    if (m.role === 'user') msgs.push({ role: 'user', content: withoutBroken(m.content) });
    else if (m.agentMessages && settings.tools.enabled) msgs.push(...m.agentMessages);
    else if (m.content?.trim()) msgs.push({ role: 'assistant', content: m.content });
  }
  return msgs;
}

function genOptions(signal, enableThinking) {
  const s = settings.sampling[enableThinking ? 'thinking' : 'normal'];
  const o = {
    maxTokens: settings.maxTokens, temperature: s.temperature, topK: s.topK, topP: s.topP, minP: s.minP,
    repetitionPenalty: settings.repetitionPenalty, enableThinking, signal,
  };
  if (settings.seed !== '' && settings.seed != null) o.seed = Number(settings.seed);
  return o;
}

// Tokens of this answer that stay in the conversation (reasoning is dropped from history).
const keptTokens = (e) => (e.thinkClosed ? e.tokens - e.thinkTokens : e.enableThinking ? 0 : e.tokens);

async function runGeneration(entry, { cont = false } = {}) {
  const controller = new AbortController();
  let resolveDone;
  gen = { controller, entry, done: new Promise((r) => { resolveDone = r; }) };
  document.querySelectorAll('.msg .regen, .msg .continue').forEach((b) => b.remove());
  entry.node.setAttribute('aria-busy', 'true');
  entry.node.querySelector('.notice')?.remove();
  entry.meta.hidden = true;
  updateComposer();
  updateChip();
  announce(cont ? 'Continuing response…' : 'Generating response…');
  const prev = cont ? entry.stats : null;
  if (!cont) entry.enableThinking = settings.thinking;
  const history = buildMessages(chat.indexOf(entry));
  entry.t0 = performance.now();
  entry.tFirst = 0;
  let stats = null, error = null;
  const images = history.flatMap((m) => (Array.isArray(m.content) ? m.content.filter((x) => x.type === 'image').map((x) => x.image) : []));
  // the message is posted right away; the image add-on (vision projector) may still be loading
  if (images.length && !engine.info?.vision) {
    updateStats();
    const ok = await ensureVision();
    if (!ok || gen?.entry !== entry || controller.signal.aborted) {
      return finishGeneration(entry, controller.signal.aborted ? localStats(entry, 'abort') : null,
        controller.signal.aborted ? null : new Error('the image add-on (vision projector) isn\'t loaded'), resolveDone);
    }
    entry.t0 = performance.now();
  }
  if (settings.tools.enabled && !cont && !images.length) {
    entry.agent = true;
    const tu = await getToolsUi();
    const r = await tu.run(entry, history, genOptions(controller.signal, entry.enableThinking), {
      onToken: () => { if (!entry.tFirst) entry.tFirst = performance.now(); entry.tokens++; },
      onThinking: (on) => {
        entry.reasoning.classList.toggle('live', on);
        if (!entry.userToggled) entry.reasoning.open = on;
        entry.summaryText.textContent = on ? 'Thinking…' : 'Reasoning';
      },
      onRender: (final) => { entry.waiting.hidden = final || !!entry.body.textContent.trim(); if (gen?.entry === entry) updateStats(); stickToBottom(); },
    }).catch((e) => ({ error: e }));
    stats = r.stats || null;
    error = r.error || null;
    if (error) console.error(error);
    entry.agentMessages = r.messages;
    entry.reasoning.classList.remove('live');
    if (!entry.userToggled) entry.reasoning.open = false;
    entry.summaryText.textContent = 'Reasoning'; // also after a stop (step limit, Stop) mid-thought
    if (!stats && !error) stats = localStats(entry, controller.signal.aborted ? 'abort' : 'eos');
    if (stats) ctxUsed = Math.max(0, stats.ctxUsed ?? (stats.promptTokens || 0) + (stats.genTokens || 0));
    return finishGeneration(entry, stats, error, resolveDone);
  }
  try {
    let input = history, opts = genOptions(controller.signal, entry.enableThinking);
    if (cont) {
      // continue the cut-off answer: the chat prompt plus the partial answer, as a raw prompt
      // (the model's own template: Qwen3.5 trims contents and opens <think> in the generation prompt)
      const { formatChat, templateFor } = await import('../src/js/chat-template.js');
      input = formatChat(history, { enableThinking: entry.enableThinking, template: templateFor(engine.info?.config) }) + entry.raw;
      opts = { ...opts, raw: true, images };
    }
    opts.onImage = (p) => { entry.imageProgress = p; updateStats(); };
    for await (const ev of engine.generate(input, opts)) {
      if (ev.type === 'token') {
        if (!entry.tFirst) entry.tFirst = performance.now();
        entry.tokens++;
        entry.raw += ev.text ?? '';
        if (!entry.thinkClosed && entry.raw.slice(-((ev.text?.length || 0) + 8)).includes('</think>')) {
          entry.thinkClosed = true;
          entry.thinkTokens = entry.tokens;
        }
        scheduleRender(entry);
      } else if (ev.type === 'done') {
        stats = ev.stats || null;
      } else if (ev.type === 'image') {
        entry.imageStatus = ev;
        if (ev.status === 'encoding') announce(`Reading image ${ev.index} of ${ev.count}…`);
        updateStats();
      }
    }
  } catch (e) {
    if (e?.name === 'AbortError' || controller.signal.aborted) stats = stats || localStats(entry, 'abort');
    else { error = e; console.error(e); }
  }
  if (error && images.length) entry.badImages = await findBadImages(images);
  if (!stats && !error) stats = localStats(entry, controller.signal.aborted ? 'abort' : 'eos');
  if (stats) {
    ctxUsed = (stats.promptTokens || 0) + (stats.genTokens || 0) - (entry.thinkClosed ? entry.thinkTokens : entry.enableThinking ? stats.genTokens || 0 : 0);
    if (prev) stats = { ...stats, genTokens: (prev.genTokens || 0) + (stats.genTokens || 0) };
    ctxUsed = Math.max(0, ctxUsed);
  }
  finishGeneration(entry, stats, error, resolveDone);
}

function finishGeneration(entry, stats, error, resolveDone) {
  const hadFocus = document.activeElement === sendBtn;
  gen = null;
  try {
    finishEntry(entry, stats, error);
  } finally {
    updateComposer();
    updateChip();
    updateStats();
    if (hadFocus || document.activeElement === document.body || !document.activeElement) prompt.focus();
    const text = plainText(entry.content);
    announce(error ? 'Generation failed.'
      : `${stats?.stopReason === 'abort' ? 'Stopped. ' : ''}${text ? `${shortName(source)}: ${text.slice(0, 150)}${text.length > 150 ? '…' : ''}` : 'No answer.'}`);
    resolveDone();
  }
}

// ---------- tools (lazy) ----------
let toolsUi = null;
async function getToolsUi() {
  if (!toolsUi) {
    const { createToolsUi } = await import('./tools-ui.js');
    toolsUi = createToolsUi({
      el, icon, $, announce, nf, settings, saveSettings, backend, copyButton,
      getEngine: () => engine,
      onChange: updateToolsToggle,
    });
  }
  return toolsUi;
}

// ---------- Code mode (lazy: web/code-ui.js) ----------
let codeUi = null;
async function getCodeUi() {
  if (!codeUi) {
    const { createCodeUi } = await import('./code-ui.js');
    codeUi = createCodeUi({
      el, icon, $, announce, nf, copyButton,
      getEngine: () => (loading ? null : engine),
      isBusy: () => !!gen,
      onExit: () => { setMode('chat'); if (!engine) $('load-btn').focus(); },
    });
  }
  return codeUi;
}
async function setMode(mode) {
  const code = mode === 'code';
  document.body.dataset.mode = code ? 'code' : 'chat';
  $('code-view').hidden = !code;
  $('code-mode').setAttribute('aria-pressed', String(code));
  history.replaceState(null, '', code ? '#code' : location.pathname + location.search);
  if (code) (await getCodeUi()).show();
  else if (engine) prompt.focus();
}
$('code-mode').addEventListener('click', () => setMode(document.body.dataset.mode === 'code' ? 'chat' : 'code'));

// tools aren't offered in chats with images yet (the reply is a plain answer)
const chatHasImages = () => attachments.length > 0 || chat.some((m) => m.images?.some((a) => !brokenImages.has(a.blob)));
function updateToolsToggle() {
  const b = $('tools-toggle');
  const on = settings.tools.enabled;
  const blocked = chatHasImages();
  b.setAttribute('aria-pressed', String(on));
  if (blocked) b.setAttribute('aria-disabled', 'true'); else b.removeAttribute('aria-disabled');
  const n = toolsUi ? toolsUi.enabledCount() : Object.values(settings.tools.builtin).filter(Boolean).length;
  $('tools-count').textContent = on ? String(n) : '';
  $('tools-count').hidden = !on || blocked;
  b.title = blocked ? 'Tools aren\'t available in chats with images yet. Start a new chat to use tools.'
    : on ? `Tools on: the model can call ${n} tool${n === 1 ? '' : 's'}. Click to turn off.` : 'Tools off. Click to let the model call tools (calculator, time, MCP servers…).';
  updateSuggestions();
}

$('tools-toggle').addEventListener('click', async () => {
  if ($('tools-toggle').getAttribute('aria-disabled') === 'true') { announce($('tools-toggle').title); return; }
  settings.tools.enabled = !settings.tools.enabled;
  saveSettings();
  updateToolsToggle();
  announce(settings.tools.enabled ? 'Tools on' : 'Tools off');
  if (settings.tools.enabled) (await getToolsUi()).prepare().then(updateToolsToggle);
});
$('tools-config').addEventListener('click', async () => (await getToolsUi()).openPanel());

function localStats(entry, stopReason) {
  const now = performance.now();
  const decodeMs = entry.tFirst ? now - entry.tFirst : 0;
  return {
    promptTokens: 0, genTokens: entry.tokens, prefillMs: (entry.tFirst || now) - entry.t0, decodeMs,
    prefillTokS: 0, decodeTokS: entry.tokens > 1 && decodeMs ? (entry.tokens - 1) / (decodeMs / 1000) : 0, stopReason,
  };
}

async function stopGeneration() {
  if (!gen) return;
  const g = gen;
  g.controller.abort();
  await g.done;
}

async function send(text) {
  text = text.trim();
  const images = attachments.slice();
  if ((!text && !images.length) || !engine || gen || loading) return;
  if (codeUi?.busy) { showNotice('Code mode is still generating: stop it there or wait for it to finish.'); return; }
  // images need the add-on: its download starts now if the user hasn't answered the prompt yet; an unknown
  // projector (the user has to pick the file) keeps the message in the composer until it's chosen
  if (images.length && !engine.info?.vision && !visionPromise) {
    if (!knownProjector()) { askVision(); return; }
    startVision();
  }
  attachments = [];
  renderAttachments();
  addUserMessage(text, images);
  const entry = addAssistantMessage();
  prompt.value = '';
  autoGrow();
  stickToBottom(true);
  updateToolsToggle();
  updateSuggestions();
  runGeneration(entry);
}

function regenerate() {
  if (gen || !engine) return;
  const last = chat.at(-1);
  if (last?.role !== 'assistant') return;
  chat.pop();
  last.node.remove();
  const entry = addAssistantMessage();
  stickToBottom(true);
  runGeneration(entry);
}

function continueEntry(entry) {
  if (gen || !engine || chat.at(-1) !== entry) return;
  stickToBottom(true);
  runGeneration(entry, { cont: true });
}

async function newChat() {
  await stopGeneration();
  chat.length = 0;
  $('messages').replaceChildren();
  try { engine?.reset(); } catch (e) { console.warn(e); }
  ctxUsed = 0;
  updateStats();
  showView();
  updateToolsToggle();
  announce('New chat started.');
  prompt.focus();
}

// ---------- stats ----------
const pctOf = (done, total) => (total > 0 ? Math.min(100, Math.floor((100 * done) / total)) : null);
/** The slow step before the first token, for the status line and the pending reply: { text, pct } (pct null = no bar). */
function pendingStep(g) {
  if (!g || g.tFirst) return null;
  if (visionLoad) {
    const v = visionLoad, pct = pctOf(v.loaded, v.total);
    return { text: v.phase === 'download' && !v.cached ? `Downloading the image add-on${pct != null ? ` ${pct}%` : '…'}${v.total ? ` of ${fmtBytes(v.total)}` : ''}` : `Loading the image add-on${pct != null ? ` ${pct}%` : '…'}`, pct: pct ?? -1 };
  }
  if (visionPromise) return { text: 'Waiting for the image add-on…', pct: -1 };
  const im = g.imageStatus?.status === 'encoding' ? g.imageStatus : null, ip = g.imageProgress;
  if (im) {
    const pct = ip?.total ? pctOf(ip.done, ip.total) : null;
    return { text: `Reading image${im.count > 1 ? ` ${im.index} of ${im.count}` : ''}…${pct != null ? ` ${pct}%` : ''}`, pct: pct ?? -1 };
  }
  const secs = (performance.now() - g.t0) / 1000;
  return { text: `Reading prompt… ${nf(secs, 1)} s`, pct: null, quiet: secs < 0.8 };
}
function updatePending(g, step) {
  const p = g?.pending;
  if (!p) return;
  p.hidden = !step || step.quiet;
  if (p.hidden) { if (step && !g.tFirst) g.waiting.hidden = false; return; }
  p.querySelector('.pending-text').textContent = step.text;
  const bar = p.querySelector('.mini-bar');
  bar.hidden = step.pct == null;
  bar.classList.toggle('indeterminate', step.pct === -1);
  bar.firstChild.style.width = step.pct >= 0 ? step.pct + '%' : '';
  g.waiting.hidden = true;
}
// Status line: live numbers while generating, otherwise just the context meter.
function updateStats() {
  const box = $('stats');
  const ctx = engine?.info?.ctx;
  const parts = [];
  const g = gen?.entry;
  const step = pendingStep(g);
  if (g) {
    updatePending(g, step);
    const now = performance.now();
    if (step) parts.push(el('span', { text: step.text }));
    else {
      const dt = (now - g.tFirst) / 1000;
      parts.push(el('span', {}, el('b', { text: fmtRate(g.tokens > 1 && dt > 0 ? (g.tokens - 1) / dt : 0) }), ' tok/s'));
      parts.push(el('span', { text: `${nf(g.tokens)} tokens` }));
      parts.push(el('span', { class: 'opt', text: `first token after ${nf((g.tFirst - g.t0) / 1000, 2)} s` }));
    }
  } else if (visionLoad) {
    const v = visionLoad, pct = pctOf(v.loaded, v.total);
    parts.push(el('span', { text: `${v.phase === 'download' && !v.cached ? 'Downloading' : 'Loading'} the image add-on${pct != null ? ` ${pct}%` : '…'}${v.total && v.phase === 'download' ? ` of ${fmtBytes(v.total)}` : ''}` }));
  }
  if (engine && ctx) {
    const used = ctxUsed + (g ? keptTokens(g) : 0);
    const frac = Math.min(1, used / ctx);
    const meter = el('span', { class: 'ctx-meter' + (frac > 0.85 ? ' high' : ''), 'aria-hidden': 'true' }, el('span'));
    meter.firstChild.style.width = (frac * 100).toFixed(1) + '%';
    parts.push(el('span', { class: 'ctx', title: 'Conversation length / context window, in tokens. Reasoning is not kept in the history, so it does not count.' },
      meter, `${nf(used)} / ${nf(ctx)} context`));
  }
  box.replaceChildren(...parts);
}
setInterval(() => { if (gen && !gen.entry.tFirst) updateStats(); }, 250);

// ---------- scrolling ----------
let stick = true;
function stickToBottom(force = false) {
  if (force) stick = true;
  if (stick) scroller.scrollTop = scroller.scrollHeight;
  updateJump();
}
function updateJump() {
  const far = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight > 80;
  $('jump').hidden = !far || $('messages').hidden;
}
scroller.addEventListener('scroll', () => {
  stick = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 40;
  updateJump();
}, { passive: true });
$('jump').addEventListener('click', () => {
  stick = true;
  scroller.scrollTo({ top: scroller.scrollHeight, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  prompt.focus();
});

// ---------- composer ----------
function autoGrow() {
  prompt.style.height = 'auto';
  prompt.style.height = Math.min(prompt.scrollHeight, innerHeight * 0.4) + 'px';
}
function updateComposer() {
  const generating = !!gen;
  sendBtn.classList.toggle('stop', generating);
  sendBtn.replaceChildren(icon(generating ? 'stop' : 'send'));
  sendBtn.setAttribute('aria-label', generating ? 'Stop generating' : 'Send message');
  sendBtn.title = generating ? 'Stop (Esc)' : 'Send (Enter)';
  sendBtn.disabled = !generating && (!engine || loading || (!prompt.value.trim() && !attachments.length));
  $('attach').hidden = !visionCapable();
  $('attach').disabled = generating;
  prompt.placeholder = engine && !loading ? `Message ${shortName(source)}…` : loading ? 'Model loading… you can type ahead' : 'Load the model to start chatting';
  $('composer').classList.toggle('inactive', !engine || loading);
  $('new-chat').disabled = !engine || loading;
  document.querySelectorAll('.msg .regen, .msg .continue').forEach((b) => { b.disabled = generating; });
}
prompt.addEventListener('input', () => { autoGrow(); updateComposer(); });
prompt.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    if (!gen) send(prompt.value);
  } else if (e.key === 'Escape' && gen) {
    e.preventDefault();
    stopGeneration();
  }
});
$('composer').addEventListener('submit', (e) => {
  e.preventDefault();
  if (gen) stopGeneration(); else send(prompt.value);
});

function updateThinking() {
  const b = $('thinking');
  b.setAttribute('aria-pressed', String(settings.thinking));
  b.title = settings.thinking
    ? 'Thinking on: the model reasons step by step before answering (slower). Click to turn off.'
    : 'Thinking off: answers directly. Click to let the model reason first (slower).';
}
$('thinking').addEventListener('click', () => {
  settings.thinking = !settings.thinking;
  saveSettings();
  updateThinking();
  announce(settings.thinking ? 'Thinking mode on' : 'Thinking mode off');
});

$('new-chat').addEventListener('click', newChat);
document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'o') { e.preventDefault(); if (engine && !loading) newChat(); }
  // Esc stops generation from anywhere on the page (dialogs handle their own Esc)
  else if (e.key === 'Escape' && gen && !e.defaultPrevented && !document.querySelector('dialog[open]')) { e.preventDefault(); stopGeneration(); }
});

const SUGGESTIONS = [
  ['Explain WebAssembly SIMD', 'in two short paragraphs'],
  ['Write a JavaScript debounce function', 'with a usage example'],
  ['What is the capital of France?', 'a quick factual check'],
  ['Give me 3 ideas for a weekend project', 'something I can build in a day'],
];
/** Empty-chat suggestions; the first ones show what the loaded model can do (images, tools). */
function updateSuggestions() {
  const list = [];
  if (visionCapable()) list.push(['Describe an image', 'attach a photo or screenshot', () => $('image-input').click()]);
  if (settings.tools.enabled && !chatHasImages()) list.push(['What is 23 × 47 + 12?', 'the model can use the calculator tool', () => send('What is 23 * 47 + 12?')]);
  for (const [title, sub] of SUGGESTIONS) if (list.length < 4) list.push([title, sub, () => send(sub.startsWith('a quick') ? title : `${title} ${sub}`)]);
  $('suggestions').replaceChildren(...list.map(([title, sub, fn]) => el('button', { type: 'button', onclick: fn }, title, el('small', { text: sub }))));
}

// ---------- onboarding actions ----------
$('load-btn').addEventListener('click', () => loadModel(source));
$('retry-btn').addEventListener('click', () => loadModel(source));
$('override-btn').addEventListener('click', () => loadModel({ ...source, tabOverride: true }));
$('use-cpu-btn').addEventListener('click', () => {
  settings.backend = 'wasm';
  saveSettings();
  announce('Compute set to CPU.');
  loadModel(source);
});
$('back-btn').addEventListener('click', () => { delete $('onboard').dataset.forced; showView(); prompt.focus(); });
$('error-sources').addEventListener('click', () => openPicker());
$('choose-model').addEventListener('click', () => openPicker());
// storage quota error (Firefox): free space, ask for persistent storage, or use a local file
$('quota-delete-btn').addEventListener('click', () => openPicker('pk-cached'));
$('quota-file-btn').addEventListener('click', () => openPicker('pk-other'));
$('quota-persist-btn').addEventListener('click', async () => {
  const granted = await backend.requestPersistence?.().catch(() => false);
  let fits = false;
  if (granted && source.kind === 'url' && source.size) fits = !!(await backend.checkQuota?.(source.size).then(() => true, () => false));
  const msg = !granted ? 'The browser declined persistent storage (Firefox asks in a prompt next to the address bar; it may also refuse for sites you rarely visit).'
    : fits ? 'Persistent storage granted: the model fits now. Press Try again.'
      : 'Persistent storage granted, but the model still doesn\'t fit: delete other downloaded models or load a local file.';
  $('quota-status').textContent = msg;
  announce(msg);
  refreshStorage();
  if (fits) $('retry-btn').focus();
});

function openPicker(section) {
  if (!picker) { alert('The model picker could not be loaded.'); return; }
  picker.open(section);
}

async function clearCache() {
  if (source.kind !== 'url') return;
  if (!confirm(`Delete the cached model (${modelName(source)}) from this browser? It will be downloaded again next time.`)) return;
  try {
    await backend.deleteCachedModel(source.url);
    announce('Cached model deleted.');
  } catch (e) {
    alert('Could not delete the cached model: ' + (e.message || e));
  }
  await refreshCacheState();
}
$('clear-cache-onboard').addEventListener('click', clearCache);
$('clear-cache').addEventListener('click', clearCache);

// drag & drop a .gguf anywhere
let dragDepth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth++; $('drop').hidden = false; });
addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; $('drop').hidden = true; } });
addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  $('drop').hidden = true;
  const f = e.dataTransfer.files?.[0];
  if (!f) return;
  if (loading) return;
  if (addAttachments(e.dataTransfer.files)) return;
  if (/mmproj/i.test(f.name) && visionCapable()) { startVision(f); return; }
  // only model files open the picker; anything else gets a notice where the user is looking
  if (!/\.gguf$/i.test(f.name)) {
    showNotice(`${f.name} isn't a model or an image. Drop a .gguf model file to load it${visionCapable() ? ', or an image to attach it' : ''}.`);
    return;
  }
  const ggufs = [...e.dataTransfer.files].filter((x) => /\.gguf$/i.test(x.name));
  if (picker && ggufs.length > 1) { picker.useFile(ggufs); return; } // the parts of a split GGUF
  if (picker) picker.useFile(f); // checks the GGUF header first
  else loadModel({ kind: 'file', file: f, name: f.name.replace(/\.gguf$/i, ''), size: f.size });
});

// ---------- images (Qwen3.5 / Qwen4 + its vision projector) ----------
const visionCapable = () => !!engine?.loadVision && ['qwen35', 'qwen4exp'].includes(engine?.info?.config?.arch);
function renderAttachments() {
  const box = $('attachments');
  box.hidden = !attachments.length;
  const n = attachments.length;
  box.replaceChildren(...attachments.map((a, i) => {
    const label = n > 1 ? `Remove image ${i + 1} of ${n}` : 'Remove image';
    return el('span', { class: 'thumb' },
      el('img', { src: a.url, alt: n > 1 ? `Image ${i + 1} of ${n} (${a.name})` : a.name }),
      el('button', { type: 'button', class: 'thumb-x', title: `${label} (${a.name})`, 'aria-label': label, onclick: () => removeAttachment(i) }, icon('x')));
  }));
  updateComposer();
  updateToolsToggle();
}
async function decodable(blob) {
  try { const b = await createImageBitmap(blob); b.close?.(); return true; } catch { return false; }
}
/** Attach the image files among `files`; true if there were any (even if this model can't take them). */
function addAttachments(files) {
  const imgs = [...(files || [])].filter((x) => x.type?.startsWith('image/'));
  if (!imgs.length) return false;
  if (!visionCapable()) {
    showNotice(engine ? `${shortName(source)} doesn't take images (image input needs a Qwen3.5 or Qwen4 model).` : 'Load a Qwen3.5 or Qwen4 model to attach images.');
    return true;
  }
  (async () => {
    // an image the browser can't decode would break every later turn of the chat: refuse it here
    const ok = [], bad = [];
    for (const x of imgs) ((await decodable(x)) ? ok : bad).push(x);
    if (bad.length) showNotice(`Couldn't read ${bad.map((x) => x.name || 'the pasted image').join(', ')}: ${bad.length === 1 ? 'it isn\'t a valid image' : 'they aren\'t valid images'} (or the format isn't supported by this browser).`);
    if (!ok.length) return;
    for (const x of ok) attachments.push({ blob: x, url: URL.createObjectURL(x), name: x.name || 'pasted image' });
    renderAttachments();
    announce(`${ok.length} image${ok.length > 1 ? 's' : ''} attached.`);
    prompt.focus();
    if (!engine.info?.vision && !visionPromise) askVision();
  })();
  return true;
}
function removeAttachment(i) {
  URL.revokeObjectURL(attachments[i].url);
  attachments.splice(i, 1);
  renderAttachments();
  prompt.focus();
}
/** After an image error: which of these images can't be decoded. They're marked and left out of later turns. */
async function findBadImages(blobs) {
  const bad = [];
  for (const blob of blobs) if (!(await decodable(blob))) { brokenImages.add(blob); bad.push(blob); }
  for (const m of chat) {
    for (const a of m.images || []) {
      if (!brokenImages.has(a.blob) || !a.img?.isConnected) continue;
      a.img.closest('.img-btn').replaceWith(el('span', { class: 'img-removed img-bad', text: `${a.name || 'An image'} couldn't be read; it is left out` }));
    }
  }
  updateToolsToggle();
  return bad;
}
function removeBadImagesAndRetry(entry) {
  if (chat.at(-1) !== entry || gen) return;
  for (const m of chat) {
    if (!m.images?.some((a) => brokenImages.has(a.blob))) continue;
    m.node.querySelectorAll('.img-bad').forEach((s) => { s.textContent = s.textContent.replace(/ couldn't be read; it is left out$/, ' removed: it couldn\'t be read'); s.classList.remove('img-bad'); });
    m.images = m.images.filter((a) => !brokenImages.has(a.blob));
    m.content = withoutBroken(m.content);
  }
  announce('Image removed. Retrying.');
  regenerate();
}

// The model's vision projector (the "image add-on"): paired with the model (catalog, models/ folder, Hugging Face
// repo), else the user picks the mmproj file. Loaded (downloaded and cached like models) once per engine; the user
// is asked before it downloads, when the first image is attached.
let visionPromise = null; // Promise<boolean> while / once the projector loads for this engine
const knownProjector = () => models?.projectorFor(source, localModels || []) ?? null;
async function projectorCached(proj) {
  try { return !!(await backend.listCachedModels?.())?.some((c) => c.complete && c.url === new URL(proj.url, location.href).href); } catch { return false; }
}
async function askVision() {
  const proj = knownProjector();
  if (!proj) {
    const file = await askProjector();
    if (file) startVision(file);
    else if (!engine.info?.vision && !visionPromise) clearAttachments('Images removed: they need the vision projector file.');
    return;
  }
  if (await projectorCached(proj)) { startVision(); return; }
  if (engine.info?.vision || visionPromise) return;
  const size = proj.size ? `${fmtBytes(proj.size)} ` : '';
  const local = localModels?.some((m) => m.url === proj.url);
  showNotice(`Image input needs a one-time ${size}add-on (the vision projector)${local ? ', copied from this machine' : ''}. It is kept in this browser for later.`, {
    actions: [['Download', () => startVision()], ['Cancel', () => { if (!visionPromise) clearAttachments('Images removed.'); }]],
  });
}
function clearAttachments(msg) {
  for (const a of attachments) URL.revokeObjectURL(a.url);
  attachments = [];
  renderAttachments();
  announce(msg);
}
function startVision(file) {
  if (engine.info?.vision) return (visionPromise = Promise.resolve(true));
  if (visionPromise) return visionPromise;
  const proj = file ? null : knownProjector();
  if (!file && !proj) return Promise.resolve(false);
  if (!$('notice').hidden && /add-on|projector/.test($('notice').textContent)) hideNotice();
  const eng = engine;
  const p = (file ? loadProjector(file) : loadProjector(proj.url, proj)).then((ok) => {
    if (!ok && visionPromise === p) visionPromise = null;
    return ok && engine === eng;
  });
  visionPromise = p;
  updateStats();
  return p;
}
async function ensureVision() {
  if (engine.info?.vision) return true;
  return startVision();
}
async function loadProjector(input, meta = { name: input.name, size: input.size }) {
  visionLoad = { phase: typeof input === 'string' ? 'download' : 'load', loaded: 0, total: meta.size || 0, name: meta.name };
  updateStats();
  updateComposer();
  announce('Loading the image add-on (vision projector)…');
  try {
    await engine.loadVision(input, { onProgress: (p) => { visionLoad = { ...visionLoad, ...p }; updateStats(); } });
    announce('Image add-on loaded.');
    return true;
  } catch (e) {
    console.warn('vision projector:', e);
    showNotice(`Could not load the image add-on (vision projector ${meta.name || 'mmproj'}): ${e.message || e}`);
    return false;
  } finally {
    visionLoad = null;
    updateStats();
    updateComposer();
  }
}
function askProjector() {
  return new Promise((resolve) => {
    const input = $('mmproj-input');
    const done = (x) => { input.onchange = null; hideNotice(); resolve(x); };
    input.onchange = () => { const x = input.files?.[0]; input.value = ''; done(x || null); };
    const n = $('notice');
    n.replaceChildren(icon('warn'), el('p', { text: `To read images, ${shortName(source)} needs its vision projector: an mmproj .gguf file from the model's repository (e.g. mmproj-…-Q8_0.gguf).` }),
      el('button', { type: 'button', class: 'btn', text: 'Choose projector file…', onclick: () => input.click() }),
      el('button', { type: 'button', class: 'btn ghost', text: 'Cancel', onclick: () => done(null) }));
    n.hidden = false;
    clearTimeout(noticeTimer);
  });
}
$('attach').addEventListener('click', () => $('image-input').click());
$('image-input').addEventListener('change', (e) => { addAttachments(e.target.files); e.target.value = ''; });
prompt.addEventListener('paste', (e) => {
  const files = [...(e.clipboardData?.files || [])];
  if (files.some((x) => x.type?.startsWith('image/'))) { e.preventDefault(); addAttachments(files); }
});

// ---------- settings dialog ----------
const NUM_FIELDS = {
  temperature: [0, 2], topP: [0, 1], topK: [0, 1000], minP: [0, 1],
  repetitionPenalty: [1, 2], maxTokens: [1, 32768],
};
const SAMPLING_KEYS = ['temperature', 'topP', 'topK', 'minP'];
let editMode = 'normal';

function fillSettings() {
  const s = settings.sampling[editMode];
  for (const k of SAMPLING_KEYS) $(k).value = s[k];
  $('repetitionPenalty').value = settings.repetitionPenalty;
  $('maxTokens').value = settings.maxTokens;
  $('seed').value = settings.seed;
  $('systemPrompt').value = settings.systemPrompt;
  $('threads').value = String(settings.threads);
  $('backend').value = settings.backend;
  updateBackendHint();
  buildGpuMemOptions();
  buildMacRam();
  buildCtxOptions();
  const cat = source.kind === 'url' ? models?.catalogEntry(source.url, source.size) : null;
  const quant = cat?.quant || source.quant || (models ? models.quantFromName(source.kind === 'file' ? source.file.name : models.fileName(source.url)) : '') || '';
  $('model-name').textContent = [shortName(source), quant && !shortName(source).endsWith(quant) ? quant : ''].filter(Boolean).join(' · ');
  const where = source.kind === 'file' ? `local file ${fileOf(source).name} (${fmtBytes(source.size ?? source.file.size)})`
    : isLocalUrl(source) ? 'this machine (models/ folder)' : models?.sourceLabel(source.url) || new URL(source.url, location.href).host;
  $('model-source').textContent = `· ${where}${source.size ? ` · ${fmtBytes(source.size)}` : ''}`;
  $('model-source').title = source.kind === 'file' ? source.file.name : new URL(source.url, location.href).href;
  updateReloadNote();
}

function buildThreadOptions() {
  const hc = features.hardwareConcurrency || navigator.hardwareConcurrency || 1;
  const sel = $('threads');
  const opts = [el('option', { value: 'auto', text: 'Auto' })];
  for (let n = 1; n <= hc; n++) opts.push(el('option', { value: String(n), text: `${n} thread${n > 1 ? 's' : ''}` }));
  sel.replaceChildren(...opts);
  const mt = features.threads !== false && features.crossOriginIsolated !== false;
  sel.disabled = !mt;
  $('threads-hint').textContent = mt
    ? `Auto measures the fastest count at load. ${hc} logical cores; usually 2–6 threads win.`
    : 'Unavailable: the page is not cross-origin isolated.';
}

/** Compute backend select: WebGPU availability, what the loaded engine runs on. Threads only matter on the CPU. */
function updateBackendHint() {
  const gpuOpt = $('backend').querySelector('option[value=webgpu]');
  gpuOpt.disabled = !features.webgpu && settings.backend !== 'webgpu';
  const info = engine?.info;
  const on = info?.backend === 'webgpu' ? `Now: GPU (${gpuName(info.gpu?.adapter)}).`
    : info ? `Now: CPU${info.gpuFallback ? ` (WebGPU not used: ${info.gpuFallback})` : ''}.` : '';
  $('backend-hint').textContent = (features.webgpu
    ? 'Auto: the GPU when WebGPU works, else the CPU. '
    : 'No WebGPU in this browser: the CPU is used. ') + on;
  $('threads-field').hidden = settings.backend === 'webgpu' || (settings.backend === 'auto' && info?.backend === 'webgpu');
}
const gpuName = (a) => [a?.vendor, a?.architecture].filter(Boolean).join(' ') || a?.description || 'WebGPU adapter';

// GPU memory budget (Settings): MoE models whose weights exceed it keep the experts that don't fit in RAM and cache the
// most used ones on the GPU (expert offload). Chrome reports no GPU memory size: Auto = the adapter estimate.
let gpuEst = null; // src/js/gpu-memory.js estimate of the adapter
const GPU_MEM_CHOICES = [4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48];
const gpuBudget = () => (settings.gpuMemory === 'auto' ? 'auto' : settings.gpuMemory === 'none' ? Infinity : Number(settings.gpuMemory) * 2 ** 30);
function gpuMemoryFit() {
  if (settings.gpuMemory === 'none') return null;
  if (settings.gpuMemory !== 'auto') return { bytes: Number(settings.gpuMemory) * 2 ** 30, source: 'setting', note: 'set in Settings' };
  return gpuEst?.bytes ? gpuEst : null;
}
const applyGpuMemory = () => models?.setGpuMemory?.(gpuMemoryFit());
function buildGpuMemOptions() {
  const sel = $('gpuMemory');
  const auto = !gpuEst ? 'no limit' : gpuEst.bytes ? `${nf(gpuEst.bytes / 2 ** 30)} GB${gpuEst.source === 'assumed' ? ', assumed' : gpuEst.source === 'tab-limit' ? `, ${gpuEst.note}` : ''}` : gpuEst.unified ? 'shared with RAM' : 'unknown: no limit';
  sel.replaceChildren(el('option', { value: 'auto', text: `Auto (${auto})` }), ...GPU_MEM_CHOICES.map((g) => el('option', { value: String(g), text: `${g} GB` })),
    el('option', { value: 'none', text: 'No limit' }));
  sel.value = [...sel.options].some((o) => o.value === String(settings.gpuMemory)) ? String(settings.gpuMemory) : 'auto';
  const o = engine?.info?.offload;
  // Qwen4 on a unified-memory GPU (no size reported): Auto can't tell whether its n-gram table fits, so it stays on the CPU
  const q4 = (engine?.info?.config?.arch ?? cfgFor(source)?.arch) === 'qwen4exp';
  const tableHint = q4 && settings.gpuMemory === 'auto' && gpuEst?.unified && !gpuEst.bytes
    ? ' Qwen4 on this GPU (shares RAM): No limit, or 40 GB or more if RAM allows, also puts its 11.5 GB n-gram table on the GPU: ~20 % faster generation.' : '';
  $('gpuMemory-hint').textContent = 'For large MoE models (Qwen4): the experts that don\'t fit stay in RAM and the most used ones are cached on the GPU. '
    + 'Browsers can\'t report GPU memory; pick your GPU\'s size minus ~1 GB (the desktop uses some).'
    + (o?.active ? ` Now: ${nf(o.slotsPerLayer)} of 256 experts per layer on the GPU${o.stats?.hitRate != null ? `, ${nf(o.stats.hitRate * 100, 1)}% hit rate` : ''}.` : '') + tableHint;
  $('gpumem-field').hidden = settings.backend === 'wasm';
}

// Safari (WebKit): its per-tab memory limit depends on the Mac's RAM, which the page can't read; the user can tell it
// (src/js/tab-memory.js: above 16 GB of RAM the budget is 12 GB instead of 6 GB)
const MAC_RAM_CHOICES = [8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192];
function buildMacRam() {
  const tab = models?.getTabLimit?.();
  $('macram-field').hidden = tab?.browser !== 'Safari';
  if ($('macram-field').hidden) return;
  const sel = $('macRam');
  sel.replaceChildren(el('option', { value: '', text: 'Not set' }), ...MAC_RAM_CHOICES.map((g) => el('option', { value: String(g), text: `${g} GB` })));
  sel.value = tab.ramGB ? String(tab.ramGB) : '';
  $('macRam-hint').textContent = 'Safari closes a tab that uses more than ~8 GB on Macs with 16 GB of RAM or less, ~16 GB with more, and can\'t tell '
    + `this page which. Larger models are refused above the budget: now ${nf(tab.bytes / 2 ** 30)} GB (${tab.note}).`;
}
$('macRam').addEventListener('change', async () => {
  const tm = await import('../src/js/tab-memory.js');
  try { if ($('macRam').value) localStorage.setItem(tm.SAFARI_RAM_KEY, $('macRam').value); else localStorage.removeItem(tm.SAFARI_RAM_KEY); } catch { /* private mode */ }
  models.setTabLimit(tm.tabMemoryLimit({ webkit: true }));
  gpuEst = features.webgpu ? await backend.gpuMemory?.().catch(() => null) ?? null : gpuEst;
  applyGpuMemory();
  buildGpuMemOptions();
  buildMacRam();
  updateRequirements();
  announce(`Safari memory budget: ${nf(models.getTabLimit().bytes / 2 ** 30)} GB.`);
});

/** Context options for the selected model with their memory use; options that can't fit are disabled. */
function buildCtxOptions() {
  const sel = $('ctx');
  const cfg = cfgFor(source);
  const name = shortName(source);
  $('ctx-label').textContent = `Context length for ${name}`;
  const opts = [];
  const auto = cfg ? models.estimateMemory(cfg, lowMemDevice() ? 2048 : undefined) : null;
  opts.push(el('option', { value: 'auto', text: auto ? `Auto (${nf(auto.ctx)} tokens · ${fmtBytes(auto.bytes)})` : 'Auto (fit to memory)' }));
  const list = cfg ? models.ctxOptions(cfg) : [1024, 2048, 4096, 8192, 16384, 32768].map((ctx) => ({ ctx, fits: true }));
  for (const o of list) {
    const why = o.overMax ? ' · above the model\'s maximum' : !o.fits ? ' · too large for browser memory' : o.high ? ' · high memory' : '';
    const opt = el('option', { value: String(o.ctx), text: `${nf(o.ctx)} tokens${o.bytes ? ` · ${fmtBytes(o.bytes)}` : ''}${why}` });
    opt.disabled = !o.fits || o.overMax;
    opts.push(opt);
  }
  sel.replaceChildren(...opts);
  const cur = ctxSetting();
  sel.value = [...sel.options].some((o) => o.value === cur && !o.disabled) ? cur : 'auto';
  $('ctx-hint').textContent = cfg
    ? 'Saved per model. "High memory" is above the ~2 GB target and may fail on devices with little RAM; larger options don\'t fit in browser memory (4 GB).'
    : 'Saved per model. Memory estimates appear once the model\'s dimensions are known.';
}

function updateReloadNote() {
  const same = loadedWith && modelKey(loadedWith.source) === modelKey(source);
  const need = !!engine && same && (String(loadedWith.threads) !== String(settings.threads) || String(loadedWith.ctx) !== String(ctxSetting())
    || String(loadedWith.backend ?? 'auto') !== String(settings.backend) || (engine.info?.config?.arch === 'qwen4exp' && String(loadedWith.gpuMemory ?? 'auto') !== String(settings.gpuMemory)));
  $('reload-note').hidden = !need;
}

for (const [k, [lo, hi]] of Object.entries(NUM_FIELDS)) {
  $(k).addEventListener('change', () => {
    let v = Number($(k).value);
    if ($(k).value === '' || !isFinite(v)) v = SAMPLING_KEYS.includes(k) ? SAMPLING[editMode][k] : DEFAULTS[k];
    v = Math.min(hi, Math.max(lo, v));
    if (k === 'topK' || k === 'maxTokens') v = Math.round(v);
    $(k).value = v;
    if (SAMPLING_KEYS.includes(k)) settings.sampling[editMode][k] = v; else settings[k] = v;
    saveSettings();
  });
}
$('seed').addEventListener('change', () => {
  const v = $('seed').value.trim();
  settings.seed = v === '' || !isFinite(Number(v)) ? '' : String(Math.max(0, Math.floor(Number(v))));
  $('seed').value = settings.seed;
  saveSettings();
});
$('systemPrompt').addEventListener('input', () => { settings.systemPrompt = $('systemPrompt').value; saveSettings(); });
$('backend').addEventListener('change', () => { settings.backend = $('backend').value; saveSettings(); updateBackendHint(); buildGpuMemOptions(); updateReloadNote(); updateLead(); });
$('gpuMemory').addEventListener('change', () => {
  settings.gpuMemory = $('gpuMemory').value;
  saveSettings();
  buildGpuMemOptions();
  applyGpuMemory();
  updateReloadNote();
  updateRequirements();
});
$('threads').addEventListener('change', () => { settings.threads = $('threads').value; saveSettings(); updateReloadNote(); updateRequirements(); });
$('ctx').addEventListener('change', () => {
  const v = $('ctx').value;
  if (v === 'auto') delete settings.ctxByModel[modelKey(source)]; else settings.ctxByModel[modelKey(source)] = v;
  saveSettings();
  updateReloadNote();
  updateRequirements();
  updateModelSummary();
});
document.querySelectorAll('input[name=mode]').forEach((r) => r.addEventListener('change', () => { editMode = r.value; fillSettings(); }));
$('reset-sampling').addEventListener('click', () => {
  settings.sampling = structuredClone(SAMPLING);
  settings.repetitionPenalty = DEFAULTS.repetitionPenalty;
  settings.maxTokens = DEFAULTS.maxTokens;
  settings.seed = '';
  saveSettings();
  fillSettings();
  announce('Sampling settings reset to defaults.');
});
$('apply-reload').addEventListener('click', () => { $('settings').close(); loadModel(source); });
$('change-source').addEventListener('click', () => { $('settings').close(); openPicker(); });

function openSettings() {
  editMode = settings.thinking ? 'thinking' : 'normal';
  document.querySelector(`input[name=mode][value=${editMode}]`).checked = true;
  fillSettings();
  refreshStorage();
  if (!$('settings').open) $('settings').showModal();
}
$('open-settings').addEventListener('click', openSettings);

// ---------- system dialog ----------
const yesNo = (v, yes = 'Yes', no = 'No') => el('span', { class: v ? 'yes' : 'no', text: v ? yes : no });
const VARIANT_INFO = {
  relaxed: 'relaxed — relaxed-SIMD int8 dot (sign trick)',
  relaxed_signed: 'relaxed_signed — relaxed-SIMD signed dot (SDOT)',
  simd: 'simd — SIMD128 i16 dot',
  scalar: 'scalar — no SIMD (slow)',
};
function kv(list, rows) {
  list.replaceChildren(...rows.flatMap(([k, v]) => [el('dt', { text: k }), el('dd', {}, v)]));
}
function openSystem() {
  const f = { ...features, ...(engine?.info?.features || {}) };
  const dot = f.relaxedDotSemantics ?? f.relaxedDot;
  kv($('features-list'), [
    ['WebAssembly SIMD', yesNo(f.simd)],
    ['Relaxed SIMD', f.relaxedSimd ? el('span', {}, yesNo(true), dot && dot !== 'unsupported' ? ` · dot semantics: ${dot}` : '') : yesNo(false)],
    ['Threads (shared memory)', yesNo(f.threads)],
    ['Cross-origin isolated', yesNo(f.crossOriginIsolated)],
    ['Multi-memory', yesNo(f.multiMemory)],
    ['WebGPU', !f.webgpu ? 'Not available' : engine?.info?.backend === 'webgpu' ? `In use — ${gpuName(engine.info.gpu?.adapter)}` : 'Available (not used)'],
    ['Logical CPU cores', String(f.hardwareConcurrency ?? navigator.hardwareConcurrency ?? '?')],
  ]);
  $('coi-warning').hidden = f.crossOriginIsolated !== false;
  const info = engine?.info;
  const rows = [['Status', loading ? 'Loading…' : engine ? (backend.mock ? 'Ready (mock engine)' : 'Ready') : 'Not loaded']];
  if (info?.backend === 'webgpu') {
    const g = info.gpu || {}, a = g.adapter || {};
    rows.push(
      ['Compute', `GPU (WebGPU)${settings.backend === 'auto' ? ' — chosen by Auto' : ''}`],
      ['GPU adapter', [gpuName(a), a.description && a.description !== gpuName(a) ? a.description : ''].filter(Boolean).join(' · ')],
      ['GPU features', (g.deviceFeatures || []).filter((x) => x !== 'core-features-and-limits').join(', ') || 'core WebGPU only'],
      ['Kernels', g.kernels ? `weights ${(g.kernels.weights || []).join(', ')} · KV cache ${g.kernels.kv}` : '—'],
      ['Context length', info.ctx ? `${nf(info.ctx)} tokens` : '—'],
      ['GPU memory', fmtBytes(info.gpuBytes) + (info.weightBytes ? ` (weights ${fmtBytes(info.weightBytes)}, KV cache ${fmtBytes(info.kvBytes)})` : '')],
    );
    const o = info.offload;
    if (o?.active) {
      rows.push(['Expert offload', `GPU + offload: hottest experts on GPU, rest in RAM — ${nf(o.slotsPerLayer)}+ of 256 experts per layer on the GPU (${nf(o.expertsResident)} of ${nf(o.expertsTotal)}), `
        + `${fmtBytes(o.hostBytes)} of expert copies in RAM, budget ${fmtBytes(o.budgetBytes)}`
        + (o.stats?.hitRate != null ? `; hit rate ${nf(o.stats.hitRate * 100, 1)}% (${nf(o.stats.hits + o.stats.misses)} expert uses), ${fmtBytes(o.stats.uploadBytes)} uploaded` : '')]);
    }
  } else if (info) {
    if (info.gpuFallback) rows.push(['Compute', `CPU (WebAssembly) — WebGPU not used: ${info.gpuFallback}`]);
    rows.push(
      ['Kernel variant', VARIANT_INFO[info.variant] || String(info.variant ?? '—')],
      ['Threads', info.prefillThreads && info.prefillThreads !== info.threads
        ? `${info.threads} decode · ${info.prefillThreads} prefill${info.poolSize ? ` (pool of ${info.poolSize})` : ''}`
        : `${info.threads ?? '—'}${info.poolSize && info.poolSize !== info.threads ? ` (pool of ${info.poolSize})` : ''}`],
      ['Context length', info.ctx ? `${nf(info.ctx)} tokens${info.ctxClamped ? ` (reduced from ${nf(info.requestedCtx)} to fit memory)` : ''}` : '—'],
      ['Memory', fmtBytes(info.memoryBytes) + (info.weightBytes ? ` (weights ${fmtBytes(info.weightBytes)}${info.kvBytes ? `, KV cache ${fmtBytes(info.kvBytes)}` : ''})` : '')],
      ['WebAssembly module', fmtBytes(info.wasmBytes) + (info.build ? ` (${info.build}.wasm)` : '')],
    );
  }
  rows.push(['Model', source.kind === 'file' ? `${source.file.name} (local file)` : new URL(source.url, location.href).href]);
  if (isCached) rows.push(['Cache', 'Stored in browser (OPFS)']);
  kv($('engine-list'), rows);
  const cfg = info?.config && typeof info.config === 'object'
    ? Object.entries(info.config).filter(([, v]) => ['number', 'string', 'boolean'].includes(typeof v)).slice(0, 24)
    : [];
  $('sys-model-sec').hidden = !cfg.length;
  kv($('config-list'), cfg.map(([k, v]) => [k, Number.isInteger(v) ? nf(v) : String(v)]));
  if (!$('system').open) $('system').showModal();
}
$('open-system').addEventListener('click', openSystem);
$('model-chip').addEventListener('click', () => openPicker());

// light-dismiss for dialogs (click on backdrop)
for (const d of document.querySelectorAll('dialog')) {
  d.addEventListener('click', (e) => {
    if (e.target !== d) return;
    const r = d.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) d.close();
  });
}

// ---------- boot ----------
async function boot() {
  updateThinking();
  updateToolsToggle();
  updateComposer();
  backend = await loadBackend();
  try { features = (await backend.detectFeatures()) || {}; } catch (e) { console.warn(e); features = {}; }
  if (typeof features.crossOriginIsolated !== 'boolean') features.crossOriginIsolated = globalThis.crossOriginIsolated === true;
  try {
    models = await import('./models.js');
    gpuEst = features.webgpu ? await backend.gpuMemory?.().catch(() => null) ?? null : null;
    if (gpuEst?.tab && !models.getTabLimit?.()) models.setTabLimit(gpuEst.tab); // WebKit recognized by its feature signals
    applyGpuMemory();
    const { createPicker } = await import('./picker.js');
    picker = createPicker({
      el, icon, fmtBytes, announce, backend,
      getCtx: ctxForUrl,
      current: () => (source.kind === 'url' ? { url: source.url } : { file: source.file }),
      engineLoaded: () => !!engine && !loading,
      choose: chooseModel,
      onCacheChange: refreshCacheState,
    });
  } catch (e) { console.warn('Model picker unavailable:', e); $('choose-model').hidden = true; }
  localModels = models ? await models.fetchLocalModels() : null;
  if (models && source.kind === 'url') {
    const cat = models.catalogEntry(source.url, source.size);
    // a catalog model that isn't in this server's models/ folder (or there is no models/ folder: static hosting, e.g.
    // GitHub Pages): fetch it from Hugging Face instead
    const local = new URL(source.url, location.href);
    if (cat && local.origin === location.origin && local.pathname.startsWith('/models/') && !localModels?.some((m) => m.url === source.url)) {
      source = { kind: 'url', url: models.hfFileUrl(cat.repo, cat.path ?? cat.file), name: cat.name, size: cat.size, cfg: cat.cfg };
    } else if (cat && !source.size) source = { ...source, name: cat.name, size: cat.size, cfg: cat.cfg }; // saved before modelInfo existed
  }
  buildThreadOptions();
  updateBanner();
  setOnboardMode('intro');
  await refreshCacheState();
  showView();
  window.llmUI = { get engine() { return engine; }, get backend() { return backend; }, get source() { return source; }, settings, chat, get code() { return codeUi; }, setMode };
  if (location.hash === '#code') await setMode('code');
  document.body.dataset.ready = '1';
  if (isCached && params.get('autoload') !== '0') loadModel(source);
}
boot();
