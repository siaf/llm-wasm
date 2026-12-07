// llm.wasm chat UI. Plain ES module; talks to src/js/engine.js (or web/mock-engine.js with ?mock=1).
import { renderMarkdown, splitThink, hooks } from './markdown.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const DEFAULT_MODEL = '/models/Qwen3-0.6B-Q8_0.gguf';
const DEFAULT_SIZE = 639446688;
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
  threads: 'auto',
  ctx: 'auto',
  systemPrompt: '',
  modelUrl: DEFAULT_MODEL,
};

// ---------- settings ----------
function loadSettings() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE) || '{}');
    return {
      ...structuredClone(DEFAULTS), ...s,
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
  const raw = src.kind === 'file' ? src.file.name : decodeURIComponent(src.url.split(/[?#]/)[0].split('/').pop() || 'model');
  return raw.replace(/\.gguf$/i, '');
};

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
        getCachedModel: cache.getCachedModel, deleteCachedModel: cache.deleteCachedModel,
        storageInfo: cache.storageInfo, requestPersistence: cache.requestPersistence,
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
let source = { kind: 'url', url: settings.modelUrl || DEFAULT_MODEL };
let loading = false;
let isCached = false;
let gen = null; // {controller, entry, done: Promise}
const chat = []; // {role, content, node} | {role:'assistant', raw, node, ...}
let ctxUsed = 0;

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
  isCached = false;
  if (source.kind === 'url') {
    try { isCached = !!(await backend.getCachedModel(source.url)); } catch { isCached = false; }
  }
  const isDefault = source.kind === 'url' && source.url === DEFAULT_MODEL;
  $('load-btn').textContent = isCached ? 'Load model' : isDefault ? 'Download & start (640 MB)' : 'Download & start';
  $('cache-note').replaceChildren(...(isCached
    ? ['The model is already stored in this browser — loading takes a few seconds and needs no network.']
    : isDefault
      ? ['The model (', el('strong', { text: '≈ 640 MB' }), ', Q8_0) downloads once and is kept in this browser\'s private storage (OPFS), so later visits load it in seconds without the network.']
      : [`Model: ${modelName(source)}. It downloads once and is kept in this browser's private storage (OPFS).`]));
  updateRequirements();
  await refreshStorage();
}

// Memory: ~685 MB (weights + activations) + f32 KV cache of 28 layers x 8 heads x 128 x 2 x 4 B per token
const KV_BYTES_PER_TOKEN = 229376;
const lowMemDevice = () => navigator.deviceMemory > 0 && navigator.deviceMemory <= 4;
const effectiveCtx = () => (settings.ctx !== 'auto' ? Number(settings.ctx) : lowMemDevice() ? 2048 : undefined);
const memEstimate = (ctx) => 684.7e6 + ctx * KV_BYTES_PER_TOKEN;

function updateRequirements() {
  const ctx = effectiveCtx() ?? 4096;
  const items = [el('li', {}, `Uses about ${fmtBytes(memEstimate(ctx))} of memory while running (${nf(ctx)}-token context; adjustable in Settings).`)];
  const conn = navigator.connection;
  if (!isCached && source.kind === 'url' && source.url === DEFAULT_MODEL) {
    const mbps = conn?.downlink;
    if (mbps > 0 && mbps < 10) items.push(el('li', {}, `Download: about ${fmtDur((DEFAULT_SIZE * 8) / (mbps * 1e6))} on your connection (${nf(mbps, 1)} Mbps).`));
    else items.push(el('li', {}, 'Download: about 1 minute at 100 Mbps, 10 minutes at 10 Mbps.'));
    if (conn?.saveData || conn?.type === 'cellular') {
      items.push(el('li', { class: 'warn' }, 'You seem to be on a cellular or data-saver connection — the download is 640 MB.'));
    }
  }
  if (lowMemDevice() && settings.ctx === 'auto') items.push(el('li', {}, 'This device reports 4 GB of memory or less, so a shorter 2,048-token context is used.'));
  $('requirements').replaceChildren(...items);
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
  document.querySelectorAll('.phases li').forEach((li, k) => {
    li.classList.toggle('done', k < idx || (k === idx && skipDone));
    li.classList.toggle('active', k === idx && !skipDone);
    if (k === idx) li.setAttribute('aria-current', 'step'); else li.removeAttribute('aria-current');
    if (k === 0) li.querySelector('.ph-name').textContent = source.kind === 'file' ? 'Local file' : prog.cached ? 'From cache' : 'Download';
  });
  if (phase !== prog.phase) {
    prog.phase = phase;
    announce(phase === 'download' ? (p.cached ? 'Model found in browser cache' : 'Downloading model') : PHASE_ANNOUNCE[phase]);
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
      label = 'Downloading' + pct;
      const s = prog.samples;
      const dt = s.length > 1 ? (s.at(-1).t - s[0].t) / 1000 : 0;
      const speed = dt > 0.3 ? (s.at(-1).loaded - s[0].loaded) / dt : 0;
      detail = p.total ? `${fmtBytes(p.loaded)} of ${fmtBytes(p.total)}` : fmtBytes(p.loaded);
      if (speed > 0) {
        detail += ` · ${fmtBytes(speed)}/s`;
        const eta = p.total ? (p.total - p.loaded) / speed : NaN;
        if (eta >= 1) detail += ` · about ${fmtDur(eta)} left`; else if (eta >= 0) detail += ' · almost done';
      }
    }
  } else if (phase === 'compile') {
    label = 'Compiling WebAssembly…';
    detail = '· allocating memory and starting worker threads';
  } else if (phase === 'load') {
    label = 'Loading weights' + pct;
    detail = '· repacking Q8_0 blocks for the SIMD kernels';
  } else {
    label = 'Tuning' + pct;
    detail = '· measuring which thread count is fastest on this device';
  }
  $('progress-label').textContent = label;
  $('progress-detail').textContent = detail;
  $('progress-hint').hidden = phase !== 'download' || p.cached || source.kind === 'file';
}

async function loadModel(src = source) {
  if (loading) return;
  if (gen) await stopGeneration();
  loading = true;
  source = src;
  delete $('onboard').dataset.forced;
  prog = { phase: null, samples: [], cached: false, raf: 0, overall: 0, downloaded: 0, last: { phase: 'download', loaded: 0, total: 0 } };
  drawProgress();
  $('progress-label').textContent = 'Starting…';
  $('progress-detail').textContent = '';
  setOnboardMode('progress');
  showView();
  updateChip();
  $('onboard').scrollIntoView({ block: 'start' });
  try {
    if (engine) { const old = engine; engine = null; await old.dispose?.(); }
    const opts = { model: src.kind === 'file' ? src.file : src.url, threads: settings.threads === 'auto' ? 'auto' : Number(settings.threads), onProgress };
    if (effectiveCtx()) opts.ctx = effectiveCtx();
    if (src.kind === 'url') backend.requestPersistence?.().catch?.(() => {});
    engine = await backend.createEngine(opts);
    loadedWith = { threads: settings.threads, ctx: settings.ctx, source: src };
    loading = false;
    announce(`Model loaded${engine.info?.threads ? `, ${engine.info.threads} thread${engine.info.threads > 1 ? 's' : ''}` : ''}. Ready to chat.`);
    showView();
    updateChip();
    updateStats();
    updateReloadNote();
    refreshCacheState();
    prompt.focus();
    stickToBottom(true);
  } catch (e) {
    console.warn('Model load failed:', e);
    loading = false;
    engine = null;
    const raw = String(e?.message || e);
    $('error-text').textContent = describeLoadError(raw, src);
    $('error-raw').textContent = raw;
    // the cache commits 32 MiB chunks, so an interrupted download resumes from the last full chunk
    const resumeAt = src.kind === 'url' && !prog.cached ? Math.floor(prog.downloaded / (32 * 2 ** 20)) * 32 * 2 ** 20 : 0;
    $('retry-btn').textContent = resumeAt > 0 ? `Try again (resumes at ${fmtBytes(resumeAt)})` : 'Try again';
    setOnboardMode('error');
    showView();
    updateChip();
    announce('Loading the model failed. ' + $('error-text').textContent);
    refreshCacheState();
    $('retry-btn').focus();
  }
}

function describeLoadError(msg, src) {
  if (/HTTP 404/.test(msg)) return 'The model file was not found at this address.';
  if (/HTTP \d/.test(msg)) return 'The server refused to send the model file.';
  if (/memory|allocat|RangeError/i.test(msg)) return 'The browser could not reserve enough memory. Close other tabs, or pick a shorter context length in Settings, then try again.';
  if (src.kind === 'url' && /fetch|network|cors|load failed|abort|incomplete/i.test(msg)) {
    const cross = new URL(src.url, location.href).origin !== location.origin;
    return cross
      ? 'The download failed. You may be offline, or the server may not allow cross-origin (CORS) requests.'
      : 'The download was interrupted. Check your connection and try again.';
  }
  if (/gguf|magic|tensor|arch|unsupported/i.test(msg)) return 'This file doesn\'t look like a supported Qwen3 Q8_0 GGUF model.';
  return 'Something went wrong while loading the model.';
}

function updateChip() {
  const chip = $('model-chip');
  if (!engine && !loading) { chip.hidden = true; return; }
  chip.hidden = false;
  chip.classList.toggle('busy', loading || !!gen);
  const info = engine?.info || {};
  const text = loading ? `Loading ${modelName(source).replace(/-Q8_0$/i, '')}…`
    : [modelName(source).replace(/-Q8_0$/i, ''), info.threads ? `${info.threads} thread${info.threads > 1 ? 's' : ''}` : null].filter(Boolean).join(' · ');
  chip.replaceChildren(el('span', { class: 'led', 'aria-hidden': 'true' }), el('span', { text }), el('span', { class: 'sr-only', text: ' — details' }));
  chip.title = 'Model and system details';
}

// ---------- chat rendering ----------
function addUserMessage(text) {
  const node = el('li', { class: 'msg user' }, el('span', { class: 'sr-only', text: 'You said: ' }), el('div', { class: 'bubble', text }));
  $('messages').append(node);
  const entry = { role: 'user', content: text, node };
  chat.push(entry);
  return entry;
}

function addAssistantMessage() {
  const summaryText = el('span', { text: 'Thinking…' });
  const reasoning = el('details', { class: 'reasoning', hidden: true }, el('summary', {}, summaryText), el('div', { class: 'think' }));
  const body = el('div', { class: 'body' });
  const waiting = el('div', { class: 'waiting', 'aria-hidden': 'true' }, el('i'), el('i'), el('i'));
  const meta = el('div', { class: 'meta', hidden: true });
  const node = el('li', { class: 'msg assistant', 'aria-busy': 'true' }, el('span', { class: 'sr-only', text: 'Qwen3 said: ' }), reasoning, waiting, body, meta);
  $('messages').append(node);
  const entry = {
    role: 'assistant', raw: '', node, reasoning, summaryText, body, meta, waiting,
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

const STOP_TEXT = { eos: 'finished', length: 'hit the max-token limit', ctx: 'context full', abort: 'stopped by you' };

function statsTitle(s) {
  const lines = [`Generated ${nf(s.genTokens)} tokens at ${fmtRate(s.decodeTokS)} tok/s (${nf(s.decodeMs / 1000, 1)} s)`];
  if (s.promptTokens) {
    const fresh = s.promptTokens - (s.cachedTokens || 0);
    lines.push(`Prompt: ${nf(s.promptTokens)} tokens${s.cachedTokens ? `, ${nf(s.cachedTokens)} reused from cache` : ''}; processed ${nf(fresh)} at ${fmtRate(s.prefillTokS)} tok/s (${nf(s.prefillMs / 1000, 2)} s)`);
  }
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
    if (!error && entry.tokens > 0 && (stats?.stopReason === 'abort' || stats?.stopReason === 'length')) {
      items.push(el('button', { type: 'button', class: 'btn ghost continue', title: 'Continue this response', onclick: () => continueEntry(entry) }, icon('play'), el('span', { text: 'Continue' })));
    }
  }
  if (stats && stats.genTokens > 0) {
    const text = `${nf(stats.genTokens)} tokens · ${fmtRate(stats.decodeTokS)} tok/s` + (stats.stopReason === 'abort' ? ' · stopped' : '');
    items.push(el('span', { class: 'msg-stats', title: statsTitle(stats), text }));
  }
  meta.replaceChildren(...items);
  entry.node.querySelector('.notice')?.remove();
  let notice = null;
  if (error) {
    notice = el('p', { class: 'notice err', role: 'alert' }, `Generation failed: ${error.message || error}`);
  } else if (stats?.stopReason === 'length') {
    notice = el('p', { class: 'notice' }, `Reached the max‑token limit (${nf(settings.maxTokens)}). Continue, or raise “Max new tokens” in Settings.`);
  } else if (stats?.stopReason === 'ctx') {
    notice = el('p', { class: 'notice' }, 'The context window is full. Start a new chat to continue (or reload with a longer context in Settings).');
  }
  if (notice) entry.body.after(notice);
  if (!entry.raw.trim() && !error) entry.body.replaceChildren(el('p', { class: 'muted', text: stats?.stopReason === 'abort' ? '(stopped before any output)' : '(empty response)' }));
  stickToBottom();
}

// ---------- generation ----------
function buildMessages(uptoIndex) {
  const msgs = [];
  if (settings.systemPrompt.trim()) msgs.push({ role: 'system', content: settings.systemPrompt.trim() });
  for (let k = 0; k < uptoIndex; k++) {
    const m = chat[k];
    if (m.role === 'user') msgs.push({ role: 'user', content: m.content });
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
  try {
    let input = history, opts = genOptions(controller.signal, entry.enableThinking);
    if (cont) {
      // continue the cut-off answer: the chat prompt plus the partial answer, as a raw prompt
      const { formatChat } = await import('../src/js/chat-template.js');
      input = formatChat(history, { enableThinking: entry.enableThinking }) + entry.raw;
      opts = { ...opts, raw: true };
    }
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
      }
    }
  } catch (e) {
    if (e?.name === 'AbortError' || controller.signal.aborted) stats = stats || localStats(entry, 'abort');
    else { error = e; console.error(e); }
  }
  if (!stats && !error) stats = localStats(entry, controller.signal.aborted ? 'abort' : 'eos');
  if (stats) {
    ctxUsed = (stats.promptTokens || 0) + (stats.genTokens || 0) - (entry.thinkClosed ? entry.thinkTokens : entry.enableThinking ? stats.genTokens || 0 : 0);
    if (prev) stats = { ...stats, genTokens: (prev.genTokens || 0) + (stats.genTokens || 0) };
    ctxUsed = Math.max(0, ctxUsed);
  }
  const hadFocus = document.activeElement === sendBtn;
  gen = null;
  try {
    finishEntry(entry, stats, error);
  } finally {
    updateComposer();
    updateChip();
    updateStats();
    if (hadFocus || document.activeElement === document.body || !document.activeElement) prompt.focus();
    const text = entry.content.trim();
    announce(error ? 'Generation failed.'
      : `${stats?.stopReason === 'abort' ? 'Stopped. ' : ''}${text ? `Qwen3: ${text.slice(0, 150)}${text.length > 150 ? '…' : ''}` : 'No answer.'}`);
    resolveDone();
  }
}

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

function send(text) {
  text = text.trim();
  if (!text || !engine || gen || loading) return;
  addUserMessage(text);
  const entry = addAssistantMessage();
  prompt.value = '';
  autoGrow();
  stickToBottom(true);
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
  announce('New chat started.');
  prompt.focus();
}

// ---------- stats ----------
// Status line: live numbers while generating, otherwise just the context meter.
function updateStats() {
  const box = $('stats');
  const ctx = engine?.info?.ctx;
  const parts = [];
  const g = gen?.entry;
  if (g) {
    const now = performance.now();
    if (!g.tFirst) parts.push(el('span', { text: `Reading prompt… ${nf((now - g.t0) / 1000, 1)} s` }));
    else {
      const dt = (now - g.tFirst) / 1000;
      parts.push(el('span', {}, el('b', { text: fmtRate(g.tokens > 1 && dt > 0 ? (g.tokens - 1) / dt : 0) }), ' tok/s'));
      parts.push(el('span', { text: `${nf(g.tokens)} tokens` }));
      parts.push(el('span', { class: 'opt', text: `first token after ${nf((g.tFirst - g.t0) / 1000, 2)} s` }));
    }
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
  sendBtn.disabled = !generating && (!engine || loading || !prompt.value.trim());
  prompt.placeholder = engine && !loading ? 'Message Qwen3…' : loading ? 'Model loading… you can type ahead' : 'Load the model to start chatting';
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
$('suggestions').replaceChildren(...SUGGESTIONS.map(([title, sub]) => {
  const b = el('button', { type: 'button' }, title, el('small', { text: sub }));
  b.addEventListener('click', () => send(sub.startsWith('a quick') ? title : `${title} ${sub}`));
  return b;
}));

// ---------- onboarding actions ----------
$('load-btn').addEventListener('click', () => loadModel(source));
$('retry-btn').addEventListener('click', () => loadModel(source));
$('back-btn').addEventListener('click', () => { delete $('onboard').dataset.forced; showView(); prompt.focus(); });
$('error-sources').addEventListener('click', () => {
  setOnboardMode('intro');
  $('sources').open = true;
  $('model-url').focus();
});
$('url-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const raw = $('model-url').value.trim();
  let url;
  try { url = new URL(raw, location.href); } catch { url = null; }
  if (!url || !/^https?:$/.test(url.protocol)) {
    $('model-url').setCustomValidity('Enter an http(s) URL to a .gguf file');
    $('model-url').reportValidity();
    return;
  }
  $('model-url').setCustomValidity('');
  settings.modelUrl = url.origin === location.origin ? url.pathname + url.search : url.href;
  saveSettings();
  loadModel({ kind: 'url', url: settings.modelUrl });
});
$('model-url').addEventListener('input', () => $('model-url').setCustomValidity(''));
$('file-input').addEventListener('change', (e) => {
  const f = e.target.files?.[0];
  if (f) loadModel({ kind: 'file', file: f });
  e.target.value = '';
});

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
  if (!/\.gguf$/i.test(f.name)) { alert(`“${f.name}” is not a .gguf model file.`); return; }
  if (loading) return;
  loadModel({ kind: 'file', file: f });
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
  $('ctx').value = String(settings.ctx);
  $('model-source').textContent = source.kind === 'file' ? `Local file: ${source.file.name} (${fmtBytes(source.file.size)})` : new URL(source.url, location.href).href;
  updateReloadNote();
}

function buildThreadOptions() {
  const hc = features.hardwareConcurrency || navigator.hardwareConcurrency || 1;
  const sel = $('threads');
  const opts = [el('option', { value: 'auto', text: 'Auto' })];
  for (let n = 1; n <= hc; n++) opts.push(el('option', { value: String(n), text: `${n} thread${n > 1 ? 's' : ''}` }));
  sel.replaceChildren(...opts);
  $('ctx').options[0].textContent = lowMemDevice() ? 'Default (2,048 on this device)' : 'Default (4,096 tokens)';
  const mt = features.threads !== false && features.crossOriginIsolated !== false;
  sel.disabled = !mt;
  $('threads-hint').textContent = mt
    ? `Auto measures the fastest count at load. ${hc} logical cores; usually 2–6 threads win.`
    : 'Unavailable: the page is not cross-origin isolated.';
}

function updateReloadNote() {
  const need = !!engine && !!loadedWith && (String(loadedWith.threads) !== String(settings.threads) || String(loadedWith.ctx) !== String(settings.ctx));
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
for (const id of ['threads', 'ctx']) {
  $(id).addEventListener('change', () => { settings[id] = $(id).value; saveSettings(); updateReloadNote(); updateRequirements(); });
}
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
$('change-source').addEventListener('click', () => {
  $('settings').close();
  $('onboard').dataset.forced = '1';
  setOnboardMode('intro');
  $('onboard').hidden = false;
  $('messages').hidden = true;
  $('empty').hidden = true;
  $('sources').open = true;
  refreshCacheState();
  $('model-url').value = source.kind === 'url' && source.url !== DEFAULT_MODEL ? source.url : '';
  $('model-url').focus();
});

$('open-settings').addEventListener('click', () => {
  editMode = settings.thinking ? 'thinking' : 'normal';
  document.querySelector(`input[name=mode][value=${editMode}]`).checked = true;
  fillSettings();
  refreshStorage();
  $('settings').showModal();
});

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
    ['WebGPU', f.webgpu ? 'Available (not used)' : 'Not available'],
    ['Logical CPU cores', String(f.hardwareConcurrency ?? navigator.hardwareConcurrency ?? '?')],
  ]);
  $('coi-warning').hidden = f.crossOriginIsolated !== false;
  const info = engine?.info;
  const rows = [['Status', loading ? 'Loading…' : engine ? (backend.mock ? 'Ready (mock engine)' : 'Ready') : 'Not loaded']];
  if (info) {
    rows.push(
      ['Kernel variant', VARIANT_INFO[info.variant] || String(info.variant ?? '—')],
      ['Threads', info.prefillThreads && info.prefillThreads !== info.threads
        ? `${info.threads} decode · ${info.prefillThreads} prefill${info.poolSize ? ` (pool of ${info.poolSize})` : ''}`
        : `${info.threads ?? '—'}${info.poolSize && info.poolSize !== info.threads ? ` (pool of ${info.poolSize})` : ''}`],
      ['Context length', info.ctx ? `${nf(info.ctx)} tokens` : '—'],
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
$('model-chip').addEventListener('click', openSystem);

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
  updateComposer();
  backend = await loadBackend();
  try { features = (await backend.detectFeatures()) || {}; } catch (e) { console.warn(e); features = {}; }
  if (typeof features.crossOriginIsolated !== 'boolean') features.crossOriginIsolated = globalThis.crossOriginIsolated === true;
  buildThreadOptions();
  updateBanner();
  setOnboardMode('intro');
  await refreshCacheState();
  showView();
  window.llmUI = { get engine() { return engine; }, get backend() { return backend; }, settings, chat };
  document.body.dataset.ready = '1';
  if (isCached && params.get('autoload') !== '0') loadModel(source);
}
boot();
