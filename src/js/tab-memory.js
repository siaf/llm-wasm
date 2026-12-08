// Per-tab memory limit of WebKit browsers (Safari, every iOS / iPadOS browser). Loaded lazily by engine.js (only where the
// UA says AppleWebKit or a budget is given) and by the UI (web/models.js, web/safari-memory-probe.html).
const isNode = typeof process !== 'undefined' && !!process.versions?.node;

// WebKit (Safari; every iOS / iPadOS browser) closes a tab whose WebContent process passes a per-tab memory limit,
// and GPU buffers count against it: ~8–16 GB depending on RAM (WebKit: 15 + 1 GB per page above 16 GB of RAM, else 7 + 1 GB;
// ~16 GB measured on a 128 GB M4 Max, results/kit-2026-12-08-m4-safari-memprobe.md; Safari doesn't tell the page its RAM)
// (WebProcessProxy::didExceedActiveMemoryLimit). Models whose footprint (GPU buffers + JS / wasm memory) exceeds
// SAFARI_BUDGET_GB are not loaded there unless overridden. web/safari-memory-probe.html measures the real limit;
// a value it saved (localStorage SAFARI_BUDGET_KEY, GB) replaces the default.
export const SAFARI_TAB_LIMIT = '~8–16 GB depending on RAM';
export const SAFARI_BUDGET_GB = 6;
export const SAFARI_BUDGET_KEY = 'llmwasm.safariBudgetGB';
/** Is this a WebKit browser? UA (Safari, iOS browsers) or feature signals (no multi-memory + an Apple GPU outside Chrome / Firefox). */
export function isWebKit({ ua = globalThis.navigator?.userAgent ?? '', multiMemory, gpuVendor = '', touch = globalThis.navigator?.maxTouchPoints ?? 0 } = {}) {
  if (/iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && touch > 1 && /AppleWebKit/.test(ua))) return true;
  if (/Chrome\/|Chromium\/|Edg\/|OPR\/|Firefox\/|Gecko\/\d/.test(ua)) return false;
  if (/AppleWebKit\/.*Safari\//.test(ua)) return true;
  return multiMemory === false && /apple/i.test(gpuVendor) && !isNode;
}
/**
 * The per-tab memory budget of this browser: { bytes, browser, limit (text), source: 'default' | 'measured' | 'option' } or
 * null (no known limit). bytes > 0: that budget (in any browser); webkit: override the detection (tests).
 */
export function tabMemoryLimit({ bytes, webkit, ...signals } = {}) {
  const wk = webkit ?? isWebKit(signals);
  if (!wk && !(bytes > 0)) return null;
  let gb = SAFARI_BUDGET_GB, source = 'default';
  try { const v = Number(globalThis.localStorage?.getItem(SAFARI_BUDGET_KEY)); if (v > 0) { gb = v; source = 'measured'; } } catch { /* no storage */ }
  if (bytes > 0) { gb = bytes / 2 ** 30; source = 'option'; }
  return { bytes: gb * 2 ** 30, browser: wk ? 'Safari' : 'this browser', limit: wk ? SAFARI_TAB_LIMIT : `~${+gb.toFixed(1)} GB`, source };
}
/** The user-facing "doesn't fit" sentence for a tab-limit browser. */
export const tabLimitText = (t) => `Doesn't fit in ${t.browser} (per-tab memory limit ${t.limit})${t.browser === 'Safari' ? ' — use Chrome or Firefox' : ''}`;

/**
 * engine.js: throw (error.code 'tab-memory') when a model's tensors (minus Qwen4's n-gram table, read from the file) +
 * 256 MiB exceed the per-tab budget (`bytes` > 0: that budget, any browser), before anything is allocated.
 */
export function checkTabMemory(header, bytes, features = {}) {
  const tab = tabMemoryLimit({ bytes: bytes || 0, multiMemory: features.multiMemory });
  if (!tab) return;
  const need = header.tensors.reduce((s, x) => s + (x.name === 'per_layer_token_embd.weight' ? 0 : x.nbytes), 0) + 2 ** 28;
  if (need > tab.bytes) {
    throw Object.assign(new Error(`${tabLimitText(tab)}: this model needs ~${(need / 1e9).toFixed(1)} GB in the tab, over the ${(tab.bytes / 2 ** 30).toFixed(1)} GiB ${tab.browser} budget (createEngine({ tabMemory: false }) loads it anyway)`), { code: 'tab-memory', needBytes: need, tab });
  }
}
