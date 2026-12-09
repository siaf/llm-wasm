// Live preview of model-written web apps, and checks run inside them (web/code-tasks.js).
//
// Threat model: as run_js (src/js/tools/run-js.js, docs/technical-notes.md): the code is untrusted. Every render is a
// fresh `<iframe sandbox="allow-scripts allow-forms">` with a srcdoc document: no allow-same-origin, so an opaque
// origin (no access to the app's DOM, globals, cookies, localStorage, IndexedDB, OPFS or caches), no top navigation,
// popups or modal dialogs. A CSP meta tag at the top of the document allows only inline / blob: scripts and styles and
// data: / blob: images and fonts: `connect-src 'none'` (no fetch / XHR / WebSocket / EventSource), no external
// scripts, frames, form targets or <base>. allow-forms only lets the page's own submit handlers run (form-action
// 'none' blocks the submission itself). Unlike run_js the code runs on the frame's main thread (it needs a DOM):
// Chrome runs sandboxed frames in their own process, but where a browser keeps them in the app's process a page
// that loops forever would block the app until it is reloaded.
//
// The harness (first script of the document) records uncaught errors, unhandled rejections and console output,
// replaces localStorage / sessionStorage (they throw in an opaque origin) with in-memory ones (seeded from the
// previous render for a "reload"), and runs check bodies on request. It talks to the app by postMessage with a
// random nonce, registered before the page's own listeners (which never see the app's commands). Check results are
// test signals for the fix loop, not a security boundary: the sandbox is.
import { makeCheckHelpers, checkFunctionSource } from './code-tasks.js';

export const PREVIEW_CSP = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:; style-src 'unsafe-inline'; "
  + "img-src data: blob:; font-src data:; media-src data: blob:; worker-src blob:; connect-src 'none'; frame-src 'none'; "
  + "form-action 'none'; base-uri 'none'";

function harnessSource(nonce, storage, lineOffset = 0) {
  return `(() => {
  const NONCE = ${JSON.stringify(nonce)}, OFFSET = ${lineOffset | 0};
  const post = (m) => parent.postMessage({ ...m, nonce: NONCE }, '*');
  const fmt = (v) => { try { if (v instanceof Error) return v.name + ': ' + v.message; if (typeof v === 'string') return v; const s = JSON.stringify(v); return s === undefined ? String(v) : s; } catch { return String(v); } };
  const line = (e) => (e && e.lineno > OFFSET ? ' (line ' + (e.lineno - OFFSET) + ')' : '');
  addEventListener('error', (e) => post({ type: 'error', text: (e.error ? fmt(e.error) : String(e.message || 'error')) + line(e) }));
  addEventListener('unhandledrejection', (e) => post({ type: 'error', text: 'Unhandled promise rejection: ' + fmt(e.reason) }));
  addEventListener('securitypolicyviolation', (e) => post({ type: 'console', level: 'warn', text: 'Blocked by the sandbox: ' + e.violatedDirective + ' ' + (e.blockedURI || '') }));
  for (const level of ['log', 'info', 'warn', 'error']) {
    const orig = console[level].bind(console);
    console[level] = (...a) => { post({ type: 'console', level, text: a.map(fmt).join(' ').slice(0, 2000) }); orig(...a); };
  }
  const mkStore = (init) => {
    const m = new Map(Object.entries(init || {}));
    return Object.freeze({
      getItem: (k) => (m.has(String(k)) ? m.get(String(k)) : null), setItem: (k, v) => { m.set(String(k), String(v)); },
      removeItem: (k) => { m.delete(String(k)); }, clear: () => m.clear(), key: (i) => [...m.keys()][i] ?? null,
      get length() { return m.size; }, dump: () => Object.fromEntries(m),
    });
  };
  const local = mkStore(${JSON.stringify(storage || {})}), session = mkStore();
  try { Object.defineProperty(window, 'localStorage', { value: local, configurable: true }); } catch {}
  try { Object.defineProperty(window, 'sessionStorage', { value: session, configurable: true }); } catch {}
  const t = (${makeCheckHelpers.toString()})();
  addEventListener('message', async (e) => {
    const d = e.data;
    if (e.source !== parent || !d || d.nonce !== NONCE) return;
    e.stopImmediatePropagation();
    if (d.type === 'storage') { post({ type: 'storage', id: d.id, data: local.dump() }); return; }
    if (d.type !== 'check') return;
    try {
      await (0, eval)('(' + d.fn + ')')(t);
      post({ type: 'result', id: d.id, ok: true });
    } catch (err) { post({ type: 'result', id: d.id, ok: false, error: err instanceof Error && err.name === 'Error' ? err.message : fmt(err) }); }
  }, true);
  addEventListener('load', () => post({ type: 'ready' }));
  document.currentScript?.remove();
})();`;
}

/** The srcdoc of a render: CSP + harness first, then the app (its doctype dropped: ours comes first). */
export function previewDocument(code, { nonce, storage } = {}) {
  const app = String(code).replace(/^[^\S\n]*<!doctype[^>]*>/i, '');
  const head = (offset) => `<!doctype html><meta http-equiv="Content-Security-Policy" content="${PREVIEW_CSP}"><script>${harnessSource(nonce, storage, offset).replace(/<\/(script)/gi, '<\\/$1')}</script>`;
  // error line numbers count from the app's first line: the harness's own lines are subtracted
  return head(head(0).split('\n').length - 1) + app;
}

const randomNonce = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join('');

/**
 * A preview pane in `container`. onLog({level: 'error' | 'warn' | 'log' | 'info', text}) streams the page's errors and
 * console output. render(code) replaces the frame; check(body) runs a check body in it; evaluate(code, checks) does a
 * whole round: render, settle, run every check (reloading for `afterReload`), and collect errors.
 */
export function createPreview(container, { onLog, title = 'Preview of the generated app' } = {}) {
  let frame = null, nonce = '', seq = 0, errors = [], logs = [];
  const pending = new Map();
  let readyWait = null;

  function onMessage(e) {
    const d = e.data;
    if (!frame || e.source !== frame.contentWindow || !d || d.nonce !== nonce || typeof d.type !== 'string') return;
    if (d.type === 'ready') { readyWait?.(); return; }
    if (d.type === 'error') { const text = String(d.text).slice(0, 2000); errors.push(text); onLog?.({ level: 'error', text, uncaught: true }); return; }
    if (d.type === 'console') {
      const entry = { level: ['log', 'info', 'warn', 'error'].includes(d.level) ? d.level : 'log', text: String(d.text).slice(0, 2000) };
      logs.push(entry);
      if (entry.level === 'error') errors.push(`console.error: ${entry.text}`);
      onLog?.(entry);
      return;
    }
    const p = pending.get(d.id);
    if (p) { pending.delete(d.id); p(d); }
  }
  addEventListener('message', onMessage);

  function request(msg, timeoutMs) {
    const id = ++seq;
    return new Promise((resolve) => {
      const timer = setTimeout(() => { pending.delete(id); resolve({ ok: false, error: `timed out after ${timeoutMs / 1000} s` }); }, timeoutMs);
      pending.set(id, (d) => { clearTimeout(timer); resolve(d); });
      frame?.contentWindow?.postMessage({ ...msg, id, nonce }, '*');
    });
  }

  /** Render code in a fresh frame; resolves after the page's load event (or 5 s). storage: localStorage to start with. */
  function render(code, { storage, keepLogs = false } = {}) {
    for (const p of pending.values()) p({ ok: false, error: 'the preview was replaced' });
    pending.clear();
    if (!keepLogs) { errors = []; logs = []; }
    nonce = randomNonce();
    const f = document.createElement('iframe');
    f.setAttribute('sandbox', 'allow-scripts allow-forms');
    f.setAttribute('referrerpolicy', 'no-referrer');
    f.setAttribute('allow', '');
    f.title = title;
    f.className = 'code-frame';
    f.srcdoc = previewDocument(code, { nonce, storage });
    const ready = new Promise((r) => {
      const timer = setTimeout(r, 5000);
      readyWait = () => { clearTimeout(timer); readyWait = null; r(); };
    });
    if (frame) frame.replaceWith(f); else container.append(f);
    frame = f;
    return ready;
  }

  const check = (body, timeoutMs = 10000) => request({ type: 'check', fn: checkFunctionSource(body) }, timeoutMs);
  const storage = async () => (await request({ type: 'storage' }, 3000)).data ?? {};
  const settle = (ms) => new Promise((r) => setTimeout(r, ms));

  async function evaluate(code, checks = [], { signal, settleMs = 300 } = {}) {
    await render(code);
    await settle(settleMs);
    const results = [];
    for (const c of checks) {
      if (signal?.aborted) break;
      // each check starts from a fresh page, as a user would after a reload; earlier checks' clicks don't leak
      if (results.length) { await render(code, { keepLogs: true }); await settle(100); }
      let r = await check(c.run);
      if (r.ok && c.afterReload) {
        const data = await storage();
        await render(code, { storage: data, keepLogs: true });
        await settle(settleMs);
        r = await check(c.afterReload);
        if (!r.ok) r = { ...r, error: `after a reload: ${r.error}` };
      }
      results.push({ name: c.name, ok: !!r.ok, ...(r.ok ? {} : { error: String(r.error ?? 'failed') }) });
    }
    if (checks.length) { await render(code, { keepLogs: true }); await settle(settleMs); } // leave the app showing, fresh
    return { errors: [...new Set(errors)], checks: results, logs: logs.slice(-50) };
  }

  return {
    render, check, storage, evaluate,
    get errors() { return errors; },
    get frame() { return frame; },
    destroy() { removeEventListener('message', onMessage); frame?.remove(); frame = null; },
  };
}
