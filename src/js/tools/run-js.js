// run_js: run model-written JavaScript in an isolated sandbox and return the value of its last
// expression (or of an explicit `return`) plus what it logged.
//
// Threat model: the code is untrusted (a model wrote it, possibly steered by a malicious web page or
// tool result). It must not reach the chat page (DOM, cookies, storage, the model's memory, other
// tools), the network, or the host realm's objects, and it must not hang or crash the app.
//
// Browser: every run gets a fresh `<iframe sandbox="allow-scripts">` (no allow-same-origin: an opaque
// origin, so no cookies / localStorage / IndexedDB / OPFS / caches of the app, and no access to the
// parent's DOM or globals) whose srcdoc carries a CSP (`default-src 'none'`, `connect-src 'none'`:
// no fetch / XHR / WebSocket / EventSource / images / imports to any URL; scripts only inline, blob:
// and eval). The iframe is not cross-origin isolated (the permissions policy keeps that to same-origin
// frames), so there is no SharedArrayBuffer constructor, and the worker deletes WebAssembly (whose
// Memory({shared: true}) would still hand out one; nothing could share it). The iframe starts a dedicated Worker from a
// blob URL (inherits the CSP) and the code runs in that worker's global scope, off the page's thread.
// Before the code runs, the worker removes its own I/O and messaging (fetch, XMLHttpRequest,
// WebSocket, EventSource, importScripts, indexedDB, caches, navigator.storage, BroadcastChannel,
// Worker, postMessage, close, WebAssembly; defense in depth on top of the opaque origin and the CSP). Results
// travel back as strings only (worker -> iframe -> page via postMessage; the page accepts messages
// only from that iframe's window and only the first result), capped at `maxChars`. The page removes
// the iframe after every run, which also kills the worker: on a result, on timeout (default 2 s,
// started when the code is sent), on abort.
//
// Node (tests, evals; only with `allowNodeBackend: true`): a child process with Node's permission model
// (no file system, child processes, workers or addons; empty environment; 64 MB heap; killed on timeout)
// runs the code in a bare `vm` context through a runner that captured its intrinsics first. See
// run-js-node.js for the layers and what they don't cover (network sockets after a vm escape).

export const RUN_JS_DEFAULTS = { timeoutMs: 2000, maxChars: 4000, memoryMb: 64 };

/**
 * Bodies to try (in order) when the code needs an async function (a top-level `return` / `await`): the
 * last statement turned into a `return` if it looks like an expression (keeps "the last expression is
 * the result"), then the code as is. A candidate that does not compile is skipped.
 */
export function asyncBodies(code) {
  const lines = code.replace(/\s+$/, '').split('\n');
  let i = lines.length - 1;
  while (i >= 0 && /^\s*(\/\/.*)?$/.test(lines[i])) i--;
  const out = [];
  if (i >= 0) {
    const parts = lines[i].replace(/;\s*$/, '').split(';');
    const tail = parts.at(-1).trim();
    if (tail && !/^(?:(?:const|let|var|if|for|while|do|switch|try|return|throw|function|class|async\s+function|import|export|break|continue|else)\b|[{}])/.test(tail)) {
      const head = parts.slice(0, -1).join(';');
      out.push([...lines.slice(0, i), (head ? head + '; ' : '') + 'return (' + tail + ');'].join('\n'));
    }
  }
  out.push(code);
  return out.map((b) => '(async () => {\n' + b + '\n})()');
}

// ---- the code that runs inside the sandbox worker (browser); a string, not a closure of this module ----
function workerSource(maxChars) {
  return `'use strict';
(() => {
  const post = self.postMessage.bind(self);
  const MAX = ${maxChars | 0};
  const fmt = (v) => {
    try {
      if (typeof v === 'string') return v;
      if (v === undefined) return 'undefined';
      if (typeof v === 'function') return 'function ' + (v.name || '(anonymous)');
      if (typeof v === 'bigint') return String(v) + 'n';
      if (typeof v === 'symbol' || typeof v === 'number' || typeof v === 'boolean' || v === null) return String(v);
      if (v instanceof Error) return v.name + ': ' + v.message;
      const s = JSON.stringify(v, (k, x) => (typeof x === 'bigint' ? String(x) + 'n' : x));
      return s === undefined ? String(v) : s;
    } catch { try { return String(v); } catch { return '[unprintable value]'; } }
  };
  const logs = [];
  let size = 0, cut = false;
  const log = (prefix) => (...args) => {
    if (size >= MAX) { cut = true; return; }
    let line = prefix + args.map(fmt).join(' ');
    if (size + line.length > MAX) { line = line.slice(0, MAX - size); cut = true; }
    logs.push(line);
    size += line.length + 1;
  };
  const con = { log: log(''), info: log(''), debug: log(''), trace: log(''), dir: log(''), table: log(''), warn: log('warning: '), error: log('error: ') };
  // remove I/O and messaging from the worker before the untrusted code runs
  const kill = (o, k) => {
    try { delete o[k]; } catch {}
    try { Object.defineProperty(o, k, { value: undefined, writable: false, configurable: false }); } catch {}
  };
  const names = ['fetch', 'XMLHttpRequest', 'WebSocket', 'WebSocketStream', 'EventSource', 'WebTransport', 'importScripts', 'indexedDB',
    'caches', 'BroadcastChannel', 'Worker', 'SharedWorker', 'postMessage', 'close', 'onmessage', 'onmessageerror', 'Request', 'Response',
    'FileReaderSync', 'requestFileSystemSync', 'webkitRequestFileSystemSync', 'storage', 'WebAssembly'];
  for (let o = self; o; o = Object.getPrototypeOf(o)) for (const k of names) if (Object.prototype.hasOwnProperty.call(o, k)) kill(o, k);
  for (const k of names) kill(self, k);
  try { for (let o = navigator; o; o = Object.getPrototypeOf(o)) for (const k of ['storage', 'locks', 'serviceWorker', 'sendBeacon']) if (Object.prototype.hasOwnProperty.call(o, k)) kill(o, k); } catch {}
  try { delete self.console; } catch {}
  try { Object.defineProperty(self, 'console', { value: Object.freeze(con), writable: false, configurable: false }); } catch {}
  const where = (e, offset) => {
    const m = /<anonymous>:(\\d+):(\\d+)/.exec(String(e && e.stack || ''));
    return m ? ' (line ' + Math.max(1, m[1] - offset) + ')' : '';
  };
  const indirect = eval;
  const asyncBodies = ${asyncBodies.toString()};
  const finish = (ok, result, error) => post({ ok, result: ok ? fmt(result).slice(0, MAX) : '', error: error || '', logs: logs.join('\\n'), truncated: cut || (ok && fmt(result).length > MAX) });
  addEventListener('message', async (e) => {
    const code = String(e.data);
    let offset = 0;
    try {
      let v;
      try { v = indirect(code); } catch (err) {
        // a top-level return / await: run the code as the body of an async function
        if (!(err instanceof SyntaxError) || !/return|await/.test(err.message)) throw err;
        offset = 3; // new Function's header lines + the async wrapper
        let fn = null;
        for (const body of asyncBodies(code)) { try { fn = new Function('return ' + body); break; } catch {} }
        if (!fn) throw err;
        v = fn();
      }
      if (v && typeof v.then === 'function') v = await v;
      finish(true, v);
    } catch (err) {
      finish(false, undefined, err instanceof Error ? err.name + ': ' + err.message + where(err, offset) : 'Uncaught ' + fmt(err));
    }
  }, { once: true });
})();
`;
}

const CSP = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:; worker-src blob:; connect-src 'none'; form-action 'none'; base-uri 'none'";

function sandboxDocument(maxChars) {
  const worker = JSON.stringify(workerSource(maxChars)).replace(/</g, '\\u003c');
  return `<!doctype html><meta http-equiv="Content-Security-Policy" content="${CSP}"><script>
(() => {
  let started = false;
  addEventListener('message', (e) => {
    if (e.source !== parent || started || !e.data || typeof e.data.code !== 'string') return;
    started = true;
    const url = URL.createObjectURL(new Blob([${worker}], { type: 'text/javascript' }));
    const w = new Worker(url);
    URL.revokeObjectURL(url);
    let done = false;
    const report = (d) => { if (done) return; done = true; w.terminate(); parent.postMessage(d, '*'); };
    w.onmessage = (m) => {
      const d = m.data || {};
      report({ type: 'done', ok: d.ok === true, result: String(d.result || ''), error: String(d.error || ''), logs: String(d.logs || ''), truncated: d.truncated === true });
    };
    w.onerror = (ev) => { ev.preventDefault(); report({ type: 'done', ok: false, error: String(ev.message || 'the code crashed'), result: '', logs: '' }); };
    w.postMessage(e.data.code);
  });
  parent.postMessage({ type: 'ready' }, '*');
})();
</script>`;
}

/** Browser: run code in a fresh sandboxed iframe + worker; resolves {ok, result, logs, error, truncated}. */
function runInIframe(code, { timeoutMs, maxChars, signal }) {
  return new Promise((resolve) => {
    const iframe = document.createElement('iframe');
    iframe.setAttribute('sandbox', 'allow-scripts');
    iframe.setAttribute('aria-hidden', 'true');
    iframe.tabIndex = -1;
    iframe.style.cssText = 'position:absolute;width:0;height:0;border:0;visibility:hidden';
    iframe.srcdoc = sandboxDocument(maxChars);
    let timer = setTimeout(() => finish({ ok: false, error: 'the sandbox did not start within 10 s' }), 10000);
    const str = (v) => (typeof v === 'string' ? v.slice(0, maxChars + 16) : '');
    const finish = (r) => {
      clearTimeout(timer);
      removeEventListener('message', onMessage);
      signal?.removeEventListener('abort', onAbort);
      iframe.remove(); // also terminates the worker
      resolve(r);
    };
    const onAbort = () => finish({ ok: false, error: 'aborted' });
    function onMessage(e) {
      if (e.source !== iframe.contentWindow || !e.data || typeof e.data !== 'object') return;
      if (e.data.type === 'ready') {
        clearTimeout(timer);
        timer = setTimeout(() => finish({ ok: false, error: `timed out after ${timeoutMs / 1000} s (the code was stopped)` }), timeoutMs);
        iframe.contentWindow.postMessage({ code }, '*');
      } else if (e.data.type === 'done') {
        const d = e.data;
        finish({ ok: d.ok === true, result: str(d.result), error: str(d.error), logs: str(d.logs), truncated: d.truncated === true });
      }
    }
    if (signal?.aborted) { resolve({ ok: false, error: 'aborted' }); return; }
    signal?.addEventListener('abort', onAbort, { once: true });
    addEventListener('message', onMessage);
    document.body.append(iframe);
  });
}

/**
 * Run untrusted JavaScript in the sandbox of the current environment (browser: iframe + worker; Node:
 * worker_threads + vm). Never throws for errors of the code; resolves {ok, result, logs, error, truncated}.
 */
export async function runSandboxed(code, {
  timeoutMs = RUN_JS_DEFAULTS.timeoutMs, maxChars = RUN_JS_DEFAULTS.maxChars, memoryMb = RUN_JS_DEFAULTS.memoryMb, signal, allowNodeBackend = false,
} = {}) {
  if (typeof code !== 'string' || !code.trim()) return { ok: false, error: 'no code given', result: '', logs: '' };
  if (typeof document !== 'undefined' && typeof window !== 'undefined') return runInIframe(code, { timeoutMs, maxChars, signal });
  if (typeof process !== 'undefined' && process.versions?.node) {
    const { runInNode } = await import('./run-js-node.js');
    // the Node backend is weaker than a browser origin (see run-js-node.js): callers opt in (tests, evals)
    if (!allowNodeBackend) return { ok: false, error: 'run_js in Node is disabled (pass allowNodeBackend: true for trusted tests / evals)', result: '', logs: '' };
    return runInNode(code, { timeoutMs, maxChars, memoryMb, signal, bodies: asyncBodies(code) });
  }
  return { ok: false, error: 'run_js needs a page (iframe sandbox) or Node', result: '', logs: '' };
}

/** The text the model sees for a run. Errors throw (the agent turns them into `Error: …` results). */
export function formatRun(r) {
  const logs = r.logs ? `\nconsole output:\n${r.logs}` : '';
  const more = r.truncated ? '\n[output truncated]' : '';
  if (!r.ok) throw new Error(r.error + logs + more);
  return (r.logs && r.result === 'undefined' ? `console output:\n${r.logs}` : r.result + logs) + more;
}

/**
 * The run_js tool. `confirm(code, {signal})` (optional, async -> boolean) is asked before every run
 * (the UI's "Ask before running code").
 */
export function createRunJs({ timeoutMs = RUN_JS_DEFAULTS.timeoutMs, maxChars = RUN_JS_DEFAULTS.maxChars, confirm, allowNodeBackend = false } = {}) {
  return {
    name: 'run_js',
    description: 'Run JavaScript in an isolated sandbox (no network, no page access, 2 s limit) and return the value of the last expression ' +
      '(or of a `return`) plus console.log output. Use it for any calculation, date arithmetic, counting, sorting or data processing ' +
      'instead of working it out yourself. new Date() is the current date and time. Examples: days until New Year: ' +
      '"const now = new Date(); const ny = new Date(now.getFullYear() + 1, 0, 1); Math.ceil((ny - now) / 86400000)"; ' +
      'sort numbers: "[42, 7, 19].sort((a, b) => a - b)".',
    parameters: {
      type: 'object',
      properties: { code: { type: 'string', description: 'JavaScript source; the last expression is the result' } },
      required: ['code'],
    },
    // waiting for the user's confirmation must not count against the agent's tool timeout
    ...(confirm ? { callTimeoutMs: 15 * 60_000 } : {}),
    async call({ code }, { signal, now } = {}) {
      if (confirm && !(await confirm(code, { signal }))) throw new Error('the user declined to run this code');
      // a pinned clock (evals): the sandbox's Date starts at that instant
      const pinned = now ? (typeof now === 'function' ? now() : now) : null;
      const src = pinned ? `{ const __t = ${pinned.getTime()}, __D = Date; Date = class extends __D { constructor(...a) { a.length ? super(...a) : super(__t); } static now() { return __t; } }; }\n${code}` : code;
      return formatRun(await runSandboxed(src, { timeoutMs, maxChars, signal, allowNodeBackend }));
    },
  };
}

export const runJs = createRunJs();
