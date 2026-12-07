// Node backend of run_js (tests, evals, CLI): the untrusted code runs in a worker_threads Worker with V8
// heap limits, inside a fresh `vm` context that has only the JavaScript built-ins (no require, process,
// Buffer, fetch, timers or host objects). See run-js.js for the threat model.
//
// Rules that keep host objects out of the context (a single host function reachable from the code
// would give it the host's Function constructor, i.e. `process` / `require`):
// - the code's value and promise are settled *inside* the context (microtaskMode 'afterEvaluate': the
//   context's own job queue is drained after every runInContext, under the timeout), never awaited by
//   the host (awaiting would hand host resolve functions to a user-defined `then`);
// - only strings cross back (formatted inside the context);
// - host errors (compile errors, the timeout) are recognised with host `instanceof` and never passed
//   into the context.
// Limits: synchronous code and promise chains are stopped by the vm timeout; anything that escapes it
// (and a memory bomb) by the V8 heap limit / worker.terminate().
import { Worker } from 'node:worker_threads';
import { asyncBodies } from './run-js.js';

// Evaluated inside the context before the code: console capture, formatting, settling the result.
const HELPERS = String.raw`(() => {
  const MAX = __MAX__;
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
  Object.defineProperty(globalThis, 'console', { value: Object.freeze({ log: log(''), info: log(''), debug: log(''), trace: log(''), dir: log(''), table: log(''), warn: log('warning: '), error: log('error: ') }), writable: false, configurable: false });
  const where = (e, offset) => { const m = /code\.js:(\d+)/.exec(String((e && e.stack) || '')); return m ? ' (line ' + Math.max(1, m[1] - offset) + ')' : ''; };
  const describe = (e, offset) => { try { return e instanceof Error ? e.name + ': ' + e.message + where(e, offset) : 'Uncaught ' + fmt(e); } catch { return 'Uncaught exception'; } };
  const P = Promise, then = P.prototype.then, resolve = P.resolve;
  const out = { state: 'pending', result: '', error: '' };
  return Object.freeze({
    settle(v, offset) {
      const ok = (x) => { out.state = 'ok'; out.result = String(fmt(x)); };
      const bad = (e) => { out.state = 'error'; out.error = String(describe(e, offset)); };
      try { then.call(resolve.call(P, v), ok, bad); } catch (e) { bad(e); }
    },
    fail(e, offset) { out.state = 'error'; out.error = String(describe(e, offset)); },
    state: () => String(out.state), result: () => String(out.result), error: () => String(out.error),
    logs: () => String(logs.join('\n')), cut: () => cut === true,
  });
})()`;

const WORKER = String.raw`
const { parentPort, workerData } = require('node:worker_threads');
const vm = require('node:vm');
const { code, timeoutMs, maxChars, helpers: HELPERS, bodies } = workerData;
const ctx = vm.createContext(Object.create(null), { codeGeneration: { strings: true, wasm: false }, microtaskMode: 'afterEvaluate' });
const h = vm.runInContext(HELPERS.replace('__MAX__', String(maxChars | 0)), ctx);
const str = (s) => (typeof s === 'string' ? s : '');
const send = (ok, result, error) => parentPort.postMessage({ ok, result: str(result).slice(0, maxChars), error: str(error), logs: str(h.logs()), truncated: h.cut() === true || str(result).length > maxChars });
const TIMEOUT = 'timed out after ' + timeoutMs / 1000 + ' s (the code was stopped)';
// import() rejects with an error created inside the context (a host error would carry the host's Function)
const importModuleDynamically = () => { throw vm.runInContext('new Error("import() is not available in the sandbox")', ctx); };
let script = null, offset = 0;
try { script = new vm.Script(code, { filename: 'code.js', importModuleDynamically }); } catch (e) {
  // compile errors are host SyntaxErrors: a top-level return / await runs the code as an async function body
  if (e instanceof SyntaxError && /return|await/.test(e.message)) {
    for (const b of bodies) { try { script = new vm.Script(b, { filename: 'code.js', importModuleDynamically }); offset = 1; break; } catch {} }
  }
  if (!script) send(false, '', (e instanceof Error ? e.name + ': ' + e.message : 'SyntaxError'));
}
if (script) {
  let sent = false;
  try {
    const v = script.runInContext(ctx, { timeout: timeoutMs });
    h.settle(v, offset);
    vm.runInContext('0', ctx, { timeout: timeoutMs }); // drains the context's job queue (promise chains)
  } catch (e) {
    // the vm timeout error may be created in either realm (afterEvaluate: in the context); its message is a primitive string
    let msg = '';
    try { msg = typeof e?.message === 'string' ? e.message : ''; } catch {}
    if (/^Script execution timed out/.test(msg)) { send(false, '', TIMEOUT); sent = true; }
    else if (e instanceof Error) { send(false, '', e.name + ': ' + e.message); sent = true; }
    else h.fail(e, offset); // a value thrown by the code (a context object): described inside the context
  }
  if (!sent) {
    const state = h.state();
    if (state === 'ok') send(true, h.result(), '');
    else if (state === 'error') send(false, '', h.error());
    else send(false, '', 'the code returned a promise that never settled (there are no timers or I/O in the sandbox)');
  }
}
`;

export function runInNode(code, { timeoutMs, maxChars, memoryMb, signal }) {
  return new Promise((resolve) => {
    const w = new Worker(WORKER, {
      eval: true, workerData: { code, timeoutMs, maxChars, helpers: HELPERS, bodies: asyncBodies(code) },
      resourceLimits: { maxOldGenerationSizeMb: memoryMb, maxYoungGenerationSizeMb: Math.max(4, memoryMb >> 2), codeRangeSizeMb: 16, stackSizeMb: 4 },
      env: {}, stdout: true, stderr: true,
      // needed for importModuleDynamically to be called (else import() rejects with a host error object)
      execArgv: ['--experimental-vm-modules', '--no-warnings'],
    });
    let settled = false;
    const finish = (r) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      w.terminate();
      resolve(r);
    };
    const timer = setTimeout(() => finish({ ok: false, error: `timed out after ${timeoutMs / 1000} s (the code was stopped)`, result: '', logs: '' }), timeoutMs + 500);
    const onAbort = () => finish({ ok: false, error: 'aborted', result: '', logs: '' });
    signal?.addEventListener('abort', onAbort, { once: true });
    w.on('message', (d) => finish({ ok: d?.ok === true, result: String(d?.result ?? ''), error: String(d?.error ?? ''), logs: String(d?.logs ?? ''), truncated: d?.truncated === true }));
    w.on('error', (e) => finish({ ok: false, result: '', logs: '', error: e?.code === 'ERR_WORKER_OUT_OF_MEMORY' ? `out of memory (limit ${memoryMb} MB; the code was stopped)` : `the code crashed: ${e?.message ?? e}` }));
    w.on('exit', () => finish({ ok: false, result: '', logs: '', error: 'the code stopped without a result' }));
  });
}
