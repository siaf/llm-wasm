// Node backend of run_js (tests, evals; opt-in: runSandboxed(…, {allowNodeBackend: true})). Node's `vm` is
// not a security boundary, so it is only the inner layer:
//
// 1. Each run is a fresh child process: `node --permission` with no --allow-* flags (no file system reads
//    or writes, no child processes, no worker threads, no native addons, no WASI), an empty environment,
//    a 64 MB V8 heap, stdin = the code, stdout = one size-capped JSON line, killed hard on timeout. The time
//    limit counts from the moment the child starts the code (it reports that on stdout), so a slow process
//    start on a loaded machine can't use up the code's time; the start itself has its own deadline.
//    Not covered by Node 22's permission model: network sockets (an escape from layer 2 could still open
//    connections) — another reason this backend is for the app's own tests and evals, not hostile input.
// 2. Inside it, the code runs in a bare `vm` context (only the JavaScript built-ins) through a runner that is
//    evaluated in that context *before* the code: it captures the intrinsics it needs, evaluates the code
//    (indirect eval), settles its promise and formats the result, the error and the console output into
//    primitive strings with those captured functions. The host side never calls into code the untrusted
//    code could have changed, never reads properties of values it threw, and is strict mode throughout (no
//    sloppy host frames for `caller` / Error.prepareStackTrace walks). WebAssembly is removed from the context.
import { spawn } from 'node:child_process';

// Runs inside the vm context, before the untrusted code: returns get() -> the result as a JSON string.
const RUNNER = String.raw`(code, bodies, MAX) => {
  'use strict';
  const G = globalThis, O = Object, JS = JSON, P = Promise, Err = Error, Syn = SyntaxError, Str = String, Re = RegExp;
  const apply = Reflect.apply, stringify = JS.stringify, then = P.prototype.then, resolve = P.resolve, exec = Re.prototype.exec;
  const defineProperty = O.defineProperty, freeze = O.freeze, slice = Str.prototype.slice, isError = (v) => { try { return v instanceof Err; } catch { return false; } };
  const indirect = eval;
  const s = (v) => (typeof v === 'string' ? v : '');
  const cut = (v, n) => apply(slice, s(v), [0, n]);
  const fmt = (v) => {
    try {
      if (typeof v === 'string') return v;
      if (v === undefined) return 'undefined';
      if (typeof v === 'function') return 'function ' + s(v.name || '(anonymous)');
      if (typeof v === 'bigint' || typeof v === 'symbol' || typeof v === 'number' || typeof v === 'boolean' || v === null) return Str(v);
      if (isError(v)) return s(Str(v.name)) + ': ' + s(Str(v.message));
      const j = apply(stringify, JS, [v, (k, x) => (typeof x === 'bigint' ? Str(x) + 'n' : x)]);
      return typeof j === 'string' ? j : s(Str(v));
    } catch { try { return s(Str(v)); } catch { return '[unprintable value]'; } }
  };
  let logs = '', size = 0, truncated = false, state = 'pending', result = '', error = '';
  const log = (prefix) => function (...args) {
    if (size >= MAX) { truncated = true; return; }
    let line = prefix;
    for (let i = 0; i < args.length; i++) line += (i ? ' ' : '') + s(fmt(args[i]));
    if (size + line.length > MAX) { line = cut(line, MAX - size); truncated = true; }
    logs += (logs ? '\n' : '') + line;
    size += line.length + 1;
  };
  const where = (e, offset) => {
    try { const m = apply(exec, /<anonymous>:(\d+):\d+/, [s(Str(e.stack))]); return m ? ' (line ' + (m[1] - offset > 0 ? m[1] - offset : 1) + ')' : ''; } catch { return ''; }
  };
  const describe = (e, offset) => { try { return isError(e) ? s(Str(e.name)) + ': ' + s(Str(e.message)) + where(e, offset) : 'Uncaught ' + s(fmt(e)); } catch { return 'Uncaught exception'; } };
  const done = (v) => { if (state !== 'pending') return; const r = s(fmt(v)); result = cut(r, MAX); if (r.length > MAX) truncated = true; state = 'ok'; };
  const fail = (e, offset) => { if (state !== 'pending') return; error = cut(describe(e, offset), MAX); state = 'error'; };
  const get = freeze(() => '{"state":' + stringify(state) + ',"result":' + stringify(result) + ',"error":' + stringify(error) +
    ',"logs":' + stringify(logs) + ',"truncated":' + (truncated ? 'true' : 'false') + '}');
  try {
    defineProperty(G, 'console', { value: freeze({ log: log(''), info: log(''), debug: log(''), trace: log(''), dir: log(''), table: log(''), warn: log('warning: '), error: log('error: ') }), writable: false, configurable: false });
    delete G.WebAssembly; // no shared memory (WebAssembly.Memory({shared: true})), no wasm
  } catch {}
  let offset = 0, v;
  try {
    try { v = indirect(code); } catch (e) {
      // a top-level return / await: run the code as the body of an async function (first candidate that compiles)
      if (!(e instanceof Syn) || !apply(exec, /return|await/, [s(Str(e.message))])) throw e;
      let ran = false;
      for (let i = 0; i < bodies.length && !ran; i++) {
        try { v = indirect(bodies[i]); ran = true; offset = 1; } catch (e2) { if (!(e2 instanceof Syn)) { offset = 1; throw e2; } }
      }
      if (!ran) throw e;
    }
    apply(then, apply(resolve, P, [v]), [done, (e) => fail(e, offset)]);
  } catch (e) { fail(e, offset); }
  return get;
}`;

// First lines of the child: an empty environment (on Windows libuv passes a few required variables such
// as USERNAME and PATH even with env: {}; they are removed before anything else runs).
const PRELUDE = `'use strict';
for (const k of Object.keys(process.env)) delete process.env[k];
`;

// The child process (strict, permission model on): reads the code from stdin, writes one JSON line.
const STARTED = 'started\n';
const CHILD = PRELUDE + 'const STARTED = ' + JSON.stringify(STARTED) + ';\n' + String.raw`const vm = require('node:vm');
const [timeoutMs, maxChars] = JSON.parse(process.argv[1]);
let input = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (d) => { input += d; });
process.stdin.on('end', () => {
  const { code, bodies, runner } = JSON.parse(input);
  const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
  const ctx = vm.createContext(Object.create(null), { codeGeneration: { strings: true, wasm: false }, microtaskMode: 'afterEvaluate' });
  // import() (also from eval'd code) rejects with an error created inside the context: Node's own error would be a
  // host object, i.e. a way to the host's Function constructor (needs --experimental-vm-modules to be called)
  const importModuleDynamically = () => { throw vm.runInContext('new Error("import() is not available in the sandbox")', ctx); };
  process.stdout.write(STARTED);
  const t0 = Date.now();
  const timeout = 'timed out after ' + timeoutMs / 1000 + ' s (the code was stopped)';
  let get;
  // nothing thrown here is inspected: the runner catches the code's own errors, so a throw is the timeout (or a crash)
  try { get = vm.runInContext('(' + runner + ')(' + JSON.stringify(code) + ', ' + JSON.stringify(bodies) + ', ' + (maxChars | 0) + ')', ctx, { timeout: timeoutMs, filename: 'runner.js', importModuleDynamically }); }
  catch { return out({ state: 'error', error: Date.now() - t0 >= timeoutMs * 0.9 ? timeout : 'the code could not be run' }); }
  try { vm.runInContext('0', ctx, { timeout: Math.max(1, timeoutMs - (Date.now() - t0)) }); } // drain the context's job queue
  catch { return out({ state: 'error', error: timeout }); }
  if (typeof get !== 'function') return out({ state: 'error', error: 'the code could not be run' });
  const r = get();
  if (typeof r !== 'string' || r.length > 4 * maxChars + 4096) return out({ state: 'error', error: 'the result could not be read' });
  process.stdout.write(r + '\n');
});
`;

const flags = (memoryMb) => ['--permission', '--experimental-vm-modules', '--no-warnings', `--max-old-space-size=${memoryMb | 0 || 64}`, '--max-semi-space-size=4'];

// startupMs: the child has that long to write STARTED; timeoutMs then counts from there (else from the spawn)
function spawnChild(src, args, input, { timeoutMs, startupMs, maxOut, signal, memoryMb = 64 }) {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [...flags(memoryMb), '-e', src, ...args], { env: {}, stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true });
    let out = '', err = '', settled = false, started = !startupMs;
    const finish = (r) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      child.kill('SIGKILL');
      resolve(r);
    };
    let timer = started ? setTimeout(() => finish({ killed: 'timeout' }), timeoutMs) : setTimeout(() => finish({ killed: 'startup' }), startupMs);
    const onAbort = () => finish({ killed: 'abort' });
    signal?.addEventListener('abort', onAbort, { once: true });
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (d) => {
      out += d;
      if (!started && out.length >= STARTED.length) {
        if (!out.startsWith(STARTED)) return finish({ out, err, code: null });
        started = true;
        out = out.slice(STARTED.length);
        clearTimeout(timer);
        timer = setTimeout(() => finish({ killed: 'timeout' }), timeoutMs);
      }
      if (out.length > maxOut) finish({ killed: 'output' });
    });
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', (d) => { if (err.length < 4096) err += d; });
    child.on('error', (e) => finish({ crashed: String(e?.message ?? e) }));
    child.on('close', (code) => finish({ out, err, code }));
    child.stdin.on('error', () => {});
    child.stdin.end(input);
  });
}

const STARTUP_MS = 30000;

export async function runInNode(code, { timeoutMs, maxChars, memoryMb, signal, bodies }) {
  const r = await spawnChild(CHILD, [JSON.stringify([timeoutMs, maxChars])], JSON.stringify({ code, bodies, runner: RUNNER }),
    { timeoutMs: timeoutMs + 2000, startupMs: STARTUP_MS, maxOut: 4 * maxChars + 8192, signal, memoryMb });
  const fail = (error) => ({ ok: false, result: '', logs: '', error, truncated: false });
  if (r.killed === 'timeout') return fail(`timed out after ${timeoutMs / 1000} s (the code was stopped)`);
  if (r.killed === 'startup') return fail(`the sandbox did not start within ${STARTUP_MS / 1000} s`);
  if (r.killed === 'abort') return fail('aborted');
  if (r.killed === 'output') return fail('the output was too large');
  if (r.crashed) return fail(`the sandbox could not start: ${r.crashed}`);
  let d;
  try { d = JSON.parse(r.out.trim().split('\n').pop() || 'null'); } catch { d = null; }
  if (!d || typeof d !== 'object') {
    return fail(/heap out of memory|Allocation failed|JavaScript heap/i.test(r.err) ? `out of memory (limit ${memoryMb} MB; the code was stopped)` : 'the code crashed');
  }
  const str = (v) => (typeof v === 'string' ? v.slice(0, maxChars) : '');
  return d.state === 'ok'
    ? { ok: true, result: str(d.result), logs: str(d.logs), error: '', truncated: d.truncated === true }
    : { ok: false, result: '', logs: str(d.logs), error: str(d.error) || (d.state === 'pending' ? 'the code returned a promise that never settled (there are no timers or I/O in the sandbox)' : 'the code failed'), truncated: d.truncated === true };
}

/** Tests only: evaluate `src` in the sandbox child's own (main) realm, to check what an escape from the vm layer could
 * do (and, with startupMs, the start / time-limit timers: `src` reports its start by writing STARTED to stdout). */
export async function runInSandboxProcessRealm(src, { timeoutMs = 5000, startupMs } = {}) {
  const r = await spawnChild(PRELUDE + src, [], '', { timeoutMs, startupMs, maxOut: 65536 });
  return { out: r.out ?? '', err: r.err ?? '', code: r.code, killed: r.killed };
}
