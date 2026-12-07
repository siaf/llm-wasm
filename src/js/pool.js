// Worker pool: N workers instantiate the same WebAssembly.Module over the same shared
// WebAssembly.Memory and run WAT entry points in lockstep (they sync with WAT barriers in
// shared memory; the main thread never blocks on atomics, it only awaits 'done' messages).
// Works with browser module Workers and Node worker_threads.
import { isNode } from './features.js';

export class Pool {
  static async create({ module, memory, size }) {
    const pool = new Pool();
    pool.size = size;
    pool.threads = size;
    pool.workers = [];
    pool.pending = new Map();
    pool.nextId = 1;
    pool.broken = null;
    const url = new URL('./worker.js', import.meta.url);
    const NodeWorker = isNode ? (await import('node:worker_threads')).Worker : null;
    try {
      await Promise.all(Array.from({ length: size }, (_, tid) => new Promise((resolve, reject) => {
        const w = isNode ? new NodeWorker(url) : new Worker(url, { type: 'module' });
        const onMessage = (msg) => {
          if (msg.type === 'boot') w.postMessage({ type: 'init', module, memory, tid });
          else if (msg.type === 'ready') resolve();
          else if (msg.type === 'done') pool._done(msg);
        };
        const onError = (e) => {
          const err = e instanceof Error ? e : new Error(e?.message || 'worker error');
          reject(err);
          pool._fail(err);
        };
        if (isNode) { w.on('message', onMessage); w.on('error', onError); }
        else { w.onmessage = (e) => onMessage(e.data); w.onerror = onError; }
        pool.workers[tid] = w;
      })));
    } catch (e) {
      pool.terminate();
      throw e;
    }
    return pool;
  }

  // Run exports[fn](...args) on workers 0..n-1 ('$tid'/'$n' placeholders are substituted).
  // Resolves with the per-thread return values. A trap or error in one worker rejects
  // immediately and breaks the pool: the other workers may be stuck in a barrier
  // (memory.atomic.wait32) forever, so all workers are terminated and later runs reject.
  run(fn, args, n = this.threads, mod) {
    if (this.broken) return Promise.reject(new Error(`worker pool is broken: ${this.broken.message}`));
    if (n < 1 || n > this.size) throw new RangeError(`threads ${n} not in 1..${this.size}`);
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { left: n, results: new Array(n), resolve, reject });
      for (let t = 0; t < n; t++) this.workers[t].postMessage({ type: 'run', id, fn, args, n, mod });
    });
  }

  // Instantiate `module` in every worker over the shared memory, importing the worker's main exports as "llm".
  link(name, module) {
    return this._all({ type: 'link', name, module });
  }

  // Weight memories 1..n: every worker instantiates the weight-kernel module per memory and splices its kernel
  // table into its main instance's (runtime.js addWeightMemories).
  linkWeights(module, mems) {
    return this._all({ type: 'wmem', module, mems });
  }

  _all(msg) {
    if (this.broken) return Promise.reject(new Error(`worker pool is broken: ${this.broken.message}`));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { left: this.size, results: new Array(this.size), resolve, reject });
      for (const w of this.workers) w.postMessage({ ...msg, id });
    });
  }

  _done(msg) {
    const p = this.pending.get(msg.id);
    if (!p) return;
    if (msg.error) { this._fail(new Error(`worker ${msg.tid}: ${msg.error}`)); return; }
    p.results[msg.tid] = msg.result;
    if (--p.left === 0) { this.pending.delete(msg.id); p.resolve(p.results); }
  }

  _fail(err) {
    if (!this.broken) this.broken = err;
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
    this.terminate();
  }

  // Thread-count auto-tune: measure(n) -> ms (lower is better) for each candidate; the
  // fastest becomes this.threads. Pass `override` to skip tuning.
  async autotune(measure, { candidates = defaultCandidates(this.size), override } = {}) {
    if (override) { this.threads = Math.min(override, this.size); return { threads: this.threads, timings: [] }; }
    const timings = [];
    for (const n of candidates.filter((n) => n <= this.size)) timings.push({ threads: n, ms: await measure(n) });
    this.threads = timings.reduce((a, b) => (b.ms < a.ms ? b : a)).threads;
    return { threads: this.threads, timings };
  }

  // Terminates every worker; resolves when they are gone (Node: worker.terminate() is async).
  terminate() {
    const done = this.workers.map((w) => w?.terminate());
    this.workers = [];
    this.broken ??= new Error('pool terminated');
    for (const p of this.pending.values()) p.reject(this.broken);
    this.pending.clear();
    return Promise.all(done).then(() => {});
  }
}

export function defaultCandidates(size) {
  const c = [1, 2, 4];
  for (let n = 6; n <= size; n += 2) c.push(n);
  if (!c.includes(size)) c.push(size);
  return c.filter((n) => n <= size);
}