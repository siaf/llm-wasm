// High-level engine: model download/cache -> load -> generate (streaming), on top of the WAT
// forward pass. The main thread only orchestrates: all compute runs in the worker pool and
// logits are read straight from shared wasm memory. Works in browsers and in Node
// (worker_threads; pass a file path as `model`).
//
//   const engine = await createEngine({ model, threads: 'auto', ctx, onProgress });
//   for await (const ev of engine.generate(messagesOrPrompt, { maxTokens, temperature, ... })) ...
//   engine.reset(); await engine.dispose();
import { detectFeatures, isNode, wasmBuildName } from './features.js';
import { createRuntime } from './runtime.js';
import { openSource, readHeader, loadModel, chooseCtx, planMemory, memoryError } from './model.js';
import { qwen3Config } from './gguf.js';
import { quantSetFor, headerKinds } from './quants.js';
import { Tokenizer } from './tokenizer.js';
import { formatChat } from './chat-template.js';
import { sample, createRng } from './sampler.js';

const MiB = 1 << 20;
const now = () => performance.now();

/**
 * @param {object} o
 * @param {string|URL|Blob} o.model  URL (browser: fetched + cached in OPFS), file path (Node), Blob/File
 * @param {number|'auto'} [o.threads='auto']  worker count; 'auto' = hardwareConcurrency and the
 *   decode / prefill thread counts are auto-tuned at load (override with decodeThreads / prefillThreads)
 * @param {number} [o.ctx]  context length (default 4096, or less if memory would exceed ~2 GiB). A requested ctx
 *   that doesn't fit the memory limit is clamped to the largest one that does (info.ctxClamped, info.requestedCtx)
 * @param {boolean} [o.ctxStrict]  throw (error.code 'memory') instead of clamping
 * @param {(p:{phase:'download'|'load'|'compile'|'tune', loaded:number, total:number, cached?:boolean}) => void} [o.onProgress]
 * @param {number} [o.batch=128]  max tokens per prefill batch (forward_batch)
 * @param {number} [o.chunk=0]  decode row split: 0 = static (best for bandwidth-bound decode), >0 = dynamic chunks of this many rows
 * @param {number} [o.prefillChunk=1]  prefill split: >0 = dynamic (L1-sized row tiles from a shared counter; evens out P/E cores), 0 = static
 * @param {string} [o.build]  force a wasm build (llm, llm-simd, llm-scalar, *-st)
 * @param {AbortSignal} [o.signal]  aborts download/load
 * @param {'cache'|'always'|false} [o.autotune='cache']  threads 'auto': reuse the decode/prefill thread
 *   counts tuned on an earlier load (localStorage, keyed by CPU count, pool size, build and model shape),
 *   or always re-tune, or never tune (use the whole pool)
 * @param {number} [o.warmupTokens=16]  JIT warm-up batch run before tuning (a smaller one mis-tunes)
 */
export async function createEngine({
  model, threads = 'auto', ctx, onProgress = () => {}, batch = 128, chunk = 0, prefillChunk = 1, build,
  decodeThreads, prefillThreads, spin, signal, ctxStrict = false, autotune: autotuneMode = 'cache', warmupTokens = 16,
} = {}) {
  const tStart = now(), timings = {};
  const userProgress = onProgress;
  onProgress = (p) => userProgress({ ...p, elapsedMs: now() - tStart });
  const features = detectFeatures();
  let input = model;
  let t = now();
  if ((typeof model === 'string' || model instanceof URL) && !(isNode && !/^https?:/i.test(String(model)))) {
    const { fetchModel } = await import('./model-cache.js');
    input = await fetchModel(String(model), { signal, onProgress: (p) => onProgress({ phase: 'download', ...p }) });
  }
  timings.downloadMs = now() - t; // OPFS lookup / download (0 for Node paths and Blobs)
  const src = await openSource(input);
  let rt;
  try {
    t = now();
    const header = await readHeader(src);
    const cfg = qwen3Config(header.metadata, header.tensors);
    const tokenizer = Tokenizer.fromGGUF(header.metadata);
    timings.headerMs = now() - t; // read + parse the GGUF header, build the tokenizer
    const buildName = build ?? wasmBuildName(features, { set: quantSetFor(headerKinds(header)) });
    const shared = !buildName.endsWith('-st');
    const hc = features.hardwareConcurrency || 1;
    const poolSize = !shared ? 1 : threads === 'auto' ? Math.max(1, Math.min(hc, 16)) : Math.max(1, threads | 0);
    const tmax = Math.max(1, batch | 0);

    // one memory, sized once for everything; shrink the context if it doesn't fit (unless ctxStrict)
    let ctxLen = chooseCtx(cfg, { ctx, tmax, threads: poolSize, strict: ctxStrict });
    onProgress({ phase: 'compile', loaded: 0, total: 1 });
    for (;;) {
      const mb = Math.ceil(planMemory(cfg, { ctx: ctxLen, tmax, threads: poolSize }).total / MiB) + 2;
      try {
        rt = await createRuntime({ build: build ?? buildName, auto: !build, threads: poolSize, initialMB: mb, maxMB: mb, features, spin });
        break;
      } catch (e) {
        if (!(e instanceof RangeError)) throw e;
        if (ctxStrict || ctxLen <= 256) {
          const err = memoryError(cfg, ctxLen, tmax, poolSize, (mb - 1) * MiB);
          err.message = `could not allocate ${mb} MiB of wasm memory (${e.message}); ${err.message}`;
          throw err;
        }
        ctxLen >>= 1; // auto-shrink the KV cache until the allocation succeeds
      }
    }
    onProgress({ phase: 'compile', loaded: 1, total: 1 });
    Object.assign(timings, rt.timings); // compileMs, memoryMs, instantiateMs, workersMs
    t = now();
    const m = await loadModel(rt, src, header, { ctx: ctxLen, tmax, onProgress, signal });
    timings.loadMs = now() - t; // all tensors + RoPE table + descriptor
    Object.assign(timings, m.timings); // readMs, repackMs (overlapping sums), tensorsMs, ropeMs
    await src.close();
    const engine = await makeEngine({ rt, m, cfg, tokenizer, features, ctxLen, tmax, chunk, prefillChunk, threads, decodeThreads, prefillThreads, onProgress, autotuneMode, warmupTokens });
    timings.tuneMs = engine.info.tuning?.ms ?? 0;
    timings.totalMs = now() - tStart;
    engine.info.timings = timings;
    engine.info.requestedCtx = ctx ?? null;
    engine.info.ctxClamped = !!ctx && ctxLen < Math.min(ctx, cfg.ctxLen || Infinity);
    return engine;
  } catch (e) {
    await rt?.close();
    await src.close();
    throw e;
  }
}

async function makeEngine({ rt, m, cfg, tokenizer, features, ctxLen, tmax, chunk, prefillChunk, threads, decodeThreads, prefillThreads, onProgress, autotuneMode = 'cache', warmupTokens = 16 }) {
  const V = cfg.vocabSize, poolSize = rt.pool?.size ?? 1;
  const thr = { decode: 1, prefill: 1 };
  let kvTokens = []; // tokens whose K/V are in the cache at positions 0..length-1
  let busy = null, disposed = false;

  const logits = () => new Float32Array(rt.memory.buffer, m.logits, V);
  const forward = (token, pos) => rt.run('forward', [m.desc, token, pos, '$tid', '$n', rt.ctl, chunk], thr.decode);
  const forwardBatch = (tokens, pos0, want) => {
    new Int32Array(rt.memory.buffer, m.btok, tokens.length).set(tokens);
    return rt.run('forward_batch', [m.desc, tokens.length, pos0, '$tid', '$n', rt.ctl, prefillChunk, want ? 1 : 0], thr.prefill);
  };
  // K/V for tokens at pos0.. ; logits of the last one end up in logits().
  // Returns how many tokens were processed (fewer than tokens.length if aborted between chunks).
  async function prefill(tokens, pos0, signal) {
    for (let i = 0; i < tokens.length; i += tmax) {
      if (signal?.aborted) return i;
      const part = tokens.slice(i, i + tmax), last = i + tmax >= tokens.length;
      if (part.length === 1) await forward(part[0], pos0 + i);
      else await forwardBatch(part, pos0 + i, last);
    }
    return tokens.length;
  }

  // thread counts
  const fixed = threads === 'auto' ? null : poolSize;
  thr.decode = Math.min(poolSize, decodeThreads ?? fixed ?? poolSize);
  thr.prefill = Math.min(poolSize, prefillThreads ?? fixed ?? poolSize);
  let tuning = null;
  if (poolSize > 1 && threads === 'auto' && (decodeThreads == null || prefillThreads == null)) {
    const key = `llm-wasm:tune:v2:${features.hardwareConcurrency}:${poolSize}:${rt.buildName}:${cfg.nLayers}x${cfg.dim}x${cfg.hiddenDim}x${cfg.vocabSize}`;
    const cached = autotuneMode === 'cache' ? readTune(key) : null;
    if (cached && cached.decode <= poolSize && cached.prefill <= poolSize) {
      // no JIT warm-up needed here: TTFT of the first generation after load was measured equal
      // with and without it (~175 ms, 128-token prompt); the warm-up only matters for tuning
      thr.decode = cached.decode;
      thr.prefill = cached.prefill;
      tuning = { cached: true, decode: [], prefill: [], ms: 0, date: cached.date };
    } else if (autotuneMode !== false) {
      tuning = await autotune();
      writeTune(key, { decode: thr.decode, prefill: thr.prefill, date: Date.now() });
    }
    kvTokens = [];
  }
  // autotune's warm-up runs on the whole pool; restore explicitly requested counts
  if (decodeThreads != null) thr.decode = Math.min(poolSize, decodeThreads);
  if (prefillThreads != null) thr.prefill = Math.min(poolSize, prefillThreads);

  async function autotune() {
    const res = { decode: [], prefill: [] };
    const time = async (fn, reps) => {
      let best = Infinity;
      for (let r = 0; r < reps; r++) { const t = now(); await fn(); best = Math.min(best, now() - t); }
      return best;
    };
    const t0 = now();
    // decode is memory-bound: a few threads saturate DRAM and SMT siblings only add barrier cost
    const decCands = [1, 2, 3, 4, 6, 8].filter((n) => n <= Math.max(2, Math.min(poolSize, Math.ceil(poolSize / 2))));
    // prefill is compute-bound: try a quarter .. all of the pool
    const preCands = [...new Set([Math.max(2, poolSize >> 1), (3 * poolSize) >> 2, poolSize])].filter((n) => n >= 2 && n <= poolSize).sort((a, b) => a - b);
    const warm = await warmup();
    onProgress({ phase: 'tune', loaded: 0, total: 2 });
    if (decodeThreads == null) {
      for (const n of decCands) {
        thr.decode = n;
        await forward(0, 0);
        res.decode.push({ threads: n, ms: await time(() => forward(0, 1), 2) });
      }
      thr.decode = res.decode.reduce((a, b) => (b.ms < a.ms ? b : a)).threads;
    }
    onProgress({ phase: 'tune', loaded: 1, total: 2 });
    if (prefillThreads == null) {
      const toks = warm;
      for (const n of preCands) {
        thr.prefill = n;
        res.prefill.push({ threads: n, ms: await time(() => forwardBatch(toks, 0, false), 1) });
      }
      thr.prefill = res.prefill.reduce((a, b) => (b.ms < a.ms ? b : a)).threads;
    }
    onProgress({ phase: 'tune', loaded: 2, total: 2 });
    res.ms = now() - t0;
    return res;
  }

  // Warm-up on every worker (V8 tiers wasm up lazily: the first calls run baseline code).
  async function warmup() {
    const warm = Array.from({ length: Math.max(4, Math.min(warmupTokens, tmax)) }, (_, i) => 1000 + i);
    thr.prefill = poolSize;
    if (warmupTokens > 0) await forwardBatch(warm, 0, true);
    thr.decode = poolSize;
    if (warmupTokens > 0) await forward(0, 0);
    return warm;
  }

  const stopIds = new Set([tokenizer.tokenToId('<|im_end|>'), tokenizer.tokenToId('<|endoftext|>'), tokenizer.eosId].filter((x) => x != null));

  async function* run(input, {
    maxTokens = 1024, temperature = 0.7, topK = 20, topP = 0.8, minP = 0, repetitionPenalty = 1,
    seed, enableThinking = false, signal, raw = false, stopTokens = [], ignoreEos = false, logitsProcessor,
  } = {}) {
    while (busy) await busy;
    if (disposed) throw new Error('engine disposed');
    let release;
    busy = new Promise((r) => { release = r; });
    try {
      const isIds = ArrayBuffer.isView(input) || (Array.isArray(input) && typeof input[0] === 'number');
      const tokens = isIds ? Array.from(input) : tokenizer.encode(typeof input !== 'string' ? formatChat(input, { enableThinking })
        : raw ? input : formatChat([{ role: 'user', content: input }], { enableThinking }));
      const stats = { promptTokens: tokens.length, cachedTokens: 0, genTokens: 0, prefillMs: 0, decodeMs: 0, prefillTokS: 0, decodeTokS: 0, stopReason: '' };
      if (logitsProcessor) stats.processorMs = 0;
      if (!tokens.length) throw new Error('empty prompt');
      if (tokens.length >= ctxLen) {
        stats.stopReason = 'ctx';
        yield { type: 'done', stats };
        return;
      }
      // reuse the cached prefix (multi-turn); the last prompt token is always re-run for its logits
      let p = 0;
      const lim = Math.min(kvTokens.length, tokens.length - 1);
      while (p < lim && kvTokens[p] === tokens[p]) p++;
      kvTokens.length = p;
      stats.cachedTokens = p;
      let t0 = now();
      const done = await prefill(tokens.slice(p), p, signal);
      kvTokens.push(...tokens.slice(p, p + done));
      stats.prefillMs = now() - t0;
      stats.prefillTokS = done ? (done * 1000) / stats.prefillMs : 0;
      if (done < tokens.length - p) {
        stats.stopReason = 'abort';
        yield { type: 'done', stats };
        return;
      }

      const rng = createRng(seed);
      const stops = new Set([...(ignoreEos ? [] : stopIds), ...stopTokens]);
      const recent = tokens.slice(-64);
      const decoder = tokenizer.createDecoder();
      const generated = [];
      let pos = tokens.length, forwards = 0;
      for (;;) {
        if (signal?.aborted) { stats.stopReason = 'abort'; break; }
        t0 = now();
        if (logitsProcessor) {
          logitsProcessor(logits(), generated);
          stats.processorMs += now() - t0;
        }
        const id = sample(logits(), { temperature, topK, topP, minP, repetitionPenalty, recent, rng });
        stats.decodeMs += now() - t0;
        if (stops.has(id)) { stats.stopReason = 'eos'; break; }
        generated.push(id);
        stats.genTokens++;
        recent.push(id);
        if (recent.length > 64) recent.shift();
        yield { type: 'token', text: decoder.push(id), id };
        if (stats.genTokens >= maxTokens) { stats.stopReason = 'length'; break; }
        if (pos >= ctxLen) { stats.stopReason = 'ctx'; break; }
        if (signal?.aborted) { stats.stopReason = 'abort'; break; }
        t0 = now();
        await forward(id, pos);
        stats.decodeMs += now() - t0;
        kvTokens.push(id);
        pos++;
        forwards++;
      }
      const tail = decoder.flush();
      if (tail) yield { type: 'token', text: tail, id: -1 };
      stats.decodeTokS = forwards ? (forwards * 1000) / stats.decodeMs : 0;
      yield { type: 'done', stats };
    } finally {
      busy = null;
      release();
    }
  }

  const engine = {
    info: {
      features, build: rt.buildName, variant: rt.variant, threads: thr.decode, prefillThreads: thr.prefill, poolSize,
      ctx: ctxLen, batch: tmax, chunk, prefillChunk, config: cfg, memoryBytes: m.memoryBytes, weightBytes: m.weightBytes, scratchBytes: m.scratchBytes,
      kvBytes: m.kvBytes, wasmBytes: rt.wasmBytes, tuning,
    },
    tokenizer,
    /**
     * Async iterator of {type:'token', text, id} ... {type:'done', stats}. `input`: chat messages, a
     * user string (or exact prompt with raw), or an array of prompt token ids (used as-is).
     * opts.logitsProcessor(logits, generatedIds) runs before each sample and may edit the logits in place.
     */
    generate: (input, opts) => run(input, opts),
    /** Forget the KV cache (next generate re-prefills everything). */
    reset() { kvTokens = []; },
    /** Terminate the workers and release the wasm memory (all references dropped). Idempotent. */
    async dispose() {
      if (disposed) return;
      disposed = true;
      kvTokens = [];
      await rt.close();
      engine.raw.rt = null;
    },
    /** Low-level access (tests, benchmarks). forward/prefill invalidate the generate() prefix cache. */
    raw: {
      rt, desc: m.desc, plan: m.plan,
      forward: (token, pos) => { kvTokens = []; return forward(token, pos); },
      forwardBatch: (tokens, pos0, want = true) => { kvTokens = []; return forwardBatch(tokens, pos0, want); },
      prefill: (tokens, pos0 = 0) => { kvTokens = []; return prefill(tokens, pos0); },
      logits,
      setThreads({ decode, prefill: pf } = {}) {
        if (decode) engine.info.threads = thr.decode = Math.min(decode, poolSize);
        if (pf) engine.info.prefillThreads = thr.prefill = Math.min(pf, poolSize);
      },
      setChunk(c, pc = prefillChunk) { chunk = c; prefillChunk = pc; engine.info.chunk = c; engine.info.prefillChunk = pc; },
      /** llm-prof build only: ms per phase accumulated by thread 0 since the last call (then reset). */
      profile() {
        const a = new Float64Array(rt.memory.buffer, m.plan.prof, 16);
        const names = ['serial', 'qkv', 'attention', 'o', 'swiglu', 'gate_up', 'down', 'lm_head', 'batch_serial'];
        const r = Object.fromEntries(names.map((n, i) => [n, a[i]]));
        r.barrier_wait = a[15];
        a.fill(0);
        return r;
      },
    },
  };
  return engine;
}

// Thread-tuning cache (browser main thread only; Node and workers have no localStorage).
function readTune(key) {
  try {
    const v = JSON.parse(globalThis.localStorage?.getItem(key) ?? 'null');
    return v && Number.isInteger(v.decode) && Number.isInteger(v.prefill) && v.decode > 0 && v.prefill > 0 ? v : null;
  } catch { return null; }
}
function writeTune(key, v) {
  try { globalThis.localStorage?.setItem(key, JSON.stringify(v)); } catch { /* storage unavailable */ }
}