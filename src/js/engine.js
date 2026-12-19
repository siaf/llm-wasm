// High-level engine: model download/cache -> load -> generate (streaming), on top of one of two
// backends: the WAT forward pass (backend 'wasm': all compute in the worker pool, logits read
// straight from shared wasm memory; browsers, and Node via worker_threads - pass a file path as
// `model`) or the WebGPU forward pass (backend 'webgpu', src/js/webgpu.js, loaded with a dynamic
// import() only when used). Tokenizer, sampling and scheduling are the same JS for both.
//
//   const engine = await createEngine({ model, backend: 'auto', threads: 'auto', ctx, onProgress });
//   for await (const ev of engine.generate(messagesOrPrompt, { maxTokens, temperature, ... })) ...
//   engine.reset(); await engine.dispose();
import { detectFeatures, isNode, wasmBuildName } from './features.js';
import { createRuntime } from './runtime.js';
import { openSource, readHeader, loadModel, chooseCtx, planMemory, memoryError, defaultStateSlots, httpSource, applyQsa, defaultCtx, defaultSpeculative, MTP_ROWS, MTP_VERIFY, qsaPlan } from './model.js';
import { qwen3Config, splitName } from './gguf.js';
import { quantSetFor, headerKinds } from './quants.js';
import { Tokenizer } from './tokenizer.js';
import { formatChat, templateFor } from './chat-template.js';
import { sample, createRng } from './sampler.js';
import { readTuneStore, writeTuneStore } from './tune-store.js';

const MiB = 1 << 20;
const VISION_HEADROOM_MB = 1536; // vision projector weights (Q8_0) + activations of the largest image
const VISION_ARCHS = ['qwen35', 'qwen4exp']; // text models with a qwen3vl_merger projector (M-RoPE)
const now = () => performance.now();

/**
 * @param {object} o
 * @param {string|URL|Blob} o.model  URL (browser: fetched + cached in OPFS), file path (Node), Blob/File
 * @param {'auto'|'wasm'|'webgpu'} [o.backend='auto']  'auto' = WebGPU when a hardware adapter exists, passes
 *   the kernel self-test and the model loads onto it, else wasm (info.gpuFallback says why); 'webgpu'
 *   throws instead of falling back (and also accepts a software adapter)
 * @param {object} [o.gpu]  WebGPU options: { batch: prefill tokens per pass (256), selfTest (true), tune ('cache' | 'always' | false: kernel config
 *   autotune, cached per adapter + model shape in localStorage / IndexedDB in a Worker), matvec: {wg, tpr}, matmul: {bm, bn, bk, f16} (fixed configs),
 *   maxBinding: cap on bytes per weight buffer (tests; default: the device's binding / buffer limits),
 *   budgetBytes: GPU memory budget, 'auto' (default: src/js/gpu-memory.js estimate) | bytes | Infinity - MoE models whose weights
 *   exceed it keep the other weights + a cache of the most used experts on the GPU and the rest in RAM (expert offload),
 *   offload: { policy: 'lfu' | 'lru', decode: 'resume' | 'sync' },
 *   pleTable: Qwen4's 11.5 GB n-gram (PLE) table on the GPU (no CPU row reads between decode steps, speculative next
 *   step on): 'auto' (default: when everything fits a known GPU memory budget with 10 % headroom; not under expert
 *   offload or in Safari) | true | false; the outcome + reason in info.gpu.pleTable }
 * @param {number|'auto'} [o.threads='auto']  worker count; 'auto' = hardwareConcurrency and the
 *   decode / prefill thread counts are auto-tuned at load (override with decodeThreads / prefillThreads)
 * @param {number} [o.ctx]  context length (default 4096, or less if memory would exceed ~2 GiB; Qwen4: 16384). A requested ctx
 *   that doesn't fit the memory limit is clamped to the largest one that does (info.ctxClamped, info.requestedCtx)
 * @param {boolean} [o.ctxStrict]  throw (error.code 'memory') instead of clamping
 * @param {(p:{phase:'download'|'load'|'compile'|'tune', loaded:number, total:number, cached?:boolean}) => void} [o.onProgress]
 * @param {number} [o.batch=128]  max tokens per prefill batch (forward_batch)
 * @param {number} [o.chunk=0]  decode row split: 0 = static (best for bandwidth-bound decode), >0 = dynamic chunks of this many rows
 * @param {number} [o.prefillChunk=1]  prefill split: >0 = dynamic (L1-sized row tiles from a shared counter; evens out P/E cores), 0 = static
 * @param {string} [o.build]  force a wasm build (llm, llm-simd, llm-scalar, *-st)
 * @param {AbortSignal} [o.signal]  aborts download/load
 * @param {'cache'|'always'|false} [o.autotune='cache']  threads 'auto': reuse the decode/prefill thread
 *   counts tuned on an earlier load (localStorage, IndexedDB in a Worker; keyed by CPU count, pool size, build and model shape),
 *   or always re-tune, or never tune (use the whole pool)
 * @param {number} [o.warmupTokens=16]  JIT warm-up batch run before tuning (a smaller one mis-tunes)
 * @param {string|URL|Blob} [o.mmproj]  vision projector GGUF (Qwen3.5 / Qwen3-VL mmproj) loaded after the model; or
 *   later with engine.loadVision(mmproj). Chat messages may then contain {type: 'image', image} items (image:
 *   {width, height, data: RGB u8} or, in browsers, a Blob / ImageBitmap)
 * @param {{minTokens?: number, maxTokens?: number, cacheImages?: number}} [o.vision]  image token budget (default 8..2116 tokens per image, as llama.cpp;
 *   per image: {type: 'image', image, maxTokens, crop: {x, y, width, height}}); cacheImages: embeddings of the most recently used
 *   images kept (default 8; an unchanged screenshot is not encoded again, matched by a 64-bit content hash)
 * @param {{topK?: number}|false} [o.qsa]  Qwen4 sparse attention: topK overrides the GGUF's indexer top_k (checks against llama.cpp
 *   --override-kv qwen4exp.attention.indexer.top_k=int:N); false = dense attention at every length (differs from llama.cpp past top_k keys)
 * @param {'auto'|number} [o.memories='auto']  wasm backend: 'auto' = one wasm memory, or - for models that don't fit
 *   one 4 GiB wasm32 memory - the weights spread over extra memories (WebAssembly multi-memory); n = force n memories
 *   (tests). info.memories / info.memorySizes report the layout
 * @param {'auto'|number|false} [o.tabMemory='auto']  per-tab memory budget of browsers that kill a tab over a limit
 *   (Safari / WebKit: tab-memory.js tabMemoryLimit, 6 GiB by default): a model needing more throws (error.code
 *   'tab-memory') before anything is allocated; a number sets the budget; false = no check (load anyway)
 */
export async function createEngine({
  model, backend = 'auto', gpu = {}, threads = 'auto', ctx, onProgress = () => {}, batch = 128, chunk = 0, prefillChunk = 1, build,
  decodeThreads, prefillThreads, spin, signal, ctxStrict = false, autotune: autotuneMode = 'cache', warmupTokens = 16, stateCheckpoints, mmproj, vision = {},
  memories = 'auto', qsa, speculative, tabMemory = 'auto', sessions = {},
} = {}) {
  const tStart = now(), timings = {};
  const userProgress = onProgress;
  onProgress = (p) => userProgress({ ...p, elapsedMs: now() - tStart });
  const features = detectFeatures();
  let input = model;
  let t = now();
  if ((typeof model === 'string' || model instanceof URL) && !(isNode && !/^https?:/i.test(String(model)))) {
    const { fetchModel } = await import('./model-cache.js');
    const url = String(model), last = url.split(/[?#]/)[0].split('/').pop(), sp = splitName(decodeURIComponent(last));
    if (sp && sp.count > 1) {
      // split GGUF: every part; on the page's own server (the dev server's models/) read in place with HTTP ranges,
      // elsewhere downloaded to OPFS part by part (each cached on its own) - then read as one virtual file
      input = [];
      const same = globalThis.location && new URL(url, location.href).origin === location.origin;
      for (let i = 0; i < sp.count; i++) {
        const u = url.replace(last, encodeURIComponent(sp.name(i)));
        if (same) { input.push(await httpSource(u)); continue; }
        input.push(await fetchModel(u, { signal, onProgress: (p) => onProgress({ phase: 'download', part: i + 1, parts: sp.count, ...p }) }));
      }
    } else input = await fetchModel(url, { signal, onProgress: (p) => onProgress({ phase: 'download', ...p }) });
  }
  timings.downloadMs = now() - t; // OPFS lookup / download (0 for Node paths and Blobs)
  const src = await openSource(input);
  let rt;
  try {
    t = now();
    const header = await readHeader(src);
    const cfg = applyQsa(qwen3Config(header.metadata, header.tensors), qsa);
    // Qwen4 MTP block as the draft model of speculative decoding (loaded only then: +0.6 GB)
    cfg.mtpOn = cfg.arch === 'qwen4exp' && cfg.nextnLayers > 0 && (speculative ?? defaultSpeculative(cfg)) === 'mtp';
    if (cfg.ple && cfg.arch === 'qwen4exp') (await import('./ple.js')).checkPleTable(header); // fail before loading weights
    const tokenizer = Tokenizer.fromGGUF(header.metadata);
    const slots = stateCheckpoints ?? defaultStateSlots(cfg); // recurrent-state checkpoints (Qwen3.5)
    const planSlots = slots + (cfg.mtpOn ? 1 : 0); // + the speculative-decoding rollback slot
    timings.headerMs = now() - t; // read + parse the GGUF header, build the tokenizer
    // a browser with a per-tab memory limit (Safari ~8–16 GB depending on RAM, GPU buffers included) would kill the tab: refuse instead
    if (tabMemory !== false && (+tabMemory > 0 || /AppleWebKit/.test(features.env))) (await import('./tab-memory.js')).checkTabMemory(header, +tabMemory, features);
    let gpuFallback = null;
    if (backend === 'webgpu' || backend === 'auto') {
      const r = await createGpuEngine({ src, header, cfg, tokenizer, features, ctx, onProgress, signal, strict: backend === 'webgpu', gpu, stateSlots: slots, qsa });
      if (r.engine && cfg.mtpOn && !r.engine.raw.be?.verify) cfg.mtpOn = false; // (expert offload: no MTP)
      if (r.engine) {
        if (!r.engine.ownsSource) await src.close();
        const e = r.engine;
        e.info.timings = { ...timings, ...e.info.timings, totalMs: now() - tStart };
        e.info.requestedCtx = ctx ?? null;
        e.info.ctxClamped = !!ctx && e.info.ctx < Math.min(ctx, cfg.ctxLen || Infinity);
        if (mmproj) await e.loadVision(mmproj, { ...vision, onProgress, signal });
        e.raw.sessionDefaults = { sessions, tabMemory, features };
        return e;
      }
      gpuFallback = r.reason;
    } else if (backend !== 'wasm') throw new Error(`unknown backend ${backend} (auto, wasm, webgpu)`);
    const buildName = build ?? wasmBuildName(features, { set: quantSetFor(headerKinds(header), cfg.arch), arch: cfg.arch });
    const shared = !buildName.endsWith('-st');
    const hc = features.hardwareConcurrency || 1;
    const poolSize = !shared ? 1 : threads === 'auto' ? Math.max(1, Math.min(hc, 16)) : Math.max(1, threads | 0);
    const tmax = Math.max(1, batch | 0);

    // one memory, sized once for everything; shrink the context if it doesn't fit (unless ctxStrict). Models that
    // can take images (Qwen3.5) may grow it later by up to VISION_HEADROOM_MB for a vision projector (reserved
    // address space only; dropped if the browser refuses the larger maximum). Models whose plan exceeds one wasm32
    // memory (4 GiB) spread their weight matrices over extra memories (WebAssembly multi-memory; see planMemory and
    // runtime.js addWeightMemories); memories: n forces n memories (tests).
    const multi = features.multiMemory;
    const memOpt = memories === 'auto' ? (multi ? 'auto' : 1) : Math.max(1, memories | 0);
    if (memOpt !== 1 && !multi) throw Object.assign(new Error(`memories: ${memories} needs WebAssembly multi-memory, which this engine lacks`), { code: 'multi-memory' });
    let ctxLen;
    try {
      ctxLen = chooseCtx(cfg, { ctx: ctx ?? defaultCtx(cfg), tmax, threads: poolSize, strict: ctxStrict, slots: planSlots, memories: memOpt });
    } catch (e) {
      if (!multi && e.code === 'memory') e.message = e.message.replace('need WebAssembly multi-memory', 'need WebAssembly multi-memory, which this engine lacks');
      throw e;
    }
    let headroom = VISION_ARCHS.includes(cfg.arch) && vision !== false ? VISION_HEADROOM_MB : 0;
    let memPlan;
    onProgress({ phase: 'compile', loaded: 0, total: 1 });
    for (;;) {
      memPlan = planMemory(cfg, { ctx: ctxLen, tmax, threads: poolSize, slots: planSlots, memories: memOpt, reserve: headroom * MiB });
      const mb = Math.ceil(memPlan.sizes[0] / MiB) + 2;
      try {
        rt = await createRuntime({ build: build ?? buildName, auto: !build, threads: poolSize, initialMB: mb, maxMB: Math.min(4095, mb + headroom), features, spin });
        if (memPlan.sizes.length > 1) await rt.addWeightMemories(memPlan.sizes.slice(1));
        break;
      } catch (e) {
        if (!(e instanceof RangeError) || e.code === 'multi-memory') throw e;
        await rt?.close();
        rt = null;
        if (headroom) { headroom = 0; continue; }
        if (ctxStrict || ctxLen <= 256) {
          const err = memoryError(cfg, ctxLen, tmax, poolSize, (mb - 1) * MiB, planSlots, memPlan.sizes.length > 1 ? memOpt : 1);
          err.message = `could not allocate ${mb} MiB of wasm memory (${e.message}); ${err.message}`;
          throw err;
        }
        ctxLen >>= 1; // auto-shrink the KV cache until the allocation succeeds
      }
    }
    onProgress({ phase: 'compile', loaded: 1, total: 1 });
    Object.assign(timings, rt.timings); // compileMs, memoryMs, instantiateMs, workersMs
    t = now();
    const m = await loadModel(rt, src, header, { ctx: ctxLen, tmax, slots: planSlots, assign: memPlan.assign, onProgress, signal, qsa, mtp: cfg.mtpOn });
    timings.loadMs = now() - t; // all tensors + RoPE table + descriptor
    Object.assign(timings, m.timings); // readMs, repackMs (overlapping sums), tensorsMs, ropeMs
    // Qwen4 PLE rows are read from the model file while generating (src/js/ple.js): the engine keeps the source open
    const ple = cfg.ple && cfg.arch === 'qwen4exp' ? (await import('./ple.js')).createPleReader(src, header, cfg, ctxLen) : null;
    if (!ple) await src.close();
    const engine = await makeEngine({ rt, m, cfg, tokenizer, features, ctxLen, tmax, chunk, prefillChunk, threads, decodeThreads, prefillThreads, onProgress, autotuneMode, warmupTokens, stateSlots: slots, ple, src: ple ? src : null });
    timings.tuneMs = engine.info.tuning?.ms ?? 0;
    timings.totalMs = now() - tStart;
    engine.info.timings = timings;
    engine.info.requestedCtx = ctx ?? null;
    engine.info.ctxClamped = !!ctx && ctxLen < Math.min(ctx, cfg.ctxLen || Infinity);
    if (gpuFallback) engine.info.gpuFallback = gpuFallback;
    if (mmproj) await engine.loadVision(mmproj, { ...vision, onProgress, signal });
    engine.raw.sessionDefaults = { sessions, tabMemory, features };
    return engine;
  } catch (e) {
    await rt?.close();
    await src.close();
    throw e;
  }
}

/**
 * Thread counts the load-time autotune measures for a pool of poolSize workers. Decode is memory-bound: a few threads
 * saturate DRAM and SMT siblings only add barrier cost, so a large pool tries up to half of it. A small pool (<= 8)
 * tries all of it: browsers that cap hardwareConcurrency (Safari: 8 on a 16-core M4 Max) or lack relaxed SIMD
 * (compute-bound kernels) decode fastest on more threads (Safari M4: 8 -> ~200 vs 4 -> ~122 tok/s). Prefill is
 * compute-bound: half .. all of the pool.
 */
export function tuneCandidates(poolSize) {
  const decMax = poolSize <= 8 ? poolSize : Math.ceil(poolSize / 2);
  return {
    decode: [1, 2, 3, 4, 6, 8].filter((n) => n <= Math.max(2, decMax)),
    prefill: [...new Set([Math.max(2, poolSize >> 1), (3 * poolSize) >> 2, poolSize])].filter((n) => n >= 2 && n <= poolSize).sort((a, b) => a - b),
  };
}

async function makeEngine({ rt, m, cfg, tokenizer, features, ctxLen, tmax, chunk, prefillChunk, threads, decodeThreads, prefillThreads, onProgress, autotuneMode = 'cache', warmupTokens = 16, stateSlots = 4, ple = null, src = null }) {
  const V = cfg.vocabSize, poolSize = rt.pool?.size ?? 1;
  let mtp = null, mtpRing = null; // Qwen4 MTP draft block (speculative decoding) and its residual ring, set below when loaded
  const thr = { decode: 1, prefill: 1 };

  const logits = () => new Float32Array(rt.memory.buffer, m.logits, V);
  // Qwen4: the PLE n-gram embedding rows of the tokens go to plan.pe before the forward
  const pleWrite = async (tokens, pos0) => { if (ple) new Float32Array(rt.memory.buffer, m.plan.pe, tokens.length * ple.width).set(await ple.embed(tokens, pos0)); };
  const forward = async (token, pos) => {
    await pleWrite([token], pos);
    return rt.run('forward', [m.desc, token, pos, '$tid', '$n', rt.ctl, chunk], thr.decode);
  };
  // next: {tokens, pos0} of the batch after this one: its PLE rows are read while this one computes (Qwen4)
  const forwardBatch = async (tokens, pos0, want, next, nthreads = thr.prefill) => {
    await pleWrite(tokens, pos0);
    if (ple && next?.tokens.length) ple.prefetch(next.tokens, next.pos0);
    new Int32Array(rt.memory.buffer, m.btok, tokens.length).set(tokens);
    // want: logits of the last token (true / 1) or of the last want tokens (speculative verification)
    return rt.run('forward_batch', [m.desc, tokens.length, pos0, '$tid', '$n', rt.ctl, prefillChunk, want === true ? 1 : want | 0], nthreads);
  };
  // K/V for tokens at pos0.. ; logits of the last one end up in logits() (want 'logits').
  // snaps: [{pos, slot}] recurrent-state checkpoints to take when the prefill passes pos (Qwen3.5).
  // Returns how many tokens were processed (fewer than tokens.length if aborted between chunks).
  async function prefill(tokens, pos0, signal, want = 'logits', snaps = []) {
    for (const s of snaps) if (s.pos === pos0) await be.saveState(s.slot);
    for (let i = 0; i < tokens.length; i += tmax) {
      if (signal?.aborted) return i;
      const part = tokens.slice(i, i + tmax), last = i + tmax >= tokens.length, logitsNow = last && want !== 'none';
      const due = snaps.filter((s) => s.pos > pos0 + i && s.pos <= pos0 + i + part.length);
      if (due.length) setSnapshots(due);
      // image tokens (negative ids): their embeddings go straight into the batch's residual rows
      for (let t = 0; t < part.length; t++) if (part[t] < 0) new Float32Array(rt.memory.buffer, m.plan.bx + t * cfg.dim * 4, cfg.dim).set(be.imageRow(part[t]));
      const single = part.length === 1 && logitsNow && part[0] >= 0;
      if (single) await forward(part[0], pos0 + i);
      else await forwardBatch(part, pos0 + i, logitsNow, { tokens: tokens.slice(i + tmax, i + 2 * tmax), pos0: pos0 + i + tmax });
      if (due.length) setSnapshots([]);
      if (mtp) await mtp.catchUp(part, pos0 + i, single);
    }
    return tokens.length;
  }
  const slotAddr = (slot) => m.plan.ckBase + slot * m.stateBytes;
  function setSnapshots(list) {
    const t = new Int32Array(rt.memory.buffer, m.plan.snap, 1 + 2 * list.length);
    list.forEach((s, k) => { t[1 + 2 * k] = s.pos; t[2 + 2 * k] = slotAddr(s.slot) - m.plan.stateBase; });
    t[0] = list.length;
  }

  // thread counts
  const fixed = threads === 'auto' ? null : poolSize;
  thr.decode = Math.min(poolSize, decodeThreads ?? fixed ?? poolSize);
  thr.prefill = Math.min(poolSize, prefillThreads ?? fixed ?? poolSize);
  let tuning = null;
  if (poolSize > 1 && threads === 'auto' && (decodeThreads == null || prefillThreads == null)) {
    const key = `llm-wasm:tune:v3:${features.hardwareConcurrency}:${poolSize}:${rt.buildName}:${cfg.nLayers}x${cfg.dim}x${cfg.hiddenDim}x${cfg.vocabSize}`;
    const cached = autotuneMode === 'cache' ? await readTune(key) : null;
    if (cached && cached.decode <= poolSize && cached.prefill <= poolSize) {
      // no JIT warm-up needed here: TTFT of the first generation after load was measured equal
      // with and without it (~175 ms, 128-token prompt); the warm-up only matters for tuning
      thr.decode = cached.decode;
      thr.prefill = cached.prefill;
      tuning = { cached: true, decode: [], prefill: [], ms: 0, date: cached.date };
    } else if (autotuneMode !== false) {
      tuning = await autotune();
      await writeTune(key, { decode: thr.decode, prefill: thr.prefill, date: Date.now() });
    }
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
    const { decode: decCands, prefill: preCands } = tuneCandidates(poolSize);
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

  const info = {
    backend: 'wasm', features, build: rt.buildName, variant: rt.variant, threads: thr.decode, prefillThreads: thr.prefill, poolSize,
    ctx: ctxLen, batch: tmax, chunk, prefillChunk, config: cfg, memoryBytes: m.memoryBytes, weightBytes: m.weightBytes, scratchBytes: m.scratchBytes,
    memories: m.memorySizes.length, memorySizes: m.memorySizes,
    kvBytes: m.kvBytes, stateBytes: m.stateBytes, stateSlots: m.stateSlots, checkpointBytes: m.checkpointBytes, wasmBytes: rt.wasmBytes, tuning,
  };
  const be = { forward, prefill, logits, close: async () => { await rt.close(); await src?.close(); } };
  // M-RoPE rows of slots [from, from + rows.length / rd) (images; see finishEngine)
  be.writeRope = (from, rows) => new Float32Array(rt.memory.buffer, m.plan.rope + from * m.plan.m.ropeDims * 4, rows.length).set(rows);
  be.loadVision = async (src, header, opts) => {
    const { createWasmVision } = await import('./vision-wasm.js');
    return createWasmVision(rt, src, header, { threads: thr.prefill, chunk: prefillChunk, ...opts });
  };
  if (m.stateBytes) {
    // Gated DeltaNet states (one contiguous region) and their checkpoint slots live in wasm memory (planned
    // with the model); forward_batch snapshots into the slots mid-prompt (see setSnapshots), saveState /
    // loadState copy between calls (generate() calls are serialized: no worker touches the states meanwhile)
    const copy = (dst, src) => new Uint8Array(rt.memory.buffer).copyWithin(dst, src, src + m.stateBytes);
    be.saveState = async (slot) => { copy(slotAddr(slot), m.plan.stateBase); };
    be.loadState = async (slot) => { copy(m.plan.stateBase, slotAddr(slot)); };
    be.snapshots = true;
  }
  if (m.plan.mtp) {
    // Qwen4 MTP: the draft block runs over (token, trunk residual of the position before it) rows (mtp_batch). The trunk
    // residuals of recent positions are kept here (copied out of the forward's residual rows); every trunk forward is
    // followed by the MTP catch-up of its tokens (the draft block's KV cache follows the trunk's)
    const P = m.plan, hcd = cfg.hc.n * cfg.dim, V8 = Math.ceil(V / 8) * 8, ring = new Map(), specSlot = stateSlots;
    mtpRing = ring;
    const row = (addr) => new Float32Array(rt.memory.buffer, addr, hcd).slice();
    const keep = (pos, h) => { ring.delete(pos); ring.set(pos, h); while (ring.size > 16) ring.delete(ring.keys().next().value); };
    const trunkRows = (n, single) => Array.from({ length: n }, (_, j) => row(single ? P.tbase + P.t.res : P.qb[0] + j * hcd * 4));
    async function run(tokens, pos0, hs, want) {
      for (let i = 0; i < tokens.length; i += MTP_ROWS) {
        const n = Math.min(MTP_ROWS, tokens.length - i), H = new Float32Array(rt.memory.buffer, P.mtpH, n * hcd);
        new Int32Array(rt.memory.buffer, m.btok, n).set(tokens.slice(i, i + n));
        for (let j = 0; j < n; j++) { if (hs[i + j]) H.set(hs[i + j], j * hcd); else H.fill(0, j * hcd, (j + 1) * hcd); }
        await rt.run('mtp_batch', [m.desc, n, pos0 + i, '$tid', '$n', rt.ctl, prefillChunk, want && i + n === tokens.length ? 1 : 0], n <= 4 ? thr.decode : thr.prefill);
      }
    }
    mtp = {
      // after a trunk forward of tokens at pos0: their MTP rows (token, h of the position before)
      async catchUp(tokens, pos0, single) {
        if (tokens.some((t) => t < 0)) { ring.clear(); return; } // image rows: no MTP (spec decoding is off for them)
        const rows = trunkRows(tokens.length, single), hs = [ring.get(pos0 - 1) ?? null, ...rows.slice(0, -1)];
        rows.forEach((h, j) => keep(pos0 + j, h));
        await run(tokens, pos0, hs, false);
      },
    };
    // speculative decoding API (finishEngine): draft = MTP rows ending at the draft position -> logits of the last row;
    // verify = trunk forward of [x, drafts] with the logits of every row and a state snapshot after x; rollback = to it
    be.mtpDraft = async (tokens, pos0) => { await run(tokens, pos0, tokens.map((_, j) => ring.get(pos0 + j - 1) ?? null), true); return logits(); };
    be.verify = async (tokens, pos0) => {
      setSnapshots([{ pos: pos0 + 1, slot: specSlot }]);
      await forwardBatch(tokens, pos0, tokens.length, null, thr.prefill);
      setSnapshots([]);
      trunkRows(tokens.length, false).forEach((h, j) => keep(pos0 + j, h));
      return tokens.map((_, j) => new Float32Array(rt.memory.buffer, m.logits + j * V8 * 4, V));
    };
    be.rollback = async () => be.loadState(specSlot);
    be.specMax = MTP_VERIFY - 1;
    info.speculative = 'mtp';
  }
  // sessions (src/js/sessions.js wasmSessionStore): the per-position state copied out / back when conversations switch
  be.makeSessionStore = (mod) => mod.wasmSessionStore({ rt, m, cfg, ctxLen, ple, ring: () => mtpRing, slotAddr, qsa: qsaPlan(cfg, ctxLen) });
  const engine = finishEngine({ be, tokenizer, ctxLen, info, template: templateFor(cfg), stateSlots });
  Object.assign(engine.raw, {
    rt, be, desc: m.desc, plan: m.plan,
    forwardBatch: (tokens, pos0, want = true) => { engine.raw.invalidate(); return forwardBatch(tokens, pos0, want); },
    setThreads({ decode, prefill: pf } = {}) {
      if (decode) info.threads = thr.decode = Math.min(decode, poolSize);
      if (pf) info.prefillThreads = thr.prefill = Math.min(pf, poolSize);
    },
    setChunk(c, pc = prefillChunk) { chunk = c; prefillChunk = pc; info.chunk = c; info.prefillChunk = pc; },
    /** llm-prof build only: ms per phase accumulated by thread 0 since the last call (then reset). */
    profile() {
      const a = new Float64Array(rt.memory.buffer, m.plan.prof, 16);
      const names = ['serial', 'qkv', 'attention', 'o', 'swiglu', 'gate_up', 'down', 'lm_head', 'batch_serial'];
      const r = Object.fromEntries(names.map((n, i) => [n, a[i]]));
      r.barrier_wait = a[15];
      a.fill(0);
      return r;
    },
  });
  const close = engine.dispose;
  engine.dispose = async () => { await close(); engine.raw.rt = null; };
  return engine;
}

/**
 * WebGPU engine (dynamic import of webgpu.js). Returns { engine } or, unless `strict`, { reason } when
 * there is no usable adapter or anything fails (the caller falls back to wasm). Abort errors propagate.
 */
async function createGpuEngine({ src, header, cfg, tokenizer, features, ctx, onProgress, signal, strict, gpu = {}, stateSlots = 4, qsa }) {
  const fail = (reason, e) => {
    if (strict || e?.name === 'AbortError') throw e ?? new Error(reason);
    return { reason };
  };
  if (!globalThis.navigator?.gpu) return fail('WebGPU is not available (navigator.gpu missing)');
  try {
    const mod = await import('./webgpu.js');
    const r = await mod.requestAdapter({ allowFallback: strict });
    if (!r.adapter || r.reason) return fail(r.reason);
    const ctxLen = Math.min(ctx ?? defaultCtx(cfg) ?? 4096, cfg.ctxLen || Infinity);
    // GPU memory budget: MoE models keep the experts that don't fit in RAM (expert offload); other models ignore it
    const be = await mod.createWebGPUBackend({
      src, header, cfg, ctx: ctxLen, batch: gpu.batch ?? 256, onProgress, signal, adapter: r.adapter,
      selfTest: gpu.selfTest ?? true, matvec: gpu.matvec, matmul: gpu.matmul, maxBinding: gpu.maxBinding, tune: gpu.tune ?? 'cache', stateSlots: stateSlots + (cfg.mtpOn ? 1 : 0), trace: gpu.trace, mapPoll: gpu.mapPoll, steps: gpu.steps,
      offload: { ...gpu.offload, budgetBytes: gpu.budgetBytes ?? 'auto' }, qsa, pleTable: gpu.pleTable,
    });
    const g = be.info;
    const info = {
      backend: 'webgpu', gpu: g, features, build: 'webgpu', variant: 'webgpu', threads: null, prefillThreads: null, poolSize: 0,
      ctx: g.ctx, batch: g.batch, config: cfg, memoryBytes: 0, weightBytes: g.weightBytes, kvBytes: g.kvBytes, stateBytes: g.stateBytes,
      stateSlots: g.stateSlots, checkpointBytes: g.checkpointBytes, scratchBytes: g.activationBytes, // activations incl. the 2 live state slots
      gpuBytes: g.weightBytes + g.kvBytes + g.activationBytes + g.checkpointBytes + (g.pleTable?.bytes ?? 0), timings: { ...g.timings },
      offload: g.offload, // MoE expert offload: slots, resident / host bytes, live hit rate (stats)
      speculative: be.verify ? 'mtp' : false, // MTP draft block loaded (speculative decoding)
    };
    const engine = finishEngine({ be, tokenizer, ctxLen: g.ctx, info, template: templateFor(cfg), stateSlots });
    engine.ownsSource = !!be.ownsSource;
    Object.assign(engine.raw, {
      rt: null, be, // the backend object (scripts/lib/remote-gpu-engine.mjs drives it from Node)
      forwardBatch: (tokens, pos0, want = true) => { engine.raw.invalidate(); return be.prefill(tokens, pos0, null, want ? 'logits' : 'none'); },
      setThreads() {}, setChunk() {},
      /** Per-kernel GPU ms (timestamp queries) of the forwards run inside fn(); null without 'timestamp-query'. */
      gpuProfile: (fn) => be.profile(fn),
      argmax: () => be.argmax(),
      /** {forwards, encodeMs (JS command encoding + submit), waitMs (submit -> result read back)} since load */
      gpuCounters: () => ({ ...be.counters }),
    });
    return { engine };
  } catch (e) {
    return fail(`WebGPU: ${e?.message ?? e}`, e);
  }
}

/**
 * The backend-independent part: prompt handling, prefix reuse (multi-turn KV cache), sampling,
 * streaming. be: { forward(token, pos, want), prefill(tokens, pos0, signal, want) -> processed,
 * logits() -> Float32Array, close(), argmaxOnDevice?, argmax?(), saveState?(slot, pos), loadState?(slot, pos) } with
 * want 'logits' | 'argmax' | 'none'.
 *
 * Recurrent models (Qwen3.5 Gated DeltaNet layers: be.saveState exists): the KV-prefix trick alone can't
 * rewind - the recurrent state after token p can't be recovered from the state after later tokens.
 * So the engine keeps up to `stateSlots` checkpoints (state copies, LRU) taken while prefilling a prompt:
 * at the end of its system turn, at positions the host asks for (opts.checkpointAt), at its last two <|im_start|>
 * tokens and before its last token (in that priority). A new prompt that shares a prefix with
 * the cached tokens continues from the live state if the prefix covers everything cached (append-only
 * chats and agent loops, raw continuations), else from the latest checkpoint inside the shared prefix
 * (regenerate: n-1; edited last message: its <|im_start|>; next turn, whose template re-renders the
 * previous answer without its <think> block: the assistant header), else from scratch. The attention layers'
 * KV cache stays valid for every position of the shared prefix, so a checkpoint at c <= prefix is enough.
 * Eviction spares the checkpoints the current prompt may need next (pinned, see anchors()): the end of
 * its system turn and the start of the first assistant turn after its last user query — so after a
 * multi-step agent run, the next user turn and a new conversation with the same tools still resume.
 */
export function finishEngine({ be, tokenizer, ctxLen, info, template = 'qwen3', stateSlots = 4, sessions: sessionsOpt = {} }) {
  let disposed = false;
  const stopIds = new Set([tokenizer.tokenToId('<|im_end|>'), tokenizer.tokenToId('<|endoftext|>'), tokenizer.eosId].filter((x) => x != null));
  const recurrent = !!be.saveState && stateSlots > 0;
  let clock = 0;
  const samePrefix = (a, b, n) => { for (let i = 0; i < n; i++) if (a[i] !== b[i]) return false; return true; };
  const hasCheckpoint = (tokens, pos) => S.cks.some((c) => c.pos === pos && samePrefix(c.tokens, tokens, pos));
  // The live conversation (the one whose state is on the device): S.kv = tokens whose K/V are in the cache at positions
  // 0..length-1; S.cks = recurrent-state checkpoints {slot, pos, tokens: the prompt prefix [0, pos), used}; S.pinned =
  // the checkpoints the current prompt wants kept (not evicted by its own new ones): the end of a leading system turn
  // (a new conversation with the same system / tools block) and the first assistant turn after the last user query
  // (an agent run's next user turn re-renders it differently: see the class comment). Sessions: see below.
  const newConv = (o = {}) => ({ kv: [], cks: [], pinned: new Set(), id: 0, priority: 0, partition: null, store: null, used: 0, closed: false, ...o });
  const main = newConv(); // engine.generate's conversation
  let S = main;
  const IMS = tokenizer.tokenToId('<|im_start|>'), TR = tokenizer.tokenToId('<tool_response>');
  const [SYS, USER, ASSIST] = ['system', 'user', 'assistant'].map((r) => tokenizer.encode(r)[0]);
  function anchors(tokens) {
    const out = [];
    if (tokens[0] === IMS && tokens[1] === SYS) { const i = tokens.indexOf(IMS, 1); if (i > 0) out.push(i); }
    let a = -1;
    for (let i = tokens.length - 2; i >= 0; i--) {
      if (tokens[i] !== IMS) continue;
      if (tokens[i + 1] === ASSIST) a = i;
      else if (tokens[i + 1] === USER && !tokens.slice(i + 2, i + 5).includes(TR)) break;
    }
    if (a >= 0) out.push(a);
    return out;
  }
  // claim a slot (free or least recently used, sparing pinned ones) for a checkpoint at pos; the caller fills it
  function claimSlot(tokens, pos) {
    const pool = S.cks.filter((c) => !S.pinned.has(c));
    const c = S.cks.length < stateSlots ? { slot: S.cks.length } : (pool.length ? pool : S.cks).reduce((a, b) => (b.used < a.used ? b : a));
    if (!S.cks.includes(c)) S.cks.push(c);
    Object.assign(c, { pos, tokens: tokens.slice(0, pos), used: ++clock });
    return c;
  }
  async function saveCheckpoint(tokens, pos) {
    if (hasCheckpoint(tokens, pos)) return;
    await be.saveState(claimSlot(tokens, pos).slot, pos);
  }

  // images: an ImageContext (src/js/vision.js, loaded with the projector) expands <|image_pad|> into per-image
  // token ids (negative), encodes images and keeps the rope rows in line with the prompt's M-RoPE layout
  let vis = null;
  be.imageRow = (id) => vis.row(id);
  const imageItems = (input) => (Array.isArray(input) ? input.flatMap((m) => (Array.isArray(m?.content) ? m.content : []))
    .filter((it) => it && typeof it === 'object' && !('text' in it) && !(it.type === 'video' || 'video' in it))
    .map((it) => (it.crop || it.maxTokens ? { src: it.image ?? it.image_url, crop: it.crop, maxTokens: it.maxTokens } : it.image ?? it.image_url ?? it)) : []);

  // several conversations (engine.session): the lazily imported session manager (src/js/sessions.js) owns the queue,
  // parking and preemption once a second conversation exists; until then requests take a simple lock
  let mgr = null, busy = null;
  const sessCfg = { ...sessionsOpt };
  const lock = async (req) => {
    if (mgr) return mgr.acquire(req);
    while (busy) await busy;
    if (mgr) return mgr.acquire(req);
    let r;
    busy = new Promise((res) => { r = res; });
    req.unlock = () => { busy = null; r(); };
    return true;
  };
  const unlock = (req) => (req.unlock ? req.unlock() : mgr?.release(req));

  async function* run(sess, input, {
    maxTokens = 1024, temperature = 0.7, topK = 20, topP = 0.8, minP = 0, repetitionPenalty = 1,
    seed, enableThinking = false, signal, raw = false, stopTokens = [], ignoreEos = false, logitsProcessor, onImage, images, speculative = true,
    constraint = null, maskOnDevice = true, forced = 'step', priority, checkpointAt = [], overflow = 'error', overflowReserve,
    onPrefill,
  } = {}) {
    if (disposed) throw new Error('engine disposed');
    if (sess.closed) throw new Error('session closed');
    const req = { s: sess, priority: priority ?? sess.priority, ownPriority: priority != null, signal }, tq = now();
    if (!(await lock(req))) {
      yield { type: 'done', stats: { promptTokens: 0, cachedTokens: 0, genTokens: 0, prefillMs: 0, decodeMs: 0, prefillTokS: 0, decodeTokS: 0, queueMs: now() - tq, stopReason: 'abort' } };
      return;
    }
    let maskSet = false, curBits = null;
    const multi = () => !!mgr?.multi();
    // preemption point (several sessions): false = aborted while preempted; on resume, the argmax mask is set again
    const yieldPoint = async () => {
      if (!multi()) return true;
      if (!(await mgr.pause(req))) return false;
      if (maskSet) be.setArgmaxMask(curBits);
      return true;
    };
    let waitedMs = 0;
    const waitTimed = async () => { const t = now(), n0 = mgr?.preemptions(), ok = await yieldPoint(); waitedMs += now() - t; return { ok, preempted: mgr?.preemptions() !== n0 }; };
    // prefill pushing to S.kv; several sessions: in chunks of the backend's batch with preemption points between them
    // (after a preemption the remaining snapshot marks are dropped: their slots may hold the restored checkpoints)
    // opts.onPrefill: also in chunks, each waited for (a chunk without a readback only queues WebGPU's work)
    let reading = 0;
    const prefillRun = async (toks, p0, w, snaps = []) => {
      if (!multi() && !onPrefill) { const k = await be.prefill(toks, p0, signal, w, snaps); S.kv.push(...toks.slice(0, k)); return k; }
      const step = info.batch || toks.length;
      let done = 0;
      for (let i = 0; i < toks.length; i += step) {
        if (i) { const y = await waitTimed(); if (!y.ok) break; if (y.preempted) snaps = []; }
        const part = toks.slice(i, i + step), a = p0 + i, last = i + step >= toks.length;
        const sn = snaps.filter((x) => (i ? x.pos > a : x.pos >= a) && x.pos <= a + part.length);
        const k = await be.prefill(part, a, signal, last ? w : 'none', sn);
        S.kv.push(...part.slice(0, k));
        done += k;
        if (onPrefill) {
          if (!last && be.sync) await be.sync();
          onPrefill({ done: a + k, total: reading });
        }
        if (k < part.length) break;
      }
      return done;
    };
    try {
      if (mgr) { await mgr.activate(sess); mgr.emit(sess, { type: 'started' }); }
      const isIds = ArrayBuffer.isView(input) || (Array.isArray(input) && typeof input[0] === 'number');
      const chat = (msgs) => formatChat(msgs, { enableThinking, template });
      const imgs = isIds ? [] : images ?? imageItems(input); // opts.images: the images of a raw prompt, in order
      if (imgs.length && !vis) throw new Error('image input needs a vision projector: engine.loadVision(mmproj) (or createEngine({ mmproj }))');
      let tokens = isIds ? Array.from(input) : tokenizer.encode(typeof input !== 'string' ? chat(input)
        : raw ? input : chat([{ role: 'user', content: input }]));
      // chat messages that don't fit (with room for the answer): the overflow policy (src/js/overflow.js), reported in stats
      let fit = null;
      const budget = ctxLen - (overflowReserve ?? Math.min(maxTokens, 512));
      if (overflow !== 'error' && Array.isArray(input) && !isIds && !imgs.length && tokens.length > budget) {
        const { fitMessages } = await import('./overflow.js');
        fit = fitMessages(input, { policy: overflow, budget, tokenizer, count: (m) => tokenizer.encode(chat(m)).length });
        tokens = tokenizer.encode(chat(fit.messages));
      }
      if (imgs.length) tokens = await vis.expand(tokens, imgs);
      const stats = { promptTokens: tokens.length, cachedTokens: 0, genTokens: 0, prefillMs: 0, decodeMs: 0, prefillTokS: 0, decodeTokS: 0, stopReason: '' };
      if (multi()) stats.queueMs = now() - tq;
      if (fit) stats.overflow = fit.report;
      if (imgs.length) Object.assign(stats, { images: imgs.length, imageTokens: 0, imageEncodeMs: 0 });
      if (logitsProcessor || constraint) stats.processorMs = 0;
      if (constraint) stats.forcedTokens = 0;
      if (!tokens.length) throw new Error('empty prompt');
      if (tokens.length >= ctxLen) {
        stats.stopReason = 'ctx';
        yield { type: 'done', stats };
        return;
      }
      // greedy without a processor / penalty: the backend may pick on the device (WebGPU: argmax
      // kernel, 4-byte readback instead of all logits); identical result to sample()'s argmax.
      // A constraint (grammar: constrain/tool-constraint.js protocol) keeps that: the allowed tokens go to the device as a
      // bitset for a masked argmax (maskOnDevice; false = the JS path: all logits read back and masked in JS).
      const cons = constraint, greedyPlain = !(temperature > 0) && !logitsProcessor && (!repetitionPenalty || repetitionPenalty === 1);
      const maskDev = !!cons && maskOnDevice !== false && !!be.setArgmaxMask && greedyPlain;
      const onDevice = !!be.argmaxOnDevice && greedyPlain && (!cons || maskDev), consJS = cons && !maskDev;
      const want = onDevice ? 'argmax' : 'logits', V = info.config?.vocabSize;
      // forced tokens (the grammar allows exactly one): taken without their logits; 'step' runs them one by one without
      // a readback (same arithmetic as plain decoding), 'batch' prefills a run of them in one forward
      const forcedMode = cons && forced ? (forced === 'batch' ? 'batch' : 'step') : null;
      const generated = [];
      let next = -1;
      const consStep = () => {
        const tc = now();
        if (forcedMode) next = cons.forced(generated);
        if (next < 0 && maskDev) { curBits = cons.bits(generated, V); be.setArgmaxMask(curBits); maskSet = true; }
        stats.processorMs += now() - tc;
      };
      if (cons) consStep();
      const wantP = next >= 0 ? 'none' : want; // the first generated token is forced: the prompt's logits aren't needed
      // reuse the cached prefix (multi-turn); the last prompt token is always re-run for its logits
      let p = 0;
      const lim = Math.min(S.kv.length, tokens.length - 1);
      while (p < lim && S.kv[p] === tokens[p]) p++;
      if (recurrent && p < S.kv.length) {
        // the live recurrent state is past p: resume from the latest checkpoint inside the shared prefix
        let best = null;
        for (const c of S.cks) if (c.pos <= p && (!best || c.pos > best.pos) && samePrefix(c.tokens, tokens, c.pos)) best = c;
        if (best) { await be.loadState(best.slot, best.pos); best.used = ++clock; }
        p = best?.pos ?? 0;
      }
      S.kv.length = p;
      stats.cachedTokens = p;
      if (vis) yield* vis.prepare(tokens, p, { stats, onImage, writeRope: be.writeRope, ctx: ctxLen });
      if (recurrent) {
        const keep = anchors(tokens);
        S.pinned = new Set(S.cks.filter((c) => keep.includes(c.pos) && samePrefix(c.tokens, tokens, c.pos)));
        for (const c of S.pinned) c.used = ++clock;
      }
      let t0 = now();
      let done;
      reading = tokens.length;
      onPrefill?.({ done: p, total: reading });
      if (recurrent) {
        // Checkpoints, most useful first, up to stateSlots: the end of a leading system turn (system + tools: the next
        // step of an agent that rebuilds its messages, a new conversation with the same tools), host-chosen positions
        // (opts.checkpointAt, e.g. where an agent's per-step observation starts), the last two <|im_start|> of the
        // prompt (start of the last message: an edited last message, an agent's replaced observation; start of the
        // assistant header: the next turn, whose re-rendered history drops this turn's empty <think> block) and n-1
        // (regenerate).
        const n = tokens.length, ims = IMS, sysEnd = tokens[0] === ims && tokens[1] === SYS ? tokens.indexOf(ims, 1) : -1, lastIms = [];
        for (let i = n - 2; i >= p && lastIms.length < 2; i--) if (tokens[i] === ims) lastIms.push(i);
        const marks = [...new Set([sysEnd, ...checkpointAt, ...lastIms, n - 1].filter((x) => Number.isInteger(x) && x >= 0 && x >= p && x <= n - 1))]
          .slice(0, stateSlots).sort((a, b) => a - b);
        if (be.snapshots) {
          // one prefill: the backend copies the state into the claimed slots when it passes each mark
          const snaps = [];
          for (const c of marks) if (!hasCheckpoint(tokens, c)) snaps.push({ pos: c, slot: claimSlot(tokens, c).slot });
          done = await prefillRun(tokens.slice(p), p, wantP, snaps);
          S.cks = S.cks.filter((c) => c.pos <= p + done); // marks past an abort were never written
        } else {
          // backends without in-batch snapshots: prefill in segments that end at the marks, save the
          // state at each, then run the last token for its logits
          let at = p;
          done = 0;
          if (marks.at(-1) !== n - 1) marks.push(n - 1); // the segments end with the last token's forward
          for (const c of marks) {
            if (c > at) {
              const part = tokens.slice(at, c);
              let k;
              if (onPrefill && !multi()) k = await prefillRun(part, at, 'none');
              else {
                k = await be.prefill(part, at, signal, 'none');
                S.kv.push(...part.slice(0, k));
              }
              done += k;
              if (k < c - at) break;
              at = c;
            }
            if (signal?.aborted) break;
            await saveCheckpoint(tokens, c);
          }
          if (at === n - 1 && !signal?.aborted) {
            await be.forward(tokens[n - 1], n - 1, wantP);
            S.kv.push(tokens[n - 1]);
            done++;
          }
        }
      } else {
        done = await prefillRun(tokens.slice(p), p, wantP);
      }
      // a prefill without a readback (the first token is forced) only queued the GPU work: wait for it, so its time is
      // the prefill's and not the first decode step's (WebGPU be.sync: one queue round trip)
      if (wantP === 'none' && done && be.sync) await be.sync();
      stats.prefillMs = now() - t0 - waitedMs;
      if (waitedMs) stats.preemptedMs = waitedMs;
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
      let pos = tokens.length, forwards = 0;
      // MTP speculative decoding (backends with a draft block, be.verify): greedy = the same tokens as the loop below
      if (be.verify && speculative !== false && !logitsProcessor && !cons && !(repetitionPenalty && repetitionPenalty !== 1) && !imgs.length) {
        const { specDecode } = await import('./speculative.js');
        const sp = { be, stats, decoder, generated, stops, maxTokens, ctxLen, signal, rng, onDevice, kvTokens: S.kv, pos, sampling: { temperature, topK, topP, minP }, adaptive: speculative !== 'always', pause: multi() ? async () => { const t = now(), ok = await yieldPoint(); waitedMs += now() - t; return ok; } : null };
        yield* specDecode(sp);
        const tail = decoder.flush();
        if (tail) yield { type: 'token', text: tail, id: -1 };
        yield { type: 'done', stats };
        return;
      }
      // pend: generated tokens whose forward hasn't run yet (a run of forced tokens and the token before it)
      const pend = [];
      const flush = async () => {
        if (forcedMode === 'batch' && pend.length > 1) await be.prefill(pend.slice(), pos, null, want);
        else for (let i = 0; i < pend.length; i++) await be.forward(pend[i], pos + i, i === pend.length - 1 ? want : 'none');
        S.kv.push(...pend);
        pos += pend.length;
        forwards += pend.length;
        pend.length = 0;
      };
      for (;;) {
        if (signal?.aborted) { stats.stopReason = 'abort'; break; }
        t0 = now();
        let id;
        if (next >= 0) { id = next; next = -1; stats.forcedTokens++; }
        else if (onDevice) {
          id = be.argmax();
          if (maskDev && !(id < V)) throw new Error('constrained decoding: the grammar allows no token');
        } else {
          if (logitsProcessor || consJS) {
            if (logitsProcessor) logitsProcessor(be.logits(), generated);
            if (consJS) cons.process(be.logits(), generated);
            stats.processorMs += now() - t0;
          }
          id = sample(be.logits(), { temperature, topK, topP, minP, repetitionPenalty, recent, rng });
        }
        stats.decodeMs += now() - t0;
        if (stops.has(id)) { stats.stopReason = 'eos'; break; }
        generated.push(id);
        stats.genTokens++;
        recent.push(id);
        if (recent.length > 64) recent.shift();
        yield { type: 'token', text: decoder.push(id), id };
        if (stats.genTokens >= maxTokens) { stats.stopReason = 'length'; break; }
        if (pos + pend.length >= ctxLen) { stats.stopReason = 'ctx'; break; }
        if (signal?.aborted) { stats.stopReason = 'abort'; break; }
        t0 = now();
        pend.push(id);
        if (cons) consStep();
        if (next < 0) {
          // the next pick needs the logits after this token (several sessions: a preemption point before the forward)
          const w0 = waitedMs;
          if (multi() && !(await waitTimed()).ok) { stats.stopReason = 'abort'; break; }
          t0 += waitedMs - w0;
          await flush();
        }
        stats.decodeMs += now() - t0;
      }
      const tail = decoder.flush();
      if (tail) yield { type: 'token', text: tail, id: -1 };
      stats.decodeTokS = forwards ? (forwards * 1000) / stats.decodeMs : 0;
      if (waitedMs) stats.preemptedMs = waitedMs;
      yield { type: 'done', stats };
    } finally {
      if (maskSet && (!mgr || mgr.running() === req)) be.setArgmaxMask(null);
      unlock(req);
    }
  }

  const engine = {
    info,
    tokenizer,
    /**
     * Async iterator of {type:'token', text, id} ... {type:'done', stats}. `input`: chat messages, a
     * user string (or exact prompt with raw), or an array of prompt token ids (used as-is).
     * opts.logitsProcessor(logits, generatedIds) runs before each sample and may edit the logits in place.
     * opts.constraint: a grammar (createToolCallConstraint: forced / bits / process over the generated ids). Greedy on a
     * backend with a device argmax (WebGPU), the allowed tokens go to the device as a bitset (masked argmax: no logits
     * readback, the speculative next step off); opts.maskOnDevice false = the JS path (logits read back and masked).
     * opts.checkpointAt: prompt positions where hybrid models (Qwen3.5 / Qwen4) should keep a recurrent-state checkpoint
     * (e.g. where an agent's per-step observation starts, so the next step resumes there); the end of the system turn
     * and the last message starts are taken anyway.
     * opts.overflow (chat messages longer than ctx minus opts.overflowReserve, default min(maxTokens, 512)): 'error'
     * (default: stopReason 'ctx') | 'drop-oldest' | 'truncate-middle' (src/js/overflow.js); stats.overflow says what was cut.
     * opts.forced ('step' default | 'batch' | false): a token the grammar allows alone is taken without its logits
     * ('step': one decode forward each, without a readback; 'batch': a run of them in one prefill); stats.forcedTokens.
     * Images: {type: 'image', image} content items (or opts.images for a raw prompt with <|image_pad|> tokens); events
     * {type: 'image', status: 'encoding' | 'encoded', ...} while new ones are encoded, opts.onImage({done, total}) progress.
     * opts.onPrefill({done, total}): how much of the prompt is read, in tokens: at the start (done = what the cache
     * already holds), then after each chunk (the backend's batch) until the first token.
     * opts.speculative (MTP draft block loaded): true (default: adaptive - drafts only while it beats plain decoding,
     * see speculative.js) | 'always' (draft every step) | false (plain decoding); stats.spec reports drafts / acceptance.
     */
    generate: (input, opts) => run(main, input, opts),
    /**
     * A conversation with its own state (several agent tabs / clients on one engine). opts: priority (default 0; per
     * request: generate(input, { priority })), partition (host-supplied, e.g. a site or profile: prefix rows are shared
     * only between sessions of the same partition; default none), onEvent({session, type: 'queued' (position) |
     * 'started' | 'preempted' | 'resumed' | 'evicted'}). Requests of all sessions run one at a time by priority (which
     * session.prioritize(p) changes, for a request under way too); see
     * the sessions block of finishEngine for parking, eviction and preemption. engine.generate is the default session.
     */
    async session(opts = {}) {
      if (disposed) throw new Error('engine disposed');
      if (!mgr) {
        while (busy) await busy;
        if (!mgr) {
          const mod = await import('./sessions.js');
          be.sessionStore ??= be.makeSessionStore?.(mod);
          if (engine.raw.sessionDefaults) await mod.configureSessions(engine, engine.raw.sessionDefaults);
          mgr = mod.createSessions({ be, main, newConv, cfg: sessCfg, ctxLen, IMS, S: () => S, setS: (x) => { S = x; }, tick: () => ++clock, vis: () => vis, disposed: () => disposed });
        }
      }
      return mgr.session(opts, (s, input, o) => run(s, input, o));
    },
    get sessions() { return mgr?.info() ?? null; },
    /** Forget the KV cache and the recurrent-state checkpoints of the default conversation (next generate re-prefills everything). */
    reset() { mgr?.drop(main, 'reset'); main.kv.length = 0; if (S === main) { main.cks = []; main.pinned = new Set(); } },
    /**
     * Load a vision projector (mmproj GGUF: Qwen3.5 / Qwen3-VL qwen3vl_merger): URL (browser: fetched + cached in
     * OPFS), file path (Node), Blob. opts: { minTokens, maxTokens (per image), onProgress, signal }. Returns info.vision.
     */
    async loadVision(mmproj, { onProgress, signal, ...opts } = {}) {
      const req = { s: null, priority: Infinity };
      await lock(req);
      try { return await loadVisionNow(mmproj, { onProgress, signal, ...opts }); } finally { unlock(req); }
    },
    async loadVisionUnlocked(mmproj, { onProgress, signal, ...opts } = {}) {
      if (!be.loadVision) throw new Error(`image input is not supported on the ${info.backend} backend`);
      if (!VISION_ARCHS.includes(info.config.arch)) throw new Error(`image input needs a Qwen3.5 or Qwen4 model (this is ${info.config.arch})`);
      let input = mmproj;
      if ((typeof mmproj === 'string' || mmproj instanceof URL) && !(isNode && !/^https?:/i.test(String(mmproj)))) {
        const { fetchModel } = await import('./model-cache.js');
        input = await fetchModel(String(mmproj), { signal, onProgress: (p) => onProgress?.({ phase: 'download', ...p }) });
      }
      const src = await openSource(input);
      try {
        const v = await be.loadVision(src, await readHeader(src), { onProgress, signal, ...opts });
        if (v.cfg.projDim !== info.config.dim) throw new Error(`vision projector output ${v.cfg.projDim} != model dim ${info.config.dim} (mmproj of another model?)`);
        const { ImageContext } = await import('./vision.js');
        vis = new ImageContext(v, { padId: tokenizer.tokenToId('<|image_pad|>'), config: info.config, cacheImages: opts.cacheImages });
      } finally { await src.close(); }
      info.vision = vis.encoder.info;
      return info.vision;
    },
    /** Encode one image ({width, height, data} or a Blob / ImageBitmap in browsers): {embeddings, nx, ny, ms, ...} (tests, benchmarks). */
    async encodeImage(image, opts) {
      if (!vis) throw new Error('no vision projector loaded');
      return vis.encoder.encode(await vis.rgb(image), opts);
    },
    /** Release the backend (wasm: terminate the workers and drop the memory; WebGPU: destroy the device). Idempotent. */
    async dispose() {
      if (disposed) return;
      disposed = true;
      mgr?.dispose();
      S.kv.length = 0;
      S.cks = [];
      await be.close();
    },
    /** Low-level access (tests, benchmarks). forward/prefill invalidate the generate() prefix cache. */
    raw: {
      /** sessions: { maxBytes, host, agingMs } (createEngine sets them from the memory budgets) */
      setSessions(o) { for (const k of ['maxBytes', 'host', 'agingMs']) if (o[k] != null) sessCfg[k] = o[k]; mgr?.configure(sessCfg); },
      invalidate() { S.kv.length = 0; },
      /** Recurrent-state checkpoints held (Qwen3.5): [{slot, pos}] */
      checkpoints: () => S.cks.map(({ slot, pos }) => ({ slot, pos })),
      forward: (token, pos) => { S.kv.length = 0; return be.forward(token, pos, 'logits'); },
      /** snaps: [{pos, slot}] recurrent-state checkpoints taken inside the prefill (backends with be.snapshots) */
      prefill: (tokens, pos0 = 0, snaps) => { S.kv.length = 0; return be.prefill(tokens, pos0, null, 'logits', snaps); },
      logits: () => be.logits(),
    },
  };
  const loadVisionNow = engine.loadVisionUnlocked;
  delete engine.loadVisionUnlocked;
  return engine;
}
// Thread-tuning cache: localStorage on a page, IndexedDB in a Worker (tune-store.js), none in Node.
async function readTune(key) {
  try {
    const v = await readTuneStore(key);
    return v && Number.isInteger(v.decode) && Number.isInteger(v.prefill) && v.decode > 0 && v.prefill > 0 ? v : null;
  } catch { return null; }
}
function writeTune(key, v) {
  return writeTuneStore(key, v).catch(() => {});
}
