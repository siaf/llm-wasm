// Qwen3 Q8_0 model loader: memory plan, streaming tensor reads + repack into wasm memory,
// and the model descriptor the WAT forward pass reads (layout documented in src/wat/llm.wat).
// The GGUF file is never held in one JS ArrayBuffer: tensors are read slice by slice (Blob.slice
// in browsers, fs reads in Node) into a staging area inside wasm memory and repacked there by
// the workers (repack_q8_0), double-buffered so reading and repacking overlap.
import { parseGGUFHeader, NeedMoreDataError, qwen3Config, GGML_TYPE } from './gguf.js';
import { isNode, VARIANTS } from './features.js';

const MiB = 1 << 20;
export const HEADER_PREFIX = 8 * MiB;
const STAGE = 16 * MiB; // per staging buffer (two of them)
const pad8 = (n) => (n + 7) & ~7;
/** Matrix kinds understood by the WAT matrix records (src/wat/llm.wat, $mv / $mm). */
export const KIND = { Q8_0x8: 0 };

// ---------------------------------------------------------------- model sources
/** Wrap a model (Node file path, Blob/File, ArrayBuffer/Uint8Array) as { size, readInto(offset, u8), close }. */
export async function openSource(model) {
  if (typeof model === 'string' || model instanceof URL) {
    if (!isNode) throw new Error('model URLs must be fetched first (see model-cache.js fetchModel)');
    const { open } = await import('node:fs/promises');
    const fh = await open(model, 'r');
    const { size } = await fh.stat();
    return {
      size,
      async readInto(offset, dst) {
        for (let done = 0; done < dst.length;) {
          const { bytesRead } = await fh.read(dst, done, dst.length - done, offset + done);
          if (!bytesRead) throw new Error(`unexpected end of model file at ${offset + done}`);
          done += bytesRead;
        }
      },
      close: () => fh.close(),
    };
  }
  if (typeof Blob !== 'undefined' && model instanceof Blob) {
    return {
      size: model.size,
      async readInto(offset, dst) {
        const ab = await model.slice(offset, offset + dst.length).arrayBuffer();
        if (ab.byteLength !== dst.length) throw new Error(`short read at ${offset}: ${ab.byteLength}/${dst.length}`);
        dst.set(new Uint8Array(ab));
      },
      close() {},
    };
  }
  if (model instanceof ArrayBuffer || ArrayBuffer.isView(model)) {
    const u8 = model instanceof Uint8Array ? model : ArrayBuffer.isView(model)
      ? new Uint8Array(model.buffer, model.byteOffset, model.byteLength) : new Uint8Array(model);
    return { size: u8.length, async readInto(offset, dst) { dst.set(u8.subarray(offset, offset + dst.length)); }, close() {} };
  }
  throw new TypeError('model must be a file path (Node), Blob/File or ArrayBuffer');
}

/** Parse the GGUF header from a prefix of the source (8 MB, more if needed). */
export async function readHeader(src) {
  let n = Math.min(HEADER_PREFIX, src.size);
  for (;;) {
    const buf = new Uint8Array(n);
    await src.readInto(0, buf);
    try {
      return parseGGUFHeader(buf);
    } catch (e) {
      if (!(e instanceof NeedMoreDataError) || n >= src.size) throw e;
      n = Math.min(src.size, Math.max(e.needed, n * 2));
    }
  }
}

// ---------------------------------------------------------------- memory plan
export function modelDims(cfg) {
  const { nLayers, dim, nHeads, nKvHeads, headDim, hiddenDim, vocabSize } = cfg;
  const qdim = nHeads * headDim, kvdim = nKvHeads * headDim;
  return { nLayers, dim, nHeads, nKvHeads, headDim, hidden: hiddenDim, vocab: vocabSize, qdim, kvdim, qkvRows: qdim + 2 * kvdim, maxCols: Math.max(dim, qdim, hiddenDim) };
}

// All allocations of the model, in order. `alloc(bytes, align)` returns a pointer; run once
// with a counting allocator (planMemory) and once with the real Arena (allocModel).
function layout(cfg, { ctx, tmax, threads }, alloc) {
  const m = modelDims(cfg);
  // kind: matrix layout / kernel family in the WAT matrix record (0 = Q8_0x8: int8 + f16 scales)
  const mat = (rows, cols) => ({ kind: KIND.Q8_0x8, rows, cols, q: alloc(pad8(rows) * cols, 64), s: alloc(pad8(rows) * (cols / 32) * 2, 64) });
  const f32 = (n, align = 64) => alloc(n * 4, align);
  const p = { m, ctx, tmax, threads };
  p.desc = alloc(256, 64);
  p.layerRecs = alloc(m.nLayers * 128, 64);
  p.prof = alloc(16 * 8, 64); // f64 per-phase timers (llm-prof build)
  p.tok = mat(m.vocab, m.dim);
  p.out = cfg.tiedEmbeddings === false ? mat(m.vocab, m.dim) : p.tok; // lm_head
  p.outNorm = f32(m.dim);
  p.layers = [];
  for (let l = 0; l < m.nLayers; l++) {
    p.layers.push({
      attnNorm: f32(m.dim), qkv: mat(m.qkvRows, m.dim), qNorm: f32(m.headDim), kNorm: f32(m.headDim),
      o: mat(m.dim, m.qdim), ffnNorm: f32(m.dim), gu: mat(2 * m.hidden, m.dim), down: mat(m.dim, m.hidden),
    });
  }
  p.weightsEnd = alloc(0, 64);
  p.rope = f32(ctx * m.headDim);
  p.qkv = f32(pad8(m.qkvRows)); p.att = f32(m.qdim); p.proj = f32(pad8(m.dim)); p.gu = f32(pad8(2 * m.hidden));
  p.logits = f32(pad8(m.vocab));
  // per-thread region: x | xb | xq | xs | scores
  const a64 = (n) => Math.ceil(n / 64) * 64;
  p.t = { xb: a64(m.dim * 4) };
  p.t.xq = p.t.xb + a64(m.maxCols * 4);
  p.t.xs = p.t.xq + a64(3 * m.maxCols); // xq + kernel prep copy (see llm.wat)
  p.t.sc = p.t.xs + a64(m.maxCols / 8);
  p.tstride = Math.ceil((p.t.sc + 2 * (ctx + 8) * 4) / 256) * 256; // 2 score rows (fused GQA pair)
  p.tbase = alloc(threads * p.tstride, 256);
  // batched prefill buffers
  p.bx = f32(tmax * m.dim); p.bxq = alloc(tmax * 3 * m.maxCols, 64); p.bxs = alloc(tmax * m.maxCols / 8, 64);
  p.bqkv = f32(tmax * m.qkvRows); p.batt = f32(tmax * m.qdim); p.bproj = f32(tmax * m.dim);
  p.bgu = f32(tmax * 2 * m.hidden); p.btok = alloc(tmax * 4, 64);
  // KV cache [layer][kv_head][pos][head_dim] bf16; doubles as the load staging area when big enough
  p.kvBytes = m.nLayers * ctx * m.kvdim * 2;
  p.kc = alloc(p.kvBytes, 4096);
  p.vc = alloc(p.kvBytes, 4096);
  p.staging = p.kvBytes >= 2 * STAGE ? p.kc : alloc(2 * STAGE, 4096);
  p.end = alloc(0, 64);
  return p;
}

/** Bytes of wasm memory needed (from address 0) for a model with this context length. */
export function planMemory(cfg, { ctx, tmax = 128, threads = 1, base = 8192 } = {}) {
  let top = base;
  const alloc = (bytes, align = 64) => { const p = Math.ceil(top / align) * align; top = p + bytes; return p; };
  const p = layout(cfg, { ctx, tmax, threads }, alloc);
  return { total: p.end, weights: p.weightsEnd - p.desc, kv: 2 * p.kvBytes, ctx, tmax, threads };
}

export const SOFT_LIMIT = 2048 * MiB; // prefer staying under 2 GiB (Safari, small devices)
export const HARD_LIMIT = 4096 * MiB - 65536; // wasm32: 65536 pages

/**
 * Context length: `ctx` if given (capped by the model), else the largest of 4096, 2048, ... 256
 * whose memory plan stays under SOFT_LIMIT, or - for models too big for that - under `limit`.
 * Throws a clear error if nothing fits.
 */
export function chooseCtx(cfg, { ctx, tmax, threads, limit = HARD_LIMIT, strict = false } = {}) {
  const maxCtx = cfg.ctxLen || 32768;
  const fits = (c, lim) => planMemory(cfg, { ctx: c, tmax, threads }).total <= lim;
  if (ctx) {
    ctx = Math.min(ctx, maxCtx);
    if (fits(ctx, limit)) return ctx;
    if (strict || !fits(256, limit)) throw memoryError(cfg, ctx, tmax, threads, limit);
    // largest multiple of 256 below the request that fits
    let lo = 1, hi = Math.floor(ctx / 256);
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (fits(mid * 256, limit)) lo = mid; else hi = mid - 1; }
    return lo * 256;
  }
  const cands = [4096, 2048, 1024, 512, 256].map((c) => Math.min(c, maxCtx));
  for (const lim of [Math.min(SOFT_LIMIT, limit), limit]) {
    const c = cands.find((c) => fits(c, lim));
    if (c) return c;
  }
  throw memoryError(cfg, 256, tmax, threads, limit);
}

export function memoryError(cfg, ctx, tmax, threads, limit) {
  const p = planMemory(cfg, { ctx, tmax, threads });
  const gb = (b) => (b / 2 ** 30).toFixed(2) + ' GiB';
  const e = new RangeError(`model needs ${gb(p.total)} of wasm memory at ctx ${ctx} (weights ${gb(p.weights)}, `
    + `KV cache ${gb(p.kv)}), more than this engine can allocate (${gb(limit)})`);
  e.code = 'memory';
  return e;
}

// ---------------------------------------------------------------- loading
/**
 * Allocate everything in rt.arena, stream the weights in and write the descriptor.
 * onProgress({phase:'load', loaded, total}) with byte counts of tensor data.
 */
export async function loadModel(rt, src, header, { ctx, tmax = 128, onProgress = () => {}, signal } = {}) {
  const cfg = qwen3Config(header.metadata, header.tensors);
  if (cfg.arch !== 'qwen3') throw new Error(`unsupported architecture ${cfg.arch}`);
  const threads = rt.pool?.size ?? 1;
  const p = layout(cfg, { ctx, tmax, threads }, (bytes, align) => rt.arena.alloc(bytes, align));
  const { m } = p;
  const mem = () => rt.memory.buffer;
  const u8 = (ptr, n) => new Uint8Array(mem(), ptr, n);
  const run = (fn, args) => rt.run(fn, args, threads);

  const tensor = (name) => {
    const t = header.tensorMap.get(name);
    if (!t) throw new Error(`missing tensor ${name}`);
    return t;
  };
  let total = 0;
  for (const t of header.tensors) total += t.nbytes;
  let loaded = 0;
  const progress = (n) => { loaded += n; onProgress({ phase: 'load', loaded, total }); };

  // double-buffered pipeline: read chunk i+1 while chunk i is being repacked
  let pending = Promise.resolve(), buf = 0;
  const now = () => performance.now(), tLoad = now();
  const timings = { readMs: 0, repackMs: 0 }; // summed per chunk; the two overlap
  const timed = (key, promise) => { const t0 = now(); return promise.then((v) => { timings[key] += now() - t0; return v; }); };
  async function loadQ8(name, rows, cols, mat, rowOffset = 0) {
    const t = tensor(name);
    if (t.type !== GGML_TYPE.Q8_0) throw new Error(`${name}: expected Q8_0, got ${t.typeName}`);
    if (t.dims[0] !== cols || (t.dims[1] ?? 1) !== rows) throw new Error(`${name}: dims [${t.dims}] != [${cols}, ${rows}]`);
    const rowBytes = (cols / 32) * 34;
    const chunkRows = Math.max(8, Math.floor(STAGE / (rowBytes * 8)) * 8);
    for (let r0 = 0; r0 < rows; r0 += chunkRows) {
      signal?.throwIfAborted();
      const n = Math.min(chunkRows, rows - r0), st = p.staging + buf * STAGE;
      const read = timed('readMs', src.readInto(t.offset + r0 * rowBytes, u8(st, n * rowBytes)));
      await Promise.all([read, pending]);
      const r = rowOffset + r0;
      pending = timed('repackMs', run('repack_q8_0', [st, n, cols, mat.q + r * cols, mat.s + r * (cols / 16), '$tid', '$n']));
      pending.catch(() => {}); // awaited later; avoid an unhandled rejection if loading fails in between
      buf ^= 1;
      progress(n * rowBytes);
    }
  }
  async function loadF32(name, ptr, n) {
    const t = tensor(name);
    if (t.type !== GGML_TYPE.F32 || t.nelements !== n) throw new Error(`${name}: expected F32[${n}], got ${t.typeName}[${t.nelements}]`);
    await timed('readMs', src.readInto(t.offset, u8(ptr, n * 4)));
    progress(n * 4);
  }

  await loadQ8('token_embd.weight', m.vocab, m.dim, p.tok);
  if (p.out !== p.tok) await loadQ8('output.weight', m.vocab, m.dim, p.out);
  await loadF32('output_norm.weight', p.outNorm, m.dim);
  for (let l = 0; l < m.nLayers; l++) {
    const L = p.layers[l], b = `blk.${l}.`;
    await loadF32(b + 'attn_norm.weight', L.attnNorm, m.dim);
    await loadQ8(b + 'attn_q.weight', m.qdim, m.dim, L.qkv, 0);
    await loadQ8(b + 'attn_k.weight', m.kvdim, m.dim, L.qkv, m.qdim);
    await loadQ8(b + 'attn_v.weight', m.kvdim, m.dim, L.qkv, m.qdim + m.kvdim);
    await loadF32(b + 'attn_q_norm.weight', L.qNorm, m.headDim);
    await loadF32(b + 'attn_k_norm.weight', L.kNorm, m.headDim);
    await loadQ8(b + 'attn_output.weight', m.dim, m.qdim, L.o);
    await loadF32(b + 'ffn_norm.weight', L.ffnNorm, m.dim);
    await loadQ8(b + 'ffn_gate.weight', m.hidden, m.dim, L.gu, 0);
    await loadQ8(b + 'ffn_up.weight', m.hidden, m.dim, L.gu, m.hidden);
    await loadQ8(b + 'ffn_down.weight', m.dim, m.hidden, L.down);
  }
  await pending;
  timings.tensorsMs = now() - tLoad;
  let t1 = now();

  // RoPE table: row pos = [cos(pos*f_i) | sin(pos*f_i)], f_i = theta^(-2i/hd), NeoX pairs (i, i+hd/2)
  const half = m.headDim / 2, rope = new Float32Array(mem(), p.rope, ctx * m.headDim);
  const freq = Float64Array.from({ length: half }, (_, i) => Math.pow(cfg.ropeTheta, (-2 * i) / m.headDim));
  for (let pos = 0; pos < ctx; pos++) {
    for (let i = 0; i < half; i++) {
      const a = pos * freq[i];
      rope[pos * m.headDim + i] = Math.cos(a);
      rope[pos * m.headDim + half + i] = Math.sin(a);
    }
  }

  timings.ropeMs = now() - t1;

  // descriptor
  const di = new Int32Array(mem(), p.desc, 64), df = new Float32Array(mem(), p.desc, 64);
  di.set([m.nLayers, m.dim, m.nHeads, m.nKvHeads, m.headDim, m.hidden, m.vocab, ctx], 0);
  df[8] = cfg.rmsEps;
  di[9] = VARIANTS[rt.variant];
  di[12] = p.outNorm; di[13] = p.rope; di[14] = p.kc; di[15] = p.vc;
  di[16] = p.qkv; di[17] = p.att; di[18] = p.proj; di[19] = p.gu; di[20] = p.logits;
  di[21] = p.tbase; di[22] = p.tstride; di[23] = p.layerRecs; df[24] = 1 / Math.sqrt(m.headDim);
  di.set([p.bx, p.bxq, p.bxs, p.bqkv, p.batt, p.bproj, p.bgu, tmax, p.t.xb, p.t.xq, p.t.xs, p.t.sc, p.btok], 25);
  di[40] = p.prof;
  const rec = (M) => [M.kind, M.q, M.s, 0];
  di.set(rec(p.tok), 44); // 176: token_embd
  di.set(rec(p.out), 48); // 192: lm_head
  const lr = new Int32Array(mem(), p.layerRecs, m.nLayers * 32);
  p.layers.forEach((L, l) => lr.set([L.attnNorm, L.qNorm, L.kNorm, L.ffnNorm, ...rec(L.qkv), ...rec(L.o), ...rec(L.gu), ...rec(L.down)], l * 32));

  const memoryBytes = mem().byteLength, weightBytes = p.weightsEnd - p.desc, kvBytes = 2 * p.kvBytes;
  return {
    cfg, plan: p, desc: p.desc, logits: p.logits, btok: p.btok, timings, bytesRead: loaded,
    memoryBytes, weightBytes, kvBytes, scratchBytes: memoryBytes - weightBytes - kvBytes,
  };
}
