// WebGPU backend: the whole Qwen3 forward pass on the GPU (embedding, RMSNorm, quantized matvecs /
// prefill matmuls with in-shader dequantization, QK-norm + RoPE, attention over an f16 KV cache,
// SwiGLU, residuals, final norm, lm_head, optional greedy argmax), one command buffer per forward.
// Only the logits (or the argmax token id) are read back; tokenizer, sampling and scheduling stay in
// JS (engine.js). Loaded with a dynamic import() only when the WebGPU backend is used.
//
// Weights are streamed file -> 32 MB slabs read straight into mappable upload buffers (4 in flight)
// -> GPU copies; Q4_K super-blocks go in as they are, Q8_0 / Q4_0 / Q4_1 / Q6_K are repacked on the
// GPU (one thread per output word; see webgpu-kernels.js for the layouts).
// No wasm memory is allocated on this path. A matrix (or a fused [Wq; Wk; Wv]) is a list of chunks
// (one GPUBuffer each): consecutive parts of one quant type share a chunk, and chunks are split by
// rows to stay under maxStorageBufferBindingSize / maxBufferSize (e.g. a 128 MiB binding limit).
import { GGML_TYPE, GGML_TYPES } from './gguf.js';
import { KIND, kindOfType, ggufRowBytes, SUPPORTED_TYPES } from './quants.js';
import * as WG from './webgpu-kernels.js';

const MiB = 1 << 20;
const STAGE = 32 * MiB; // bytes per staging slab (file read + GPU upload unit)
const SLOTS = 4; // slabs in flight
const ATT_WG = 512; // decode attention: up to this many workgroups (heads x key splits, flash-decoding partials)
const SLOT = 256; // uniform slot stride (minUniformBufferOffsetAlignment)
const alignUp = (n, a) => Math.ceil(n / a) * a;
const now = () => performance.now();
const f2u = (f) => new Uint32Array(Float32Array.of(f).buffer)[0];

/** Bytes of the q / s regions of a rows x cols matrix of `kind` in the GPU layout. */
export function gpuLayout(kind, rows, cols) {
  const nb = cols / 32, ns = cols / 256;
  switch (kind) {
    case KIND.Q8_0: return { q: rows * cols, s: rows * nb * 2 };
    case KIND.Q4_0: return { q: (rows * cols) / 2, s: rows * nb * 2 };
    case KIND.Q4_1: return { q: (rows * cols) / 2, s: rows * nb * 4 };
    case KIND.Q4_K: return { q: rows * ns * 144, s: 0 };
    case KIND.Q6_K: return { q: rows * ns * 208, s: rows * ns * 2 };
  }
  throw new Error(`WebGPU: no layout for kind ${kind}`);
}

/**
 * Request an adapter. Returns { adapter } or { reason } (no navigator.gpu, no adapter, or a
 * software fallback adapter unless allowFallback).
 */
export async function requestAdapter({ powerPreference = 'high-performance', allowFallback = false } = {}) {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return { reason: 'WebGPU is not available (navigator.gpu missing)' };
  const adapter = await gpu.requestAdapter({ powerPreference }).catch(() => null);
  if (!adapter) return { reason: 'no WebGPU adapter' };
  if (adapter.info?.isFallbackAdapter && !allowFallback) return { reason: 'only a software (fallback) WebGPU adapter', adapter };
  return { adapter };
}

/** Plain-object description of an adapter (System panel, benchmark records). */
export function adapterInfo(adapter) {
  const i = adapter.info ?? {};
  const L = adapter.limits;
  return {
    vendor: i.vendor || '', architecture: i.architecture || '', device: i.device || '', description: i.description || '',
    isFallbackAdapter: !!i.isFallbackAdapter, subgroupMinSize: i.subgroupMinSize, subgroupMaxSize: i.subgroupMaxSize,
    features: [...adapter.features].sort(),
    wgslLanguageFeatures: [...(globalThis.navigator?.gpu?.wgslLanguageFeatures ?? [])].sort(),
    limits: {
      maxBufferSize: L.maxBufferSize, maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize, maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
      maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage,
    },
  };
}

/**
 * Create the backend: device, pipelines, self-test, weights + KV cache on the GPU.
 * @returns backend { info, forward(token, pos, want), prefill(tokens, pos0, signal, want), logits(), argmax(), profile(), dispose() }
 *   want: 'logits' (read back all logits) | 'argmax' (read back the GPU argmax id) | 'none'
 */
export async function createWebGPUBackend({
  src, header, cfg, ctx = 4096, batch = 256, onProgress = () => {}, signal, adapter, selfTest = true,
  matvec: mvOpt = {}, matmul: mmOpt = {}, maxBinding,
} = {}) {
  const t0 = now(), timings = {};
  const userProgress = onProgress;
  onProgress = (p) => userProgress({ ...p, backend: 'webgpu' });
  onProgress({ phase: 'compile', loaded: 0, total: 1 });
  if (!adapter) {
    const r = await requestAdapter();
    if (!r.adapter || r.reason) throw new Error(r.reason);
    adapter = r.adapter;
  }
  const AL = adapter.limits;
  const features = ['timestamp-query'].filter((f) => adapter.features.has(f));
  const device = await adapter.requestDevice({
    requiredFeatures: features,
    requiredLimits: {
      maxBufferSize: AL.maxBufferSize, maxStorageBufferBindingSize: AL.maxStorageBufferBindingSize,
      maxComputeWorkgroupStorageSize: AL.maxComputeWorkgroupStorageSize,
      maxStorageBuffersPerShaderStage: Math.min(AL.maxStorageBuffersPerShaderStage, 10),
    },
  });
  let lost = null;
  device.lost.then((i) => { lost = i; });
  const queue = device.queue;
  const B = GPUBufferUsage;
  timings.deviceMs = now() - t0;
  const fail = (e) => { try { device.destroy(); } catch { /* already gone */ } throw e; };
  try {
    return await setup();
  } catch (e) { return fail(e); }

  async function setup() {
    // ------------------------------------------------------------ model plan
    const { nLayers, dim, nHeads, nKvHeads, headDim: HD, hiddenDim: hid, vocabSize: V } = cfg;
    const qdim = nHeads * HD, kvdim = nKvHeads * HD, qkvRows = qdim + 2 * kvdim;
    ctx = Math.min(ctx, cfg.ctxLen || ctx);
    const tmax = Math.max(1, batch | 0);
    if (HD % 8 || HD > 256 || (HD & (HD - 1))) throw new Error(`WebGPU: head dim ${HD} not supported`);
    const DL = device.limits;
    const maxChunk = Math.floor(Math.min(DL.maxStorageBufferBindingSize, DL.maxBufferSize, maxBinding ?? Infinity) / 256) * 256;
    // prefill matmul tile: BM rows x BN tokens x BK columns (f32 in workgroup memory)
    const mmCfg = { bm: mmOpt.bm ?? 64, bn: mmOpt.bn ?? 64, bk: mmOpt.bk ?? 32 };
    const wgMem = (c) => (c.bm + c.bn) * (c.bk / 4 + 1) * 16;
    if (wgMem(mmCfg) > DL.maxComputeWorkgroupStorageSize) Object.assign(mmCfg, { bm: 64, bn: 32, bk: 32 });
    const tensor = (name) => {
      const t = header.tensorMap.get(name);
      if (!t) throw new Error(`missing tensor ${name}`);
      return t;
    };
    const kindsUsed = new Set();
    const mat = (cols, parts) => {
      const segs = [], ps = [];
      let row = 0;
      for (const [name, rows] of parts) {
        const t = tensor(name), kind = kindOfType(t.type);
        if (kind < 0) throw new Error(`${name}: ${GGML_TYPES[t.type]?.name ?? t.type} weights are not supported (supported: ${SUPPORTED_TYPES.join(', ')})`);
        if (t.dims[0] !== cols || (t.dims[1] ?? 1) !== rows) throw new Error(`${name}: dims [${t.dims}] != [${cols}, ${rows}]`);
        if (cols % 256 && (kind === KIND.Q4_K || kind === KIND.Q6_K)) throw new Error(`${name}: ${cols} columns`);
        if (cols % 64 || rows % 2) throw new Error(`${name}: WebGPU kernels need columns % 64 == 0 and an even row count`);
        kindsUsed.add(kind);
        const last = segs.at(-1);
        if (last && last.kind === kind) last.rows += rows; else segs.push({ kind, row0: row, rows });
        ps.push({ name, t, kind, row0: row, rows });
        row += rows;
      }
      const chunks = [];
      for (const s of segs) {
        const L1 = gpuLayout(s.kind, 1, cols);
        const maxRows = Math.max(8, Math.floor((maxChunk - 64) / (L1.q + L1.s) / 8) * 8);
        for (let r = 0; r < s.rows; r += maxRows) {
          const n = Math.min(maxRows, s.rows - r), L = gpuLayout(s.kind, n, cols), qb = alignUp(L.q, 16);
          chunks.push({ kind: s.kind, row0: s.row0 + r, rows: n, cols, soff: qb / 4, size: alignUp(qb + L.s, 16), buf: null });
        }
      }
      return { cols, rows: row, chunks, parts: ps };
    };
    const tok = mat(dim, [['token_embd.weight', V]]);
    const out = header.tensorMap.has('output.weight') ? mat(dim, [['output.weight', V]]) : tok;
    const layers = [];
    for (let l = 0; l < nLayers; l++) {
      const b = `blk.${l}.`;
      layers.push({
        qkv: mat(dim, [[b + 'attn_q.weight', qdim], [b + 'attn_k.weight', kvdim], [b + 'attn_v.weight', kvdim]]),
        o: mat(qdim, [[b + 'attn_output.weight', dim]]),
        gate: mat(dim, [[b + 'ffn_gate.weight', hid]]), up: mat(dim, [[b + 'ffn_up.weight', hid]]),
        down: mat(hid, [[b + 'ffn_down.weight', dim]]),
      });
    }
    const mats = [tok, ...(out !== tok ? [out] : []), ...layers.flatMap((L) => [L.qkv, L.o, L.gate, L.up, L.down])];
    let weightBytes = 0;
    for (const M of mats) for (const c of M.chunks) weightBytes += c.size;

    // ------------------------------------------------------------ pipelines
    let t = now();
    const mvCfg = { wg: mvOpt.wg ?? 256, tpr: mvOpt.tpr ?? 64 };
    const pipes = {};
    const compile = async (key, code) => {
      const module = device.createShaderModule({ code, label: key });
      try {
        pipes[key] = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label: key });
      } catch (e) {
        const info = await module.getCompilationInfo?.().catch(() => null);
        const msgs = info?.messages?.map((m) => `${m.type} ${m.lineNum}:${m.linePos} ${m.message}`).join('; ');
        throw new Error(`WebGPU pipeline ${key}: ${e.message}${msgs ? ` (${msgs})` : ''}`);
      }
    };
    const jobs = [
      compile('rmsnorm', WG.rmsnorm()), compile('rope', WG.rope(HD)), compile('attn', WG.attention(HD)),
      compile('combine', WG.attnCombine(HD)), compile('swiglu', WG.swiglu()), compile('argmax1', WG.argmax1()), compile('argmax2', WG.argmax2()),
    ];
    const tokKinds = new Set([...tok.chunks].map((c) => c.kind));
    for (const k of kindsUsed) {
      const n = WG.KIND_NAMES[k];
      jobs.push(compile(`mv_${n}_set`, WG.matvec(k, { ...mvCfg, mode: 'set' })), compile(`mv_${n}_add`, WG.matvec(k, { ...mvCfg, mode: 'add' })),
        compile(`mv_${n}_swiglu`, WG.matvec(k, { ...mvCfg, mode: 'swiglu' })),
        compile(`mm_${n}_set`, WG.matmul(k, { mode: 'set', ...mmCfg })), compile(`mm_${n}_add`, WG.matmul(k, { mode: 'add', ...mmCfg })));
      if (k !== KIND.Q4_K) jobs.push(compile(`repack_${n}`, WG.repack(k)));
      if (tokKinds.has(k)) jobs.push(compile(`embed_${n}`, WG.embed(k)));
    }
    await Promise.all(jobs);
    timings.compileMs = now() - t;

    const buf = (size, usage, label) => device.createBuffer({ size: alignUp(Math.max(size, 16), 16), usage, label });
    const bg = (pipe, entries) => device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: Object.entries(entries).map(([binding, r]) => ({ binding: +binding, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
    });
    // uniform slots
    const mkParams = (n) => {
      const data = new Uint32Array((n * SLOT) / 4), gbuf = buf(n * SLOT, B.UNIFORM | B.COPY_DST, 'params');
      let used = 0;
      return {
        buf: gbuf,
        slot(words) {
          if (used >= n) throw new Error('WebGPU: out of uniform slots');
          data.set(words, (used * SLOT) / 4);
          return { buffer: gbuf, offset: SLOT * used++, size: alignUp(words.length * 4, 16) };
        },
        flush() { queue.writeBuffer(gbuf, 0, data, 0, (used * SLOT) / 4); },
      };
    };

    // ------------------------------------------------------------ self-test (before allocating the model)
    if (selfTest) {
      t = now();
      const st = await kernelSelfTest([...kindsUsed]);
      timings.selfTestMs = now() - t;
      if (!st.ok) { const e = new Error(`WebGPU self-test failed: ${st.reason}`); e.code = 'selftest'; throw e; }
    }

    // ------------------------------------------------------------ buffers
    onProgress({ phase: 'compile', loaded: 1, total: 1 });
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    for (const M of mats) for (const c of M.chunks) c.buf = buf(c.size, B.STORAGE | B.COPY_DST, 'w');
    const normWords = alignUp(dim, 64) * 2 + alignUp(HD, 64) * 2;
    const normStride = alignUp(normWords * 4, 256);
    const NORM = buf(normStride * nLayers + alignUp(dim * 4, 256), B.STORAGE | B.COPY_DST, 'norms');
    const normAt = (l, which) => {
      const base = l * normStride;
      return [base, base + alignUp(dim, 64) * 4, base + alignUp(dim, 64) * 8, base + alignUp(dim, 64) * 8 + alignUp(HD, 64) * 4][which];
    };
    const outNormAt = nLayers * normStride;
    const kvLayer = nKvHeads * ctx * HD * 2;
    const KC = [], VC = [];
    for (let l = 0; l < nLayers; l++) { KC.push(buf(kvLayer, B.STORAGE, 'k')); VC.push(buf(kvLayer, B.STORAGE, 'v')); }
    const maxSplit = Math.max(1, Math.min(Math.ceil(ctx / (HD / 2)), Math.floor(ATT_WG / nHeads)));
    const S = B.STORAGE, SD = B.STORAGE | B.COPY_DST;
    const X = buf(tmax * dim * 4, S, 'x'), XB = buf(tmax * dim * 4, S, 'xb'), QKV = buf(tmax * qkvRows * 4, S, 'qkv');
    const Q = buf(tmax * qdim * 4, S, 'q'), ATT = buf(tmax * qdim * 4, S, 'att'), GU = buf(tmax * 2 * hid * 4, S, 'gu');
    const H = buf(tmax * hid * 4, S, 'h'), LOGITS = buf(V * 4, S | B.COPY_SRC, 'logits');
    const TOK = buf(tmax * 4, SD, 'tok'), RES = buf(16, S | B.COPY_SRC, 'res'), AM = buf(8 * Math.ceil(V / 1024), S, 'argmax');
    const PART = buf(nHeads * maxSplit * (HD + 2) * 4, S, 'part'), ROPE = buf(ctx * HD * 4, SD, 'rope');
    const STEP = buf(16, B.UNIFORM | B.COPY_DST, 'step');
    const LOGRB = buf(V * 4, B.MAP_READ | B.COPY_DST, 'logits-rb'), RESRB = buf(16, B.MAP_READ | B.COPY_DST, 'res-rb');
    const kvBytes = 2 * nLayers * kvLayer;
    const actBytes = (2 * tmax * dim + tmax * qkvRows + 2 * tmax * qdim + 3 * tmax * hid + 2 * V) * 4 + ctx * HD * 4;

    // ------------------------------------------------------------ weights
    t = now();
    const up = await uploadWeights();
    timings.uploadMs = now() - t;
    Object.assign(timings, up.timings);
    // RoPE table: row pos = [cos(pos*f_i) | sin(pos*f_i)], f_i = theta^(-2i/hd) (as model.js)
    const half = HD / 2, rope = new Float32Array(ctx * HD);
    const freq = Float64Array.from({ length: half }, (_, i) => Math.pow(cfg.ropeTheta, (-2 * i) / HD));
    for (let pos = 0; pos < ctx; pos++) {
      for (let i = 0; i < half; i++) { const a = pos * freq[i]; rope[pos * HD + i] = Math.cos(a); rope[pos * HD + half + i] = Math.sin(a); }
    }
    queue.writeBuffer(ROPE, 0, rope);

    // ------------------------------------------------------------ programs
    // A program is the list of dispatches of one forward; bind groups are static, only the dispatch
    // sizes depend on the step (T tokens, ns attention splits, what to read back).
    const P = mkParams(64 + nLayers * 64 + 4 * (tok.chunks.length + out.chunks.length));
    const nwg = (n) => (n <= 65535 ? [n, 1, 1] : [65535, Math.ceil(n / 65535), 1]);
    const rpw = mvCfg.wg / mvCfg.tpr;
    const pm = (c, yoff, ldy) => P.slot([c.rows, c.cols, c.soff, yoff + c.row0, ldy, c.row0, f2u(cfg.rmsEps), 0]);
    const kn = (c) => WG.KIND_NAMES[c.kind];
    const normRes = (off) => ({ buffer: NORM, offset: off, size: dim * 4 });
    const mvRecs = (name, M, Xb, Yb, mode, yoff = 0) => M.chunks.map((c) => {
      const p = pipes[`mv_${kn(c)}_${mode}`];
      return { name, pipe: p, bg: bg(p, { 0: pm(c, yoff, 0), 1: c.buf, 2: Xb, 3: Yb }), size: () => nwg(Math.ceil(c.rows / rpw)) };
    });
    const mmRecs = (name, M, Xb, Yb, mode, ldy, yoff = 0) => M.chunks.map((c) => ({
      name, pipe: pipes[`mm_${kn(c)}_${mode}`], bg: bg(pipes[`mm_${kn(c)}_${mode}`], { 0: pm(c, yoff, ldy), 1: c.buf, 2: Xb, 3: Yb, 4: STEP }),
      size: (T) => [Math.ceil(c.rows / mmCfg.bm), Math.ceil(T / mmCfg.bn), 1],
    }));
    const norm = (name, off, Xb, Yb, last = 0) => ({
      name, pipe: pipes.rmsnorm,
      bg: bg(pipes.rmsnorm, { 0: P.slot([dim, last, f2u(cfg.rmsEps), 0]), 1: Xb, 2: normRes(off), 3: Yb, 4: STEP }),
      size: (T) => [last ? 1 : T, 1, 1],
    });
    const pAttn = P.slot([nHeads, nKvHeads, ctx, maxSplit, f2u(1 / Math.sqrt(HD)), 0, 0, 0]);
    const pRope = P.slot([nHeads, nKvHeads, qkvRows, ctx, f2u(cfg.rmsEps), 0, 0, 0]);
    const pSwi = P.slot([hid, 0, 0, 0]);
    const pArg = P.slot([V, 0, 0, 0]);
    const embedRecs = tok.chunks.map((c) => ({
      name: 'embed', pipe: pipes[`embed_${kn(c)}`], bg: bg(pipes[`embed_${kn(c)}`], { 0: pm(c, 0, 0), 1: c.buf, 3: X, 4: STEP, 6: TOK }),
      size: (T) => [Math.ceil(dim / 16 / 64), T, 1],
    }));
    const fusedSwiglu = (L) => L.gate.chunks.length === 1 && L.up.chunks.length === 1 && L.gate.chunks[0].kind === L.up.chunks[0].kind;
    const ifOut = (recs) => recs.map((r) => { const s = r.size; return { ...r, size: (T, ns, want) => (want === 'none' ? null : s(T, ns)) }; });
    function program(decode) {
      const recs = [...embedRecs];
      layers.forEach((L, l) => {
        recs.push(norm('rmsnorm', normAt(l, 0), X, XB));
        recs.push(...(decode ? mvRecs('qkv', L.qkv, XB, QKV, 'set') : mmRecs('qkv', L.qkv, XB, QKV, 'set', qkvRows)));
        recs.push({
          name: 'rope', pipe: pipes.rope,
          bg: bg(pipes.rope, { 0: pRope, 1: QKV, 2: { buffer: NORM, offset: normAt(l, 2), size: HD * 4 }, 3: { buffer: NORM, offset: normAt(l, 3), size: HD * 4 }, 4: ROPE, 5: Q, 6: KC[l], 7: VC[l], 8: STEP }),
          size: (T) => [nHeads + 2 * nKvHeads, T, 1],
        });
        recs.push({ name: 'attn', pipe: pipes.attn, bg: bg(pipes.attn, { 0: pAttn, 1: STEP, 2: Q, 3: KC[l], 4: VC[l], 5: ATT, 6: PART }), size: (T, ns) => [nHeads, T, ns] });
        if (decode) recs.push({ name: 'attn', pipe: pipes.combine, bg: bg(pipes.combine, { 0: pAttn, 1: STEP, 5: ATT, 6: PART }), size: (T, ns) => (ns > 1 ? [nHeads, 1, 1] : null) });
        recs.push(...(decode ? mvRecs('o', L.o, ATT, X, 'add') : mmRecs('o', L.o, ATT, X, 'add', dim)));
        recs.push(norm('rmsnorm', normAt(l, 1), X, XB));
        if (decode && fusedSwiglu(L)) {
          const c = L.gate.chunks[0], p = pipes[`mv_${kn(c)}_swiglu`];
          recs.push({ name: 'gate_up', pipe: p, bg: bg(p, { 0: pm(c, 0, 0), 1: c.buf, 5: L.up.chunks[0].buf, 2: XB, 3: H }), size: () => nwg(Math.ceil(c.rows / rpw)) });
        } else {
          recs.push(...(decode ? mvRecs('gate_up', L.gate, XB, GU, 'set') : mmRecs('gate_up', L.gate, XB, GU, 'set', 2 * hid)));
          recs.push(...(decode ? mvRecs('gate_up', L.up, XB, GU, 'set', hid) : mmRecs('gate_up', L.up, XB, GU, 'set', 2 * hid, hid)));
          recs.push({ name: 'swiglu', pipe: pipes.swiglu, bg: bg(pipes.swiglu, { 0: pSwi, 1: GU, 3: H, 4: STEP }), size: (T) => [Math.ceil(hid / 256), T, 1] });
        }
        recs.push(...(decode ? mvRecs('down', L.down, H, X, 'add') : mmRecs('down', L.down, H, X, 'add', dim)));
      });
      // final norm (of the last token) + lm_head + optional argmax
      recs.push(...ifOut([norm('rmsnorm', outNormAt, X, XB, 1), ...mvRecs('lm_head', out, XB, LOGITS, 'set')]));
      recs.push({ name: 'argmax', pipe: pipes.argmax1, bg: bg(pipes.argmax1, { 0: pArg, 1: LOGITS, 2: AM }), size: (T, ns, want) => (want === 'argmax' ? [Math.ceil(V / 1024), 1, 1] : null) });
      recs.push({ name: 'argmax', pipe: pipes.argmax2, bg: bg(pipes.argmax2, { 0: pArg, 2: AM, 3: RES, 4: TOK }), size: (T, ns, want) => (want === 'argmax' ? [1, 1, 1] : null) });
      return recs;
    }
    const progDecode = program(true), progPrefill = program(false);
    P.flush();
    await queue.onSubmittedWorkDone();
    const oom = await device.popErrorScope(), verr = await device.popErrorScope();
    if (verr) throw new Error(`WebGPU validation error during setup: ${verr.message}`);
    if (oom) { const e = new RangeError(`WebGPU out of memory: ${oom.message}`); e.code = 'memory'; throw e; }

    // ------------------------------------------------------------ forward
    const logitsArr = new Float32Array(V);
    let lastArgmax = -1;
    const hasTs = features.includes('timestamp-query');
    let prof = null; // per-kernel GPU ms accumulated while profiling
    const nq = Math.max(progDecode.length, progPrefill.length);
    const qset = hasTs ? device.createQuerySet({ type: 'timestamp', count: 2 * nq }) : null;
    const QRES = hasTs ? buf(16 * nq, B.QUERY_RESOLVE | B.COPY_SRC, 'ts') : null;
    const QRB = hasTs ? buf(16 * nq, B.MAP_READ | B.COPY_DST, 'ts-rb') : null;
    const counters = { forwards: 0, encodeMs: 0, waitMs: 0, speculated: 0, specHits: 0 };
    const resRB = [RESRB, buf(16, B.MAP_READ | B.COPY_DST, 'res-rb2')];
    let rbi = 0;

    /**
     * Encode + submit one forward of T tokens at pos0 (tokens: ids to upload, or null = TOK[0] as left
     * by the previous step's argmax kernel). Returns a promise of the read-back result.
     */
    function submit(T, pos0, tokens, want) {
      if (lost) throw new Error(`WebGPU device lost: ${lost.message || lost.reason}`);
      if (T > tmax) throw new Error(`batch of ${T} > ${tmax}`);
      if (pos0 + T > ctx) throw new Error(`position ${pos0 + T} > ctx ${ctx}`);
      const te = now();
      if (tokens) queue.writeBuffer(TOK, 0, Uint32Array.from(tokens));
      const decode = T === 1;
      // decode: split the keys into tiles of hd/2 (one per workgroup), at most maxSplit splits per head
      const tile = HD / 2, nk = pos0 + 1;
      const chunk = decode ? tile * Math.ceil(nk / tile / Math.min(maxSplit, Math.ceil(nk / tile))) : 0x40000000;
      const ns = decode ? Math.ceil(nk / chunk) : 1;
      queue.writeBuffer(STEP, 0, Uint32Array.of(pos0, T, ns, chunk));
      const enc = device.createCommandEncoder();
      const timed = !!prof;
      let pass = timed ? null : enc.beginComputePass();
      const names = [];
      for (const r of decode ? progDecode : progPrefill) {
        const size = r.size(T, ns, want);
        if (!size) continue;
        if (timed) {
          const i = names.length;
          pass = enc.beginComputePass({ timestampWrites: { querySet: qset, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
          names.push(r.name);
        }
        pass.setPipeline(r.pipe);
        pass.setBindGroup(0, r.bg);
        pass.dispatchWorkgroups(size[0], size[1], size[2]);
        if (timed) pass.end();
      }
      if (!timed) pass.end();
      else {
        enc.resolveQuerySet(qset, 0, 2 * names.length, QRES, 0);
        enc.copyBufferToBuffer(QRES, 0, QRB, 0, 16 * names.length);
      }
      const rb = want === 'logits' ? LOGRB : want === 'argmax' ? resRB[rbi++ & 1] : null;
      if (rb) enc.copyBufferToBuffer(want === 'logits' ? LOGITS : RES, 0, rb, 0, want === 'logits' ? V * 4 : 16);
      queue.submit([enc.finish()]);
      counters.encodeMs += now() - te;
      counters.forwards++;
      return (async () => {
        if (rb) await rb.mapAsync(GPUMapMode.READ);
        let res;
        if (want === 'logits') logitsArr.set(new Float32Array(rb.getMappedRange()));
        else if (want === 'argmax') res = new Uint32Array(rb.getMappedRange())[0];
        rb?.unmap();
        if (timed) {
          await QRB.mapAsync(GPUMapMode.READ);
          const ts = new BigUint64Array(QRB.getMappedRange(), 0, 2 * names.length);
          names.forEach((n, i) => { prof[n] = (prof[n] ?? 0) + Number(ts[2 * i + 1] - ts[2 * i]) / 1e6; });
          QRB.unmap();
        }
        if (lost) throw new Error(`WebGPU device lost: ${lost.message || lost.reason}`);
        return res;
      })();
    }

    // Speculative greedy decoding: right after submitting step `pos` with want 'argmax', step pos + 1
    // is submitted too, its input token being TOK[0] as written by step pos's argmax kernel; the GPU
    // never waits for the CPU. If the caller then asks for (lastArgmax, pos + 1) - always, unless it
    // stops or switches to sampling - the work is already queued; otherwise the speculative step is
    // discarded (its K/V at pos + 1 is overwritten by the next real step; queue order keeps this safe).
    let spec = null; // { pos, result: Promise<id> }
    const speculate = (pos) => { spec = pos < ctx ? { pos, result: submit(1, pos, null, 'argmax') } : null; if (spec) counters.speculated++; };
    async function drop() {
      if (!spec) return;
      const s = spec;
      spec = null;
      await s.result.catch(() => {});
    }
    async function step(tokens, pos0, want) {
      const tw = now();
      let r;
      if (spec && want === 'argmax' && tokens.length === 1 && spec.pos === pos0 && tokens[0] === lastArgmax) {
        r = spec.result;
        spec = null;
        counters.specHits++;
      } else {
        await drop();
        r = submit(tokens.length, pos0, tokens, want);
      }
      if (want === 'argmax') speculate(pos0 + tokens.length);
      const v = await r;
      if (want === 'argmax') lastArgmax = v;
      counters.waitMs += now() - tw;
    }

    const info = {
      backend: 'webgpu', adapter: adapterInfo(adapter), deviceFeatures: [...device.features].sort(),
      kernels: {
        weights: [...kindsUsed].map((k) => WG.KIND_NAMES[k]),
        matvec: `f32 dequant, ${mvCfg.wg} threads, ${mvCfg.tpr} per row, workgroup-memory reduction`,
        matmul: `f32 dequant, ${mmCfg.bm}x${mmCfg.bn}x${mmCfg.bk} tiles in workgroup memory`,
        kv: 'f16 (packed)', attention: `online softmax; decode: split-K over up to ${maxSplit} workgroups per head`,
        greedy: 'on-device argmax, speculative next step',
      },
      ctx, batch: tmax, weightBytes, kvBytes, activationBytes: actBytes, maxBindingBytes: maxChunk,
      chunks: mats.reduce((a, M) => a + M.chunks.length, 0), bytesRead: up.bytesRead, timings,
    };
    timings.totalMs = now() - t0;
    return {
      info,
      forward: (token, pos, want = 'logits') => step([token], pos, want),
      async prefill(tokens, pos0 = 0, sig, want = 'logits') {
        for (let i = 0; i < tokens.length; i += tmax) {
          if (sig?.aborted) return i;
          const part = tokens.slice(i, i + tmax), last = i + tmax >= tokens.length;
          await step(part, pos0 + i, last ? want : 'none');
        }
        return tokens.length;
      },
      logits: () => logitsArr,
      argmax: () => lastArgmax,
      argmaxOnDevice: true,
      counters,
      /** Per-kernel GPU time (ms, timestamp queries) of the forwards run inside fn(); null without timestamp-query. */
      async profile(fn) {
        if (!hasTs) return null;
        await drop();
        prof = {};
        try { await fn(); await drop(); return prof; } finally { prof = null; }
      },
      async close() {
        await drop().catch(() => {});
        try { device.destroy(); } catch { /* ignore */ }
      },
    };

    // ------------------------------------------------------------ weight upload
    async function uploadWeights() {
      const pieces = [];
      let total = 0;
      for (const M of mats) {
        for (const pt of M.parts) {
          const rb = ggufRowBytes(pt.t.type, M.cols), maxRows = Math.max(8, Math.floor(STAGE / rb / 8) * 8);
          for (let r = 0; r < pt.rows;) {
            const mrow = pt.row0 + r, c = M.chunks.find((x) => mrow >= x.row0 && mrow < x.row0 + x.rows);
            const n = Math.min(pt.rows - r, c.row0 + c.rows - mrow, maxRows);
            pieces.push({ off: pt.t.offset + r * rb, len: n * rb, kind: pt.kind, chunk: c, crow: mrow - c.row0, rows: n, cols: M.cols });
            r += n;
          }
        }
      }
      const f32 = (name, off, n) => {
        const t = tensor(name);
        if (t.type !== GGML_TYPE.F32 || t.nelements !== n) throw new Error(`${name}: expected F32[${n}], got ${t.typeName}[${t.nelements}]`);
        pieces.push({ off: t.offset, len: n * 4, dst: NORM, dstOff: off });
      };
      for (let l = 0; l < nLayers; l++) {
        const b = `blk.${l}.`;
        f32(b + 'attn_norm.weight', normAt(l, 0), dim); f32(b + 'ffn_norm.weight', normAt(l, 1), dim);
        f32(b + 'attn_q_norm.weight', normAt(l, 2), HD); f32(b + 'attn_k_norm.weight', normAt(l, 3), HD);
      }
      f32('output_norm.weight', outNormAt, dim);
      for (const pc of pieces) {
        total += pc.len;
        if (pc.off % 4) throw new Error(`WebGPU loader: unaligned tensor data at ${pc.off}`);
      }
      pieces.sort((a, b) => a.off - b.off);
      const slabs = [];
      for (const pc of pieces) {
        const s = slabs.at(-1);
        if (s && pc.off >= s.end && pc.off + pc.len - s.off <= STAGE) { s.pieces.push(pc); s.end = pc.off + pc.len; } else slabs.push({ off: pc.off, end: pc.off + pc.len, pieces: [pc] });
      }
      // repack parameters: a ring of uniform slots written with queue.writeBuffer (queue-ordered, so a
      // slot can be rewritten while earlier submissions that read it are still pending)
      const LPB = buf(1024 * SLOT, B.UNIFORM | B.COPY_DST, 'load-params');
      let ring = 0;
      // per slot: a mappable upload buffer the file bytes are read into directly (no extra JS copy,
      // no queue.writeBuffer staging) and a storage buffer the repack kernels read from
      const UP = Array.from({ length: SLOTS }, () => device.createBuffer({ size: STAGE + 16, usage: B.MAP_WRITE | B.COPY_SRC, mappedAtCreation: true, label: 'upload' }));
      const mapped = UP.map(() => true);
      const staging = Array.from({ length: SLOTS }, () => buf(STAGE + 16, B.STORAGE | B.COPY_DST, 'staging'));
      const free = Array.from({ length: SLOTS }, (_, i) => i), waiters = [];
      const acquire = () => (free.length ? Promise.resolve(free.pop()) : new Promise((r) => waiters.push(r)));
      const release = (s) => (waiters.length ? waiters.shift()(s) : free.push(s));
      const tm = { readMs: 0 };
      let loaded = 0, failed = null;
      const inflight = new Set();
      for (const s of slabs) {
        if (failed) break;
        signal?.throwIfAborted();
        const slot = await acquire();
        const job = (async () => {
          const up = UP[slot], len = s.end - s.off, len4 = alignUp(len, 4);
          if (!mapped[slot]) { await up.mapAsync(GPUMapMode.WRITE); mapped[slot] = true; }
          const tr = now();
          await src.readInto(s.off, new Uint8Array(up.getMappedRange(0, len4), 0, len));
          tm.readMs += now() - tr;
          up.unmap();
          mapped[slot] = false;
          const enc = device.createCommandEncoder();
          const reps = [];
          let staged = false;
          for (const pc of s.pieces) {
            const at = pc.off - s.off;
            if (pc.dst) { enc.copyBufferToBuffer(up, at, pc.dst, pc.dstOff, pc.len); continue; }
            const c = pc.chunk, kind = pc.kind, nb = pc.cols / 32, ns = pc.cols / 256;
            if (kind === KIND.Q4_K) { enc.copyBufferToBuffer(up, at, c.buf, pc.crow * ns * 144, pc.len); continue; }
            if (!staged) { enc.copyBufferToBuffer(up, 0, staging[slot], 0, len4); staged = true; }
            const [blocks, dq, ds] = kind === KIND.Q8_0 ? [pc.rows * nb, (pc.crow * pc.cols) / 4, c.soff + (pc.crow * nb) / 2]
              : kind === KIND.Q4_0 ? [pc.rows * nb, (pc.crow * pc.cols) / 8, c.soff + (pc.crow * nb) / 2]
                : kind === KIND.Q4_1 ? [pc.rows * nb, (pc.crow * pc.cols) / 8, c.soff + pc.crow * nb]
                  : [pc.rows * ns, pc.crow * ns * 52, c.soff + (pc.crow * ns) / 2];
            const w = WG.repackWords(kind, blocks), o = SLOT * (ring++ % 1024);
            queue.writeBuffer(LPB, o, Uint32Array.of(w.nq, w.ns, at, dq, ds, 0, 0, 0));
            reps.push({ p: pipes[`repack_${WG.KIND_NAMES[kind]}`], o, c, n: w.nq + w.ns });
          }
          if (reps.length) {
            const pass = enc.beginComputePass();
            for (const { p, o, c, n } of reps) {
              pass.setPipeline(p);
              pass.setBindGroup(0, bg(p, { 0: { buffer: LPB, offset: o, size: 32 }, 1: staging[slot], 2: c.buf }));
              pass.dispatchWorkgroups(...nwgL(Math.ceil(n / 256)));
            }
            pass.end();
          }
          queue.submit([enc.finish()]);
          loaded += s.pieces.reduce((a, pc) => a + pc.len, 0);
          onProgress({ phase: 'load', loaded, total });
          // the slot is free once the GPU has consumed the upload buffer (it can be mapped again)
          await up.mapAsync(GPUMapMode.WRITE);
          mapped[slot] = true;
        })().catch((e) => { failed ??= e; }).finally(() => release(slot));
        inflight.add(job);
        job.finally(() => inflight.delete(job));
      }
      await Promise.all([...inflight]);
      await queue.onSubmittedWorkDone();
      for (const b of [...UP, ...staging, LPB]) b.destroy();
      if (failed) throw failed;
      return { bytesRead: loaded, timings: tm };
    }
    function nwgL(n) { return n <= 65535 ? [n, 1, 1] : [65535, Math.ceil(n / 65535), 1]; }

    // ------------------------------------------------------------ kernel self-test
    // Random GGUF rows of every weight type the model uses go through the real repack, matvec and
    // matmul pipelines; results must match a JS dot product over llama.cpp's dequantization.
    async function kernelSelfTest(kinds) {
      const { randomRows, dequantRow } = await import('./quants-ref.js');
      const KT = [GGML_TYPE.Q8_0, GGML_TYPE.Q4_0, 3, GGML_TYPE.Q4_K, GGML_TYPE.Q6_K];
      const rows = 24, cols = 512, T = 3;
      let seed = 0x9e3779b9;
      const rnd = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return (seed >>> 0) / 2 ** 32; };
      const x = Float32Array.from({ length: T * cols }, () => rnd() * 2 - 1);
      const XT = buf(x.byteLength, B.STORAGE | B.COPY_DST, 'test-x');
      queue.writeBuffer(XT, 0, x);
      const LP = mkParams(16), STT = buf(16, B.UNIFORM | B.COPY_DST, 'test-step');
      queue.writeBuffer(STT, 0, Uint32Array.of(0, T, 1, 0));
      const made = [XT, LP.buf, STT];
      try {
        for (const kind of kinds) {
          const type = KT[kind], raw = randomRows(type, rows, cols, rnd), n = WG.KIND_NAMES[kind];
          const L = gpuLayout(kind, rows, cols), qb = alignUp(L.q, 16), nb = cols / 32, ns = cols / 256;
          const W = buf(qb + L.s, B.STORAGE | B.COPY_DST, 'test-w'), Y1 = buf(rows * 4, B.STORAGE | B.COPY_SRC, 'test-y1');
          const Y2 = buf(T * rows * 4, B.STORAGE | B.COPY_SRC, 'test-y2'), RB = buf(T * rows * 4 + rows * 4, B.MAP_READ | B.COPY_DST, 'test-rb');
          made.push(W, Y1, Y2, RB);
          const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
          if (kind === KIND.Q4_K) queue.writeBuffer(W, 0, raw);
          else {
            const SB = buf(raw.length + 16, B.STORAGE | B.COPY_DST, 'test-s');
            made.push(SB);
            const pad = new Uint8Array(alignUp(raw.length, 4));
            pad.set(raw);
            queue.writeBuffer(SB, 0, pad);
            const w = WG.repackWords(kind, kind === KIND.Q6_K ? rows * ns : rows * nb);
            pass.setPipeline(pipes[`repack_${n}`]);
            pass.setBindGroup(0, bg(pipes[`repack_${n}`], { 0: LP.slot([w.nq, w.ns, 0, 0, qb / 4, 0, 0, 0]), 1: SB, 2: W }));
            pass.dispatchWorkgroups(Math.ceil((w.nq + w.ns) / 256));
          }
          const c = { rows, cols, soff: qb / 4, row0: 0 };
          const p1 = pipes[`mv_${n}_set`], p2 = pipes[`mm_${n}_set`];
          pass.setPipeline(p1);
          pass.setBindGroup(0, bg(p1, { 0: LP.slot([rows, cols, c.soff, 0, 0, 0, 0, 0]), 1: W, 2: XT, 3: Y1 }));
          pass.dispatchWorkgroups(Math.ceil(rows / (mvCfg.wg / mvCfg.tpr)));
          pass.setPipeline(p2);
          pass.setBindGroup(0, bg(p2, { 0: LP.slot([rows, cols, c.soff, 0, rows, 0, 0, 0]), 1: W, 2: XT, 3: Y2, 4: STT }));
          pass.dispatchWorkgroups(Math.ceil(rows / mmCfg.bm), 1);
          pass.end();
          LP.flush();
          enc.copyBufferToBuffer(Y1, 0, RB, 0, rows * 4);
          enc.copyBufferToBuffer(Y2, 0, RB, rows * 4, T * rows * 4);
          queue.submit([enc.finish()]);
          await RB.mapAsync(GPUMapMode.READ);
          const got = new Float32Array(RB.getMappedRange().slice(0));
          RB.unmap();
          const rb = ggufRowBytes(type, cols), w = new Float32Array(cols);
          for (let r = 0; r < rows; r++) {
            dequantRow(type, raw, r * rb, cols, w);
            for (let tk = 0; tk < T; tk++) {
              let ref = 0, mag = 0;
              for (let i = 0; i < cols; i++) { ref += w[i] * x[tk * cols + i]; mag += Math.abs(w[i] * x[tk * cols + i]); }
              const tol = 1e-4 * mag + 1e-6;
              const mm = got[rows + tk * rows + r];
              if (!(Math.abs(mm - ref) <= tol)) return { ok: false, reason: `${n} matmul row ${r} token ${tk}: ${mm} vs ${ref}` };
              if (tk === 0 && !(Math.abs(got[r] - ref) <= tol)) return { ok: false, reason: `${n} matvec row ${r}: ${got[r]} vs ${ref}` };
            }
          }
        }
        return { ok: true };
      } finally {
        for (const b of made) b.destroy();
      }
    }
  }
}
