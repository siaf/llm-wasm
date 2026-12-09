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
import { GGML_TYPE, GGML_TYPES, inprojParts, f16ToF32 } from './gguf.js';
import { KIND, KINDS, kindOfType, ggufRowBytes, SUPPORTED_TYPES } from './quants.js';
import * as WG from './webgpu-kernels.js';
// autotune cache: localStorage on a page, IndexedDB in a Worker
import { readTuneStore as readStore, writeTuneStore as writeStore } from './tune-store.js';

const MiB = 1 << 20;
const STAGE = 32 * MiB; // bytes per staging slab (file read + GPU upload unit)
const SLOTS = 4; // slabs in flight
const ATT_WG = 512; // decode attention: aim for up to this many workgroups (head groups x key splits)
const ACH = 256; // decode attention: max keys per split (workgroup)
const SMALL_T = 32; // prefill batches up to this many tokens use 32-token matmul tiles
const SLOT = 256; // uniform slot stride (minUniformBufferOffsetAlignment)
const alignUp = (n, a) => Math.ceil(n / a) * a;
const now = () => performance.now();
const f2u = (f) => new Uint32Array(Float32Array.of(f).buffer)[0];

/** Bytes of the q / s regions of a rows x cols matrix of `kind` in the GPU layout. */
export function gpuLayout(kind, rows, cols) {
  const nb = cols / 32, ns = cols / 256;
  switch (kind) {
    case KIND.Q8_0: return { q: rows * cols, s: rows * nb * 2 };
    case KIND.Q4_0: case KIND.IQ4_NL: return { q: (rows * cols) / 2, s: rows * nb * 2 };
    case KIND.Q4_1: return { q: (rows * cols) / 2, s: rows * nb * 4 };
    case KIND.Q4_K: return { q: rows * ns * 144, s: 0 };
    case KIND.Q6_K: return { q: rows * ns * 208, s: rows * ns * 2 };
    case KIND.Q5_K: return { q: rows * ns * 176, s: 0 };
    case KIND.IQ4_XS: return { q: rows * ns * 144, s: 0 }; // super-blocks padded 136 -> 144 B
    case KIND.Q2_K: return { q: rows * ns * 80, s: rows * ns * 4 };
    case KIND.Q3_K: return { q: rows * ns * 112, s: rows * ns * 2 };
    case WG.KIND_F32: return { q: rows * cols * 4, s: 0 };
  }
  throw new Error(`WebGPU: no layout for kind ${kind}`);
}
const RAW_KINDS = new Set([KIND.Q4_K, KIND.Q5_K]); // super-blocks uploaded unchanged (16-byte multiples)
const rawBlockBytes = (kind) => (kind === KIND.Q4_K ? 144 : 176);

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
 * mapAsync that doesn't wait for a slow device poll. Some browsers resolve mapAsync only when the WebGPU device is next
 * polled: Firefox 160 (wgpu) on a ~100 ms timer unless another WebGPU call comes in, so each readback took up to 100 ms
 * (the M4 Max kit run: decode exactly 20.2 tok/s with one step in flight; 10.0 without). An empty queue.submit([]) polls
 * the device. mode 'auto': one empty copy + map round trip at load; over 20 ms -> while a map is pending, poke the queue
 * once per ~0.25 ms, on MessageChannel ticks (not timers: those are clamped to 4 ms). true / false: force on / off.
 * Returns { map(buffer, mode, offset?, size?), enabled, probeMs, pokedMs }.
 */
export async function mapPoller(device, mode = 'auto') {
  let pending = 0, running = false, enabled = mode === true, probeMs = null, pokedMs = null;
  const mc = new MessageChannel();
  let wake = null;
  mc.port1.onmessage = () => wake?.();
  const tick = () => new Promise((r) => { wake = r; mc.port2.postMessage(0); });
  async function loop() {
    running = true;
    let last = 0;
    while (pending > 0) {
      const t = now();
      if (t - last >= 0.25) { device.queue.submit([]); last = t; }
      await tick();
    }
    running = false;
  }
  const map = (b, m, ...range) => {
    const p = b.mapAsync(m, ...range);
    if (!enabled) return p;
    pending++;
    const done = () => { pending--; };
    p.then(done, done);
    if (!running) loop();
    return p;
  };
  if (mode === 'auto') {
    // up to three round trips (Firefox answered the first in 18-20 ms, then each one at its 100 ms poll; Chrome 2-8 ms);
    // when on: one poked round trip (pokedMs: if poking doesn't help either, multi-step decode is used - steps 'auto')
    const src = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_SRC }), rb = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const trip = async () => {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(src, 0, rb, 0, 16);
      device.queue.submit([enc.finish()]);
      const t = now();
      await map(rb, GPUMapMode.READ);
      rb.unmap();
      return now() - t;
    };
    probeMs = 0;
    for (let i = 0; i < 3 && probeMs <= 15; i++) probeMs = Math.max(probeMs, await trip());
    enabled = probeMs > 15;
    if (enabled) pokedMs = await trip();
    rb.destroy(); src.destroy();
  }
  return { map, get enabled() { return enabled; }, probeMs, pokedMs };
}

/**
 * Create the backend: device, pipelines, self-test, weights + KV cache on the GPU.
 * @returns backend { info, forward(token, pos, want), prefill(tokens, pos0, signal, want), logits(), argmax(), profile(), dispose() }
 *   want: 'logits' (read back all logits) | 'argmax' (read back the GPU argmax id) | 'none'
 */
export async function createWebGPUBackend({
  src, header, cfg, ctx = 4096, batch = 256, onProgress = () => {}, signal, adapter, selfTest = true, stateSlots = 4,
  matvec: mvOpt = {}, matmul: mmOpt = {}, maxBinding, tune = 'cache', trace = false, offload = null, qsa = null, pleTable = 'auto', mapPoll = 'auto', steps = 'auto',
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
  const features = ['timestamp-query', 'shader-f16'].filter((f) => adapter.features.has(f));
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
  const poll = await mapPoller(device, mapPoll);
  const mapAsync = poll.map;
  timings.deviceMs = now() - t0;
  const fail = (e) => { try { device.destroy(); } catch { /* already gone */ } throw e; };
  try {
    return await setup();
  } catch (e) { return fail(e); }

  async function setup() {
    // ------------------------------------------------------------ model plan
    const { nLayers, dim, nHeads, nKvHeads, headDim: HD, hiddenDim: hid, vocabSize: V } = cfg;
    // Qwen3.5: q heads followed by their output gates (qstride 2*HD), partial RoPE, Gated DeltaNet layers
    const types = cfg.layerTypes ?? Array(nLayers).fill('attn');
    const QS = cfg.attnGate ? 2 * HD : HD, RD = cfg.ropeDims ?? HD, SS = cfg.ssm;
    const inner = SS ? SS.nV * SS.headV : 0, inprojRows = SS ? SS.convDim + inner + 2 * SS.nV : 0;
    const qdim = nHeads * HD, kvdim = nKvHeads * HD, qkvRows = nHeads * QS + 2 * kvdim;
    if (SS && (SS.convKernel !== 4 || SS.headK % 32 || SS.headK > 128 || (SS.headK & (SS.headK - 1)) || SS.headV > 256 || (SS.headV & (SS.headV - 1))
      || SS.headV % (128 / (SS.headK / 32)))) throw new Error(`WebGPU: Gated DeltaNet shape ${JSON.stringify(SS)} not supported`);
    ctx = Math.min(ctx, cfg.ctxLen || ctx);
    const tmax = Math.max(1, batch | 0);
    if (HD % 8 || HD > 256 || HD < 32 || (HD & (HD - 1))) throw new Error(`WebGPU: head dim ${HD} not supported`);
    const grp = nHeads / nKvHeads, AG = grp <= 4 && Number.isInteger(grp) ? grp : 1; // q heads per decode-attention workgroup
    const DL = device.limits;
    const maxChunk = Math.floor(Math.min(DL.maxStorageBufferBindingSize, DL.maxBufferSize, maxBinding ?? Infinity) / 256) * 256;
    // prefill matmul tile: BM rows x BN tokens x BK columns (f32 / f16 in workgroup memory)
    const wgMem = (c) => (c.i8 ? (c.bm + c.bn) * 48 : (c.bm + c.bn) * (c.bk / 4 + 1) * (c.f16 ? 8 : 16));
    // int8 prefill (dot4I8Packed) only where the WGSL language feature exists; autotune decides if it is used
    const hasDot4 = !!globalThis.navigator?.gpu?.wgslLanguageFeatures?.has('packed_4x8_integer_dot_product');
    let mmCfg = { bm: mmOpt.bm ?? 64, bn: mmOpt.bn ?? 64, bk: mmOpt.bk ?? 32, f16: !!mmOpt.f16 && features.includes('shader-f16') };
    if (wgMem(mmCfg) > DL.maxComputeWorkgroupStorageSize) mmCfg = { bm: 64, bn: 32, bk: 32, f16: false };
    const tensor = (name) => {
      const t = header.tensorMap.get(name);
      if (!t) throw new Error(`missing tensor ${name}`);
      return t;
    };
    const kindsUsed = new Set();
    // GPU weight kind of a GGUF type: the quant kinds, or f32 rows for F32 / F16 / BF16 matrices (small ones: MoE routers, PLE)
    const gpuKind = (type) => (type === GGML_TYPE.F32 || type === GGML_TYPE.F16 || type === GGML_TYPE.BF16 ? WG.KIND_F32 : kindOfType(type));
    // align: chunks split at multiples of this many rows (stacked MoE experts: whole experts per buffer)
    const mat = (cols, parts, align = 8) => {
      const segs = [], ps = [];
      let row = 0;
      for (const [name, rows] of parts) {
        const t = tensor(name), kind = gpuKind(t.type);
        if (kind < 0) throw new Error(`${name}: ${GGML_TYPES[t.type]?.name ?? t.type} weights are not supported (supported: ${SUPPORTED_TYPES.join(', ')})`);
        if (t.dims[0] !== cols || t.dims.slice(1).reduce((a, b) => a * b, 1) !== rows) throw new Error(`${name}: dims [${t.dims}] != [${cols}, ${rows}]`);
        if (cols % 256 && KINDS[kind]?.block === 256) throw new Error(`${name}: ${cols} columns`);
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
        const maxRows = Math.floor((maxChunk - 64) / (L1.q + L1.s) / align) * align;
        if (maxRows < align) throw new Error(`WebGPU: ${align} rows of ${parts[0][0]} exceed the buffer binding limit`);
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
    let nAttn = 0;
    // Qwen4 MoE (qwen4exp): hyper-connection mixers per layer (attention / FFN), router, stacked experts (whole experts
    // per buffer), shared expert, the PLE key / value projections in their layer, and the final hc mixer (no output_norm)
    const Q4X = cfg.arch === 'qwen4exp', MOE = cfg.moe, PLE = cfg.ple;
    const HC = Q4X ? cfg.hc.n : 0, HR = Q4X ? cfg.hc.rank : 0, hcDim = HC * dim;
    // expert offload (MoE weights over a GPU memory budget, src/js/webgpu-offload.js): imported only when the budget is
    // finite - offload.budgetBytes: bytes | 'auto' (src/js/gpu-memory.js estimate: discrete GPUs of known / assumed size)
    let gpuMem = null, budgetBytes = offload?.budgetBytes, budgetKnown = budgetBytes != null && budgetBytes !== 'auto';
    if (Q4X && budgetBytes === 'auto') { gpuMem = (await import('./gpu-memory.js')).estimateGpuMemory(adapter.info ?? {}); budgetBytes = gpuMem.bytes ?? Infinity; budgetKnown = gpuMem.bytes > 0; }
    budgetBytes = +budgetBytes || Infinity;
    const OFFM = Q4X && (Number.isFinite(budgetBytes) || offload?.force) ? await import('./webgpu-offload.js') : null;
    let XO = null; // the offload runtime when the experts don't fit the budget
    const ROUTED = Q4X && (!!trace || !!OFFM); // per-layer expert ids of every token read back with each forward (be.routing())
    if (Q4X && (MOE.nExpert > 256 || (MOE.nExpert & (MOE.nExpert - 1)) || MOE.nUsed > 32 || MOE.ffShexp !== MOE.ffExp)) throw new Error(`WebGPU: MoE shape ${JSON.stringify(MOE)} not supported`);
    const hcMats = (b, w) => ({ down: mat(hcDim, [[`${b}${w}_down${b ? '_inject' : ''}.weight`, HR + (b ? HC : 0)]]), up: mat(HR, [[`${b}${w}_up.weight`, hcDim]]) });
    // QSA sparse attention (Qwen4 indexer, src/js/webgpu-qsa.js): only when some token can see more than top_k
    // keys (dense below); qsa.topK overrides the GGUF's top_k (checks against llama.cpp --override-kv), qsa: false = dense
    const IXC = Q4X && cfg.indexer?.ratio > 0 && !cfg.indexer.off && qsa !== false ? { ...cfg.indexer, topK: qsa?.topK ?? cfg.indexer.topK } : null;
    const QSA = IXC && Math.min(ctx, cfg.ctxLen || ctx) > IXC.topK + IXC.ratio - 1 ? IXC : null;
    const QK = QSA ? await import('./webgpu-qsa.js') : null; // the indexer kernels (lazy)
    const MK = Q4X && cfg.mtpOn ? await import('./webgpu-mtp.js') : null; // the MTP input kernel (lazy)
    // MTP draft block (speculative decoding: cfg.mtpOn, set by createEngine): one more attention + MoE layer at index
    // nLayers (its own KV layer) + eh_proj, norms and its hc head; not with expert offload / routing traces
    const MTPON = Q4X && cfg.mtpOn && cfg.nextnLayers > 0 && !OFFM && !trace;
    for (let l = 0; l < nLayers + (MTPON ? 1 : 0); l++) {
      const b = `blk.${l}.`;
      const ffn = Q4X ? {
        hcA: hcMats(b, 'hc_attn'), hcF: hcMats(b, 'hc_ffn'), router: mat(dim, [[b + 'ffn_gate_inp.weight', MOE.nExpert]]),
        ge: mat(dim, [[b + 'ffn_gate_exps.weight', MOE.nExpert * MOE.ffExp]], MOE.ffExp), ue: mat(dim, [[b + 'ffn_up_exps.weight', MOE.nExpert * MOE.ffExp]], MOE.ffExp),
        de: mat(MOE.ffExp, [[b + 'ffn_down_exps.weight', MOE.nExpert * dim]], dim),
        gate: mat(dim, [[b + 'ffn_gate_shexp.weight', hid]]), up: mat(dim, [[b + 'ffn_up_shexp.weight', hid]]), down: mat(hid, [[b + 'ffn_down_shexp.weight', dim]]),
        ...(PLE && l === PLE.layer ? { pk: mat(dim, [[b + 'ple_key.weight', hcDim]]), pv: mat(dim, [[b + 'ple_value.weight', dim]]) } : {}),
      } : {
        gate: mat(dim, [[b + 'ffn_gate.weight', hid]]), up: mat(dim, [[b + 'ffn_up.weight', hid]]),
        down: mat(hid, [[b + 'ffn_down.weight', dim]]),
      };
      if (l < nLayers && types[l] === 'deltanet') {
        layers.push({
          type: 1, ...ffn, o: mat(inner, [[b + 'ssm_out.weight', dim]]),
          qkv: mat(dim, inprojParts(cfg, l)),
        });
      } else {
        layers.push({
          type: 0, kvl: nAttn++, ...ffn, o: mat(qdim, [[b + 'attn_output.weight', dim]]),
          qkv: mat(dim, [[b + 'attn_q.weight', nHeads * QS], [b + 'attn_k.weight', kvdim], [b + 'attn_v.weight', kvdim]]),
          ...(QSA ? { ixk: mat(dim, [[b + 'indexer.k_proj.weight', QSA.keyLen]]), ixq: mat(dim, [[b + 'indexer.q_proj.weight', QSA.heads * QSA.keyLen]]) } : {}),
        });
      }
    }
    const hcHead = Q4X ? hcMats('', 'output_hc') : null;
    const mtpW = MTPON ? { L: layers[nLayers], eh: mat(2 * dim, [[`blk.${nLayers}.nextn.eh_proj.weight`, dim]]),
      head: { down: mat(hcDim, [[`blk.${nLayers}.nextn.hc_head_down.weight`, HR]]), up: mat(HR, [[`blk.${nLayers}.nextn.hc_head_up.weight`, hcDim]]) } } : null;
    const lmats = (L) => [L.qkv, L.o, L.gate, L.up, L.down, ...(Q4X ? [L.hcA.down, L.hcA.up, L.hcF.down, L.hcF.up, L.router, L.ge, L.ue, L.de, ...(L.pk ? [L.pk, L.pv] : []), ...(L.ixk ? [L.ixk, L.ixq] : [])] : [])];
    const extraMats = () => [...(hcHead ? [hcHead.down, hcHead.up] : []), ...(mtpW ? [mtpW.eh, mtpW.head.down, mtpW.head.up] : [])];
    let mats = [tok, ...(out !== tok ? [out] : []), ...layers.flatMap(lmats), ...extraMats()];
    let weightBytes = 0;
    for (const M of mats) for (const c of M.chunks) weightBytes += c.size;

    // ------------------------------------------------------------ pipelines
    let t = now();
    const pipes = {}, pending = {};
    const compile = (key, code) => (pending[key] ??= (async () => {
      const module = device.createShaderModule({ code: code(), label: key });
      try {
        return (pipes[key] = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label: key }));
      } catch (e) {
        const info = await module.getCompilationInfo?.().catch(() => null);
        const msgs = info?.messages?.map((m) => `${m.type} ${m.lineNum}:${m.linePos} ${m.message}`).join('; ');
        throw new Error(`WebGPU pipeline ${key}: ${e.message}${msgs ? ` (${msgs})` : ''}`);
      }
    })());
    // decode matvec / prefill matmul pipelines per weight kind, mode and tile config (autotuned below)
    const mvKey = (k, mode, c) => `mv_${WG.KIND_NAMES[k]}_${mode}_${c.wg}x${c.tpr}`;
    const mvtKey = (k, mode) => `mvt_${WG.KIND_NAMES[k]}_${mode}_${mvCfg.wg}x${mvCfg.tpr}`; // multi-token (verification)
    const mmKey = (k, mode, c) => `mm_${WG.KIND_NAMES[k]}_${mode}_${c.bm}x${c.bn}x${c.bk}${c.f16 ? 'h' : ''}${c.i8 ? 'q' : ''}`;
    // f32 weights (routers, PLE) always prefill with f32 tiles (no int8 codes; f16 tiles would round the router logits)
    const mmF32 = (c) => (wgMem({ bm: 64, bn: c.bn, bk: 32 }) <= DL.maxComputeWorkgroupStorageSize ? { bm: 64, bn: c.bn, bk: 32 } : { bm: 64, bn: 32, bk: 32 });
    const mmFor = (k, c) => (k === WG.KIND_F32 && (c.i8 || c.f16) ? mmF32(c) : c);
    const mvPipes = (c, modes = ['set', 'add', 'swiglu'], kinds = kindsUsed) => Promise.all([...kinds].flatMap((k) => modes.map((mode) => compile(mvKey(k, mode, c), () => WG.matvec(k, { ...c, mode })))));
    const mmPipes = (c, modes = ['set', 'add'], kinds = kindsUsed) => Promise.all([...(c.i8 ? [compile('quantx', WG.quantx)] : []),
      ...[...kinds].flatMap((k) => modes.map((mode) => { const kc = mmFor(k, c); return compile(mmKey(k, mode, kc), () => (kc.i8 ? WG.matmulI8(k, { ...kc, mode }) : WG.matmul(k, { ...kc, mode }))); }))]);
    // MoE expert matvecs (per kind of the stacked expert tensors)
    const moeKinds = new Set(Q4X ? layers.flatMap((L) => [L.ge, L.ue, L.de]).flatMap((M) => M.chunks.map((c) => c.kind)) : []);
    const moeKey = (k, mode, c, m = false) => `moe_${WG.KIND_NAMES[k]}_${mode}_${c.wg}x${c.tpr}${m ? '_m' : ''}`;
    const moePipes = (c, m = false) => Promise.all([...moeKinds].flatMap((k) => ['gate', 'up', 'down'].map((mode) => compile(moeKey(k, mode, c, m), () => WG.moeMatvec(k, { ...c, mode, map: m })))));
    // prefill: expert-major (the pairs routed to an expert share each dequantized weight block)
    const MG = { wg: 128, tpr: 4, nt: 8 }, moeGKey = (k, mode, m = false) => `moeg_${WG.KIND_NAMES[k]}_${mode}${m ? '_m' : ''}`;
    const moeGPipes = (m = false) => Promise.all([...moeKinds].flatMap((k) => ['gate', 'up', 'down'].map((mode) => compile(moeGKey(k, mode, m), () => WG.moeGroupMv(k, { ...MG, mode, map: m })))));
    let mvCfg = { wg: mvOpt.wg ?? 256, tpr: mvOpt.tpr ?? 64 };
    const jobs = [
      compile('rmsnorm', WG.rmsnorm), compile('rope', () => WG.rope(HD, RD, QS)), compile('attn', () => WG.attnDecode(HD, AG, ACH)), compile('attnp', () => WG.attnPrefill(HD)),
      compile('combine', () => WG.attnCombine(HD)), compile('swiglu', WG.swiglu), compile('argmax1', () => WG.argmax1()), compile('argmax1m', () => WG.argmax1(true)), compile('argmax2', WG.argmax2),
      mvPipes(mvCfg), mmPipes(mmCfg),
      ...(cfg.attnGate ? [compile('gate', () => WG.attnGate(HD, QS))] : []),
      ...(SS ? [compile('dnConv', WG.dnConv), compile('dnNorm', () => WG.dnNorm(SS.headK)), compile('dnRecur', () => WG.dnRecur(SS.headK)),
        compile('dnGated', () => WG.dnGated(SS.headV, Q4X))] : []),
      ...(Q4X ? [compile('hcInit', WG.hcInit), compile('hcNorm', WG.hcNorm), compile('hcLo', WG.hcLo), compile('hcMix', WG.hcMix), compile('hcCombine', WG.hcCombine),
        compile('moeRoute', () => WG.moeRoute(MOE.nExpert, ROUTED)), moePipes(mvCfg), compile('moeGroup', () => WG.moeGroup(MOE.nExpert)), compile('moeCombine', WG.moeCombine), moeGPipes(),
        ...(PLE ? [compile('pleGate', WG.pleGate), compile('pleConv', () => WG.pleConv(PLE.conv, PLE.nGram))] : [])] : []),
      ...(QSA ? QK.qsaPipelines(compile, WG, QSA, { RD, HD, AG, ACH, mq: MTPON }) : []),
      ...(MTPON ? [compile('attnMq', () => WG.attnDecode(HD, AG, ACH, false, true)), compile('combineMq', () => WG.attnCombine(HD, true)), compile('mtpIn', MK.mtpIn)] : []),
    ];
    const tokKinds = new Set([...tok.chunks].map((c) => c.kind));
    for (const k of kindsUsed) {
      const n = WG.KIND_NAMES[k];
      if (!RAW_KINDS.has(k)) jobs.push(compile(`repack_${n}`, () => WG.repack(k)));
      if (tokKinds.has(k)) jobs.push(compile(`embed_${n}`, () => WG.embed(k)));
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
    const normWords = alignUp(dim, 64) * 2 + alignUp(HD, 64) * 2;
    const normStride = alignUp(normWords * 4, 256);
    const NORM = buf(normStride * layers.length + alignUp(dim * 4, 256), B.STORAGE | B.COPY_DST, 'norms');
    const normAt = (l, which) => {
      const base = l * normStride;
      return [base, base + alignUp(dim, 64) * 4, base + alignUp(dim, 64) * 8, base + alignUp(dim, 64) * 8 + alignUp(HD, 64) * 4][which];
    };
    const outNormAt = layers.length * normStride;
    const kvLayer = nKvHeads * ctx * HD * 2;
    const KC = [], VC = [];
    // (copy usages: sessions park / restore rows of the cache)
    for (let l = 0; l < nAttn; l++) { KC.push(buf(kvLayer, B.STORAGE | B.COPY_SRC | B.COPY_DST, 'k')); VC.push(buf(kvLayer, B.STORAGE | B.COPY_SRC | B.COPY_DST, 'v')); }
    // Gated DeltaNet: f32 parameters (conv taps [cd][4], ssm_a, dt_bias, ssm_norm) and the recurrent states:
    // STATE = 2 slots (even / odd token count, see webgpu-kernels.js) of [layer][conv 3*cd | ssm nV*dv*dk] f32
    const a64 = (n) => alignUp(n, 64);
    let spWords = 0, slotWords = 0;
    for (const L of layers) {
      if (L.type !== 1) continue;
      L.sp = { cw: spWords, ao: spWords + a64(4 * SS.convDim) };
      L.sp.dto = L.sp.ao + a64(SS.nV); L.sp.no = L.sp.dto + a64(SS.nV); spWords = L.sp.no + a64(SS.headV);
      L.st = { conv: slotWords, ssm: slotWords + a64(3 * SS.convDim) };
      slotWords = L.st.ssm + a64(SS.nV * SS.headV * SS.headK);
    }
    // Qwen4: small f32 parameters in SP too (hc gammas, shared-expert gate vectors, the PLE norms + conv taps),
    // and the PLE conv history ((conv - 1) * nGram inputs of hc*dim channels) as one more state region
    const qp = {};
    const spAlloc = (n) => { const o = spWords; spWords += a64(n); return o; };
    const pleH = PLE ? (PLE.conv - 1) * PLE.nGram : 0, pleWords = a64(pleH * hcDim);
    let pleSt = 0;
    if (Q4X) {
      for (const L of layers) L.qp = { a: spAlloc(hcDim), f: spAlloc(hcDim), sg: spAlloc(dim) };
      for (const L of layers) if (L.ixk) L.ixn = { q: spAlloc(QSA.keyLen), k: spAlloc(QSA.keyLen) };
      qp.head = spAlloc(hcDim);
      if (mtpW) Object.assign(mtpW, { hn: spAlloc(hcDim), enorm: spAlloc(dim), hnorm: spAlloc(hcDim) });
      if (PLE) { qp.nk = spAlloc(hcDim); qp.nq = spAlloc(hcDim); qp.nc = spAlloc(hcDim); qp.cw = spAlloc(hcDim * PLE.conv); pleSt = slotWords; slotWords += pleWords; }
    }
    const stateBytes = slotWords * 4;
    const SP = SS ? buf(spWords * 4, B.STORAGE | B.COPY_DST, 'ssm-params') : null;
    const STATE = SS ? buf(2 * stateBytes, B.STORAGE | B.COPY_SRC | B.COPY_DST, 'ssm-state') : null;
    if (SS && 2 * stateBytes > maxChunk) throw new Error(`WebGPU: recurrent state ${2 * stateBytes} B exceeds the binding limit`);
    // checkpoint slots (engine.js), per layer [slot][conv 3*cd | ssm] so a layer binds only its own region and the
    // conv / delta-rule kernels can snapshot mid-batch; saveState / loadState copy layer by layer
    // multi-step greedy decode (stepBatch): 'auto' = 8 steps per readback where readbacks stay slow even when the device is
    // poked, else 1 (Firefox poked: 1 step + 1 in flight 105.7 tok/s vs 8 per readback 97.0; Chrome: 106.8 vs 100.1).
    // Not with PLE (Qwen4's n-gram rows are read on the CPU per token), expert offload, MTP or routing traces.
    const MAXSTEPS = 64, STEPS = PLE || OFFM || MTPON || trace ? 1 : steps === 'auto' ? (poll.pokedMs > 15 ? 8 : 1) : Math.max(1, Math.min(MAXSTEPS, steps | 0));
    // + one slot for it (the state at the start of a batch, restored when a stop inside the batch leaves 2+ forwards past it)
    const MSX = SS && STEPS > 1 ? 1 : 0;
    const nSlots = SS ? Math.max(1, stateSlots) + MSX : 0, msSlot = nSlots - 1, mtpSlot = nSlots - 1 - MSX;
    let ckWords = 0;
    const layerWords = SS ? a64(3 * SS.convDim) + a64(SS.nV * SS.headV * SS.headK) : 0;
    for (const L of layers) if (L.type === 1) { L.ck = ckWords; ckWords += nSlots * layerWords; }
    const pleCk = ckWords;
    if (PLE) ckWords += nSlots * pleWords;
    const CKB = SS ? buf(ckWords * 4, B.STORAGE | B.COPY_SRC | B.COPY_DST, 'state-checkpoints') : null;
    const checkpointBytes = ckWords * 4;
    const maxSplit = Math.max(Math.ceil(ctx / ACH), Math.min(Math.ceil(ctx / 64), Math.floor((ATT_WG * AG) / nHeads)));
    const S = B.STORAGE, SD = B.STORAGE | B.COPY_DST;
    const qkvW = Math.max(qkvRows, inprojRows), attW = Math.max(qdim, inner);
    const X = buf(tmax * dim * 4, SD, 'x'), XB = buf(tmax * dim * 4, SD, 'xb'), QKV = buf(tmax * qkvW * 4, S, 'qkv');
    const Q = buf(tmax * qdim * 4, S, 'q'), ATT = buf(tmax * attW * 4, SD, 'att'), GU = buf(tmax * 2 * hid * 4, S, 'gu');
    const maxCols = Math.max(dim, qdim, hid, inner, hcDim);
    // MTP: up to NV rows of logits / argmax / attention partials (verification), the eh rows of the draft block (T * hc
    // rows of 2 * dim), its h inputs and a ring of the trunk residuals of the last 16 positions
    const NV = MTPON ? 4 : 1, xqCols = Math.max(maxCols, MTPON ? 2 * HC * dim : 0);
    const XQ = buf(tmax * xqCols, S, 'xq'), XSB = buf(tmax * (xqCols / 32) * 16, S, 'xs'); // int8 activations (dot4I8Packed prefill)
    const H = buf(tmax * hid * 4, SD, 'h'), LOGITS = buf(NV * alignUp(V, 8) * 4, S | B.COPY_SRC, 'logits');
    const TOK = buf(tmax * 4, SD, 'tok'), RES = buf(16, S | B.COPY_SRC, 'res'), AM = buf(NV * 8 * Math.ceil(V / 1024), S, 'argmax');
    // constrained greedy decoding: the allowed tokens as a bitset for the masked argmax (setArgmaxMask)
    const MASK = buf(alignUp(Math.ceil(V / 32), 4) * 4, SD, 'argmax-mask');
    let argMaskOn = false, argMaskWords = null;
    const PART = buf(NV * nHeads * maxSplit * (HD + 2) * 4, S, 'part'), ROPE = buf(ctx * RD * 4, SD, 'rope');
    const STEP = buf(48, B.UNIFORM | B.COPY_DST, 'step'), STEP2 = MTPON ? buf(48, B.UNIFORM | B.COPY_DST, 'step2') : null;
    const LOGRB = buf(NV * alignUp(V, 8) * 4, B.MAP_READ | B.COPY_DST, 'logits-rb'), RESRB = buf(16, B.MAP_READ | B.COPY_DST, 'res-rb');
    const MTPB = MTPON ? { MH: buf(tmax * hcDim * 4, SD, 'mtp-h'), EH: buf(tmax * HC * 2 * dim * 4, S, 'mtp-eh'), RING: buf(16 * hcDim * 4, S | B.COPY_SRC | B.COPY_DST, 'mtp-ring') } : null;
    const kvBytes = 2 * nAttn * kvLayer;
    // Qwen4: hc residual streams, mixer intermediates, MoE routing / expert hiddens, PLE inputs
    const LDL = HR + HC, K8 = Q4X ? MOE.nUsed : 0;
    const q4b = Q4X ? {
      HRES: buf(tmax * hcDim * 4, S | B.COPY_SRC, 'hc-res'), XN: buf(tmax * hcDim * 4, S, 'hc-xn'), LOI: buf(tmax * LDL * 4, S, 'hc-lo'), LOS: buf(tmax * HR * 4, S, 'hc-los'),
      GATE: buf(tmax * hcDim * 4, S, 'hc-gate'), OUT: buf(tmax * dim * 4, S, 'out'), OUT2: buf(tmax * dim * 4, S, 'out2'),
      RL: buf(tmax * MOE.nExpert * 4, S, 'router'), SEL: buf(tmax * K8 * 4, S | (OFFM ? B.COPY_SRC : 0), 'moe-sel'), WTS: buf(tmax * K8 * 4, S, 'moe-w'), SG: buf(tmax * 4, S, 'shexp-gate'),
      H8: buf(tmax * K8 * MOE.ffExp * 4, S, 'moe-h'), GRP: buf((MOE.nExpert + 1 + tmax * K8) * 4, S | (OFFM ? B.COPY_SRC : 0), 'moe-grp'), D8: buf(tmax * K8 * dim * 4, S, 'moe-d'),
      ...(ROUTED ? { ROUTE: buf(nLayers * tmax * K8 * 4, S | B.COPY_SRC, 'route'), ROUTERB: buf(nLayers * tmax * K8 * 4, B.MAP_READ | B.COPY_DST, 'route-rb') } : {}),
      ...(PLE ? { PE: buf(tmax * PLE.heads * PLE.headDim * 4, SD, 'ple-e'), PK: buf(tmax * hcDim * 4, S, 'ple-k'), PV: buf(tmax * dim * 4, S, 'ple-v'),
        PG: buf(tmax * hcDim * 4, S, 'ple-g'), PN: buf(tmax * hcDim * 4, S, 'ple-n') } : {}),
    } : null;
    const actBytes = (2 * tmax * dim + tmax * qkvW + tmax * qdim + tmax * attW + 3 * tmax * hid + 2 * V) * 4 + ctx * RD * 4 + 2 * stateBytes
      + (Q4X ? tmax * 4 * (7 * hcDim + LDL + HR + 3 * dim + MOE.nExpert + 3 * K8 + 1 + K8 * MOE.ffExp + K8 * dim) + (MOE.nExpert + 1) * 4 : 0);
    // QSA indexer buffers + program records (webgpu-qsa.js)
    const QX = QSA ? QK.qsaSetup(QSA, { ctx, tmax, nAttn, buf, bg, pipes, f2u, SP, ROPE, STEP, XB, dim, eps: cfg.rmsEps, get P() { return P; } }) : null;
    const qsaBytes = QX?.bytes ?? 0;

    // expert offload: plan the expert cache under the budget (every other buffer stays as it is), then the weights
    let offPlan = null;
    if (OFFM) {
      const exp = new Set(layers.flatMap((L) => [L.ge, L.ue, L.de]));
      const nonExpert = mats.filter((M) => !exp.has(M)).reduce((a, M) => a + M.chunks.reduce((b, c) => b + c.size, 0), 0);
      offPlan = OFFM.planOffload({ layers, NE: MOE.nExpert, ff: MOE.ffExp, dim, gpuLayout, maxChunk, budgetBytes,
        fixedBytes: nonExpert + kvBytes + actBytes + checkpointBytes + qsaBytes, minSlots: offload.minSlots, force: offload.force });
      if (offPlan.active) {
        mats = [tok, ...(out !== tok ? [out] : []), ...layers.flatMap(lmats), ...extraMats()];
        weightBytes = mats.reduce((a, M) => a + M.chunks.reduce((b, c) => b + c.size, 0), 0);
        XO = await OFFM.createOffload({
          device, queue, layers, NE: MOE.nExpert, K8, nLayers, buf, bg, src, q4b, V, LOGITS, RES, LOGRB, get logitsArr() { return logitsArr; }, hasTs: features.includes('timestamp-query'), mapAsync,
        }, offPlan, offload);
        await Promise.all([moePipes(mvCfg, true), moeGPipes(true)]);
      }
    }
    for (const M of mats) for (const c of M.chunks) c.buf = buf(c.size, B.STORAGE | B.COPY_DST, 'w');
    // Qwen4 PLE table on the GPU (gpu.pleTable): the IQ4_NL n-gram rows are hashed + gathered by pleGather, so the CPU
    // doesn't read them between decode steps and the speculative next step stays on (+11.5 GB of GPU memory)
    const PLT = PLE ? await (await import('./webgpu-ple.js')).setupPleTable({ header, P: PLE, maxChunk, maxBuffers: device.limits.maxStorageBuffersPerShaderStage - 3, ctx, buf, mode: pleTable, budgetBytes, budgetKnown,
      offload: !!XO, fixedBytes: weightBytes + kvBytes + actBytes + checkpointBytes + qsaBytes }) : null;
    if (PLT?.chunks) await compile('pleGather', PLT.code);

    // ------------------------------------------------------------ weights
    t = now();
    const up = await uploadWeights(XO ? offPlan.hostBytes : 0);
    if (XO) await XO.load((done) => onProgress({ phase: 'load', loaded: up.total - offPlan.hostBytes + done, total: up.total }), signal);
    timings.uploadMs = now() - t;
    if (PLT?.chunks) { t = now(); await PLT.upload({ src, queue, signal, onProgress }); timings.pleTableMs = now() - t; }
    Object.assign(timings, up.timings);
    // RoPE table: row pos = [cos(pos*f_i) | sin(pos*f_i)], f_i = theta^(-2i/rd) (as model.js; rd = rotary dims)
    const half = RD / 2, rope = new Float32Array(ctx * RD);
    const freq = Float64Array.from({ length: half }, (_, i) => Math.pow(cfg.ropeTheta, (-2 * i) / RD));
    for (let pos = 0; pos < ctx; pos++) {
      for (let i = 0; i < half; i++) { const a = pos * freq[i]; rope[pos * RD + i] = Math.cos(a); rope[pos * RD + half + i] = Math.sin(a); }
    }
    queue.writeBuffer(ROPE, 0, rope);

    // ------------------------------------------------------------ autotune (cached per adapter + model shape)
    t = now();
    const tuning = await autotune();
    const mmSmall = { ...mmCfg, bn: Math.min(mmCfg.bn, 32) };
    await mmPipes(mmSmall);
    if (Q4X) await moePipes(mvCfg, !!XO);
    if (MTPON) await Promise.all([...kindsUsed].flatMap((k) => ['set', 'add', 'swiglu'].map((mode) => compile(mvtKey(k, mode), () => WG.matvec(k, { ...mvCfg, mode, mt: true })))));
    timings.tuneMs = now() - t;

    // ------------------------------------------------------------ programs
    // A program is the list of dispatches of one forward; bind groups are static, only the dispatch
    // sizes depend on the step (T tokens, ns attention splits, what to read back).
    const P = mkParams(64 + nLayers * (Q4X ? 256 : 64) + 4 * (tok.chunks.length + out.chunks.length));
    const nwg = (n) => (n <= 65535 ? [n, 1, 1] : [65535, Math.ceil(n / 65535), 1]);
    const rpw = mvCfg.wg / mvCfg.tpr;
    const pm = (c, yoff, ldy) => P.slot([c.rows, c.cols, c.soff, yoff + c.row0, ldy, c.row0, f2u(cfg.rmsEps), 0]);
    const kn = (c) => WG.KIND_NAMES[c.kind];
    const normRes = (off) => ({ buffer: NORM, offset: off, size: dim * 4 });
    const mvRecs = (name, M, Xb, Yb, mode, yoff = 0) => M.chunks.map((c) => {
      const p = pipes[mvKey(c.kind, mode, mvCfg)];
      return { name, pipe: p, bg: bg(p, { 0: pm(c, yoff, 0), 1: c.buf, 2: Xb, 3: Yb }), size: () => nwg(Math.ceil(c.rows / rpw)) };
    });
    // prefill matmuls (int8 config: preceded by one quantx of their input, shared by consecutive matmuls)
    // (batches of <= SMALL_T tokens use the same kernel with a 32-token tile: less wasted work for short prompts)
    // stp / tsz: another step uniform (its token count) - the MTP eh_proj runs over T * hc rows (STEP2)
    const mmRecs = (name, M, Xb, Yb, mode, ldy, yoff = 0, stp = STEP, tsz = (T) => T) => M.chunks.map((c) => {
      const v = [mmCfg, mmSmall].map((k0) => {
        const k = mmFor(c.kind, k0), p = pipes[mmKey(c.kind, mode, k)];
        const e = k.i8 ? { 0: pm(c, yoff, ldy), 1: c.buf, 2: XQ, 3: Yb, 4: stp, 5: XSB } : { 0: pm(c, yoff, ldy), 1: c.buf, 2: Xb, 3: Yb, 4: stp };
        return { pipe: p, bg: bg(p, e), k };
      });
      const at = (T) => v[tsz(T) <= SMALL_T && mmSmall.bn < mmCfg.bn ? 1 : 0];
      return { name, pick: (T) => at(T), size: (T) => [Math.ceil(c.rows / at(T).k.bm), Math.ceil(tsz(T) / at(T).k.bn), 1] };
    });
    const quant = (Xb, cols, stp = STEP) => (mmCfg.i8 ? [{
      name: 'quantx', pipe: pipes.quantx, bg: bg(pipes.quantx, { 0: P.slot([cols, 0, 0, 0]), 1: Xb, 2: XQ, 3: XSB, 4: stp }), size: (T) => [Math.ceil(cols / 32 / 64), stp === STEP ? T : T * HC, 1],
    }] : []);
    // multi-token decode matvecs (speculative verification; webgpu-kernels.js matvec mt): Y rows ldy floats apart
    const mvtRecs = (name, M, Xb, Yb, mode, yoff = 0, ldy = 0) => M.chunks.map((c) => {
      const p = pipes[mvtKey(c.kind, mode)];
      return { name, pipe: p, bg: bg(p, { 0: pm(c, yoff, ldy), 1: c.buf, 2: Xb, 3: Yb, 4: STEP }), size: () => nwg(Math.ceil(c.rows / rpw)) };
    });
    const norm = (name, off, Xb, Yb, last = 0) => ({
      name, pipe: pipes.rmsnorm,
      bg: bg(pipes.rmsnorm, { 0: P.slot([dim, last, f2u(cfg.rmsEps), 0]), 1: Xb, 2: normRes(off), 3: Yb, 4: STEP }),
      size: (T) => [last ? 1 : T, 1, 1],
    });
    const pAttnW = [nHeads, nKvHeads, ctx, maxSplit, f2u(1 / Math.sqrt(HD))], pAttn = P.slot([...pAttnW, 0, 0, 0]);
    const pRope = P.slot([nHeads, nKvHeads, qkvRows, ctx, f2u(cfg.rmsEps), 0, 0, 0]);
    const pGate = cfg.attnGate ? P.slot([nHeads, qkvRows, 0, 0]) : null;
    const pSwi = P.slot([hid, 0, 0, 0]);
    const pArg = P.slot([V, 0, 0, 0]), V8 = alignUp(V, 8), pArgR = MTPON ? P.slot([V, V8, 0, 0]) : null;
    const embedRecs = tok.chunks.map((c) => ({
      name: 'embed', pipe: pipes[`embed_${kn(c)}`], bg: bg(pipes[`embed_${kn(c)}`], { 0: pm(c, 0, 0), 1: c.buf, 3: X, 4: STEP, 6: TOK }),
      size: (T) => [Math.ceil(dim / 16 / 64), T, 1],
    }));
    const fusedSwiglu = (L) => L.gate.chunks.length === 1 && L.up.chunks.length === 1 && L.gate.chunks[0].kind === L.up.chunks[0].kind;
    const ifOut = (recs) => recs.map((r) => { const s = r.size; return { ...r, size: (T, ns, want) => (want === 'none' ? null : s(T, ns)) }; });
    // Gated DeltaNet layer: in-proj -> conv + SiLU -> L2 norm of q / k -> delta rule -> gated RMSNorm (-> ssm_out)
    const dnRecs = (L) => {
      const rb = 128 / (SS.headK / 32), cd = SS.convDim, sv = (k) => (k * slotWords + L.st.ssm) / 4;
      const ck = { buffer: CKB, offset: L.ck * 4, size: nSlots * layerWords * 4 };
      return [
        { name: 'deltanet', pipe: pipes.dnConv, bg: bg(pipes.dnConv, { 0: P.slot([cd, inprojRows, L.sp.cw, L.st.conv, slotWords + L.st.conv, layerWords, 0, 0]), 1: QKV, 2: SP, 3: STATE, 4: STEP, 5: ck }), size: () => [Math.ceil(cd / 256), 1, 1] },
        { name: 'deltanet', pipe: pipes.dnNorm, bg: bg(pipes.dnNorm, { 0: P.slot([inprojRows, 0, f2u(cfg.rmsEps), 0]), 1: QKV }), size: (T) => [2 * SS.nK, T, 1] },
        {
          name: 'deltanet', pipe: pipes.dnRecur,
          bg: bg(pipes.dnRecur, { 0: P.slot([SS.nK, SS.nV, SS.headV, inprojRows, cd, inner, L.sp.ao, L.sp.dto, sv(0), sv(1), f2u(1 / Math.sqrt(SS.headV)), layerWords / 4, (L.st.ssm - L.st.conv) / 4, 0, 0, 0]), 1: QKV, 2: SP, 3: STATE, 4: STEP, 5: ATT, 6: ck }),
          size: () => [SS.nV, SS.headV / rb, 1],
        },
        { name: 'deltanet', pipe: pipes.dnGated, bg: bg(pipes.dnGated, { 0: P.slot([inprojRows, cd, inner, L.sp.no, f2u(cfg.rmsEps), 0, 0, 0]), 1: QKV, 2: SP, 5: ATT }), size: (T) => [SS.nV, T, 1] },
      ];
    };
    // last-row argmax: plain, or masked by MASK while setArgmaxMask holds a bitset (constrained greedy decoding)
    const argmaxRecs = () => [
      { name: 'argmax', pipe: pipes.argmax1, bg: bg(pipes.argmax1, { 0: pArg, 1: LOGITS, 2: AM }), size: (T, ns, want) => (want === 'argmax' && !argMaskOn ? [Math.ceil(V / 1024), 1, 1] : null) },
      { name: 'argmax', pipe: pipes.argmax1m, bg: bg(pipes.argmax1m, { 0: pArg, 1: LOGITS, 2: AM, 5: MASK }), size: (T, ns, want) => (want === 'argmax' && argMaskOn ? [Math.ceil(V / 1024), 1, 1] : null) },
      { name: 'argmax', pipe: pipes.argmax2, bg: bg(pipes.argmax2, { 0: pArg, 2: AM, 3: RES, 4: TOK }), size: (T, ns, want) => (want === 'argmax' ? [1, 1, 1] : null) },
    ];
    function program(decode) {
      const recs = [...embedRecs];
      layers.forEach((L, l) => {
        recs.push(norm('rmsnorm', normAt(l, 0), X, XB));
        const rows = L.type === 1 ? inprojRows : qkvRows, ocols = L.type === 1 ? inner : qdim;
        recs.push(...(decode ? mvRecs('qkv', L.qkv, XB, QKV, 'set') : [...quant(XB, dim), ...mmRecs('qkv', L.qkv, XB, QKV, 'set', rows)]));
        if (L.type === 1) recs.push(...dnRecs(L));
        else {
          recs.push({
            name: 'rope', pipe: pipes.rope,
            bg: bg(pipes.rope, { 0: pRope, 1: QKV, 2: { buffer: NORM, offset: normAt(l, 2), size: HD * 4 }, 3: { buffer: NORM, offset: normAt(l, 3), size: HD * 4 }, 4: ROPE, 5: Q, 6: KC[L.kvl], 7: VC[L.kvl], 8: STEP }),
            size: (T) => [nHeads + 2 * nKvHeads, T, 1],
          });
          if (decode) recs.push({ name: 'attn', pipe: pipes.attn, bg: bg(pipes.attn, { 0: pAttn, 1: STEP, 2: Q, 3: KC[L.kvl], 4: VC[L.kvl], 5: ATT, 6: PART }), size: (T, ns) => [nHeads / AG, ns, 1] });
          else recs.push({ name: 'attn', pipe: pipes.attnp, bg: bg(pipes.attnp, { 0: pAttn, 1: STEP, 2: Q, 3: KC[L.kvl], 4: VC[L.kvl], 5: ATT }), size: (T) => [nHeads, Math.ceil(T / 16), 1] });
          if (decode) recs.push({ name: 'attn', pipe: pipes.combine, bg: bg(pipes.combine, { 0: pAttn, 1: STEP, 5: ATT, 6: PART }), size: (T, ns) => (ns > 1 ? [nHeads, 1, 1] : null) });
          if (pGate) recs.push({ name: 'attn', pipe: pipes.gate, bg: bg(pipes.gate, { 0: pGate, 1: QKV, 3: ATT, 4: STEP }), size: (T) => [Math.ceil(qdim / 256), T, 1] });
        }
        recs.push(...(decode ? mvRecs('o', L.o, ATT, X, 'add') : [...quant(ATT, ocols), ...mmRecs('o', L.o, ATT, X, 'add', dim)]));
        recs.push(norm('rmsnorm', normAt(l, 1), X, XB));
        if (decode && fusedSwiglu(L)) {
          const c = L.gate.chunks[0], p = pipes[mvKey(c.kind, 'swiglu', mvCfg)];
          recs.push({ name: 'gate_up', pipe: p, bg: bg(p, { 0: pm(c, 0, 0), 1: c.buf, 5: L.up.chunks[0].buf, 2: XB, 3: H }), size: () => nwg(Math.ceil(c.rows / rpw)) });
        } else {
          recs.push(...(decode ? mvRecs('gate_up', L.gate, XB, GU, 'set') : [...quant(XB, dim), ...mmRecs('gate_up', L.gate, XB, GU, 'set', 2 * hid)]));
          recs.push(...(decode ? mvRecs('gate_up', L.up, XB, GU, 'set', hid) : mmRecs('gate_up', L.up, XB, GU, 'set', 2 * hid, hid)));
          recs.push({ name: 'swiglu', pipe: pipes.swiglu, bg: bg(pipes.swiglu, { 0: pSwi, 1: GU, 3: H, 4: STEP }), size: (T) => [Math.ceil(hid / 256), T, 1] });
        }
        recs.push(...(decode ? mvRecs('down', L.down, H, X, 'add') : [...quant(H, hid), ...mmRecs('down', L.down, H, X, 'add', dim)]));
      });
      // final norm (of the last token) + lm_head + optional argmax
      recs.push(...ifOut([norm('rmsnorm', outNormAt, X, XB, 1), ...mvRecs('lm_head', out, XB, LOGITS, 'set')]));
      recs.push(...argmaxRecs());
      return recs;
    }
    // Qwen4 MoE program (see reference-qwen4.js): hc residual HRES, per layer [PLE] -> hc mix -> DeltaNet / attention
    // -> OUT -> hc combine -> hc mix -> router + top-k -> experts (gate, up, down over the selected rows) + shared
    // expert -> hc combine; then the final hc mix of the last token -> lm_head. QSA layers: the indexer records + the
    // dense / masked attention pair of webgpu-qsa.js.
    // mode: 'decode' | 'prefill' | 'verify' (speculative verification: the decode kernels over the T tokens of the step -
    // per token the same arithmetic as a decode step - with the logits and argmax of every row) | 'mtp' (the MTP draft
    // block over its rows: prefill kernels, then the nextn head of the last row)
    function programQ4(decode, mode = decode ? 'decode' : 'prefill') {
      const VER = mode === 'verify', MTPP = mode === 'mtp', Qb = q4b, recs = MTPP ? [] : [...embedRecs];
      const mv = (name, M, Xb, Yb, m, yoff = 0, ldy = 0) => (VER ? mvtRecs(name, M, Xb, Yb, m, yoff, ldy) : mvRecs(name, M, Xb, Yb, m, yoff));
      const lin = (name, M, Xb, Yb, cols, ldy, dec = decode) => (dec ? mv(name, M, Xb, Yb, 'set', 0, ldy) : [...quant(Xb, cols), ...mmRecs(name, M, Xb, Yb, 'set', ldy)]);
      if (!MTPP) recs.push({ name: 'hc', pipe: pipes.hcInit, bg: bg(pipes.hcInit, { 0: P.slot([dim, HC, 0, 0]), 1: X, 3: Qb.HRES, 4: STEP }), size: (T) => [Math.ceil(dim / 256), T, 1] });
      const mix = (goff, M, last = 0) => {
        const tt = (T) => (last ? 1 : T);
        return [
          { name: 'hc', pipe: pipes.hcNorm, bg: bg(pipes.hcNorm, { 0: P.slot([dim, HC, f2u(cfg.rmsEps), goff, last, 0, 0, 0]), 1: Qb.HRES, 2: SP, 3: Qb.XN, 4: STEP }), size: (T) => [HC, tt(T), 1] },
          ...lin('hc', M.down, Qb.XN, Qb.LOI, hcDim, LDL, decode || !!last),
          { name: 'hc', pipe: pipes.hcLo, bg: bg(pipes.hcLo, { 0: P.slot([HR, LDL, HC, 0]), 1: Qb.LOI, 3: Qb.LOS, 4: STEP }), size: (T) => [Math.ceil(HR / 256), tt(T), 1] },
          ...lin('hc', M.up, Qb.LOS, Qb.GATE, HR, hcDim, decode || !!last),
          { name: 'hc', pipe: pipes.hcMix, bg: bg(pipes.hcMix, { 0: P.slot([dim, HC, 0, 0]), 1: Qb.XN, 2: Qb.GATE, 3: XB, 4: STEP }), size: (T) => [Math.ceil(dim / 256), tt(T), 1] },
        ];
      };
      const combine = (has2) => ({
        name: 'hc', pipe: pipes.hcCombine, size: (T) => [Math.ceil(dim / 256), T, 1],
        bg: bg(pipes.hcCombine, { 0: P.slot([dim, HC, HR, LDL, has2, 0, 0, 0]), 1: Qb.HRES, 2: Qb.OUT, 3: Qb.LOI, 4: STEP, 5: Qb.OUT2, 6: Qb.SG }),
      });
      const experts = (mode, M, Xb, Yb, n, l) => M.chunks.map((c, i) => {
        const p = pipes[moeKey(c.kind, mode, mvCfg, !!XO)], e = { 0: P.slot([n, c.cols, c.soff, c.row0 / n, c.rows / n, K8, i === 0 ? 1 : 0, XO ? XO.mapOff(l) : 0]), 1: c.buf, 2: Xb, 3: Yb, 4: STEP, 5: Qb.SEL };
        if (mode === 'down') e[6] = Qb.WTS;
        if (XO) e[7] = XO.MAP;
        return { name: 'moe', pipe: p, bg: bg(p, e), size: (T) => [Math.ceil((mode === 'down' ? n : K8 * n) / rpw), T, 1] };
      });
      const pGrp = decode ? null : P.slot([MOE.nExpert, K8, 0, 0]), pComb = decode ? null : P.slot([dim, K8, 0, 0]);
      const grouped = (mode, M, Xb, Yb, n, l) => M.chunks.map((c) => {
        const p = pipes[moeGKey(c.kind, mode, !!XO)];
        return { name: 'moe', pipe: p, size: () => [Math.ceil(n / (MG.wg / MG.tpr)), c.rows / n, 1],
          bg: bg(p, { 0: P.slot([n, c.cols, c.soff, c.row0 / n, c.rows / n, K8, MOE.nExpert + 1, XO ? XO.invOff(l) : 0]), 1: c.buf, 2: Xb, 3: Yb, 5: Qb.GRP, ...(XO ? { 6: XO.MAP } : {}) }) };
      });
      const layer = (L, l) => {
        if (L.pk) {
          if (PLT?.chunks) {
            recs.push({ name: 'ple', pipe: pipes.pleGather, size: (T) => [1, T, 1],
              bg: bg(pipes.pleGather, PLT.entries(TOK, Qb.PE, STEP)) });
          }
          recs.push(...lin('ple', L.pk, Qb.PE, Qb.PK, dim, hcDim), ...lin('ple', L.pv, Qb.PE, Qb.PV, dim, dim));
          recs.push({ name: 'ple', pipe: pipes.pleGate, size: (T) => [HC, T, 1],
            bg: bg(pipes.pleGate, { 0: P.slot([dim, HC, f2u(cfg.rmsEps), qp.nk, qp.nq, qp.nc, 0, 0]), 1: Qb.PK, 2: Qb.HRES, 3: Qb.PV, 4: STEP, 5: SP, 6: Qb.PG, 7: Qb.PN }) });
          recs.push({ name: 'ple', pipe: pipes.pleConv, size: () => [Math.ceil(hcDim / 256), 1, 1],
            bg: bg(pipes.pleConv, { 0: P.slot([hcDim, qp.cw, pleSt, slotWords + pleSt, pleWords, 0, 0, 0]), 1: Qb.HRES, 2: SP, 3: STATE, 4: STEP,
              5: { buffer: CKB, offset: pleCk * 4, size: nSlots * pleWords * 4 }, 6: Qb.PG, 7: Qb.PN }) });
        }
        recs.push(...mix(L.qp.a, L.hcA));
        const rows = L.type === 1 ? inprojRows : qkvRows, ocols = L.type === 1 ? inner : qdim;
        recs.push(...lin('qkv', L.qkv, XB, QKV, dim, rows));
        if (L.type === 1) recs.push(...dnRecs(L));
        else {
          if (L.ixk) recs.push(...QX.recs(L, lin));
          recs.push({
            name: 'rope', pipe: pipes.rope,
            bg: bg(pipes.rope, { 0: pRope, 1: QKV, 2: { buffer: NORM, offset: normAt(l, 2), size: HD * 4 }, 3: { buffer: NORM, offset: normAt(l, 3), size: HD * 4 }, 4: ROPE, 5: Q, 6: KC[L.kvl], 7: VC[L.kvl], 8: STEP }),
            size: (T) => [nHeads + 2 * nKvHeads, T, 1],
          });
          const ae = { 0: pAttn, 1: STEP, 2: Q, 3: KC[L.kvl], 4: VC[L.kvl], 5: ATT, ...(decode ? { 6: PART } : {}) }, ap = VER ? pipes.attnMq : decode ? pipes.attn : pipes.attnp;
          // verify: per token the key split of a decode step at its position (attnDecode mq); the widest is the last token's
          const asz = VER ? (T) => [nHeads / AG, splitsAt(stepPos0 + T - 1), T] : decode ? (T, ns) => [nHeads / AG, ns, 1] : (T) => [nHeads, Math.ceil(T / 16), 1];
          const att = [{ name: 'attn', pipe: ap, bg: bg(ap, ae), entries: ae, size: asz }];
          recs.push(...(L.ixk ? QX.attn(att, decode, pAttnW, VER) : att));
          if (VER) recs.push({ name: 'attn', pipe: pipes.combineMq, bg: bg(pipes.combineMq, { 0: pAttn, 1: STEP, 5: ATT, 6: PART }), size: (T) => [nHeads, T, 1] });
          else if (decode) recs.push({ name: 'attn', pipe: pipes.combine, bg: bg(pipes.combine, { 0: pAttn, 1: STEP, 5: ATT, 6: PART }), size: (T, ns) => (ns > 1 ? [nHeads, 1, 1] : null) });
          recs.push({ name: 'attn', pipe: pipes.gate, bg: bg(pipes.gate, { 0: pGate, 1: QKV, 3: ATT, 4: STEP }), size: (T) => [Math.ceil(qdim / 256), T, 1] });
        }
        recs.push(...lin('o', L.o, ATT, Qb.OUT, ocols, dim));
        recs.push(combine(0));
        recs.push(...mix(L.qp.f, L.hcF));
        recs.push(...lin('router', L.router, XB, Qb.RL, dim, MOE.nExpert));
        recs.push({ name: 'router', pipe: pipes.moeRoute, size: (T) => [T, 1, 1],
          bg: bg(pipes.moeRoute, { 0: P.slot([MOE.nExpert, K8, dim, L.qp.sg, l, 0, 0, 0]), 1: Qb.RL, 2: Qb.SEL, 3: Qb.WTS, 4: STEP, 5: XB, 6: SP, 7: Qb.SG, ...(ROUTED ? { 8: Qb.ROUTE } : {}) }) });
        if (XO && decode) {
          // expert offload: miss check / sync point; on a miss the check also enables router predictions for the next
          // layers from this layer's input (pre-gating: their likely experts are uploaded with this layer's misses)
          recs.push({ hook: 'check', l });
          for (let k = 1; k <= XO.predict && l + k < nLayers; k++) recs.push(...mvRecs('pred', layers[l + k].router, XB, XO.PRED, 'set', (k - 1) * MOE.nExpert).map((r) => ({ ...r, pred: true })));
        }
        if (decode) recs.push(...experts('gate', L.ge, XB, Qb.H8, MOE.ffExp, l), ...experts('up', L.ue, XB, Qb.H8, MOE.ffExp, l), ...experts('down', L.de, Qb.H8, Qb.OUT, dim, l));
        else {
          recs.push({ name: 'moe', pipe: pipes.moeGroup, size: () => [1, 1, 1], bg: bg(pipes.moeGroup, { 0: pGrp, 1: Qb.SEL, 2: Qb.GRP, 4: STEP }) });
          const g = [...grouped('gate', L.ge, XB, Qb.H8, MOE.ffExp, l), ...grouped('up', L.ue, XB, Qb.H8, MOE.ffExp, l), ...grouped('down', L.de, Qb.H8, Qb.D8, dim, l)];
          if (XO) recs.push({ hook: 'pre', l, round: g }); else recs.push(...g);
          recs.push({ name: 'moe', pipe: pipes.moeCombine, size: (T) => [Math.ceil(dim / 256), T, 1], bg: bg(pipes.moeCombine, { 0: pComb, 1: Qb.D8, 3: Qb.OUT, 4: STEP, 6: Qb.WTS }) });
        }
        if (decode && fusedSwiglu(L)) {
          const c = L.gate.chunks[0], p = pipes[VER ? mvtKey(c.kind, 'swiglu') : mvKey(c.kind, 'swiglu', mvCfg)];
          recs.push({ name: 'shexp', pipe: p, bg: bg(p, { 0: pm(c, 0, hid), 1: c.buf, 5: L.up.chunks[0].buf, 2: XB, 3: H, ...(VER ? { 4: STEP } : {}) }), size: () => nwg(Math.ceil(c.rows / rpw)) });
        } else {
          recs.push(...(decode ? mv('shexp', L.gate, XB, GU, 'set', 0, 2 * hid) : [...quant(XB, dim), ...mmRecs('shexp', L.gate, XB, GU, 'set', 2 * hid)]));
          recs.push(...(decode ? mv('shexp', L.up, XB, GU, 'set', hid, 2 * hid) : mmRecs('shexp', L.up, XB, GU, 'set', 2 * hid, hid)));
          recs.push({ name: 'shexp', pipe: pipes.swiglu, bg: bg(pipes.swiglu, { 0: pSwi, 1: GU, 3: H, 4: STEP }), size: (T) => [Math.ceil(hid / 256), T, 1] });
        }
        recs.push(...lin('shexp', L.down, H, Qb.OUT2, hid, dim));
        recs.push(combine(1));
      };
      if (MTPP) {
        // MTP rows: [rmsnorm(embedding) | rmsnorm(h)_s] per stream (MH: the trunk residuals of the positions before the
        // rows) -> eh_proj over T * hc rows (STEP2) -> the block's layer -> the nextn head of the last row
        recs.push(...embedRecs);
        recs.push({ name: 'mtp', pipe: pipes.mtpIn, size: (T) => [HC, T, 1],
          bg: bg(pipes.mtpIn, { 0: P.slot([dim, HC, f2u(cfg.rmsEps), mtpW.enorm, mtpW.hnorm, 0, 0, 0]), 1: X, 2: MTPB.MH, 3: SP, 4: MTPB.EH }) });
        recs.push(...quant(MTPB.EH, 2 * dim, STEP2), ...mmRecs('mtp', mtpW.eh, MTPB.EH, Qb.HRES, 'set', dim, 0, STEP2, (T) => T * HC));
        layer(mtpW.L, nLayers);
        recs.push(...ifOut([...mix(mtpW.hn, mtpW.head, 1), ...mvRecs('lm_head', out, XB, LOGITS, 'set')]));
      } else layers.forEach((L, l) => { if (l < nLayers) layer(L, l); });
      if (VER) {
        // every row: final hc mix -> lm_head (rows V8 apart) -> argmax (RES[t])
        recs.push(...mix(qp.head, hcHead, 0), ...mvtRecs('lm_head', out, XB, LOGITS, 'set', 0, V8));
        recs.push({ name: 'argmax', pipe: pipes.argmax1, bg: bg(pipes.argmax1, { 0: pArgR, 1: LOGITS, 2: AM }), size: (T, ns, want) => (want === 'argmax' ? [Math.ceil(V / 1024), T, 1] : null) });
        recs.push({ name: 'argmax', pipe: pipes.argmax2, bg: bg(pipes.argmax2, { 0: pArgR, 2: AM, 3: RES, 4: TOK }), size: (T, ns, want) => (want === 'argmax' ? [1, T, 1] : null) });
        return recs;
      }
      // the final hc mixer of the last token (no output_norm) + lm_head + optional argmax
      if (!MTPP) recs.push(...ifOut([...mix(qp.head, hcHead, 1), ...mvRecs('lm_head', out, XB, LOGITS, 'set')]));
      recs.push(...argmaxRecs());
      return recs;
    }
    const progDecode = (Q4X ? programQ4 : program)(true), progPrefill = (Q4X ? programQ4 : program)(false);
    const progVerify = MTPON ? programQ4(true, 'verify') : null, progMtp = MTPON ? programQ4(false, 'mtp') : null;
    P.flush();
    if (XO) await XO.prepare(progDecode, progPrefill, compile);
    await queue.onSubmittedWorkDone();
    const verr = await device.popErrorScope(), oom = await device.popErrorScope(); // LIFO
    if (verr) throw new Error(`WebGPU validation error during setup: ${verr.message}`);
    if (oom) { const e = new RangeError(`WebGPU out of memory: ${oom.message}`); e.code = 'memory'; throw e; }

    // ------------------------------------------------------------ forward
    const logitsArr = new Float32Array(V);
    let lastArgmax = -1, lastRoute = null, mb = null; // mb: multi-step greedy decode (stepBatch)
    const hasTs = features.includes('timestamp-query');
    let prof = null; // per-kernel GPU ms accumulated while profiling
    const nq = Math.max(progDecode.length, progPrefill.length + (progMtp?.length ?? 0), progVerify?.length ?? 0);
    const qset = hasTs ? device.createQuerySet({ type: 'timestamp', count: 2 * nq }) : null;
    const QRES = hasTs ? buf(16 * nq, B.QUERY_RESOLVE | B.COPY_SRC, 'ts') : null;
    const QRB = hasTs ? buf(16 * nq, B.MAP_READ | B.COPY_DST, 'ts-rb') : null;
    const counters = { forwards: 0, encodeMs: 0, waitMs: 0, speculated: 0, specHits: 0 };
    if (XO) { counters.offload = XO.stats; XO.info.residentBytes = weightBytes + kvBytes + actBytes + checkpointBytes + qsaBytes; }
    const resRB = [RESRB, buf(16, B.MAP_READ | B.COPY_DST, 'res-rb2')];
    const IDS = buf(4 * MAXSTEPS, B.COPY_SRC | B.COPY_DST, 'ids'), IDSRB = buf(4 * MAXSTEPS, B.MAP_READ | B.COPY_DST, 'ids-rb');
    let rbi = 0;

    /**
     * Encode + submit one forward of T tokens at pos0 (tokens: ids to upload, or null = TOK[0] as left
     * by the previous step's argmax kernel). Returns a promise of the read-back result.
     */
    // kind: null (decode / prefill by T) | 'verify' (all-row logits / argmax) | 'mtp' (the draft block over T rows, h from
    // the ring); catchUp (MTP on): after a trunk forward, the MTP rows of its tokens in the same submission
    // ids (multi-step greedy, stepBatch): { k, n } = step k of n: its argmax id goes to IDS[k]; the last step reads IDS back
    function submit(T, pos0, tokens, want, snaps = [], kind = null, catchUp = false, ids = null) {
      if (lost) throw new Error(`WebGPU device lost: ${lost.message || lost.reason}`);
      if (T > tmax) throw new Error(`batch of ${T} > ${tmax}`);
      if (pos0 + T > ctx) throw new Error(`position ${pos0 + T} > ctx ${ctx}`);
      const te = now();
      if (tokens) {
        queue.writeBuffer(TOK, 0, Uint32Array.from(tokens)); // image tokens (negative ids) wrap to ids the embedding kernel skips
        tokens.forEach((id, t) => { if (id < 0) queue.writeBuffer(X, t * dim * 4, api.imageRow(id)); });
      }
      const decode = T === 1;
      // decode: split the keys into chunks of 64..ACH keys (one workgroup per head group and chunk)
      const nk = pos0 + 1, splits = Math.max(1, Math.min(maxSplit, Math.ceil(nk / 64)));
      const chunk = decode ? alignUp(Math.ceil(nk / splits), 64) : 0x40000000;
      const ns = decode ? Math.ceil(nk / chunk) : 1;
      const sn = [0, 1, 2].map((k) => snaps[k] ?? { pos: 0, slot: 0 });
      queue.writeBuffer(STEP, 0, Uint32Array.of(pos0, T, ns, chunk, snaps.length, ...sn.map((x) => x.pos - pos0), ...sn.map((x) => x.slot), 0));
      QX?.step(pos0, T);
      stepPos0 = pos0;
      if (XO) { counters.forwards++; return XO.run(T, ns, want); }
      const enc = device.createCommandEncoder();
      const timed = !!prof;
      const names = [];
      const run = (prog, w) => {
        let pass = timed ? null : enc.beginComputePass();
        for (const r of prog) {
          const size = r.size(T, ns, w);
          if (!size) continue;
          if (timed) {
            const i = names.length;
            pass = enc.beginComputePass({ timestampWrites: { querySet: qset, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
            names.push(r.name);
          }
          const x = r.pick ? r.pick(T) : r;
          pass.setPipeline(x.pipe);
          pass.setBindGroup(0, x.bg);
          pass.dispatchWorkgroups(size[0], size[1], size[2]);
          if (timed) pass.end();
        }
        if (!timed) pass.end();
      };
      const rowB = hcDim * 4, slot = (p) => (((p % 16) + 16) % 16) * rowB;
      // MTP rows read the trunk residual of the position before each: from the ring (drafts) or this forward's rows (catch-up)
      const mtpRun = (w) => {
        queue.writeBuffer(STEP2, 0, Uint32Array.of(pos0, T * HC, 1, 0x40000000, 0, 0, 0, 0, 0, 0, 0, 0));
        run(progMtp, w);
      };
      if (kind === 'mtp') {
        for (let t = 0; t < T; t++) enc.copyBufferToBuffer(MTPB.RING, slot(pos0 + t - 1), MTPB.MH, t * rowB, rowB);
        mtpRun(want);
      } else {
        run(kind === 'verify' ? progVerify : decode ? progDecode : progPrefill, want);
        if (MTPON) {
          if (catchUp) {
            enc.copyBufferToBuffer(MTPB.RING, slot(pos0 - 1), MTPB.MH, 0, rowB);
            if (T > 1) enc.copyBufferToBuffer(q4b.HRES, 0, MTPB.MH, rowB, (T - 1) * rowB);
          }
          for (let t = Math.max(0, T - 16); t < T; t++) enc.copyBufferToBuffer(q4b.HRES, t * rowB, MTPB.RING, slot(pos0 + t), rowB);
          if (catchUp) mtpRun('none');
        }
      }
      if (timed) {
        enc.resolveQuerySet(qset, 0, 2 * names.length, QRES, 0);
        enc.copyBufferToBuffer(QRES, 0, QRB, 0, 16 * names.length);
      }
      const rows = kind === 'verify' ? T : 1, lb = rows * alignUp(V, 8) * 4;
      const rb = want === 'logits' ? LOGRB : want === 'argmax' && !ids ? resRB[rbi++ & 1] : null;
      if (rb) enc.copyBufferToBuffer(want === 'logits' ? LOGITS : RES, 0, rb, 0, want === 'logits' ? lb : 16);
      const idsLast = ids && ids.k === ids.n - 1;
      if (ids) enc.copyBufferToBuffer(RES, 0, IDS, 4 * ids.k, 4);
      if (idsLast) enc.copyBufferToBuffer(IDS, 0, IDSRB, 0, alignUp(4 * ids.n, 8));
      const routeN = ROUTED ? nLayers * T * K8 : 0;
      if (routeN) enc.copyBufferToBuffer(q4b.ROUTE, 0, q4b.ROUTERB, 0, routeN * 4);
      queue.submit([enc.finish()]);
      counters.encodeMs += now() - te;
      counters.forwards++;
      return (async () => {
        if (rb) await mapAsync(rb, GPUMapMode.READ);
        if (idsLast) {
          await mapAsync(IDSRB, GPUMapMode.READ);
          const v = new Uint32Array(IDSRB.getMappedRange(0, alignUp(4 * ids.n, 8)).slice(0, 4 * ids.n));
          IDSRB.unmap();
          return v;
        }
        if (ids) return null; // a step of the batch before the last: nothing to read
        if (routeN) {
          await mapAsync(q4b.ROUTERB, GPUMapMode.READ);
          lastRoute = new Uint32Array(q4b.ROUTERB.getMappedRange(0, routeN * 4).slice(0));
          q4b.ROUTERB.unmap();
        }
        let res;
        if (want === 'logits') {
          if (kind === 'verify') res = Array.from({ length: rows }, (_, t) => new Float32Array(rb.getMappedRange(t * alignUp(V, 8) * 4, V * 4).slice(0)));
          else logitsArr.set(new Float32Array(rb.getMappedRange(0, V * 4)));
        } else if (want === 'argmax') res = kind === 'verify' ? Array.from(new Uint32Array(rb.getMappedRange(), 0, rows)) : new Uint32Array(rb.getMappedRange())[0];
        rb?.unmap();
        if (timed) {
          await mapAsync(QRB, GPUMapMode.READ);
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
    let stepPos0 = 0; // pos0 of the step being encoded (verification: per-token key splits)
    function splitsAt(p) { const nk = p + 1, s = Math.max(1, Math.min(maxSplit, Math.ceil(nk / 64))); return Math.ceil(nk / alignUp(Math.ceil(nk / s), 64)); }
    const speculate = (pos) => { spec = pos < ctx ? { pos, result: submit(1, pos, null, 'argmax') } : null; if (spec) counters.speculated++; };
    // Multi-step greedy decode (STEPS > 1): a greedy forward runs STEPS forwards, each fed the previous one's on-device
    // argmax, and reads their ids back once (mb = { pos0, n, ids, a: ids handed out }); the following forwards that ask
    // for exactly those (token, pos) are served from it. A batch dropped early (a stop, sampling, a new prompt) left
    // n - a forwards past the last accepted one: K / V there are overwritten before they're read, but the double-buffered
    // recurrent state (Qwen3.5) is clobbered from the second one on - so the state at the batch start is saved to a
    // spare checkpoint slot first, and restored + the accepted tokens re-run (decode kernels: the same state as token by
    // token) when that happens.
    async function drop() {
      if (mb) {
        const b = mb;
        mb = null;
        if (MSX && b.n - b.a >= 2) {
          await copyState(msSlot, b.pos0, false);
          let r = null;
          for (let i = 0; i < b.a; i++) r = submit(1, b.pos0 + i, [i ? b.ids[i - 1] : b.token], 'none');
          await r;
        }
      }
      if (!spec) return;
      const s = spec;
      spec = null;
      await s.result.catch(() => {});
    }
    async function stepBatch(token, pos0) {
      if (mb && mb.pos0 + mb.a === pos0 && mb.a < mb.n && token === mb.ids[mb.a - 1]) { lastArgmax = mb.ids[mb.a++]; counters.specHits++; return; }
      await drop();
      const tw = now(), n = Math.min(STEPS, ctx - pos0);
      if (MSX) await copyState(msSlot, pos0, true);
      let r;
      for (let k = 0; k < n; k++) r = submit(1, pos0 + k, k ? null : [token], 'argmax', [], null, false, { k, n });
      const ids = await r;
      mb = { pos0, n, ids, token, a: 1 };
      lastArgmax = ids[0];
      counters.waitMs += now() - tw;
    }
    async function step(tokens, pos0, want, snaps, kind = null, catchUp = false) {
      // (masked argmax: the next step's mask depends on this step's token, so no multi-step batch or speculative step)
      if (STEPS > 1 && want === 'argmax' && tokens.length === 1 && !snaps?.length && !kind && !prof && !argMaskOn) return stepBatch(tokens[0], pos0);
      const tw = now();
      let r;
      if (spec && want === 'argmax' && tokens.length === 1 && spec.pos === pos0 && tokens[0] === lastArgmax && !snaps?.length && !kind && !argMaskOn) {
        r = spec.result;
        spec = null;
        counters.specHits++;
      } else {
        await drop();
        if (PLE && !PLT?.chunks && kind !== 'mtp') await pleWrite(tokens, pos0);
        r = submit(tokens.length, pos0, tokens, want, snaps, kind, catchUp);
      }
      if (kind) { const v = await r; counters.waitMs += now() - tw; return v; }
      // no speculation while profiling: two in-flight timed submits would share the query buffers; nor with PLE
      // n-gram embeddings read by the CPU (the next token's rows are fetched from the file; not with gpu.pleTable)
      if (want === 'argmax' && !prof && (!PLE || PLT?.chunks) && !XO && !argMaskOn) speculate(pos0 + tokens.length);
      const v = await r;
      if (want === 'argmax') lastArgmax = v;
      counters.waitMs += now() - tw;
    }
    // PLE (Qwen4): the per-layer n-gram embedding rows of each token (16 hashed rows of 128 values) are read from the
    // model file (the 11 GB IQ4_NL table is not uploaded) and written to PE before the forward (src/js/ple.js)
    const pleReader = PLE ? (await import('./ple.js')).createPleReader(src, header, cfg, ctx) : null;
    async function pleWrite(tokens, pos0) {
      const tp = now();
      queue.writeBuffer(q4b.PE, 0, await pleReader.embed(tokens, pos0));
      counters.pleMs = (counters.pleMs ?? 0) + now() - tp;
    }

    const info = {
      backend: 'webgpu', adapter: adapterInfo(adapter), deviceFeatures: [...device.features].sort(),
      kernels: {
        weights: [...kindsUsed].map((k) => WG.KIND_NAMES[k]),
        matvec: `f32 dequant, ${mvCfg.wg} threads, ${mvCfg.tpr} per row, workgroup-memory reduction`,
        matmul: mmCfg.i8 ? `int8 activations x int8 weight codes, dot4I8Packed, ${mmCfg.bm}x${mmCfg.bn}x32 tiles, f32 block scales`
          : `dequant to ${mmCfg.f16 ? 'f16' : 'f32'} tiles of ${mmCfg.bm}x${mmCfg.bn}x${mmCfg.bk} in workgroup memory, f32 accumulation`,
        wgsl: { packed4x8Dot: hasDot4 },
        kv: 'f16 (packed)', attention: `decode: ${AG} q heads per workgroup, split-K over up to ${maxSplit} chunks of <= ${ACH} keys; prefill: 16-query tiles, online softmax`,
        greedy: STEPS > 1 ? `on-device argmax, ${STEPS} steps per readback` : 'on-device argmax, speculative next step',
      },
      ctx, batch: tmax, weightBytes, kvBytes, qsaBytes, stateBytes, stateSlots: nSlots - (SS ? MSX : 0), checkpointBytes, activationBytes: actBytes, maxBindingBytes: maxChunk,
      // readbacks: the device poked while a map is pending (mapPoller: browsers that poll the device on a timer)
      mapPoll: { enabled: poll.enabled, probeMs: poll.probeMs == null ? null : +poll.probeMs.toFixed(1), pokedMs: poll.pokedMs == null ? null : +poll.pokedMs.toFixed(1) },
      chunks: mats.reduce((a, M) => a + M.chunks.length, 0), bytesRead: up.bytesRead, timings, tuning,
      // expert offload: the live cache state (slots, hit rate, uploads) or, with a budget the model fits, { active: false }
      offload: XO ? XO.info : OFFM ? { active: false, budgetBytes, expertBytes: offPlan?.expertBytes } : null, gpuMemory: gpuMem,
      memoryBudget: { bytes: budgetBytes === 'auto' ? null : budgetBytes ?? null, known: !!budgetKnown }, // sessions (engine.js): GPU room for parked conversations
      pleTable: PLT?.info, // gpu.pleTable (Qwen4): { mode, on, bytes, chunks?, reason } (webgpu-ple.js pleTableDecision)
    };
    if (SS) info.kernels.deltanet = 'conv + SiLU (thread per channel), L2 norm, delta rule (workgroup per head x 32 state rows, state in registers, tokens in order), gated RMSNorm; 2 state slots';
    if (QSA) {
      info.qsa = { topK: QSA.topK, ratio: QSA.ratio, heads: QSA.heads, keyLen: QSA.keyLen };
      info.kernels.qsa = `indexer: f16 raw keys + pooled keys per ${QSA.ratio} cells, scores + radix top-${QSA.topK / QSA.ratio} blocks -> cell masks (past ${QSA.topK} keys)`;
    }
    timings.totalMs = now() - t0;
    // Recurrent-state checkpoints (engine.js): copies of the state slot of position `pos` in GPU buffers.
    // A pending speculative step is dropped first (its result was computed from the state being replaced).
    const copyState = async (slot, pos, save) => {
      if (slot >= nSlots) throw new RangeError(`state slot ${slot} >= ${nSlots}`);
      await drop();
      const enc = device.createCommandEncoder();
      for (const L of layers) {
        if (L.type !== 1) continue;
        const live = (pos & 1) * stateBytes + L.st.conv * 4, ck = (L.ck + slot * layerWords) * 4;
        if (save) enc.copyBufferToBuffer(STATE, live, CKB, ck, layerWords * 4);
        else enc.copyBufferToBuffer(CKB, ck, STATE, live, layerWords * 4);
      }
      if (PLE) {
        const live = (pos & 1) * stateBytes + pleSt * 4, ck = (pleCk + slot * pleWords) * 4;
        if (save) enc.copyBufferToBuffer(STATE, live, CKB, ck, pleWords * 4);
        else enc.copyBufferToBuffer(CKB, ck, STATE, live, pleWords * 4);
      }
      queue.submit([enc.finish()]);
    };
    // sessions (src/js/sessions.js gpuSessionStore): the per-position state copied out / back when conversations switch
    const makeSessionStore = (mod) => mod.gpuSessionStore({ device, queue, mapAsync, drop, KC, VC, nAttn, nKvHeads, HD, ctx, QX, PLT, MTPB, SS, layers, STATE, CKB,
      stateBytes, layerWords, PLE, pleSt, pleWords, pleCk, pleReader, resetArgmax: () => { lastArgmax = -1; } });
    const stateApi = SS ? {
      saveState: (slot, pos) => copyState(slot, pos, true),
      loadState: (slot, pos) => copyState(slot, pos, false),
      snapshots: true,
    } : {};
    const api = {
      info,
      ...stateApi,
      makeSessionStore,
      // M-RoPE rows of slots [from, ...) (images; engine.js) and the vision encoder (src/js/webgpu-vision.js)
      writeRope: (from, rows) => queue.writeBuffer(ROPE, from * RD * 4, rows),
      async loadVision(vsrc, vheader, opts) {
        await drop();
        const { createGpuVision } = await import('./webgpu-vision.js');
        return createGpuVision({ device, queue }, vsrc, vheader, opts);
      },
      forward: (token, pos, want = 'logits') => step([token], pos, want),
      // MTP speculative decoding (engine.js finishEngine): draft rows -> the draft token (argmax) or the last row's logits;
      // verify -> every row's argmax / logits with a state snapshot after the first token; rollback -> to that snapshot
      ...(MTPON ? {
        mtpDraft: (tokens, pos0, want = 'logits') => step(tokens, pos0, want, [], 'mtp').then((v) => (want === 'logits' ? logitsArr : v)),
        verify: (tokens, pos0, want = 'logits') => step(tokens, pos0, want, [{ pos: pos0 + 1, slot: mtpSlot }], 'verify'),
        rollback: (pos) => copyState(mtpSlot, pos, false),
        specMax: 1,
      } : {}),
      // snaps: [{pos, slot}] recurrent-state checkpoints taken by the conv / delta-rule kernels when they pass pos
      async prefill(tokens, pos0 = 0, sig, want = 'logits', snaps = []) {
        for (const x of snaps) if (x.pos === pos0) await copyState(x.slot, pos0, true);
        for (let i = 0; i < tokens.length; i += tmax) {
          if (sig?.aborted) return i;
          const part = tokens.slice(i, i + tmax), last = i + tmax >= tokens.length;
          const due = snaps.filter((x) => x.pos > pos0 + i && x.pos <= pos0 + i + part.length);
          await step(part, pos0 + i, last ? want : 'none', due, null, MTPON && !part.some((t) => t < 0));
        }
        return tokens.length;
      },
      logits: () => logitsArr,
      argmax: () => lastArgmax,
      /** gpu.trace (MoE): expert ids of the last forward, [layer][token][k] (Uint32Array) */
      routing: () => lastRoute,
      argmaxOnDevice: true,
      /** Resolves when the work queued so far has run (timing a step that read nothing back). */
      sync: () => queue.onSubmittedWorkDone(),
      /**
       * Constrained greedy decoding: until changed, 'argmax' forwards pick among the tokens whose bit is set in `words`
       * (Uint32Array over the V logits; null = all). Uploaded only when it's another array (callers cache one per grammar
       * state). A pending speculative / multi-step result, computed without it, is dropped by the next step.
       */
      setArgmaxMask(words) {
        if (words && words !== argMaskWords) queue.writeBuffer(MASK, 0, words);
        argMaskWords = words ?? argMaskWords;
        argMaskOn = !!words;
      },
      counters,
      /** Per-kernel GPU time (ms, timestamp queries) of the forwards run inside fn(); null without timestamp-query. */
      async profile(fn) {
        if (!hasTs || XO) return null;
        await drop();
        prof = {};
        try { await fn(); await drop(); return prof; } finally { prof = null; }
      },
      async close() {
        await drop().catch(() => {});
        XO?.destroy();
        try { device.destroy(); } catch { /* ignore */ }
        if (PLE) await src.close();
      },
      ownsSource: !!PLE, // PLE rows are read from the model file while generating: the backend closes the source
    };
    return api;

    // ------------------------------------------------------------ weight upload
    async function uploadWeights(extra = 0) {
      const pieces = [];
      let total = extra;
      for (const M of mats) {
        for (const pt of M.parts) {
          const rb = ggufRowBytes(pt.t.type, M.cols), maxRows = Math.max(8, Math.floor(STAGE / rb / 8) * 8);
          for (let r = 0; r < pt.rows;) {
            const mrow = pt.row0 + r, c = M.chunks.find((x) => mrow >= x.row0 && mrow < x.row0 + x.rows);
            const n = Math.min(pt.rows - r, c.row0 + c.rows - mrow, maxRows);
            pieces.push({ off: pt.t.offset + r * rb, len: n * rb, kind: pt.kind, type: pt.t.type, chunk: c, crow: mrow - c.row0, rows: n, cols: M.cols });
            r += n;
          }
        }
      }
      const late = []; // F16 vectors: converted on the CPU after the upload
      const f32 = (name, off, n, dst = NORM) => {
        const t = tensor(name);
        if (t.type === GGML_TYPE.F16 && t.nelements === n) { late.push({ t, off, n, dst }); return; }
        if (t.type !== GGML_TYPE.F32 || t.nelements !== n) throw new Error(`${name}: expected F32[${n}], got ${t.typeName}[${t.nelements}]`);
        pieces.push({ off: t.offset, len: n * 4, dst, dstOff: off });
      };
      for (let l = 0; l < layers.length; l++) {
        const b = `blk.${l}.`, L = layers[l];
        if (!Q4X) {
          f32(b + 'attn_norm.weight', normAt(l, 0), dim);
          f32(b + (cfg.arch === 'qwen35' ? 'post_attention_norm.weight' : 'ffn_norm.weight'), normAt(l, 1), dim);
        }
        if (L.type === 1) {
          f32(b + 'ssm_conv1d.weight', L.sp.cw * 4, 4 * SS.convDim, SP); f32(b + 'ssm_a', L.sp.ao * 4, SS.nV, SP);
          f32(b + 'ssm_dt.bias', L.sp.dto * 4, SS.nV, SP); f32(b + 'ssm_norm.weight', L.sp.no * 4, SS.headV, SP);
        } else { f32(b + 'attn_q_norm.weight', normAt(l, 2), HD); f32(b + 'attn_k_norm.weight', normAt(l, 3), HD); }
        if (L.ixn) { f32(b + 'indexer.q_norm.weight', L.ixn.q * 4, QSA.keyLen, SP); f32(b + 'indexer.k_norm.weight', L.ixn.k * 4, QSA.keyLen, SP); }
        if (Q4X) {
          f32(b + 'hc_attn_norm.weight', L.qp.a * 4, hcDim, SP); f32(b + 'hc_ffn_norm.weight', L.qp.f * 4, hcDim, SP);
          f32(b + 'ffn_gate_inp_shexp.weight', L.qp.sg * 4, dim, SP);
          if (PLE && l === PLE.layer) {
            f32(b + 'ple_norm_key.weight', qp.nk * 4, hcDim, SP); f32(b + 'ple_norm_query.weight', qp.nq * 4, hcDim, SP);
            f32(b + 'ple_norm_conv.weight', qp.nc * 4, hcDim, SP); f32(b + 'ple_conv1d.weight', qp.cw * 4, hcDim * PLE.conv, SP);
          }
        }
      }
      if (Q4X) f32('output_hc_norm.weight', qp.head * 4, hcDim, SP);
      else f32('output_norm.weight', outNormAt, dim);
      if (mtpW) {
        const b = `blk.${nLayers}.nextn.`;
        f32(b + 'hc_head_norm.weight', mtpW.hn * 4, hcDim, SP); f32(b + 'enorm.weight', mtpW.enorm * 4, dim, SP); f32(b + 'hnorm.weight', mtpW.hnorm * 4, hcDim, SP);
      }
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
          if (!mapped[slot]) { await mapAsync(up, GPUMapMode.WRITE); mapped[slot] = true; }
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
            if (RAW_KINDS.has(kind)) { enc.copyBufferToBuffer(up, at, c.buf, pc.crow * ns * rawBlockBytes(kind), pc.len); continue; }
            if (kind === WG.KIND_F32 && pc.type === GGML_TYPE.F32) { enc.copyBufferToBuffer(up, at, c.buf, pc.crow * pc.cols * 4, pc.len); continue; }
            if (!staged) { enc.copyBufferToBuffer(up, 0, staging[slot], 0, len4); staged = true; }
            const [blocks, dq, ds] = kind === KIND.Q8_0 ? [pc.rows * nb, (pc.crow * pc.cols) / 4, c.soff + (pc.crow * nb) / 2]
              : kind === KIND.Q4_0 || kind === KIND.IQ4_NL ? [pc.rows * nb, (pc.crow * pc.cols) / 8, c.soff + (pc.crow * nb) / 2]
                : kind === KIND.Q4_1 ? [pc.rows * nb, (pc.crow * pc.cols) / 8, c.soff + pc.crow * nb]
                  : kind === KIND.IQ4_XS ? [pc.rows * ns, pc.crow * ns * 36, c.soff]
                    : kind === KIND.Q2_K ? [pc.rows * ns, pc.crow * ns * 20, c.soff + pc.crow * ns]
                      : kind === KIND.Q3_K ? [pc.rows * ns, pc.crow * ns * 28, c.soff + (pc.crow * ns) / 2]
                    : kind === WG.KIND_F32 ? [pc.rows * pc.cols, pc.crow * pc.cols, c.soff]
                      : [pc.rows * ns, pc.crow * ns * 52, c.soff + (pc.crow * ns) / 2];
            const w = WG.repackWords(kind, blocks), o = SLOT * (ring++ % 1024);
            queue.writeBuffer(LPB, o, Uint32Array.of(w.nq, w.ns, at, dq, ds, pc.type === GGML_TYPE.BF16 ? 2 : 1, 0, 0));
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
          await mapAsync(up, GPUMapMode.WRITE);
          mapped[slot] = true;
        })().catch((e) => { failed ??= e; }).finally(() => release(slot));
        inflight.add(job);
        job.finally(() => inflight.delete(job));
      }
      await Promise.all([...inflight]);
      await queue.onSubmittedWorkDone();
      for (const b of [...UP, ...staging, LPB]) b.destroy();
      if (failed) throw failed;
      for (const { t, off, n, dst } of late) {
        const raw = new Uint8Array(n * 2);
        await src.readInto(t.offset, raw);
        const f = new Float32Array(n);
        for (let i = 0; i < n; i++) f[i] = f16ToF32(raw[2 * i] | (raw[2 * i + 1] << 8));
        queue.writeBuffer(dst, off, f);
      }
      return { bytesRead: loaded, timings: tm, total };
    }
    function nwgL(n) { return n <= 65535 ? [n, 1, 1] : [65535, Math.ceil(n / 65535), 1]; }

    // ------------------------------------------------------------ autotune
    // Times candidate decode-matvec (threads per row, workgroup size) and prefill-matmul (tile shape,
    // f16 tiles when 'shader-f16' exists) configs on a real gate and down matrix (mid layer: the
    // file's dominant quant kinds), checks each against the default config's output, keeps the
    // fastest. The choice is cached (localStorage, or IndexedDB in a Worker) per adapter, features, weight kinds and shape.
    async function autotune() {
      const fixedMv = mvOpt.wg != null || mvOpt.tpr != null, fixedMm = ['bm', 'bn', 'bk', 'f16'].some((k) => mmOpt[k] != null);
      if (tune === false || (fixedMv && fixedMm)) return null;
      const ai = adapter.info ?? {};
      const key = `llm-wasm:gputune:v3:${[ai.vendor, ai.architecture, ai.device, ai.description].join('/')}:${features.join(',')}:${[...kindsUsed].sort()}:${dim}x${hid}${Q4X ? ':qwen4exp' : ''}`;
      const okMv = (c) => c && Number.isInteger(c.wg) && Number.isInteger(c.tpr) && c.wg <= DL.maxComputeInvocationsPerWorkgroup && c.wg % c.tpr === 0 && (c.tpr & (c.tpr - 1)) === 0;
      const okMm = (c) => c && [16, 32, 64, 128].includes(c.bm) && [16, 32, 64, 128].includes(c.bn) && [16, 32, 64].includes(c.bk) && (!c.f16 || features.includes('shader-f16'))
        && (!c.i8 || hasDot4) && !(c.i8 && c.f16) && wgMem(c) <= DL.maxComputeWorkgroupStorageSize;
      if (tune === 'cache') {
        const c = await readStore(key);
        if (c && okMv(c.matvec) && okMm(c.matmul)) {
          if (!fixedMv) mvCfg = c.matvec;
          if (!fixedMm) mmCfg = c.matmul;
          await Promise.all([mvPipes(mvCfg), mmPipes(mmCfg)]);
          return { cached: true, matvec: mvCfg, matmul: mmCfg, date: c.date };
        }
      }
      onProgress({ phase: 'tune', loaded: 0, total: 2 });
      const L = layers[nLayers >> 1], test = Q4X ? [L.qkv.chunks[0], L.o.chunks[0]] : [L.gate.chunks[0], L.down.chunks[0]];
      const xin = Q4X ? [XB, ATT] : [XB, H]; // inputs of the two test matrices
      const kinds = new Set(test.map((c) => c.kind));
      const T = Math.min(tmax, 128), ymax = T * Math.max(hid, dim, ...test.map((c) => c.rows)); // the matmul tile is tuned for 128-token batches
      // matvec reps per measurement: ~128 MB of weights (timestamps are quantized to ~0.1 ms)
      const mvReps = Math.max(4, Math.min(32, Math.round((128 * MiB) / (test[0].size + test[1].size))));
      let seed = 0x2545f491;
      const rnd = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return (seed >>> 0) / 2 ** 32 - 0.5; };
      queue.writeBuffer(XB, 0, Float32Array.from({ length: T * dim }, rnd));
      queue.writeBuffer(xin[1], 0, Float32Array.from({ length: T * test[1].cols }, rnd));
      queue.writeBuffer(STEP, 0, Uint32Array.of(0, T, 1, 0));
      const YT = buf(ymax * 4, B.STORAGE | B.COPY_SRC, 'tune-y'), RBT = buf(ymax * 4, B.MAP_READ | B.COPY_DST, 'tune-rb');
      const PT = mkParams(16);
      const pmv = test.map((c) => PT.slot([c.rows, c.cols, c.soff, 0, 0, 0, 0, 0]));
      const pmm = test.map((c) => PT.slot([c.rows, c.cols, c.soff, 0, c.rows, 0, 0, 0]));
      const pq = test.map((c) => PT.slot([c.cols, 0, 0, 0]));
      PT.flush();
      const ts = features.includes('timestamp-query');
      const tq = ts ? device.createQuerySet({ type: 'timestamp', count: 2 }) : null;
      const TQR = ts ? buf(16, B.QUERY_RESOLVE | B.COPY_SRC, 'tune-ts') : null, TQB = ts ? buf(16, B.MAP_READ | B.COPY_DST, 'tune-ts-rb') : null;
      // best of `reps` timed submissions of encode(pass) (GPU timestamps when available, else wall clock)
      const measure = async (encode, reps = 4) => {
        let best = Infinity;
        for (let r = 0; r <= reps; r++) {
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass(ts ? { timestampWrites: { querySet: tq, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
          encode(pass);
          pass.end();
          if (ts) { enc.resolveQuerySet(tq, 0, 2, TQR, 0); enc.copyBufferToBuffer(TQR, 0, TQB, 0, 16); }
          const t1 = now();
          queue.submit([enc.finish()]);
          let ms;
          if (ts) {
            await mapAsync(TQB, GPUMapMode.READ);
            const v = new BigUint64Array(TQB.getMappedRange());
            ms = Number(v[1] - v[0]) / 1e6;
            TQB.unmap();
          } else { await queue.onSubmittedWorkDone(); ms = now() - t1; }
          if (r > 0 && ms > 0) best = Math.min(best, ms); // r = 0: warm-up
        }
        return best;
      };
      const readY = async (n) => {
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(YT, 0, RBT, 0, n * 4);
        queue.submit([enc.finish()]);
        await mapAsync(RBT, GPUMapMode.READ);
        const y = new Float32Array(RBT.getMappedRange(0, n * 4).slice(0));
        RBT.unmap();
        return y;
      };
      const close = (y, ref, rel) => {
        let mx = 0, d = 0;
        for (let i = 0; i < ref.length; i++) { mx = Math.max(mx, Math.abs(ref[i])); d = Math.max(d, Math.abs(y[i] - ref[i])); }
        return d <= rel * mx;
      };
      // Candidates are measured round-robin, ROUNDS times each, keeping each one's best time: GPU clocks
      // ramp up (and share a power budget with the CPU on integrated GPUs), so a single pass in a fixed
      // order favours whatever runs last. A candidate must beat the default by > 3 % to replace it.
      const ROUNDS = 3;
      const run = async (cands, pipesFor, encodeOne, nOut, reps, rel) => {
        await Promise.all(cands.map((c) => pipesFor(c).catch(() => null)));
        const res = cands.map((c) => ({ ...c, ms: Infinity }));
        const enc = (c) => (pass) => { for (let k = 0; k < reps; k++) test.forEach((m, i) => encodeOne(pass, c, m, i)); };
        // warm-up: ~4 measurements of the default before anything is timed
        for (let k = 0; k < 4; k++) await measure(enc(cands[0]), 0).catch(() => {});
        let ref = null;
        for (let round = 0; round < ROUNDS; round++) {
          for (const [j, c] of cands.entries()) {
            const r = res[j];
            if (r.error) continue;
            try {
              r.ms = Math.min(r.ms, await measure(enc(c), 2));
              if (round === 0) { // output check vs the default candidate (last test matrix)
                const y = await readY(nOut);
                if (!ref) ref = y; else if (!close(y, ref, rel(c))) { r.ms = Infinity; r.error = 'output mismatch'; }
              }
            } catch (e) { r.ms = Infinity; r.error = String(e.message ?? e).slice(0, 120); }
          }
        }
        if (Number.isFinite(res[0].ms)) for (const r of res.slice(1)) if (r.ms > res[0].ms * 0.97) r.slower = true;
        return res;
      };
      const tmv = (c, m, i) => bg(pipes[mvKey(m.kind, 'set', c)], { 0: pmv[i], 1: m.buf, 2: xin[i], 3: YT });
      const mvC = [mvCfg, { wg: 256, tpr: 32 }, { wg: 128, tpr: 32 }, { wg: 64, tpr: 64 }, { wg: 128, tpr: 16 }, { wg: 64, tpr: 16 }]
        .filter((c, i, a) => okMv(c) && a.findIndex((x) => x.wg === c.wg && x.tpr === c.tpr) === i);
      const f16 = features.includes('shader-f16');
      const mmC = [mmCfg, { bm: 64, bn: 128, bk: 32 }, ...(f16 || hasDot4 ? [] : [{ bm: 128, bn: 64, bk: 32 }, { bm: 32, bn: 32, bk: 32 }]),
        ...(f16 ? [{ bm: 64, bn: 64, bk: 32, f16: true }, { bm: 64, bn: 128, bk: 32, f16: true }, { bm: 32, bn: 64, bk: 32, f16: true }] : []),
        ...(hasDot4 ? [{ bm: 64, bn: 64, bk: 32, i8: true }, { bm: 64, bn: 128, bk: 32, i8: true }, { bm: 32, bn: 64, bk: 32, i8: true }] : [])]
        .map((c) => ({ ...c, f16: !!c.f16, i8: !!c.i8 }))
        .filter((c, i, a) => okMm(c) && a.findIndex((x) => mmKey(0, '', x) === mmKey(0, '', c)) === i);
      const mvRes = fixedMv ? [] : await run(mvC, (c) => mvPipes(c, ['set'], kinds), (pass, c, m, i) => {
        pass.setPipeline(pipes[mvKey(m.kind, 'set', c)]);
        pass.setBindGroup(0, tmv(c, m, i));
        pass.dispatchWorkgroups(...nwgL(Math.ceil(m.rows / (c.wg / c.tpr))));
      }, test[1].rows, mvReps, () => 1e-4);
      onProgress({ phase: 'tune', loaded: 1, total: 2 });
      const mmRes = fixedMm ? [] : await run(mmC, (c) => mmPipes(c, ['set'], kinds), (pass, c, m, i) => {
        const p = pipes[mmKey(m.kind, 'set', c)];
        if (c.i8) { // the int8 path pays for its activation quantization
          pass.setPipeline(pipes.quantx);
          pass.setBindGroup(0, bg(pipes.quantx, { 0: pq[i], 1: xin[i], 2: XQ, 3: XSB, 4: STEP }));
          pass.dispatchWorkgroups(Math.ceil(m.cols / 32 / 64), T, 1);
        }
        pass.setPipeline(p);
        pass.setBindGroup(0, bg(p, c.i8 ? { 0: pmm[i], 1: m.buf, 2: XQ, 3: YT, 4: STEP, 5: XSB } : { 0: pmm[i], 1: m.buf, 2: xin[i], 3: YT, 4: STEP }));
        pass.dispatchWorkgroups(Math.ceil(m.rows / c.bm), Math.ceil(T / c.bn), 1);
      }, T * test[1].rows, 1, (c) => (c.f16 || c.i8 ? 3e-2 : 1e-4));
      onProgress({ phase: 'tune', loaded: 2, total: 2 });
      for (const b of [YT, RBT, PT.buf, TQR, TQB]) b?.destroy();
      tq?.destroy();
      const best = (rs) => rs.filter((r) => Number.isFinite(r.ms) && !r.slower).reduce((a, b) => (b.ms < a.ms ? b : a), { ms: Infinity });
      const bmv = best(mvRes), bmm = best(mmRes);
      if (Number.isFinite(bmv.ms)) mvCfg = { wg: bmv.wg, tpr: bmv.tpr };
      if (Number.isFinite(bmm.ms)) mmCfg = { bm: bmm.bm, bn: bmm.bn, bk: bmm.bk, f16: bmm.f16, i8: bmm.i8 };
      await Promise.all([mvPipes(mvCfg), mmPipes(mmCfg)]);
      // a pinned half isn't a tuning result: don't cache it as one for later default loads
      if (!fixedMv && !fixedMm) await writeStore(key, { matvec: mvCfg, matmul: mmCfg, date: Date.now() });
      return { cached: false, matvec: mvCfg, matmul: mmCfg, candidates: { matvec: mvRes, matmul: mmRes }, timer: ts ? 'timestamp-query' : 'wall clock' };
    }

    // ------------------------------------------------------------ kernel self-test
    // Random GGUF rows of every weight type the model uses go through the real repack, matvec and
    // matmul pipelines; results must match a JS dot product over llama.cpp's dequantization.
    async function kernelSelfTest(kinds) {
      const { randomRows, dequantRow } = await import('./quants-ref.js');
      const KT = KINDS.map((k) => k.ggml);
      const rows = 24, cols = 512, T = 3;
      let seed = 0x9e3779b9;
      const rnd = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return (seed >>> 0) / 2 ** 32; };
      const x = Float32Array.from({ length: T * cols }, () => rnd() * 2 - 1);
      const XT = buf(x.byteLength, B.STORAGE | B.COPY_DST, 'test-x');
      queue.writeBuffer(XT, 0, x);
      const LP = mkParams(16), STT = buf(48, B.UNIFORM | B.COPY_DST, 'test-step');
      queue.writeBuffer(STT, 0, Uint32Array.of(0, T, 1, 0));
      const made = [XT, LP.buf, STT];
      try {
        for (const kind of kinds) {
          if (kind === WG.KIND_F32) continue;
          const type = KT[kind], raw = randomRows(type, rows, cols, rnd), n = WG.KIND_NAMES[kind];
          const L = gpuLayout(kind, rows, cols), qb = alignUp(L.q, 16), nb = cols / 32, ns = cols / 256;
          const W = buf(qb + L.s, B.STORAGE | B.COPY_DST | B.COPY_SRC, 'test-w'), Y1 = buf(rows * 4, B.STORAGE | B.COPY_SRC, 'test-y1');
          const Y2 = buf(T * rows * 4, B.STORAGE | B.COPY_SRC, 'test-y2'), RB = buf(T * rows * 4 + rows * 4 + qb + L.s, B.MAP_READ | B.COPY_DST, 'test-rb');
          made.push(W, Y1, Y2, RB);
          const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
          if (RAW_KINDS.has(kind)) queue.writeBuffer(W, 0, raw);
          else {
            const SB = buf(raw.length + 16, B.STORAGE | B.COPY_DST, 'test-s');
            made.push(SB);
            const pad = new Uint8Array(alignUp(raw.length, 4));
            pad.set(raw);
            queue.writeBuffer(SB, 0, pad);
            const w = WG.repackWords(kind, kind !== KIND.Q8_0 && KINDS[kind].block === 256 ? rows * ns : rows * nb);
            pass.setPipeline(pipes[`repack_${n}`]);
            pass.setBindGroup(0, bg(pipes[`repack_${n}`], { 0: LP.slot([w.nq, w.ns, 0, 0, qb / 4, 0, 0, 0]), 1: SB, 2: W }));
            pass.dispatchWorkgroups(Math.ceil((w.nq + w.ns) / 256));
          }
          const c = { rows, cols, soff: qb / 4, row0: 0 };
          const p1 = pipes[mvKey(kind, 'set', mvCfg)], p2 = pipes[mmKey(kind, 'set', mmCfg)];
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
          const lay = OFFM && !RAW_KINDS.has(kind) && OFFM.hostLayoutKinds.has(kind); // expert offload: host-side layout == GPU repack
          if (lay) enc.copyBufferToBuffer(W, 0, RB, (T + 1) * rows * 4, alignUp(qb + L.s, 4));
          queue.submit([enc.finish()]);
          await mapAsync(RB, GPUMapMode.READ);
          const got = new Float32Array(RB.getMappedRange().slice(0));
          RB.unmap();
          if (lay) {
            const hq = new Uint8Array(L.q), hs = new Uint8Array(L.s), w8 = new Uint8Array(got.buffer, (T + 1) * rows * 4);
            OFFM.hostLayout(kind, raw, null, hq, 0, hs, 0);
            for (let i = 0; i < L.q; i++) if (hq[i] !== w8[i]) return { ok: false, reason: `${n} host layout byte ${i}` };
            for (let i = 0; i < L.s; i++) if (hs[i] !== w8[qb + i]) return { ok: false, reason: `${n} host layout scale byte ${i}` };
          }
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
