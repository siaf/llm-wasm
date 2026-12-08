// Expert offload for the WebGPU backend (MoE models whose weights exceed the GPU memory budget; imported by
// webgpu.js only when a budget is set): every non-expert weight stays on the GPU, each MoE layer gets a cache of
// C expert slots in GPU buffers, and a host copy of every expert (GPU layout, so an upload is a plain copy) lives in
// RAM. Kernels see experts through MAP[layer][expert] -> slot (decode) or INV[layer][slot] -> expert (prefill).
//
// Decode ('resume', default): one pass per token with every dispatch indirect; after each layer's router a check
// kernel looks the 8 selected experts up in MAP and, on a miss, records the layer and zeroes the dispatch arguments
// of everything after it (the rest of the pass is a run of empty dispatches). The CPU reads back the stop layer and
// the routing of the layers that ran, uploads the missing experts (LFU with decay; never an expert of the current
// selection) and resumes the pass at that layer's experts - nothing before it is recomputed. Syncs per token =
// 1 + layers with a miss. ('sync': read back each layer's selection before its experts, 40 syncs per token.)
// Prefill: per layer, the experts the batch routes to (moeGroup counts, read back) are processed in rounds: first
// the resident ones, then the missing ones in batches of up to C slots (uploaded, then the expert-major kernels over
// those slots only).
import { KIND, ggufRowBytes } from './quants.js';

const NONE = 0xffffffff;
const STG = 32 << 20; // staging buffer bytes (mapped upload ring)
const RING = 6;
const now = () => performance.now();
const alignUp = (n, a) => Math.ceil(n / a) * a;

// GGUF block -> GPU layout (webgpu-kernels.js header; the same bytes the repack_* kernels write):
// [raw block bytes, q segments [src offset, length | -zero padding], s segment [src offset, length]]
const LAYOUT = {
  [KIND.Q8_0]: [34, [[2, 32]], [0, 2]],
  [KIND.Q4_0]: [18, [[2, 16]], [0, 2]],
  [KIND.IQ4_NL]: [18, [[2, 16]], [0, 2]],
  [KIND.Q4_1]: [20, [[4, 16]], [0, 4]],
  [KIND.Q6_K]: [210, [[0, 208]], [208, 2]],
  [KIND.IQ4_XS]: [136, [[0, 8], [0, -8], [8, 128]], null],
  [KIND.Q2_K]: [84, [[16, 64], [0, 16]], [80, 4]],
  [KIND.Q3_K]: [110, [[0, 108], [0, -4]], [108, 2]],
};

/**
 * GGUF bytes of `blocks` blocks of `kind` -> the GPU layout's q region (q, at qo) and s region (s, at so).
 * Q4_K / Q5_K are uploaded as they are.
 */
export function hostLayout(kind, raw, blocks, q, qo = 0, s = null, so = 0) {
  if (kind === KIND.Q4_K || kind === KIND.Q5_K) { q.set(raw.subarray(0, raw.length), qo); return; }
  const L = LAYOUT[kind];
  if (!L) throw new Error(`expert offload: no host layout for weight kind ${kind}`);
  const [bb, segs, ss] = L;
  blocks ??= raw.length / bb;
  let o = qo, p = so;
  for (let b = 0, r = 0; b < blocks; b++, r += bb) {
    for (const [a, n] of segs) {
      if (n < 0) { q.fill(0, o, o - n); o -= n; continue; }
      for (let i = 0; i < n; i++) q[o + i] = raw[r + a + i];
      o += n;
    }
    if (ss) { for (let i = 0; i < ss[1]; i++) s[p + i] = raw[r + ss[0] + i]; p += ss[1]; }
  }
}
export const hostLayoutKinds = new Set([KIND.Q4_K, KIND.Q5_K, ...Object.keys(LAYOUT).map(Number)]);

/**
 * WGSL: miss check after a layer's router (decode, one token): any selected expert not in MAP -> stop: record the layer,
 * enable the router predictions that follow (ARGS [p0, p1): wx x 1 x 1) and zero the dispatch arguments after them.
 */
const CHECK = /* wgsl */ `
struct PK { mo: u32, k: u32, layer1: u32, a0: u32, an: u32, p0: u32, p1: u32, wx: u32 }
@group(0) @binding(0) var<uniform> p: PK;
@group(0) @binding(1) var<storage, read> SEL: array<u32>;
@group(0) @binding(2) var<storage, read> MAP: array<u32>;
@group(0) @binding(3) var<storage, read_write> STOPF: array<u32>;
@group(0) @binding(4) var<storage, read_write> ARGS: array<u32>;
var<workgroup> ws: u32;
var<workgroup> wm: atomic<u32>;
var<workgroup> wm2: u32;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {
  if (li == 0u) { ws = STOPF[0]; atomicStore(&wm, 0u); }
  if (workgroupUniformLoad(&ws) != 0u) { return; }
  if (li < p.k) { if (MAP[p.mo + SEL[li]] == 0xffffffffu) { atomicOr(&wm, 1u); } }
  workgroupBarrier();
  if (li == 0u) { wm2 = atomicLoad(&wm); }
  if (workgroupUniformLoad(&wm2) == 0u) { return; }
  if (li == 0u) { STOPF[0] = p.layer1; }
  for (var i = p.p0 + li; i < p.p1; i += 64u) { ARGS[i] = select(1u, p.wx, (i - p.p0) % 3u == 0u); }
  for (var i = p.a0 + li; i < p.an; i += 64u) { ARGS[i] = 0u; }
}`;

/**
 * Plan the expert cache under a GPU memory budget. env: { layers (Qwen4: L.ge / L.ue / L.de stacked expert mats),
 * NE, ff, dim, gpuLayout, maxChunk, budgetBytes, fixedBytes (everything but the expert weights), reserveBytes }.
 * Returns { active, slots: C per layer, poolBytes, expertBytes, ... } and, when active, replaces each layer's
 * ge / ue / de by a pool of C slots (the original mats move to L.xe for the host copies).
 */
export function planOffload({ layers, NE, ff, dim, gpuLayout, maxChunk, budgetBytes, fixedBytes, reserveBytes = 256 << 20, minSlots = 16, force = false }) {
  const per = layers.map((L) => [L.ge, L.ue, L.de].map((M, i) => {
    const n = i === 2 ? dim : ff, kind = M.chunks[0].kind, g = gpuLayout(kind, n, M.cols);
    if (M.chunks.some((c) => c.kind !== kind)) throw new Error('expert offload: mixed weight kinds in one expert tensor');
    return { M, n, kind, cols: M.cols, q: g.q, s: g.s, raw: ggufRowBytes(M.parts[0].t.type, M.cols) * n, t: M.parts[0].t };
  }));
  const eBytes = per.map((ts) => ts.reduce((a, x) => a + x.q + x.s, 0)); // one expert of each layer (gate + up + down)
  const allExperts = eBytes.reduce((a, b) => a + b, 0) * NE;
  const pool = budgetBytes - fixedBytes - reserveBytes, sum = eBytes.reduce((a, b) => a + b, 0);
  const plan = { budgetBytes, fixedBytes, reserveBytes, expertBytes: allExperts, active: false, per, eBytes };
  // force (measurements): the offload path with every expert in a slot (no misses after the first use)
  if (!force && (!Number.isFinite(budgetBytes) || pool >= allExperts + 16 * layers.length * 64)) return plan;
  let C = force && !Number.isFinite(pool) ? NE : Math.min(NE, Math.floor(pool / sum));
  if (C < minSlots) {
    const need = fixedBytes + reserveBytes + minSlots * sum;
    const e = new RangeError(`GPU memory budget ${(budgetBytes / 2 ** 30).toFixed(1)} GiB is too small for this MoE model even with expert offload (needs >= ${(need / 2 ** 30).toFixed(1)} GiB: ${(fixedBytes / 2 ** 30).toFixed(1)} GiB of non-expert weights, KV cache and activations + ${minSlots} expert slots per layer)`);
    e.code = 'memory';
    throw e;
  }
  const slots = layers.map(() => C);
  let left = pool - C * sum;
  for (let l = 0; l < layers.length && C < NE; l++) if (left >= eBytes[l]) { slots[l]++; left -= eBytes[l]; }
  const poolMat = (x, C) => {
    const unit = x.q + x.s, maxSlots = Math.max(1, Math.floor((maxChunk - 64) / unit)), chunks = [];
    for (let s = 0; s < C; s += maxSlots) {
      const k = Math.min(maxSlots, C - s), g = gpuLayout(x.kind, k * x.n, x.cols), qb = alignUp(g.q, 16);
      chunks.push({ kind: x.kind, row0: s * x.n, rows: k * x.n, cols: x.cols, soff: qb / 4, size: alignUp(qb + g.s, 16), buf: null, slot0: s });
    }
    return { cols: x.cols, rows: C * x.n, chunks, parts: [], pool: true };
  };
  layers.forEach((L, l) => {
    L.xe = per[l];
    [L.ge, L.ue, L.de] = per[l].map((x) => poolMat(x, slots[l]));
  });
  plan.poolBytes = layers.reduce((a, L) => a + [L.ge, L.ue, L.de].reduce((b, M) => b + M.chunks.reduce((c, x) => c + x.size, 0), 0), 0);
  return Object.assign(plan, { active: true, slots, hostBytes: allExperts });
}

/**
 * The runtime: host copies, cache state, uploads and the offload forward. env from webgpu.js (see there).
 */
export async function createOffload(env, plan, { policy = 'lfu', decode: decodeMode = 'resume', decay = 0.98, segLayers = 4, window = 3, predict = 0 } = {}) {
  const { device, queue, layers, NE, K8, nLayers, buf, bg, src, q4b, V, LOGITS, RES } = env;
  const mapAsync = env.mapAsync ?? ((b, ...a) => b.mapAsync(...a)); // webgpu.js mapPoller (Firefox: no 100 ms poll wait)
  const B = GPUBufferUsage, S = B.STORAGE;
  const Cmax = Math.max(...plan.slots), stride = NE + Cmax;
  const mapOff = (l) => l * stride, invOff = (l) => l * stride + NE;
  const MAPH = new Uint32Array(nLayers * stride).fill(NONE);
  const MAP = buf(MAPH.byteLength, S | B.COPY_DST, 'expert-map');
  const STOPF = buf(16, S | B.COPY_DST | B.COPY_SRC, 'offload-stop');
  const RB = buf(32 + nLayers * K8 * 4 + (NE + 1) * 4 + 16, B.MAP_READ | B.COPY_DST, 'offload-rb');
  const PRED = buf(Math.max(1, predict) * NE * 4, S | B.COPY_SRC, 'offload-pred'); // router logits of the next layers (pre-gating)
  // GPU time of each decode pass (timestamp queries when the device has them): stats.gpuMs
  const TQ = env.hasTs ? device.createQuerySet({ type: 'timestamp', count: 2 }) : null, TQR = TQ ? buf(16, B.QUERY_RESOLVE | B.COPY_SRC, 'offload-ts') : null;
  const st = layers.map((L, l) => ({
    C: plan.slots[l], slotE: new Int32Array(plan.slots[l]).fill(-1), eSlot: new Int32Array(NE).fill(-1),
    freq: new Float32Array(NE), last: new Float64Array(NE), clock: 0,
  }));
  const info = {
    active: true, budgetBytes: plan.budgetBytes, policy, decode: decodeMode, slots: plan.slots, slotsPerLayer: Math.min(...plan.slots),
    expertsResident: plan.slots.reduce((a, b) => a + b, 0), expertsTotal: NE * nLayers,
    poolBytes: plan.poolBytes, fixedBytes: plan.fixedBytes, hostBytes: plan.hostBytes, expertBytes: plan.expertBytes,
    residentBytes: 0, // set by webgpu.js (every GPU buffer)
  };
  const stats = { hits: 0, misses: 0, prefillHits: 0, prefillMisses: 0, uploads: 0, uploadBytes: 0, decodeUploadBytes: 0, syncs: 0, passes: 0, tokens: 0, syncMs: 0, uploadMs: 0, encodeMs: 0, serveMs: 0, gpuMs: 0, prefetched: 0, prefetchUsed: 0, hitRate: null };
  info.stats = stats;

  // ---------------------------------------------------------------- host copies (GPU layout) + initial fill
  // carved from big slabs: WebAssembly memories (4 GiB each, like the wasm engine's weight memories; Chrome refuses
  // tens of GB of separate ArrayBuffers sooner) or 1 GiB ArrayBuffers
  const slabs = [];
  let slab = null, slabUsed = 0, hostLeft = layers.reduce((a, L) => a + L.xe.reduce((b, x) => b + alignUp(NE * x.q, 16) + alignUp(NE * x.s, 16), 0), 0);
  const hostAlloc = (n) => {
    if (!slab || slabUsed + n > slab.byteLength) {
      const want = Math.max(n, Math.min(hostLeft, 4 * 2 ** 30 - 65536));
      try {
        slab = typeof WebAssembly === 'object' ? new WebAssembly.Memory({ initial: Math.ceil(want / 65536), maximum: Math.ceil(want / 65536) }).buffer : new ArrayBuffer(Math.max(n, 2 ** 30));
      } catch {
        try { slab = new ArrayBuffer(Math.max(n, 2 ** 30)); } catch (e) {
          const err = new RangeError(`expert offload: could not allocate host memory for the experts (${(plan.hostBytes / 2 ** 30).toFixed(1)} GiB of free RAM needed; ${(slabs.reduce((a, s) => a + s.byteLength, 0) / 2 ** 30).toFixed(1)} GiB allocated): ${e.message}`);
          err.code = 'memory';
          throw err;
        }
      }
      slabs.push(slab);
      slabUsed = 0;
    }
    const v = new Uint8Array(slab, slabUsed, n);
    slabUsed += alignUp(n, 16);
    hostLeft -= alignUp(n, 16);
    return v;
  };
  const host = layers.map((L) => L.xe.map((x) => ({ ...x, hq: null, hs: null })));
  async function load(onProgress, signal, base = 0) {
    let done = 0;
    const jobs = [];
    for (let l = 0; l < nLayers; l++) {
      for (const h of host[l]) {
        h.hq = hostAlloc(NE * h.q);
        h.hs = h.s ? hostAlloc(NE * h.s) : null;
        const per = Math.max(1, Math.floor((32 << 20) / h.raw));
        for (let e = 0; e < NE; e += per) jobs.push({ h, e, k: Math.min(per, NE - e) });
      }
    }
    // 4 reads in flight (file / HTTP range latency); raw kinds land in place, the others are re-laid out from a buffer
    let next = 0;
    const worker = async () => {
      const tmp = new Uint8Array(32 << 20);
      while (next < jobs.length) {
        signal?.throwIfAborted();
        const { h, e, k } = jobs[next++], off = h.t.offset + e * h.raw;
        if (h.kind === KIND.Q4_K || h.kind === KIND.Q5_K) await src.readInto(off, h.hq.subarray(e * h.q, (e + k) * h.q));
        else {
          const r = tmp.subarray(0, k * h.raw);
          await src.readInto(off, r);
          hostLayout(h.kind, r, (k * h.raw) / LAYOUT[h.kind][0], h.hq, e * h.q, h.hs, e * h.s);
        }
        done += k * (h.q + h.s);
        onProgress?.(base + done, plan.hostBytes);
      }
    };
    await Promise.all([worker(), worker(), worker(), worker()]);
    // initial contents: experts 0 .. C-1 (the first prompt's prefill replaces them with what it routes to)
    for (let l = 0; l < nLayers; l++) {
      for (let s = 0; s < st[l].C; s++) await place(l, s, s);
      writeMap(l);
    }
    flush();
    await queue.onSubmittedWorkDone();
  }

  // ---------------------------------------------------------------- uploads: a ring of mapped staging buffers
  const ring = Array.from({ length: RING }, () => ({ buf: device.createBuffer({ size: STG, usage: B.MAP_WRITE | B.COPY_SRC, mappedAtCreation: true, label: 'offload-staging' }), ready: null, map: null, used: 0 }));
  for (const r of ring) r.map = new Uint8Array(r.buf.getMappedRange());
  let cur = null, cenc = null, sealed = [];
  const free = () => ring.find((r) => r.map && r !== cur && !sealed.includes(r));
  async function acquire() {
    for (;;) {
      const r = free();
      if (r) return r;
      if (sealed.length || cenc) flush();
      const w = ring.find((x) => x.ready);
      if (!w) throw new Error('expert offload: no staging buffer');
      await w.ready;
    }
  }
  async function put(bytes, dst, dstOff) {
    const n = bytes.length;
    if (!cur || cur.used + n > STG) { if (cur) seal(); cur = await acquire(); }
    const t = now();
    cur.map.set(bytes, cur.used);
    stats.uploadMs += now() - t;
    (cenc ??= device.createCommandEncoder()).copyBufferToBuffer(cur.buf, cur.used, dst, dstOff, n);
    cur.used += alignUp(n, 16);
    stats.uploadBytes += n;
  }
  function seal() { cur.buf.unmap(); cur.map = null; sealed.push(cur); cur = null; }
  function flush() {
    if (cur && cur.used) seal();
    if (cenc) { queue.submit([cenc.finish()]); cenc = null; }
    for (const r of sealed) {
      r.ready = mapAsync(r.buf, GPUMapMode.WRITE).then(() => { r.map = new Uint8Array(r.buf.getMappedRange()); r.used = 0; r.ready = null; });
    }
    sealed = [];
  }
  // expert e of layer l -> slot s (gate, up, down; q and s regions)
  async function place(l, e, s) {
    const S0 = st[l];
    const old = S0.slotE[s];
    if (old >= 0) S0.eSlot[old] = -1;
    S0.slotE[s] = e;
    S0.eSlot[e] = s;
    const L = layers[l], mats = [L.ge, L.ue, L.de];
    for (let i = 0; i < 3; i++) {
      const h = host[l][i], c = mats[i].chunks.findLast((x) => x.slot0 <= s), j = s - c.slot0;
      await put(h.hq.subarray(e * h.q, (e + 1) * h.q), c.buf, j * h.q);
      if (h.s) await put(h.hs.subarray(e * h.s, (e + 1) * h.s), c.buf, c.soff * 4 + j * h.s);
    }
    stats.uploads++;
  }
  function writeMap(l, inv = null) {
    const S0 = st[l], o = mapOff(l);
    for (let e = 0; e < NE; e++) MAPH[o + e] = S0.eSlot[e] < 0 ? NONE : S0.eSlot[e];
    for (let s = 0; s < Cmax; s++) MAPH[o + NE + s] = inv ? (s < S0.C ? inv[s] : NONE) : NONE;
    queue.writeBuffer(MAP, o * 4, MAPH, o, stride);
  }
  // cache policy: decayed use counts (LFU) or recency (LRU); a victim is never an expert of the current selection
  function touch(l, e, w = 1) {
    const S0 = st[l];
    S0.freq[e] += w;
    S0.last[e] = S0.clock;
  }
  function tick(l, n = 1) {
    const S0 = st[l];
    S0.clock += n;
    if (policy === 'lfu') { const f = Math.pow(decay, n); for (let e = 0; e < NE; e++) S0.freq[e] *= f; }
  }
  function victim(l, keep) {
    const S0 = st[l];
    let v = -1, best = Infinity;
    for (let s = 0; s < S0.C; s++) {
      const e = S0.slotE[s];
      if (e < 0) return s;
      if (keep.has(e)) continue;
      const sc = policy === 'lru' ? S0.last[e] : S0.freq[e] * 1e9 + S0.last[e];
      if (sc < best) { best = sc; v = s; }
    }
    return v;
  }
  // decode: one token's selection of layer l -> stats, LFU state, uploads of the misses (true if any)
  async function serve(l, sel) {
    const S0 = st[l], keep = new Set(sel);
    tick(l);
    let miss = 0;
    for (const e of keep) {
      touch(l, e);
      if (S0.eSlot[e] >= 0) { stats.hits++; continue; }
      stats.misses++;
      miss++;
      const s = victim(l, keep);
      if (s < 0) throw new Error(`expert offload: no free slot in layer ${l}`);
      const b = stats.uploadBytes;
      await place(l, e, s);
      stats.decodeUploadBytes += stats.uploadBytes - b;
    }
    if (miss) { writeMap(l); flush(); }
    return miss > 0;
  }

  // ---------------------------------------------------------------- programs (set by prepare())
  let progD = null, progP = null, idx = null, nIdx = 0, checkAt = null, argsBuf = null, argsH = null, checkPipe = null;
  async function prepare(pd, pp, compile) {
    progD = pd;
    progP = pp;
    checkPipe = await compile('moeCheck', () => CHECK);
    idx = new Int32Array(pd.length).fill(-1);
    checkAt = [];
    for (let i = 0; i < pd.length; i++) if (!pd[i].hook) idx[i] = nIdx++;
    argsH = new Uint32Array(3 * nIdx);
    argsBuf = buf(argsH.byteLength, S | B.INDIRECT | B.COPY_DST, 'offload-args');
    const PK = buf(256 * nLayers, B.UNIFORM | B.COPY_DST, 'offload-check-params'), pk = new Uint32Array(64 * nLayers);
    for (let i = 0; i < pd.length; i++) {
      const r = pd[i];
      if (r.hook !== 'check') continue;
      let a = i + 1;
      while (a < pd.length && pd[a].pred) a++; // the router predictions after the check: [i + 1, a)
      const p0 = a > i + 1 ? 3 * idx[i + 1] : 0, p1 = a > i + 1 ? 3 * (idx[a - 1] + 1) : 0, wx = a > i + 1 ? pd[i + 1].size()[0] : 0;
      while (a < pd.length && idx[a] < 0) a++;
      const l = r.l;
      pk.set([mapOff(l), K8, l + 1, 3 * (a < pd.length ? idx[a] : nIdx), 3 * nIdx, p0, p1, wx], 64 * l);
      checkAt[l] = i;
      r.predEnd = a;
      r.bg = bg(checkPipe, { 0: { buffer: PK, offset: 256 * l, size: 32 }, 1: q4b.SEL, 2: MAP, 3: STOPF, 4: argsBuf });
    }
    queue.writeBuffer(PK, 0, pk);
  }

  const readRB = async (bytes) => {
    const t = now();
    await mapAsync(RB, GPUMapMode.READ, 0, alignUp(bytes, 8));
    stats.syncMs += now() - t;
    stats.syncs++;
    const v = new Uint32Array(RB.getMappedRange(0, alignUp(bytes, 8)).slice(0));
    RB.unmap();
    return v;
  };
  const LOGRB = want => (want === 'logits' ? env.LOGRB : null);
  async function finishOut(enc, want) {
    if (want === 'argmax') enc.copyBufferToBuffer(RES, 0, RB, 16, 16);
    const lr = LOGRB(want);
    if (lr) enc.copyBufferToBuffer(LOGITS, 0, lr, 0, V * 4);
  }
  async function readOut(want, v) {
    const lr = LOGRB(want);
    if (lr) { await mapAsync(lr, GPUMapMode.READ); env.logitsArr.set(new Float32Array(lr.getMappedRange())); lr.unmap(); }
    return want === 'argmax' ? v[4] : undefined;
  }
  const encode = (pass, r, T, ns, want) => {
    const size = r.size(T, ns, want);
    if (!size) return;
    const x = r.pick ? r.pick(T) : r;
    pass.setPipeline(x.pipe);
    pass.setBindGroup(0, x.bg);
    pass.dispatchWorkgroups(size[0], size[1], size[2]);
  };

  // decode, 'resume': indirect dispatches, stop at the first layer with a miss, upload, resume there. A pass is
  // submitted as command buffers of `segLayers` layers, at most `window` of them ahead of the GPU: each one copies the
  // stop flag + routing to its own readback buffer, so a stop is seen one segment later and the GPU process doesn't
  // record (and the GPU doesn't skip through) the rest of the forward first.
  const predAt = 32 + nLayers * K8 * 4 + 16, RBS = [], rbSize = predAt + predict * NE * 4;
  const segRB = (k) => (RBS[k] ??= buf(rbSize, B.MAP_READ | B.COPY_DST, 'offload-seg-rb'));
  async function runResume(T, ns, want) {
    let n = 0;
    for (let i = 0; i < progD.length; i++) {
      if (idx[i] < 0) continue;
      const s = progD[i].pred ? [0, 0, 0] : progD[i].size(T, ns, want) ?? [0, 0, 0];
      argsH[n++] = s[0]; argsH[n++] = s[1]; argsH[n++] = s[2];
    }
    const tsAt = 32 + nLayers * K8 * 4;
    let from = 0, l0 = 0, out, prefetchedNow = null;
    for (;;) {
      queue.writeBuffer(argsBuf, 0, argsH);
      queue.writeBuffer(STOPF, 0, Uint32Array.of(0));
      // segments: [from, after the check of every segLayers-th layer) ...
      const segs = [];
      let s0 = from, nl = 0;
      for (let i = from; i < progD.length; i++) {
        if (progD[i].hook === 'check' && ++nl % segLayers === 0) { segs.push([s0, progD[i].predEnd]); s0 = progD[i].predEnd; }
      }
      segs.push([s0, progD.length]);
      const pend = [];
      const submitSeg = (k) => {
        const te = now(), [a, b] = segs[k], last = k === segs.length - 1, rb = segRB(k);
        const enc = device.createCommandEncoder(), pass = enc.beginComputePass(TQ ? { timestampWrites: { querySet: TQ, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
        for (let i = a; i < b; i++) {
          const r = progD[i];
          if (r.hook === 'check') {
            pass.setPipeline(checkPipe);
            pass.setBindGroup(0, r.bg);
            pass.dispatchWorkgroups(1);
            continue;
          }
          if (idx[i] < 0 || (!argsH[3 * idx[i]] && !r.pred)) continue;
          const x = r.pick ? r.pick(T) : r;
          pass.setPipeline(x.pipe);
          pass.setBindGroup(0, x.bg);
          pass.dispatchWorkgroupsIndirect(argsBuf, 12 * idx[i]);
        }
        pass.end();
        enc.copyBufferToBuffer(STOPF, 0, rb, 0, 16);
        if (predict) enc.copyBufferToBuffer(PRED, 0, rb, predAt, predict * NE * 4);
        enc.copyBufferToBuffer(q4b.ROUTE, 0, rb, 32, nLayers * K8 * 4);
        if (TQ) { enc.resolveQuerySet(TQ, 0, 2, TQR, 0); enc.copyBufferToBuffer(TQR, 0, rb, tsAt, 16); }
        if (last) { if (want === 'argmax') enc.copyBufferToBuffer(RES, 0, rb, 16, 16); if (LOGRB(want)) enc.copyBufferToBuffer(LOGITS, 0, env.LOGRB, 0, V * 4); }
        queue.submit([enc.finish()]);
        stats.encodeMs += now() - te;
        stats.syncs++;
        pend[k] = mapAsync(rb, GPUMapMode.READ);
      };
      const read = (k) => { const rb = segRB(k), v = new Uint32Array(rb.getMappedRange().slice(0)); rb.unmap(); return v; };
      let k = 0, done = 0, v = null;
      while (k < segs.length && k < window) submitSeg(k++);
      const tw = now();
      for (;;) {
        await pend[done];
        v = read(done);
        if (TQ) { const t = new BigUint64Array(v.buffer, tsAt, 2); stats.gpuMs += Number(t[1] - t[0]) / 1e6; }
        done++;
        if (v[0] || done === segs.length) break;
        if (k < segs.length) submitSeg(k++);
      }
      for (; done < k; done++) { await pend[done]; read(done); } // in flight after a stop: empty dispatches
      stats.syncMs += now() - tw;
      stats.passes++;
      const stop = v[0], end = stop ? stop - 1 : nLayers;
      for (let l = l0; l < end; l++) {
        tick(l);
        for (let j = 0; j < K8; j++) { const e = v[8 + l * K8 + j]; touch(l, e); stats.hits++; if (prefetchedNow?.has(l * NE + e)) stats.prefetchUsed++; }
      }
      if (!stop) { out = await readOut(want, v); break; }
      const l = stop - 1, sel = Array.from(v.subarray(8 + l * K8, 8 + (l + 1) * K8));
      const ts = now(), missed = await serve(l, sel);
      if (!missed) throw new Error(`expert offload: layer ${l} stopped without a miss`);
      // pre-gating: the next layers' routers applied to this layer's input; upload their likely experts now
      const pl = new Float32Array(v.buffer, predAt, predict * NE);
      for (let j = 1; j <= predict && l + j < nLayers; j++) {
        const lg = pl.subarray((j - 1) * NE, j * NE), top = [...lg.keys()].sort((x, y) => lg[y] - lg[x]).slice(0, K8), keep = new Set(top);
        for (const e of top) {
          if (st[l + j].eSlot[e] >= 0) continue;
          const s = victim(l + j, keep);
          if (s < 0) break;
          await place(l + j, e, s);
          stats.prefetched++;
          (prefetchedNow ??= new Set()).add((l + j) * NE + e);
        }
        writeMap(l + j);
      }
      flush();
      stats.serveMs += now() - ts;
      from = checkAt[l] + 1;
      l0 = l + 1;
    }
    return out;
  }
  // decode 'sync' (and prefill): segments that end at each MoE layer's router (decode) / grouping (prefill)
  async function runSegments(T, ns, want) {
    const decode = T === 1, prog = decode ? progD : progP;
    let enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    for (const r of prog) {
      if (!r.hook) { encode(pass, r, T, ns, want); continue; }
      pass.end();
      const l = r.l;
      if (decode) enc.copyBufferToBuffer(q4b.SEL, 0, RB, 32, K8 * 4);
      else enc.copyBufferToBuffer(q4b.GRP, 0, RB, 32, (NE + 1) * 4);
      queue.submit([enc.finish()]);
      stats.passes++;
      const v = await readRB(32 + (decode ? K8 : NE + 1) * 4);
      if (decode) await serve(l, Array.from(v.subarray(8, 8 + K8)));
      else await rounds(l, v.subarray(8, 8 + NE + 1), r.round, T);
      enc = device.createCommandEncoder();
      pass = enc.beginComputePass();
    }
    pass.end();
    finishOut(enc, want);
    queue.submit([enc.finish()]);
    stats.passes++;
    const v = want === 'argmax' ? await readRB(32) : null;
    return readOut(want, v);
  }
  // prefill, layer l: run the batch's experts over the cache slots, resident ones first, then the rest in batches
  async function rounds(l, grp, recs, T) {
    const S0 = st[l], need = [], cnt = new Map();
    for (let e = 0; e < NE; e++) { const c = grp[e + 1] - grp[e]; if (c) { need.push(e); cnt.set(e, c); } }
    tick(l, T);
    for (const e of need) touch(l, e, cnt.get(e));
    const run = (inv) => {
      writeMap(l, inv);
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      for (const r of recs) encode(pass, r, T, 1, 'none');
      pass.end();
      queue.submit([enc.finish()]);
    };
    const inv = new Uint32Array(S0.C).fill(NONE), missing = [];
    for (const e of need) {
      if (S0.eSlot[e] >= 0) { inv[S0.eSlot[e]] = e; stats.prefillHits++; } else { missing.push(e); stats.prefillMisses++; }
    }
    if (missing.length < need.length) run(inv);
    // missing experts, hottest first; each batch fills the slots of the least valuable residents
    missing.sort((a, b) => cnt.get(b) - cnt.get(a));
    for (let i = 0; i < missing.length; i += S0.C) {
      const batch = missing.slice(i, i + S0.C), keep = new Set(batch), inv2 = new Uint32Array(S0.C).fill(NONE);
      // keep this batch's experts out of the victim choice (they are being placed)
      for (const e of batch) {
        const s = victim(l, keep);
        await place(l, e, s);
        inv2[s] = e;
        keep.add(e);
      }
      flush();
      run(inv2);
    }
    writeMap(l);
  }

  return {
    info, stats, MAP, PRED, predict, mapOff, invOff, load, prepare,
    async run(T, ns, want) {
      stats.tokens += T === 1 ? 1 : 0;
      const r = T === 1 && decodeMode === 'resume' ? await runResume(T, ns, want) : await runSegments(T, ns, want);
      stats.hitRate = stats.hits + stats.misses ? stats.hits / (stats.hits + stats.misses) : null;
      return r;
    },
    destroy() {
      for (const r of ring) r.buf.destroy();
      for (const h of host.flat()) h.hq = h.hs = null;
      slabs.length = 0;
      slab = null;
    },
  };
}
