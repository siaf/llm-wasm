// QSA sparse-attention indexer kernels (Qwen4), imported by webgpu.js only for qwen4exp models with a context past
// indexer.top_k keys. See webgpu.js (qsaRecs) and the WAT twin (qwen4exp block of src/wat/llm.wat).
import { ST, RED } from './webgpu-kernels.js';

// ------------------------------------------------------------------ QSA sparse-attention indexer (Qwen4)
// llama.cpp build_qsa_sel (src/models/qwen4exp.cpp) + llama_memory_hybrid_idx (one sequence, cells in order): a raw
// indexer key per cell (f16, no norm / RoPE), a pooled key per complete block of R cells (mean -> RMSNorm -> RoPE at
// the block's first cell -> f16), per token the scores of its visible blocks and the top-k block selection + its
// incomplete tail block as a bitmask over the cells (M[t][mw]) that the masked attention kernels read.
const QP = 'struct PQ { nh: u32, ld: u32, ntop: u32, eps: f32, mw: u32, sw: u32, scale: f32, p7: u32 }';

/** Per (raw key | indexer q head, token): raw key -> IK[pos] (f16); q head -> RMSNorm (q_norm) + partial NeoX RoPE -> IQ (f32). */
export const qsaPrep = (D, RD) => {
  if (RD > D / 2) throw new Error('WebGPU qsaPrep: rotary dims must be <= key_length / 2');
  return /* wgsl */ `
${ST}
${QP}
const D = ${D}u;
const H2 = ${D / 2}u;
const RD = ${RD}u;
const R2 = ${RD / 2}u;
@group(0) @binding(0) var<uniform> p: PQ;
@group(0) @binding(1) var<storage, read> XQ: array<f32>;
@group(0) @binding(2) var<storage, read> qn: array<f32>;
@group(0) @binding(3) var<storage, read> rope: array<f32>;
@group(0) @binding(4) var<storage, read_write> IQ: array<f32>;
@group(0) @binding(5) var<storage, read_write> IK: array<u32>;
@group(0) @binding(6) var<storage, read> XK: array<f32>;
@group(0) @binding(8) var<uniform> st: St;
${RED('red', D / 2, (a, b) => `${a} + ${b}`)}
var<workgroup> tmp: array<f32, ${D / 2}>;
@compute @workgroup_size(${D / 2})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let t = wid.y;
  let pos = st.pos0 + t;
  if (wid.x == 0u) {
    let b = t * D + 2u * li;
    IK[pos * H2 + li] = pack2x16float(vec2<f32>(XK[b], XK[b + 1u]));
    return;
  }
  let h = wid.x - 1u;
  let b = (t * p.nh + h) * D;
  let x0 = XQ[b + li];
  let x1 = XQ[b + li + H2];
  let inv = 1.0 / sqrt(red_all(x0 * x0 + x1 * x1, li) / f32(D) + p.eps);
  let y0 = x0 * inv * qn[li];
  let y1 = x1 * inv * qn[li + H2];
  tmp[li] = y0;
  workgroupBarrier();
  var r0 = y0;
  if (li < R2) { r0 = y0 * rope[pos * RD + li] - tmp[li + R2] * rope[pos * RD + R2 + li]; }
  else if (li < RD) { let i = li - R2; r0 = tmp[i] * rope[pos * RD + R2 + i] + y0 * rope[pos * RD + i]; }
  IQ[(t * p.nh + h) * D + li] = r0;
  IQ[(t * p.nh + h) * D + li + H2] = y1;
}`;
};

/** Pooled keys of the blocks of R cells this batch completes: mean of the raw keys -> RMSNorm (k_norm) -> RoPE at the first cell. */
export const qsaPool = (D, RD, R) => /* wgsl */ `
${ST}
${QP}
const D = ${D}u;
const H2 = ${D / 2}u;
const RD = ${RD}u;
const R2 = ${RD / 2}u;
const R = ${R}u;
@group(0) @binding(0) var<uniform> p: PQ;
@group(0) @binding(1) var<storage, read> IK: array<u32>;
@group(0) @binding(2) var<storage, read> kn: array<f32>;
@group(0) @binding(3) var<storage, read> rope: array<f32>;
@group(0) @binding(4) var<storage, read_write> IP: array<u32>;
@group(0) @binding(8) var<uniform> st: St;
${RED('red', D / 2, (a, b) => `${a} + ${b}`)}
var<workgroup> tmp: array<f32, ${D}>;
fn rot(d: u32, pos: u32) -> f32 {
  if (d < R2) { return tmp[d] * rope[pos * RD + d] - tmp[d + R2] * rope[pos * RD + R2 + d]; }
  if (d < RD) { let i = d - R2; return tmp[i] * rope[pos * RD + R2 + i] + tmp[d] * rope[pos * RD + i]; }
  return tmp[d];
}
@compute @workgroup_size(${D / 2})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let blk = st.pos0 / R + wid.x;
  var m = unpack2x16float(IK[blk * R * H2 + li]);
  for (var j = 1u; j < R; j++) { m = m + unpack2x16float(IK[(blk * R + j) * H2 + li]); }
  m = m * (1.0 / f32(R));
  let inv = 1.0 / sqrt(red_all(m.x * m.x + m.y * m.y, li) / f32(D) + p.eps);
  tmp[2u * li] = m.x * inv * kn[2u * li];
  tmp[2u * li + 1u] = m.y * inv * kn[2u * li + 1u];
  workgroupBarrier();
  let pos = blk * R;
  IP[blk * H2 + li] = pack2x16float(vec2<f32>(rot(2u * li, pos), rot(2u * li + 1u, pos)));
}`;

/** Score of block k for token t (when the token sees more than ntop blocks): sum_h relu(q_h . pooled_k) * scale. */
export const qsaScore = (D, NH, R) => /* wgsl */ `
${ST}
${QP}
const D4 = ${D / 4}u;
const D8 = ${D / 8}u;
const NH = ${NH}u;
const R = ${R}u;
@group(0) @binding(0) var<uniform> p: PQ;
@group(0) @binding(1) var<storage, read> IQ: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> IP: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> SC: array<f32>;
@group(0) @binding(8) var<uniform> st: St;
var<workgroup> q: array<vec4<f32>, ${(NH * D) / 4}>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let t = wid.y;
  let nv = (st.pos0 + t + 1u) / R;
  for (var e = li; e < NH * D4; e += 64u) { q[e] = IQ[t * NH * D4 + e]; }
  workgroupBarrier();
  let k = wid.x * 64u + li;
  if (nv <= p.ntop || k >= nv) { return; }
  var s = 0.0;
  for (var h = 0u; h < NH; h++) {
    var d = 0.0;
    for (var i = 0u; i < D8; i++) {
      let w = IP[k * D8 + i];
      d += dot(q[h * D4 + 2u * i], vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)))
        + dot(q[h * D4 + 2u * i + 1u], vec4<f32>(unpack2x16float(w.z), unpack2x16float(w.w)));
    }
    s += max(d, 0.0) * p.scale;
  }
  SC[t * p.sw + k] = s;
}`;

/**
 * Cell mask of token t: its tail cells [nv*R, pos] plus every complete block (nv <= ntop) or the ntop blocks of highest
 * score (radix select on the non-negative f32 bits; ties at the threshold: lower blocks first).
 */
export const qsaMask = (R) => {
  if (32 % R) throw new Error('WebGPU qsaMask: the block size must divide 32');
  return /* wgsl */ `
${ST}
${QP}
const R = ${R}u;
const BPW = ${32 / R}u;
@group(0) @binding(0) var<uniform> p: PQ;
@group(0) @binding(1) var<storage, read> SC: array<f32>;
@group(0) @binding(2) var<storage, read_write> M: array<u32>;
@group(0) @binding(8) var<uniform> st: St;
var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> cnt: array<u32, 256>;
var<workgroup> sh: vec3<u32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let t = wid.x;
  let pos = st.pos0 + t;
  let nv = (pos + 1u) / R;
  let dense = nv <= p.ntop;
  let sb = t * p.sw;
  var th = 0u;
  var need = 0u;
  if (!dense) {
    var prefix = 0u;
    var pm = 0u;
    need = p.ntop;
    for (var sft = 24u; sft < 32u; sft -= 8u) {
      atomicStore(&hist[li], 0u);
      workgroupBarrier();
      for (var k = li; k < nv; k += 256u) {
        let b = bitcast<u32>(SC[sb + k]);
        if ((b & pm) == prefix) { atomicAdd(&hist[(b >> sft) & 255u], 1u); }
      }
      workgroupBarrier();
      if (li == 0u) {
        var cum = 0u;
        var bin = 255u;
        loop {
          let c = atomicLoad(&hist[bin]);
          if (cum + c >= need || bin == 0u) { break; }
          cum += c;
          bin -= 1u;
        }
        sh = vec3<u32>(prefix | (bin << sft), pm | (255u << sft), need - cum);
      }
      workgroupBarrier();
      prefix = sh.x;
      pm = sh.y;
      need = sh.z;
      workgroupBarrier();
    }
    th = prefix;
  }
  let nw = pos / 32u + 1u;
  let wpt = (nw + 255u) / 256u;
  let w0 = min(nw, li * wpt);
  let w1 = min(nw, w0 + wpt);
  var eq = 0u;
  if (!dense) {
    for (var k = w0 * BPW; k < min(nv, w1 * BPW); k++) { if (bitcast<u32>(SC[sb + k]) == th) { eq++; } }
  }
  cnt[li] = eq;
  workgroupBarrier();
  var before = 0u;
  for (var j = 0u; j < li; j++) { before += cnt[j]; }
  for (var w = w0; w < w1; w++) {
    var bits = 0u;
    for (var j = 0u; j < BPW; j++) {
      let k = w * BPW + j;
      if (k >= nv) { break; }
      var sel = dense;
      if (!dense) {
        let b = bitcast<u32>(SC[sb + k]);
        if (b > th) { sel = true; } else if (b == th) { sel = before < need; before++; }
      }
      if (sel) { bits |= ((1u << R) - 1u) << (R * j); }
    }
    for (var c = max(nv * R, w * 32u); c <= min(pos, w * 32u + 31u); c++) { bits |= 1u << (c - w * 32u); }
    M[t * p.mw + w] = bits;
  }
}`;
};


// ------------------------------------------------------------------ backend glue (webgpu.js)
/** Pipelines of the indexer kernels + the masked attention variants (WG: webgpu-kernels.js). */
export const qsaPipelines = (compile, WG, Q, { RD, HD, AG, ACH, mq }) => [
  compile('qsaPrep', () => qsaPrep(Q.keyLen, RD)), compile('qsaPool', () => qsaPool(Q.keyLen, RD, Q.ratio)),
  compile('qsaScore', () => qsaScore(Q.keyLen, Q.heads, Q.ratio)), compile('qsaMask', () => qsaMask(Q.ratio)),
  compile('attnM', () => WG.attnDecode(HD, AG, ACH, true)), compile('attnpM', () => WG.attnPrefill(HD, true)),
  ...(mq ? [compile('attnMmq', () => WG.attnDecode(HD, AG, ACH, true, true))] : []),
];

/**
 * Buffers and program records of the indexer. Per attention layer the raw indexer keys per cell + pooled keys per block
 * (f16, cached like K / V); per batch the projections, roped queries, block scores and the cell masks. Every forward
 * stores the raw keys and pools the blocks it completes; when a token of the batch sees more than top_k keys
 * (now.sparse, set per submit by step()) the queries are scored, the masks built and the masked attention kernels run
 * instead of the dense ones (identical to llama.cpp below that: it keeps every key).
 */
export function qsaSetup(Q, e) {
  const { ctx, tmax, nAttn, buf, bg, pipes, f2u, SP, ROPE, STEP, XB, dim } = e; // e.P (uniform slots) is set later
  const S = GPUBufferUsage.STORAGE, CP = GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, D = Q.keyLen, NQ = Q.heads * D, R = Q.ratio, nBlk = Math.ceil(ctx / R), MW = Math.ceil(ctx / 32);
  const B = {
    IK: Array.from({ length: nAttn }, () => buf(ctx * D * 2, S | CP, 'qsa-k')), IP: Array.from({ length: nAttn }, () => buf(nBlk * D * 2, S | CP, 'qsa-pool')),
    XK: buf(tmax * D * 4, S, 'qsa-xk'), XQ: buf(tmax * NQ * 4, S, 'qsa-xq'), IQ: buf(tmax * NQ * 4, S, 'qsa-q'),
    SC: buf(tmax * nBlk * 4, S, 'qsa-scores'), M: buf(tmax * MW * 4, S, 'qsa-mask'),
  };
  const now = { pos0: 0, sparse: false };
  const onlyIf = (recs, on) => recs.map((r) => { const s = r.size; return { ...r, size: (T, ns, want) => (now.sparse === on ? s(T, ns, want) : null) }; });
  let pQ, pA;
  const sp = (o, n) => ({ buffer: SP, offset: o * 4, size: n * 4 });
  return {
    bytes: nAttn * (ctx * D * 2 + nBlk * D * 2) + tmax * 4 * (D + 2 * NQ + nBlk + MW),
    // per-position buffers (sessions, webgpu.js): raw keys [ctx][D] f16, pooled keys [ctx / R][D] f16 per layer
    keys: { IK: B.IK, IP: B.IP, D, R },
    step(pos0, T) { now.pos0 = pos0; now.sparse = pos0 + T - 1 >= Q.topK + R - 1; },
    /** indexer records of attention layer L (lin: the program's matvec / matmul records) */
    recs(L, lin) {
      pQ ??= e.P.slot([Q.heads, 0, Q.topK / R, f2u(e.eps), MW, nBlk, f2u(1 / Math.sqrt(D)), 0]);
      const i = L.kvl;
      return [
        ...lin('qsa', L.ixk, XB, B.XK, dim, D),
        ...onlyIf(lin('qsa', L.ixq, XB, B.XQ, dim, NQ), true),
        { name: 'qsa', pipe: pipes.qsaPrep, bg: bg(pipes.qsaPrep, { 0: pQ, 1: B.XQ, 2: sp(L.ixn.q, D), 3: ROPE, 4: B.IQ, 5: B.IK[i], 6: B.XK, 8: STEP }), size: (T) => [now.sparse ? Q.heads + 1 : 1, T, 1] },
        { name: 'qsa', pipe: pipes.qsaPool, bg: bg(pipes.qsaPool, { 0: pQ, 1: B.IK[i], 2: sp(L.ixn.k, D), 3: ROPE, 4: B.IP[i], 8: STEP }),
          size: (T) => { const n = Math.floor((now.pos0 + T) / R) - Math.floor(now.pos0 / R); return n > 0 ? [n, 1, 1] : null; } },
        ...onlyIf([
          { name: 'qsa', pipe: pipes.qsaScore, bg: bg(pipes.qsaScore, { 0: pQ, 1: B.IQ, 2: B.IP[i], 3: B.SC, 8: STEP }), size: (T) => [Math.ceil(Math.floor((now.pos0 + T) / R) / 64), T, 1] },
          { name: 'qsa', pipe: pipes.qsaMask, bg: bg(pipes.qsaMask, { 0: pQ, 1: B.SC, 2: B.M, 8: STEP }), size: (T) => [T, 1, 1] },
        ], true),
      ];
    },
    /** the dense attention records `att` (decode: attn, prefill: attnp) + their masked twins, one of them per forward */
    attn(att, decode, pAttn, mq = false) {
      pA ??= e.P.slot([...pAttn.slice(0, 5), MW, 0, 0]);
      const m = att.map((r) => {
        const p = mq ? pipes.attnMmq : decode ? pipes.attnM : pipes.attnpM, e2 = { ...r.entries, 0: pA, 7: B.M };
        return { ...r, pipe: p, bg: bg(p, e2) };
      });
      return [...onlyIf(att, false), ...onlyIf(m, true)];
    },
  };
}
