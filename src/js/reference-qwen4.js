// Slow pure-JS forward pass of Qwen4 MoE (GGUF arch qwen4exp), the correctness oracle of the engines.
// Follows llama.cpp src/models/qwen4exp.cpp (+ delta-net-base.cpp, llama-graph.cpp build_moe_ffn, the ggml CPU
// ops) step by step, incl. the QSA sparse-attention indexer (dense while a token sees <= indexer.top_k keys;
// opts.qsa.topK overrides top_k, as llama.cpp --override-kv qwen4exp.attention.indexer.top_k=int:N).
//
//   residual: hc = 4 parallel streams of dim (all = the token embedding at the start)
//   per layer: [PLE n-gram embedding in its layer] -> hc mix -> Gated DeltaNet | gated attention -> hc combine
//              -> hc mix -> MoE (softmax router, top-8 renormalized) + sigmoid-gated shared expert -> hc combine
//   hc mix(res):  xn[s] = rmsnorm(res[s]) * norm[s];  [lo | inject] = W_down_inject . xn / hc;
//                 gate = W_up . silu(lo);  out = mean_s(xn[s] * sigmoid(gate[s]))
//   hc combine:   res[s] += out * 2 * sigmoid(inject[s])
//   head:         logits = output . hc_mix(res, output_hc_*)   (no output_norm)
//
// Weights are read on demand through `read(tensor, byteOffset, byteLength)` (the model is 35 GB):
// dense matrices are dequantized to f32 once (cacheF32), experts per use (LRU of f32 experts).
import { modelConfig, pleRows } from './gguf.js';
export { pleRows };
import { dequantRow, ggufRowBytes } from './quants-ref.js';
import { f16Round } from './q8.js';

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const bf16Round = (x) => { const u = new Uint32Array(Float32Array.of(x).buffer)[0]; return new Float32Array(Uint32Array.of(((u + 0x7fff + ((u >>> 16) & 1)) >>> 16) << 16).buffer)[0]; };
const silu = (x) => x / (1 + Math.exp(-x));
const softplus = (u) => (u > 20 ? u : Math.log1p(Math.exp(u)));

function rmsnorm(out, x, w, eps, off = 0, n = x.length, woff = 0) {
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[off + i] * x[off + i];
  const s = 1 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) out[off + i] = x[off + i] * s * w[woff + i];
}

/**
 * @param {object} header merged GGUF header (gguf.js mergeSplitHeaders)
 * @param {(t: object, off: number, len: number) => Uint8Array} read bytes [off, off + len) of tensor t's data
 */
export function createQwen4Reference(header, read, { maxSeq = 512, cacheF32 = true, expertCache = 512, qsa } = {}) {
  const cfg = modelConfig(header.metadata, header.tensors);
  if (cfg.arch !== 'qwen4exp') throw new Error(`not a qwen4exp model: ${cfg.arch}`);
  const { nLayers, dim, nHeads, nKvHeads, headDim, vocabSize, rmsEps: eps, ropeTheta } = cfg;
  const S = cfg.ssm, HC = cfg.hc.n, R = cfg.hc.rank, M = cfg.moe, P = cfg.ple;
  const hcDim = HC * dim, qDim = nHeads * headDim, kvDim = nKvHeads * headDim;
  const rd = cfg.ropeDims, half = rd / 2;
  const T = (name) => { const t = header.tensorMap.get(name); if (!t) throw new Error(`missing tensor ${name}`); return t; };

  // dense matrix (rows x cols, GGUF dims [cols, rows]) -> { rows, cols, row(r) or f32 }
  const cache = new Map();
  function dense(name, row0 = 0, nRows) {
    const t = T(name), cols = t.dims[0], rows = nRows ?? (t.nelements / cols);
    const key = `${name}:${row0}:${rows}`;
    if (cacheF32 && cache.has(key)) return cache.get(key);
    const rb = ggufRowBytes(t.type, cols), bytes = read(t, row0 * rb, rows * rb), w = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r++) dequantRow(t.type, bytes, r * rb, cols, w.subarray(r * cols, (r + 1) * cols));
    const m = { rows, cols, w };
    if (cacheF32) cache.set(key, m);
    return m;
  }
  const f32 = (name) => { const t = T(name), out = new Float32Array(t.nelements); dequantRow(t.type, read(t, 0, t.nbytes), 0, t.nelements, out); return out; };
  function matvec(out, m, x, xoff = 0) {
    const { rows, cols, w } = m;
    for (let r = 0, o = 0; r < rows; r++, o += cols) {
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      for (let c = 0; c < cols; c += 4) { a0 += w[o + c] * x[xoff + c]; a1 += w[o + c + 1] * x[xoff + c + 1]; a2 += w[o + c + 2] * x[xoff + c + 2]; a3 += w[o + c + 3] * x[xoff + c + 3]; }
      out[r] = (a0 + a1) + (a2 + a3);
    }
    return out;
  }
  // experts: rows [e*n, (e+1)*n) of a stacked [nExpert * n, cols] tensor, LRU of dequantized experts
  const lru = new Map();
  function expert(name, e, n) {
    const key = `${name}:${e}`;
    let m = lru.get(key);
    if (m) { lru.delete(key); lru.set(key, m); return m; }
    const t = T(name), cols = t.dims[0], rb = ggufRowBytes(t.type, cols), bytes = read(t, e * n * rb, n * rb), w = new Float32Array(n * cols);
    for (let r = 0; r < n; r++) dequantRow(t.type, bytes, r * rb, cols, w.subarray(r * cols, (r + 1) * cols));
    m = { rows: n, cols, w };
    lru.set(key, m);
    if (lru.size > expertCache) lru.delete(lru.keys().next().value);
    return m;
  }

  const layers = [];
  for (let l = 0; l < nLayers; l++) {
    const b = `blk.${l}.`;
    const L = {
      type: cfg.layerTypes[l],
      hcAttnNorm: f32(b + 'hc_attn_norm.weight'), hcFfnNorm: f32(b + 'hc_ffn_norm.weight'),
      routerName: b + 'ffn_gate_inp.weight', shGate: f32(b + 'ffn_gate_inp_shexp.weight'),
    };
    if (L.type === 'deltanet') Object.assign(L, { conv: f32(b + 'ssm_conv1d.weight'), a: f32(b + 'ssm_a'), dtBias: f32(b + 'ssm_dt.bias'), ssmNorm: f32(b + 'ssm_norm.weight') });
    else Object.assign(L, { qNorm: f32(b + 'attn_q_norm.weight'), kNorm: f32(b + 'attn_k_norm.weight') });
    if (P && l === P.layer) Object.assign(L, { pleNormKey: f32(b + 'ple_norm_key.weight'), pleNormQuery: f32(b + 'ple_norm_query.weight'), pleNormConv: f32(b + 'ple_norm_conv.weight'), pleConv: f32(b + 'ple_conv1d.weight') });
    layers.push(L);
  }
  const headNorm = f32('output_hc_norm.weight');
  const invFreq = Float64Array.from({ length: half }, (_, i) => Math.pow(ropeTheta, (-2 * i) / rd));
  function rope(v, nh, pos, stride) {
    for (let h = 0; h < nh; h++) {
      const base = h * stride;
      for (let i = 0; i < half; i++) {
        const a = pos * invFreq[i], c = Math.cos(a), s = Math.sin(a), x0 = v[base + i], x1 = v[base + i + half];
        v[base + i] = x0 * c - x1 * s;
        v[base + i + half] = x0 * s + x1 * c;
      }
    }
  }

  const res = new Float32Array(hcDim), xn = new Float32Array(hcDim), loInj = new Float32Array(R + HC), gate = new Float32Array(hcDim);
  const cur = new Float32Array(dim), out = new Float32Array(dim), inject = new Float32Array(HC);
  // hc mix of res with gammas `norm` (GGUF [dim * hc]); returns the inject weights in `inject` (if any)
  function hcMix(norm, downName, upName, withInject) {
    for (let s = 0; s < HC; s++) rmsnorm(xn, res, norm, eps, s * dim, dim, s * dim);
    const down = dense(downName);
    matvec(loInj, down, xn);
    for (let i = 0; i < down.rows; i++) loInj[i] /= HC;
    const lo = loInj.subarray(0, R).map(silu);
    matvec(gate, dense(upName), lo);
    cur.fill(0);
    for (let s = 0; s < HC; s++) for (let i = 0; i < dim; i++) cur[i] += xn[s * dim + i] * sigmoid(gate[s * dim + i]);
    for (let i = 0; i < dim; i++) cur[i] /= HC;
    if (withInject) for (let s = 0; s < HC; s++) inject[s] = loInj[R + s];
  }
  function hcCombine(y) {
    for (let s = 0; s < HC; s++) {
      const w = 2 * sigmoid(inject[s]);
      for (let i = 0; i < dim; i++) res[s * dim + i] += y[i] * w;
    }
  }

  // ---- QSA indexer (llama.cpp build_qsa_sel + llama_memory_hybrid_idx, single sequence): per token a raw key
  // (k_proj, no norm / rope, stored f16 as in the idx cache); blocks of `ratio` consecutive cells are pooled when
  // complete: mean of the raw keys -> RMSNorm (k_norm) -> RoPE at the block's first position -> f16. A token at
  // position p sees the (p+1)/ratio complete blocks; with more than top_k/ratio of them it attends to the cells of
  // the top_k/ratio blocks of highest score sum_h relu(q_h . pooled) / sqrt(key_len) (q = RoPE(RMSNorm(q_proj x)) per
  // head) plus its incomplete tail block; otherwise to every cell (dense).
  const IX = cfg.indexer?.ratio > 0 ? { ...cfg.indexer, topK: qsa?.topK ?? cfg.indexer.topK } : null;
  const ixRaw = IX ? layers.map((L) => (L.type === 'attn' ? new Float32Array(maxSeq * IX.keyLen) : null)) : null;
  const ixPool = IX ? layers.map((L) => (L.type === 'attn' ? new Float32Array(Math.ceil(maxSeq / IX.ratio) * IX.keyLen) : null)) : null;
  const ixq = IX ? new Float32Array(IX.heads * IX.keyLen) : null;
  for (const [l, L] of layers.entries()) {
    if (IX && L.type === 'attn') Object.assign(L, { ixQNorm: f32(`blk.${l}.indexer.q_norm.weight`), ixKNorm: f32(`blk.${l}.indexer.k_norm.weight`) });
  }
  let lastSel = null;
  /** Cells attended by the token at pos in attention layer l (null: all of [0, pos]). */
  function qsaSelect(l, L, pos) {
    const b = `blk.${l}.`, D = IX.keyLen, R = IX.ratio, raw = ixRaw[l], pool = ixPool[l];
    // qsa.bf16: the indexer input rounded to bf16 (llama.cpp CPU: BF16 weights take bf16 activations)
    const xin = qsa?.bf16 ? cur.map(bf16Round) : cur;
    const kr = matvec(new Float32Array(D), dense(b + 'indexer.k_proj.weight'), xin);
    for (let i = 0; i < D; i++) raw[pos * D + i] = f16Round(kr[i]);
    if ((pos + 1) % R === 0) {
      const blk = (pos + 1) / R - 1, pk = new Float32Array(D);
      for (let j = 0; j < R; j++) for (let i = 0; i < D; i++) pk[i] = Math.fround(pk[i] + raw[(blk * R + j) * D + i]);
      for (let i = 0; i < D; i++) pk[i] = Math.fround(pk[i] * (1 / R));
      rmsnorm(pk, pk, L.ixKNorm, eps);
      rope(pk, 1, blk * R, D);
      for (let i = 0; i < D; i++) pool[blk * D + i] = f16Round(pk[i]);
    }
    const nv = Math.floor((pos + 1) / R), nTop = Math.floor(IX.topK / R);
    if (nv <= nTop) return null;
    matvec(ixq, dense(b + 'indexer.q_proj.weight'), xin);
    for (let h = 0; h < IX.heads; h++) rmsnorm(ixq, ixq, L.ixQNorm, eps, h * D, D);
    rope(ixq, IX.heads, pos, D);
    const sc = new Float64Array(nv), w = 1 / Math.sqrt(D);
    for (let k = 0; k < nv; k++) {
      let s = 0;
      for (let h = 0; h < IX.heads; h++) {
        let d = 0;
        for (let i = 0; i < D; i++) d += ixq[h * D + i] * pool[k * D + i];
        s += Math.max(d, 0) * w;
      }
      sc[k] = s;
    }
    // ties: lower block first
    const order = Array.from({ length: nv }, (_, k) => k).sort((a, c) => sc[c] - sc[a] || a - c);
    const cells = [];
    for (const k of order.slice(0, nTop)) for (let j = 0; j < R; j++) cells.push(k * R + j);
    for (let p = nv * R; p <= pos; p++) cells.push(p);
    return cells.sort((a, c) => a - c);
  }

  // ---- attention (gated q, QK-norm, partial RoPE; QSA cell selection past indexer.top_k keys)
  const keyCache = layers.map((L) => (L.type === 'attn' ? new Float32Array(maxSeq * kvDim) : null));
  const valCache = layers.map((L) => (L.type === 'attn' ? new Float32Array(maxSeq * kvDim) : null));
  const qg = new Float32Array(2 * qDim), kk = new Float32Array(kvDim), vv = new Float32Array(kvDim), att = new Float32Array(Math.max(qDim, S.inner)), scores = new Float32Array(maxSeq);
  function attention(l, L, pos) {
    const b = `blk.${l}.`;
    const sel = IX ? qsaSelect(l, L, pos) : null;
    lastSel = sel;
    const cells = sel ?? Array.from({ length: pos + 1 }, (_, t) => t);
    matvec(qg, dense(b + 'attn_q.weight'), cur);
    matvec(kk, dense(b + 'attn_k.weight'), cur);
    matvec(vv, dense(b + 'attn_v.weight'), cur);
    const qs = 2 * headDim;
    for (let h = 0; h < nHeads; h++) rmsnorm(qg, qg, L.qNorm, eps, h * qs, headDim);
    for (let h = 0; h < nKvHeads; h++) rmsnorm(kk, kk, L.kNorm, eps, h * headDim, headDim);
    rope(qg, nHeads, pos, qs);
    rope(kk, nKvHeads, pos, headDim);
    keyCache[l].set(kk, pos * kvDim);
    valCache[l].set(vv, pos * kvDim);
    const kc = keyCache[l], vc = valCache[l], scale = 1 / Math.sqrt(headDim), group = nHeads / nKvHeads;
    for (let h = 0; h < nHeads; h++) {
      const qo = h * qs, ao = h * headDim, kvo = Math.floor(h / group) * headDim;
      let max = -Infinity;
      for (const t of cells) {
        let s = 0;
        for (let i = 0; i < headDim; i++) s += qg[qo + i] * kc[t * kvDim + kvo + i];
        scores[t] = s * scale;
        if (scores[t] > max) max = scores[t];
      }
      let sum = 0;
      for (const t of cells) { scores[t] = Math.exp(scores[t] - max); sum += scores[t]; }
      for (let i = 0; i < headDim; i++) att[ao + i] = 0;
      for (const t of cells) { const w = scores[t] / sum; for (let i = 0; i < headDim; i++) att[ao + i] += w * vc[t * kvDim + kvo + i]; }
      for (let i = 0; i < headDim; i++) att[ao + i] *= sigmoid(qg[qo + headDim + i]);
    }
    matvec(out, dense(b + 'attn_output.weight'), att);
  }

  // ---- Gated DeltaNet (as Qwen3.5, sigmoid output gate)
  const nk1 = S.convKernel - 1;
  const convState = layers.map((L) => (L.type === 'deltanet' ? new Float32Array(nk1 * S.convDim) : null));
  const ssmState = layers.map((L) => (L.type === 'deltanet' ? new Float32Array(S.nV * S.headV * S.headK) : null));
  const qkvz = new Float32Array(S.convDim + S.inner), convOut = new Float32Array(S.convDim), ba = new Float32Array(2 * S.nV);
  function deltanet(l, L) {
    const b = `blk.${l}.`, { convDim, headK: dk, headV: dv, nK, nV, inner, convKernel: K } = S;
    matvec(qkvz, dense(b + 'attn_qkv_gate.weight'), cur);
    matvec(ba, dense(b + 'ssm_beta_alpha.weight'), cur);
    const cs = convState[l];
    for (let c = 0; c < convDim; c++) {
      let s = 0;
      for (let i = 0; i < nk1; i++) s += cs[i * convDim + c] * L.conv[c * K + i];
      s += qkvz[c] * L.conv[c * K + nk1];
      convOut[c] = silu(s);
      for (let i = 0; i < nk1 - 1; i++) cs[i * convDim + c] = cs[(i + 1) * convDim + c];
      cs[(nk1 - 1) * convDim + c] = qkvz[c];
    }
    for (let h = 0; h < 2 * nK; h++) {
      let ss = 0;
      for (let i = 0; i < dk; i++) ss += convOut[h * dk + i] ** 2;
      const r = 1 / Math.sqrt(ss + eps);
      for (let i = 0; i < dk; i++) convOut[h * dk + i] *= r;
    }
    const st = ssmState[l], sc = 1 / Math.sqrt(dv);
    for (let h = 0; h < nV; h++) {
      const kh = h % nK, qo = kh * dk, ko = nK * dk + kh * dk, vo = 2 * nK * dk + h * dv;
      const beta = sigmoid(ba[h]), decay = Math.exp(L.a[h] * softplus(ba[nV + h] + L.dtBias[h]));
      for (let j = 0; j < dv; j++) {
        const row = h * dv * dk + j * dk;
        let kv = 0;
        for (let i = 0; i < dk; i++) { st[row + i] *= decay; kv += st[row + i] * convOut[ko + i]; }
        const delta = (convOut[vo + j] - kv) * beta;
        let o = 0;
        for (let i = 0; i < dk; i++) { st[row + i] += convOut[ko + i] * delta; o += st[row + i] * convOut[qo + i]; }
        att[h * dv + j] = o * sc;
      }
      rmsnorm(att, att, L.ssmNorm, eps, h * dv, dv);
      for (let j = 0; j < dv; j++) att[h * dv + j] *= sigmoid(qkvz[convDim + h * dv + j]);
    }
    matvec(out, dense(b + 'ssm_out.weight'), att.subarray(0, inner));
  }

  // ---- MoE FFN
  const logitsR = new Float32Array(M.nExpert), g1 = new Float32Array(Math.max(M.ffExp, M.ffShexp)), u1 = new Float32Array(g1.length), y1 = new Float32Array(dim);
  let lastRoute = null;
  function moe(l, L) {
    const b = `blk.${l}.`;
    matvec(logitsR, dense(L.routerName), cur);
    let max = -Infinity;
    for (const v of logitsR) if (v > max) max = v;
    let sum = 0;
    const probs = new Float32Array(M.nExpert);
    for (let e = 0; e < M.nExpert; e++) { probs[e] = Math.exp(logitsR[e] - max); sum += probs[e]; }
    for (let e = 0; e < M.nExpert; e++) probs[e] /= sum;
    const order = Array.from({ length: M.nExpert }, (_, e) => e).sort((a, c) => probs[c] - probs[a] || a - c);
    const sel = order.slice(0, M.nUsed);
    let ws = 0;
    for (const e of sel) ws += probs[e];
    ws = Math.max(ws, 6.103515625e-5);
    lastRoute = sel.map((e) => [e, probs[e] / ws]);
    out.fill(0);
    const ffn = (gm, um, dm, w) => {
      matvec(g1, gm, cur); matvec(u1, um, cur);
      for (let i = 0; i < gm.rows; i++) g1[i] = silu(g1[i]) * u1[i];
      matvec(y1, dm, g1);
      for (let i = 0; i < dim; i++) out[i] += w * y1[i];
    };
    for (const [e, w] of lastRoute) ffn(expert(b + 'ffn_gate_exps.weight', e, M.ffExp), expert(b + 'ffn_up_exps.weight', e, M.ffExp), expert(b + 'ffn_down_exps.weight', e, dim), w);
    let sg = 0;
    for (let i = 0; i < dim; i++) sg += L.shGate[i] * cur[i];
    ffn(dense(b + 'ffn_gate_shexp.weight'), dense(b + 'ffn_up_shexp.weight'), dense(b + 'ffn_down_shexp.weight'), sigmoid(sg));
  }

  // ---- PLE n-gram hash embedding (one layer)
  const pleHist = P ? new Float32Array((P.conv - 1) * P.nGram * hcDim) : null; // last (conv-1)*nGram normalized inputs, oldest first
  const tokHist = [];
  function ple(L, token) {
    const pt = T('per_layer_token_embd.weight'), rb = ggufRowBytes(pt.type, P.headDim);
    const rows = pleRows(P, token, [...tokHist].reverse());
    const emb = new Float32Array(P.heads * P.headDim);
    rows.forEach((r, h) => dequantRow(pt.type, read(pt, r * rb, rb), 0, P.headDim, emb.subarray(h * P.headDim, (h + 1) * P.headDim)));
    const b = `blk.${P.layer}.`, key = matvec(new Float32Array(hcDim), dense(b + 'ple_key.weight'), emb), value = matvec(new Float32Array(dim), dense(b + 'ple_value.weight'), emb);
    const kn = new Float32Array(hcDim), qn = new Float32Array(hcDim), gated = new Float32Array(hcDim), nrm = new Float32Array(hcDim);
    for (let s = 0; s < HC; s++) {
      rmsnorm(kn, key, L.pleNormKey, eps, s * dim, dim, s * dim);
      rmsnorm(qn, res, L.pleNormQuery, eps, s * dim, dim, s * dim);
      let d = 0;
      for (let i = 0; i < dim; i++) d += kn[s * dim + i] * qn[s * dim + i];
      d /= Math.sqrt(dim);
      const g = sigmoid(Math.sign(d) * Math.sqrt(Math.max(Math.abs(d), 1e-6)));
      for (let i = 0; i < dim; i++) gated[s * dim + i] = value[i] * g;
      rmsnorm(nrm, gated, L.pleNormConv, eps, s * dim, dim, s * dim);
    }
    // depthwise causal conv, dilation nGram: out[c] = sum_k w[c][k] * x[c][t - (K-1-k)*nGram], then SiLU
    const K = P.conv, H = (K - 1) * P.nGram;
    for (let c = 0; c < hcDim; c++) {
      let acc = 0;
      for (let k = 0; k < K; k++) {
        const back = (K - 1 - k) * P.nGram;
        acc += L.pleConv[c * K + k] * (back === 0 ? nrm[c] : pleHist[(H - back) * hcDim + c]);
      }
      res[c] += gated[c] + silu(acc);
    }
    pleHist.copyWithin(0, hcDim);
    pleHist.set(nrm, (H - 1) * hcDim);
  }

  function resetStates() {
    for (const c of convState) c?.fill(0);
    for (const c of ssmState) c?.fill(0);
    pleHist?.fill(0);
    tokHist.length = 0;
  }

  const tokEmbd = T('token_embd.weight'), embRb = ggufRowBytes(tokEmbd.type, dim);
  /** One token at position pos (positions in order from 0). opts.onLayer(l, res) observes the hc residual. */
  function forward(token, pos, { onLayer, routes } = {}) {
    if (pos >= maxSeq) throw new Error(`pos ${pos} >= maxSeq ${maxSeq}`);
    if (pos === 0) resetStates();
    dequantRow(tokEmbd.type, read(tokEmbd, token * embRb, embRb), 0, dim, cur);
    for (let s = 0; s < HC; s++) res.set(cur, s * dim);
    for (let l = 0; l < nLayers; l++) {
      const L = layers[l], b = `blk.${l}.`;
      if (P && l === P.layer) ple(L, token);
      hcMix(L.hcAttnNorm, b + 'hc_attn_down_inject.weight', b + 'hc_attn_up.weight', true);
      if (L.type === 'deltanet') deltanet(l, L); else attention(l, L, pos);
      hcCombine(out);
      hcMix(L.hcFfnNorm, b + 'hc_ffn_down_inject.weight', b + 'hc_ffn_up.weight', true);
      moe(l, L);
      routes?.push(lastRoute);
      hcCombine(out);
      onLayer?.(l, res);
    }
    if (P) { tokHist.push(token); if (tokHist.length > P.nGram) tokHist.shift(); }
    hcMix(headNorm, 'output_hc_down.weight', 'output_hc_up.weight', false);
    const logits = new Float32Array(vocabSize);
    matvec(logits, dense('output.weight'), cur);
    return logits;
  }
  return { config: cfg, forward, lastSelection: () => lastSel, reset: () => { for (const c of keyCache) c?.fill(0); for (const c of valCache) c?.fill(0); for (const c of ixRaw ?? []) c?.fill(0); resetStates(); } };
}
