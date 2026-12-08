// Slow but straightforward pure-JS Qwen3 / Qwen3.5 forward pass operating directly on
// GGUF bytes (Q8_0 / Q4_0 / Q4_1 / Q4_K / Q5_K / Q6_K rows dequantized on the fly, as llama.cpp's
// dequantize_row_*). Correctness oracle for the WAT kernels; not meant to be fast.
// Qwen3.5 (arch qwen35) follows llama.cpp's src/models/qwen35.cpp + delta-net-base.cpp + the
// ggml CPU ops (ssm_conv, gated_delta_net): Gated DeltaNet layers (causal conv1d over the qkv
// projection, SiLU, L2-normalized q / k, decay g = ssm_a * softplus(alpha + dt_bias), beta =
// sigmoid(beta), delta rule on a per-head [dv][dk] state, gated RMSNorm with silu(z), ssm_out) and
// full-attention layers with a sigmoid output gate (q projection = [q | gate] per head), QK-norm and
// partial NeoX RoPE (M-RoPE with equal t/h/w positions for text = plain RoPE on the rotary dims).
import { modelConfig, f16ToF32, readF32Tensor, GGML_TYPE } from './gguf.js';
import { dequantRow, ggufRowBytes } from './quants-ref.js';
import { kindOfType } from './quants.js';

function toU8(bytes) {
  if (bytes instanceof Uint8Array) return bytes;
  if (ArrayBuffer.isView(bytes)) return new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return new Uint8Array(bytes);
}

function rmsnorm(out, x, w, eps, off = 0, n = x.length) {
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[off + i] * x[off + i];
  const s = 1 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) out[off + i] = x[off + i] * s * w[i];
}

/**
 * @param {Uint8Array|ArrayBuffer} ggufBytes full GGUF file contents
 * @param {object} header result of parseGGUFHeader
 * @param {{maxSeq?: number}} [opts]
 */
export function createReferenceModel(ggufBytes, header, { maxSeq = 512 } = {}) {
  const u8 = toU8(ggufBytes);
  const i8 = new Int8Array(u8.buffer, u8.byteOffset, u8.byteLength);
  const config = modelConfig(header.metadata, header.tensors);
  const { nLayers, dim, nHeads, nKvHeads, headDim, hiddenDim, vocabSize, rmsEps: eps, ropeTheta } = config;
  const qwen35 = config.arch === 'qwen35';
  const qDim = nHeads * headDim;
  const kvDim = nKvHeads * headDim;
  const ropeDims = config.ropeDims ?? headDim;
  const half = ropeDims / 2;
  const S = config.ssm;

  const tensor = (name) => {
    const t = header.tensorMap.get(name);
    if (!t) throw new Error(`missing tensor ${name}`);
    return t;
  };
  const q8 = (name, cols, rows) => {
    const t = tensor(name);
    if (kindOfType(t.type) < 0 && ![0, 1, 30].includes(t.type)) throw new Error(`${name}: unsupported type ${t.typeName}`); // F32 / F16 / BF16: dequantRow
    if (t.dims[0] !== cols || (t.dims[1] ?? 1) !== rows) throw new Error(`${name}: dims [${t.dims}] != [${cols}, ${rows}]`);
    return t;
  };
  // rows [row0, row0 + n) of a merged GGUF matrix as a tensor record of its own
  const rows = (name, cols, row0, n) => {
    const t = tensor(name), rb = ggufRowBytes(t.type, cols);
    return { ...t, offset: t.offset + row0 * rb, dims: [cols, n], nelements: cols * n, nbytes: n * rb };
  };
  const f32 = (name) => readF32Tensor(u8, tensor(name));

  const tokEmbd = q8('token_embd.weight', dim, vocabSize);
  const output = header.tensorMap.has('output.weight') ? q8('output.weight', dim, vocabSize) : tokEmbd;
  const outputNorm = f32('output_norm.weight');
  const layers = [];
  for (let l = 0; l < nLayers; l++) {
    const p = `blk.${l}.`;
    const L = {
      attnNorm: f32(p + 'attn_norm.weight'),
      ffnNorm: f32(p + (qwen35 ? 'post_attention_norm.weight' : 'ffn_norm.weight')),
      wGate: q8(p + 'ffn_gate.weight', dim, hiddenDim),
      wUp: q8(p + 'ffn_up.weight', dim, hiddenDim),
      wDown: q8(p + 'ffn_down.weight', hiddenDim, dim),
    };
    if (qwen35 && config.layerTypes[l] === 'deltanet') {
      Object.assign(L, {
        type: 'deltanet',
        ...(S.merged ? {
          wqkv: rows(p + 'attn_qkv_gate.weight', dim, 0, S.convDim), wz: rows(p + 'attn_qkv_gate.weight', dim, S.convDim, S.inner),
          wBeta: rows(p + 'ssm_beta_alpha.weight', dim, 0, S.nV), wAlpha: rows(p + 'ssm_beta_alpha.weight', dim, S.nV, S.nV),
        } : {
          wqkv: q8(p + 'attn_qkv.weight', dim, S.convDim),
          wz: q8(p + 'attn_gate.weight', dim, S.inner),
          wBeta: q8(p + 'ssm_beta.weight', dim, S.nV),
          wAlpha: q8(p + 'ssm_alpha.weight', dim, S.nV),
        }),
        conv: f32(p + 'ssm_conv1d.weight'), // [convDim][convKernel]
        a: f32(p + 'ssm_a'), dtBias: f32(p + 'ssm_dt.bias'), ssmNorm: f32(p + 'ssm_norm.weight'),
        wOut: q8(p + 'ssm_out.weight', S.inner, dim),
      });
    } else {
      Object.assign(L, {
        type: 'attn',
        wq: q8(p + 'attn_q.weight', dim, qwen35 ? 2 * qDim : qDim),
        wk: q8(p + 'attn_k.weight', dim, kvDim),
        wv: q8(p + 'attn_v.weight', dim, kvDim),
        qNorm: f32(p + 'attn_q_norm.weight'),
        kNorm: f32(p + 'attn_k_norm.weight'),
        wo: q8(p + 'attn_output.weight', qDim, dim),
      });
    }
    layers.push(L);
  }

  // out[r] = sum_c W[r][c] * x[c], W a GGUF matrix (dims [cols, rows]): Q8_0 directly, other
  // types through a dequantized row.
  const wrow = new Float32Array(Math.max(dim, qDim, hiddenDim, S?.inner ?? 0));
  function matvec(out, t, x) {
    const cols = t.dims[0], rows = t.dims[1] ?? 1;
    if (t.type !== GGML_TYPE.Q8_0) {
      const rb = ggufRowBytes(t.type, cols), w = wrow.subarray(0, cols);
      for (let r = 0; r < rows; r++) {
        dequantRow(t.type, u8, t.offset + r * rb, cols, w);
        let acc = 0;
        for (let c = 0; c < cols; c++) acc += w[c] * x[c];
        out[r] = acc;
      }
      return;
    }
    const nb = cols >> 5;
    const rowBytes = nb * 34;
    for (let r = 0; r < rows; r++) {
      let o = t.offset + r * rowBytes;
      let acc = 0;
      for (let b = 0, xo = 0; b < nb; b++, o += 34, xo += 32) {
        const d = f16ToF32(u8[o] | (u8[o + 1] << 8));
        let s = 0;
        for (let j = 0; j < 32; j++) s += i8[o + 2 + j] * x[xo + j];
        acc += d * s;
      }
      out[r] = acc;
    }
  }

  const invFreq = new Float64Array(half);
  for (let i = 0; i < half; i++) invFreq[i] = Math.pow(ropeTheta, (-2 * i) / ropeDims);
  // NeoX-style RoPE: rotate pairs (i, i + ropeDims/2) of the first ropeDims dims of each head
  // (heads `stride` floats apart).
  function rope(v, nh, pos, stride = headDim) {
    for (let h = 0; h < nh; h++) {
      const base = h * stride;
      for (let i = 0; i < half; i++) {
        const a = pos * invFreq[i];
        const c = Math.cos(a), s = Math.sin(a);
        const x0 = v[base + i], x1 = v[base + i + half];
        v[base + i] = x0 * c - x1 * s;
        v[base + i + half] = x0 * s + x1 * c;
      }
    }
  }

  const x = new Float32Array(dim);
  const xb = new Float32Array(dim);
  const xb2 = new Float32Array(dim);
  const qg = new Float32Array(qwen35 ? 2 * qDim : qDim); // qwen35: [q | gate] per head
  const k = new Float32Array(kvDim);
  const v = new Float32Array(kvDim);
  const att = new Float32Array(Math.max(qDim, S?.inner ?? 0));
  const scores = new Float32Array(maxSeq);
  const hb = new Float32Array(hiddenDim);
  const hb2 = new Float32Array(hiddenDim);
  const keyCache = layers.map((L) => (L.type === 'attn' ? new Float32Array(maxSeq * kvDim) : null));
  const valCache = layers.map((L) => (L.type === 'attn' ? new Float32Array(maxSeq * kvDim) : null));
  const scale = 1 / Math.sqrt(headDim);
  const group = nHeads / nKvHeads;
  const qs = qwen35 ? 2 * headDim : headDim; // stride of q heads in qg
  // Gated DeltaNet: conv state = the last convKernel-1 inputs per channel (oldest first), ssm state
  // per value head [dv][dk] (row j = value dim j, as ggml's transposed s_out)
  const nk1 = S ? S.convKernel - 1 : 0;
  const convState = layers.map((L) => (L.type === 'deltanet' ? new Float32Array(nk1 * S.convDim) : null));
  const ssmState = layers.map((L) => (L.type === 'deltanet' ? new Float32Array(S.nV * S.headV * S.headK) : null));
  const qkvc = S ? new Float32Array(S.convDim) : null, convOut = S ? new Float32Array(S.convDim) : null;
  const z = S ? new Float32Array(S.inner) : null, ba = S ? new Float32Array(S.nV) : null, al = S ? new Float32Array(S.nV) : null;
  const silu = (g) => g / (1 + Math.exp(-g));
  const softplus = (u) => (u > 20 ? u : Math.log1p(Math.exp(u)));

  function attention(l, L, pos) {
    matvec(qg, L.wq, xb);
    matvec(k, L.wk, xb);
    matvec(v, L.wv, xb);
    for (let h = 0; h < nHeads; h++) rmsnorm(qg, qg, L.qNorm, eps, h * qs, headDim);
    for (let h = 0; h < nKvHeads; h++) rmsnorm(k, k, L.kNorm, eps, h * headDim, headDim);
    rope(qg, nHeads, pos, qs);
    rope(k, nKvHeads, pos);
    keyCache[l].set(k, pos * kvDim);
    valCache[l].set(v, pos * kvDim);

    const kc = keyCache[l], vc = valCache[l];
    for (let h = 0; h < nHeads; h++) {
      const qo = h * qs, ao = h * headDim;
      const kvo = Math.floor(h / group) * headDim;
      let max = -Infinity;
      for (let t = 0; t <= pos; t++) {
        let s = 0;
        const ko = t * kvDim + kvo;
        for (let i = 0; i < headDim; i++) s += qg[qo + i] * kc[ko + i];
        s *= scale;
        scores[t] = s;
        if (s > max) max = s;
      }
      let sum = 0;
      for (let t = 0; t <= pos; t++) { scores[t] = Math.exp(scores[t] - max); sum += scores[t]; }
      for (let i = 0; i < headDim; i++) att[ao + i] = 0;
      for (let t = 0; t <= pos; t++) {
        const w = scores[t] / sum;
        const vo = t * kvDim + kvo;
        for (let i = 0; i < headDim; i++) att[ao + i] += w * vc[vo + i];
      }
      if (qwen35) for (let i = 0; i < headDim; i++) att[ao + i] *= 1 / (1 + Math.exp(-qg[qo + headDim + i]));
    }
    matvec(xb2, L.wo, att.subarray(0, qDim));
  }

  function deltanet(l, L) {
    const { convDim, headK: dk, headV: dv, nK, nV, inner, convKernel: K } = S;
    matvec(qkvc, L.wqkv, xb);
    matvec(z, L.wz, xb);
    matvec(ba, L.wBeta, xb);
    matvec(al, L.wAlpha, xb);
    // causal depthwise conv over [state | x] (ggml_ssm_conv), then SiLU; state <- last K-1 inputs
    const cs = convState[l];
    for (let c = 0; c < convDim; c++) {
      let s = 0;
      for (let i = 0; i < nk1; i++) s += cs[i * convDim + c] * L.conv[c * K + i];
      s += qkvc[c] * L.conv[c * K + nk1];
      convOut[c] = silu(s);
      for (let i = 0; i < nk1 - 1; i++) cs[i * convDim + c] = cs[(i + 1) * convDim + c];
      cs[(nk1 - 1) * convDim + c] = qkvc[c];
    }
    // q = conv[0, nK*dk), k = conv[nK*dk, 2*nK*dk), v = conv[2*nK*dk, convDim); L2-normalize q, k per head
    const l2 = (o, n) => {
      let ss = 0;
      for (let i = 0; i < n; i++) ss += convOut[o + i] * convOut[o + i];
      const r = 1 / Math.sqrt(ss + eps);
      for (let i = 0; i < n; i++) convOut[o + i] *= r;
    };
    for (let h = 0; h < 2 * nK; h++) l2(h * dk, dk);
    const st = ssmState[l], sc = 1 / Math.sqrt(dv);
    for (let h = 0; h < nV; h++) {
      const kh = h % nK, qo = kh * dk, ko = nK * dk + kh * dk, vo = 2 * nK * dk + h * dv;
      const beta = 1 / (1 + Math.exp(-ba[h]));
      const decay = Math.exp(L.a[h] * softplus(al[h] + L.dtBias[h]));
      for (let j = 0; j < dv; j++) {
        const row = h * dv * dk + j * dk;
        let kv = 0;
        for (let i = 0; i < dk; i++) { st[row + i] *= decay; kv += st[row + i] * convOut[ko + i]; }
        const delta = (convOut[vo + j] - kv) * beta;
        let o = 0;
        for (let i = 0; i < dk; i++) { st[row + i] += convOut[ko + i] * delta; o += st[row + i] * convOut[qo + i]; }
        att[h * dv + j] = o * sc;
      }
      // gated RMSNorm: norm(o) * ssm_norm * silu(z)
      rmsnorm(att, att, L.ssmNorm, eps, h * dv, dv);
      for (let j = 0; j < dv; j++) att[h * dv + j] *= silu(z[h * dv + j]);
    }
    matvec(xb2, L.wOut, att.subarray(0, inner));
  }

  /**
   * Run one token at position `pos` (positions must be fed in order from 0; pos 0 clears the
   * recurrent states). `onLayer(l, x)` optionally observes the residual stream after each layer.
   */
  function forward(token, pos, { onLayer } = {}) {
    if (pos >= maxSeq) throw new Error(`pos ${pos} >= maxSeq ${maxSeq}`);
    if (pos === 0) resetStates();
    dequantRow(tokEmbd.type, u8, tokEmbd.offset + token * ggufRowBytes(tokEmbd.type, dim), dim, x);

    for (let l = 0; l < nLayers; l++) {
      const L = layers[l];
      rmsnorm(xb, x, L.attnNorm, eps);
      if (L.type === 'deltanet') deltanet(l, L); else attention(l, L, pos);
      for (let i = 0; i < dim; i++) x[i] += xb2[i];

      rmsnorm(xb, x, L.ffnNorm, eps);
      matvec(hb, L.wGate, xb);
      matvec(hb2, L.wUp, xb);
      for (let i = 0; i < hiddenDim; i++) hb[i] = silu(hb[i]) * hb2[i];
      matvec(xb2, L.wDown, hb);
      for (let i = 0; i < dim; i++) x[i] += xb2[i];
      onLayer?.(l, x);
    }

    rmsnorm(xb, x, outputNorm, eps);
    const logits = new Float32Array(vocabSize);
    matvec(logits, output, xb);
    return logits;
  }

  function resetStates() {
    for (const c of convState) c?.fill(0);
    for (const c of ssmState) c?.fill(0);
  }
  function reset() {
    for (const c of keyCache) c?.fill(0);
    for (const c of valCache) c?.fill(0);
    resetStates();
  }

  return { config, forward, reset };
}

/** Index of the largest logit. */
export function argmax(logits) {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  return best;
}

/** Top-k [{id, logit}] sorted descending. */
export function topK(logits, k) {
  const out = [];
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (out.length < k || v > out[out.length - 1].logit) {
      out.push({ id: i, logit: v });
      out.sort((a, b) => b.logit - a.logit);
      if (out.length > k) out.pop();
    }
  }
  return out;
}
