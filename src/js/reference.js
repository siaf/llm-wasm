// Slow but straightforward pure-JS Qwen3 forward pass operating directly on
// GGUF bytes (Q8_0 / Q4_0 / Q4_1 / Q4_K / Q6_K rows dequantized on the fly, as llama.cpp's
// dequantize_row_*). Correctness oracle for the WAT kernels; not meant to be fast.
import { qwen3Config, f16ToF32, readF32Tensor, GGML_TYPE } from './gguf.js';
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
  const config = qwen3Config(header.metadata, header.tensors);
  const { nLayers, dim, nHeads, nKvHeads, headDim, hiddenDim, vocabSize, rmsEps: eps, ropeTheta } = config;
  const qDim = nHeads * headDim;
  const kvDim = nKvHeads * headDim;
  const half = headDim / 2;

  const tensor = (name) => {
    const t = header.tensorMap.get(name);
    if (!t) throw new Error(`missing tensor ${name}`);
    return t;
  };
  const q8 = (name, cols, rows) => {
    const t = tensor(name);
    if (kindOfType(t.type) < 0) throw new Error(`${name}: unsupported type ${t.typeName}`);
    if (t.dims[0] !== cols || (t.dims[1] ?? 1) !== rows) throw new Error(`${name}: dims [${t.dims}] != [${cols}, ${rows}]`);
    return t;
  };
  const f32 = (name) => readF32Tensor(u8, tensor(name));

  const tokEmbd = q8('token_embd.weight', dim, vocabSize);
  const output = header.tensorMap.has('output.weight') ? q8('output.weight', dim, vocabSize) : tokEmbd;
  const outputNorm = f32('output_norm.weight');
  const layers = [];
  for (let l = 0; l < nLayers; l++) {
    const p = `blk.${l}.`;
    layers.push({
      attnNorm: f32(p + 'attn_norm.weight'),
      wq: q8(p + 'attn_q.weight', dim, qDim),
      wk: q8(p + 'attn_k.weight', dim, kvDim),
      wv: q8(p + 'attn_v.weight', dim, kvDim),
      qNorm: f32(p + 'attn_q_norm.weight'),
      kNorm: f32(p + 'attn_k_norm.weight'),
      wo: q8(p + 'attn_output.weight', qDim, dim),
      ffnNorm: f32(p + 'ffn_norm.weight'),
      wGate: q8(p + 'ffn_gate.weight', dim, hiddenDim),
      wUp: q8(p + 'ffn_up.weight', dim, hiddenDim),
      wDown: q8(p + 'ffn_down.weight', hiddenDim, dim),
    });
  }

  // out[r] = sum_c W[r][c] * x[c], W a GGUF matrix (dims [cols, rows]): Q8_0 directly, other
  // types through a dequantized row.
  const wrow = new Float32Array(Math.max(dim, qDim, hiddenDim));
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
  for (let i = 0; i < half; i++) invFreq[i] = Math.pow(ropeTheta, (-2 * i) / headDim);
  // NeoX-style RoPE: rotate pairs (i, i + headDim/2) within each head.
  function rope(v, nh, pos) {
    for (let h = 0; h < nh; h++) {
      const base = h * headDim;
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
  const q = new Float32Array(qDim);
  const k = new Float32Array(kvDim);
  const v = new Float32Array(kvDim);
  const att = new Float32Array(qDim);
  const scores = new Float32Array(maxSeq);
  const hb = new Float32Array(hiddenDim);
  const hb2 = new Float32Array(hiddenDim);
  const keyCache = layers.map(() => new Float32Array(maxSeq * kvDim));
  const valCache = layers.map(() => new Float32Array(maxSeq * kvDim));
  const scale = 1 / Math.sqrt(headDim);
  const group = nHeads / nKvHeads;

  /**
   * Run one token at position `pos` (positions must be fed in order from 0).
   * `onLayer(l, x)` optionally observes the residual stream after each layer.
   */
  function forward(token, pos, { onLayer } = {}) {
    if (pos >= maxSeq) throw new Error(`pos ${pos} >= maxSeq ${maxSeq}`);
    dequantRow(tokEmbd.type, u8, tokEmbd.offset + token * ggufRowBytes(tokEmbd.type, dim), dim, x);

    for (let l = 0; l < nLayers; l++) {
      const L = layers[l];
      rmsnorm(xb, x, L.attnNorm, eps);
      matvec(q, L.wq, xb);
      matvec(k, L.wk, xb);
      matvec(v, L.wv, xb);
      for (let h = 0; h < nHeads; h++) rmsnorm(q, q, L.qNorm, eps, h * headDim, headDim);
      for (let h = 0; h < nKvHeads; h++) rmsnorm(k, k, L.kNorm, eps, h * headDim, headDim);
      rope(q, nHeads, pos);
      rope(k, nKvHeads, pos);
      keyCache[l].set(k, pos * kvDim);
      valCache[l].set(v, pos * kvDim);

      const kc = keyCache[l], vc = valCache[l];
      for (let h = 0; h < nHeads; h++) {
        const qo = h * headDim;
        const kvo = Math.floor(h / group) * headDim;
        let max = -Infinity;
        for (let t = 0; t <= pos; t++) {
          let s = 0;
          const ko = t * kvDim + kvo;
          for (let i = 0; i < headDim; i++) s += q[qo + i] * kc[ko + i];
          s *= scale;
          scores[t] = s;
          if (s > max) max = s;
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) { scores[t] = Math.exp(scores[t] - max); sum += scores[t]; }
        for (let i = 0; i < headDim; i++) att[qo + i] = 0;
        for (let t = 0; t <= pos; t++) {
          const w = scores[t] / sum;
          const vo = t * kvDim + kvo;
          for (let i = 0; i < headDim; i++) att[qo + i] += w * vc[vo + i];
        }
      }
      matvec(xb2, L.wo, att);
      for (let i = 0; i < dim; i++) x[i] += xb2[i];

      rmsnorm(xb, x, L.ffnNorm, eps);
      matvec(hb, L.wGate, xb);
      matvec(hb2, L.wUp, xb);
      for (let i = 0; i < hiddenDim; i++) {
        const g = hb[i];
        hb[i] = (g / (1 + Math.exp(-g))) * hb2[i];
      }
      matvec(xb2, L.wDown, hb);
      for (let i = 0; i < dim; i++) x[i] += xb2[i];
      onLayer?.(l, x);
    }

    rmsnorm(xb, x, outputNorm, eps);
    const logits = new Float32Array(vocabSize);
    matvec(logits, output, xb);
    return logits;
  }

  function reset() {
    for (const c of keyCache) c.fill(0);
    for (const c of valCache) c.fill(0);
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
