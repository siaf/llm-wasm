// Pure-JS f32 reference of the Qwen3.5 / Qwen3-VL vision encoder (mmproj, qwen3vl_merger) - slow, for tests and
// fixture generation. Graph as llama.cpp tools/mtmd/models/qwen3vl.cpp (b13041):
//   x = (W0 + W1) * patch + patch_bias + pos_embd           (Conv3D temporal kernel of a still image = 2 Conv2D)
//   per block: x += o(attn(rope2d(q), rope2d(k), v)) of LN1(x); x += down(gelu(up(LN2(x))))   (LayerNorm with bias)
//   post LN; 4 consecutive patches (a 2x2 block) concatenated -> mm.2(gelu(mm.0(.)))  -> projDim per token
import { readF32Tensor } from './gguf.js';
import { visionConfig, preprocess, positionEmbeddings, visionRope } from './vision.js';

export const geluTanh = (x) => (x <= -10 ? 0 : x >= 10 ? x : 0.5 * x * (1 + Math.tanh(0.7978845608028654 * x * (1 + 0.044715 * x * x))));

export function createVisionReference(bytes, header) {
  const cfg = visionConfig(header.metadata);
  const T = (name) => {
    const t = header.tensorMap.get(name);
    if (!t) throw new Error(`missing tensor ${name}`);
    return readF32Tensor(bytes, t);
  };
  const D = cfg.dim, F = cfg.ffnSrc, H = cfg.heads, hd = cfg.headDim;
  const w0 = T('v.patch_embd.weight'), w1 = T('v.patch_embd.weight.1');
  const patchW = w0.map((v, i) => v + w1[i]);
  const W = {
    patchW, patchB: T('v.patch_embd.bias'), pos: T('v.position_embd.weight'), postW: T('v.post_ln.weight'), postB: T('v.post_ln.bias'),
    mm0: T('mm.0.weight'), mm0b: T('mm.0.bias'), mm2: T('mm.2.weight'), mm2b: T('mm.2.bias'),
    layers: Array.from({ length: cfg.layers }, (_, l) => {
      const b = `v.blk.${l}.`;
      return {
        ln1w: T(b + 'ln1.weight'), ln1b: T(b + 'ln1.bias'), qkv: T(b + 'attn_qkv.weight'), qkvb: T(b + 'attn_qkv.bias'),
        o: T(b + 'attn_out.weight'), ob: T(b + 'attn_out.bias'), ln2w: T(b + 'ln2.weight'), ln2b: T(b + 'ln2.bias'),
        up: T(b + 'ffn_up.weight'), upb: T(b + 'ffn_up.bias'), down: T(b + 'ffn_down.weight'), downb: T(b + 'ffn_down.bias'),
      };
    }),
  };
  // Y[n][rows] = X[n][cols] W^T + b
  const linear = (X, n, cols, Wm, b, rows) => {
    const Y = new Float32Array(n * rows);
    for (let t = 0; t < n; t++) {
      const x = X.subarray(t * cols, (t + 1) * cols);
      for (let r = 0; r < rows; r++) {
        let s = 0;
        const o = r * cols;
        for (let i = 0; i < cols; i++) s += Wm[o + i] * x[i];
        Y[t * rows + r] = s + (b ? b[r] : 0);
      }
    }
    return Y;
  };
  const layerNorm = (X, n, w, b, eps) => {
    const Y = new Float32Array(X.length);
    for (let t = 0; t < n; t++) {
      let m = 0, v = 0;
      for (let i = 0; i < D; i++) m += X[t * D + i];
      m /= D;
      for (let i = 0; i < D; i++) { const d = X[t * D + i] - m; v += d * d; }
      const s = 1 / Math.sqrt(v / D + eps);
      for (let i = 0; i < D; i++) Y[t * D + i] = (X[t * D + i] - m) * s * w[i] + b[i];
    }
    return Y;
  };
  const rope = (QKV, n, off, R) => {
    const half = hd / 2;
    for (let t = 0; t < n; t++) for (let h = 0; h < H; h++) {
      const p = t * 3 * D + off + h * hd, r = t * hd;
      for (let i = 0; i < half; i++) {
        const c = R[r + i], s = R[r + half + i], x0 = QKV[p + i], x1 = QKV[p + half + i];
        QKV[p + i] = x0 * c - x1 * s;
        QKV[p + half + i] = x0 * s + x1 * c;
      }
    }
  };

  /** img {width, height, data RGB} -> { pre, embeddings: Float32Array [nTokens][projDim], hidden?: per-layer trace } */
  function encode(img, opts = {}) {
    const pre = preprocess(img, cfg, opts), n = pre.nPatches;
    const pe = positionEmbeddings(W.pos, cfg, pre), R = visionRope(pre, cfg);
    let x = linear(pre.patches, n, 3 * cfg.patch * cfg.patch, W.patchW, W.patchB, D);
    for (let i = 0; i < x.length; i++) x[i] += pe[i];
    const trace = [];
    if (opts.onLayer) opts.trace = true;
    const scale = 1 / Math.sqrt(hd), sc = new Float64Array(n);
    for (const L of W.layers) {
      const h = layerNorm(x, n, L.ln1w, L.ln1b, cfg.eps);
      const qkv = linear(h, n, D, L.qkv, L.qkvb, 3 * D);
      rope(qkv, n, 0, R);
      rope(qkv, n, D, R);
      const att = new Float32Array(n * D);
      for (let hh = 0; hh < H; hh++) {
        for (let i = 0; i < n; i++) {
          const q = i * 3 * D + hh * hd;
          let mx = -Infinity;
          for (let j = 0; j < n; j++) {
            const k = j * 3 * D + D + hh * hd;
            let s = 0;
            for (let e = 0; e < hd; e++) s += qkv[q + e] * qkv[k + e];
            sc[j] = s * scale;
            if (sc[j] > mx) mx = sc[j];
          }
          let sum = 0;
          for (let j = 0; j < n; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
          const o = i * D + hh * hd;
          for (let j = 0; j < n; j++) {
            const v = j * 3 * D + 2 * D + hh * hd, p = sc[j] / sum;
            for (let e = 0; e < hd; e++) att[o + e] += p * qkv[v + e];
          }
        }
      }
      const ao = linear(att, n, D, L.o, L.ob, D);
      for (let i = 0; i < x.length; i++) x[i] += ao[i];
      const h2 = layerNorm(x, n, L.ln2w, L.ln2b, cfg.eps);
      const u = linear(h2, n, D, L.up, L.upb, F);
      for (let i = 0; i < u.length; i++) u[i] = geluTanh(u[i]);
      const dn = linear(u, n, F, L.down, L.downb, D);
      for (let i = 0; i < x.length; i++) x[i] += dn[i];
      if (opts.trace) trace.push(x.slice(0, 16));
      opts.onLayer?.(trace.length - 1, x);
    }
    const y = layerNorm(x, n, W.postW, W.postB, cfg.eps);
    const m = n / 4, md = cfg.mergedDim;
    const h1 = linear(y, m, md, W.mm0, W.mm0b, md);
    for (let i = 0; i < h1.length; i++) h1[i] = geluTanh(h1[i]);
    const emb = linear(h1, m, md, W.mm2, W.mm2b, cfg.projDim);
    return { pre, embeddings: emb, trace };
  }
  return { cfg, encode };
}
