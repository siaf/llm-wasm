// PLE (per-layer n-gram embeddings, Qwen4 / qwen4exp): each token's 16 hashed rows of the IQ4_NL table
// per_layer_token_embd (11 GB, never loaded whole) are read from the model file on demand. Used by both backends.
import { pleRows } from './gguf.js';
import { dequantRow, ggufRowBytes } from './quants-ref.js';

/**
 * @param src model source ({ readInto(offset, u8) }, open while generating)
 * @returns { embed(tokens, pos0) -> Float32Array [tokens.length][heads * headDim] }  (positions in order; prefix reuse
 *   may rewind pos0: the tokens before it, needed as n-gram predecessors, are kept by position)
 */
export function createPleReader(src, header, cfg, ctx, { cacheRows = 65536 } = {}) {
  const P = cfg.ple, t = header.tensorMap.get('per_layer_token_embd.weight');
  if (!t) throw new Error('missing tensor per_layer_token_embd.weight');
  const rb = ggufRowBytes(t.type, P.headDim), width = P.heads * P.headDim;
  const tokAt = new Int32Array(ctx).fill(-1), cache = new Map();
  const row = async (r) => {
    let v = cache.get(r);
    if (v) { cache.delete(r); cache.set(r, v); return v; }
    const raw = new Uint8Array(rb);
    await src.readInto(t.offset + r * rb, raw);
    v = dequantRow(t.type, raw, 0, P.headDim);
    cache.set(r, v);
    if (cache.size > cacheRows) cache.delete(cache.keys().next().value);
    return v;
  };
  return {
    width,
    async embed(tokens, pos0) {
      const E = new Float32Array(tokens.length * width), jobs = [];
      tokens.forEach((id, i) => { tokAt[pos0 + i] = id < 0 ? P.image : id; }); // image tokens hash as the image token id
      for (let i = 0; i < tokens.length; i++) {
        const p = pos0 + i, prev = Array.from({ length: P.nGram - 1 }, (_, s) => (p - s - 1 >= 0 ? tokAt[p - s - 1] : -1));
        pleRows(P, tokAt[p], prev).forEach((r, h) => jobs.push(row(r).then((v) => E.set(v, i * width + h * P.headDim))));
      }
      await Promise.all(jobs);
      return E;
    },
  };
}
