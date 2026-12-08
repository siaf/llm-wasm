// Reads llama-perplexity's --kl-divergence-base file (tools/perplexity/perplexity.cpp): "_logits_", n_ctx, n_vocab,
// n_chunk (int32), the tokens (n_chunk * n_ctx int32), then per chunk the n_ctx - 1 - n_ctx/2 scored positions as
// [scale f32, min_log_prob f32, n_vocab uint16 (padded to even)], log p(i) = min_log_prob + scale * q[i].
// Rows are read on demand (an 8K-context dump is GBs).
import { openSync, readSync } from 'node:fs';

export function readKlBase(path) {
  const fd = openSync(path, 'r');
  const read = (off, len) => { const b = Buffer.allocUnsafe(len); for (let d = 0; d < len;) d += readSync(fd, b, d, len - d, off + d); return b; };
  const h = read(0, 20);
  if (h.toString('latin1', 0, 8) !== '_logits_') throw new Error(`${path}: not a llama-perplexity logits file`);
  const nCtx = h.readInt32LE(8), nVocab = h.readInt32LE(12), nChunk = h.readInt32LE(16);
  const tb = read(20, nChunk * nCtx * 4), tokens = new Int32Array(tb.buffer.slice(tb.byteOffset, tb.byteOffset + tb.length));
  const first = nCtx >> 1, nScored = nCtx - 1 - first, nv = 2 * ((nVocab + 1) >> 1) + 4, rowBytes = nv * 2;
  const base = 20 + nChunk * nCtx * 4;
  return {
    nCtx, nVocab, nChunk, first, nScored, tokens,
    chunkTokens: (c) => Array.from(tokens.subarray(c * nCtx, (c + 1) * nCtx)),
    /** log-probs (Float64Array) of chunk c, scored position j (0 .. nScored-1 = absolute position first + j) */
    logProbs(c, j) {
      const r = read(base + (c * nScored + j) * rowBytes, rowBytes), scale = r.readFloatLE(0), min = r.readFloatLE(4);
      const out = new Float64Array(nVocab);
      for (let i = 0; i < nVocab; i++) out[i] = min + scale * r.readUInt16LE(8 + 2 * i);
      return out;
    },
  };
}

/** log softmax of logits in f64 */
export function logSoftmax(logits) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - max);
  const ls = Math.log(sum), out = new Float64Array(logits.length);
  for (let i = 0; i < logits.length; i++) out[i] = logits[i] - max - ls;
  return out;
}

/**
 * Compares our log-probs with llama.cpp's at one position: KL(llama || ours) (over llama's support above its
 * quantization floor), |delta log p| of the next token, argmax agreement.
 */
export function compareLogProbs(ref, ours, next) {
  // entries at llama.cpp's floor (logit < max - 16, stored as 0) are excluded from the KL
  let kl = 0, am = 0, bm = 0, floor = Infinity;
  for (let i = 0; i < ref.length; i++) if (ref[i] < floor) floor = ref[i];
  for (let i = 0; i < ref.length; i++) {
    if (ref[i] > floor) kl += Math.exp(ref[i]) * (ref[i] - ours[i]);
    if (ref[i] > ref[am]) am = i;
    if (ours[i] > ours[bm]) bm = i;
  }
  return { kl, dNext: Math.abs(ref[next] - ours[next]), nllRef: -ref[next], nll: -ours[next], same: am === bm };
}
