// Token sampling on a logits vector (Float32Array, may be a view of shared wasm memory).
// Greedy when temperature <= 0; otherwise repetition penalty -> temperature -> top-k ->
// softmax -> min-p -> top-p, then a draw from a seeded RNG.

/** mulberry32: small, fast, seedable PRNG returning floats in [0, 1). */
export function createRng(seed = (Math.random() * 2 ** 32) >>> 0) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function argmax(logits, n = logits.length) {
  let best = 0, bv = logits[0];
  for (let i = 1; i < n; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
  return best;
}

// llama.cpp-style penalty: positive logits divided, negative multiplied.
export function applyRepetitionPenalty(logits, ids, penalty) {
  if (!penalty || penalty === 1 || !ids?.length) return;
  for (const id of new Set(ids)) {
    const v = logits[id];
    logits[id] = v > 0 ? v / penalty : v * penalty;
  }
}

// Indices of the k largest logits, sorted descending (k small: insertion into a sorted list).
// The hot path is a tight skip loop over values <= the current k-th best (same shape as an
// argmax scan); insertions are rare (~k ln(n/k)).
function topKIndices(logits, n, k) {
  const ids = new Int32Array(k), vals = new Float64Array(k);
  let size = 0, th = -Infinity, i = 0;
  for (;;) {
    while (i < n && !(logits[i] > th)) i++;
    if (i >= n) break;
    const v = logits[i];
    let j = size < k ? size++ : k - 1;
    while (j > 0 && vals[j - 1] < v) { vals[j] = vals[j - 1]; ids[j] = ids[j - 1]; j--; }
    vals[j] = v; ids[j] = i;
    if (size === k) th = vals[k - 1];
    i++;
  }
  return size ? Array.from(ids.subarray(0, size)) : [argmax(logits, n)];
}

/**
 * @param {Float32Array} logits
 * @param {{temperature?:number, topK?:number, topP?:number, minP?:number, repetitionPenalty?:number,
 *          recent?:number[], rng?:() => number, n?:number}} opts
 */
export function sample(logits, opts = {}) {
  const { rng = Math.random } = opts;
  const d = distribution(logits, opts);
  if (d.greedy) return d.ids[0];
  let r = rng() * d.sum;
  for (let i = 0; i < d.ids.length; i++) { r -= d.probs[i]; if (r <= 0) return d.ids[i]; }
  return d.ids[d.ids.length - 1];
}

/**
 * The distribution sample() draws from: { ids, probs (descending, summing to `sum`), sum, greedy } after the repetition
 * penalty (applied to `logits` in place), temperature, top-k, min-p and top-p (speculative decoding's acceptance test).
 */
export function distribution(logits, { temperature = 0, topK = 0, topP = 1, minP = 0, repetitionPenalty = 1, recent, n = logits.length } = {}) {
  applyRepetitionPenalty(logits, recent, repetitionPenalty);
  if (!(temperature > 0)) return { ids: [argmax(logits, n)], probs: [1], sum: 1, greedy: true };
  let ids;
  if (topK > 0 && topK < n) ids = topKIndices(logits, n, topK);
  else {
    // all tokens within 30/T nats of the max (anything further has p < 1e-13)
    const mx = logits[argmax(logits, n)], cut = mx - 30 * temperature;
    ids = [];
    for (let i = 0; i < n; i++) if (logits[i] >= cut) ids.push(i);
    ids.sort((a, b) => logits[b] - logits[a]);
  }
  const mx = logits[ids[0]];
  let probs = ids.map((id) => Math.exp((logits[id] - mx) / temperature));
  let sum = probs.reduce((a, b) => a + b, 0);
  probs = probs.map((p) => p / sum);
  let keep = probs.length;
  if (minP > 0) { const th = minP * probs[0]; while (keep > 1 && probs[keep - 1] < th) keep--; }
  if (topP < 1) {
    let c = 0;
    for (let i = 0; i < keep; i++) { c += probs[i]; if (c >= topP) { keep = i + 1; break; } }
  }
  sum = 0;
  for (let i = 0; i < keep; i++) sum += probs[i];
  return { ids: ids.slice(0, keep), probs: probs.slice(0, keep), sum, greedy: false };
}
