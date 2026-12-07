// Perplexity with the llm.wasm engine, computed exactly like llama.cpp's llama-perplexity
// (tools/perplexity): the token stream is cut into n_ctx-token chunks (no BOS for Qwen3: its GGUF has
// add_bos_token = false), each chunk is evaluated from an empty KV cache, and only the second half
// is scored: logits at positions first .. n_ctx-2 (first = n_ctx/2) predict tokens first+1 .. n_ctx-1.
// PPL = exp(mean NLL); the error estimate is llama.cpp's (std of the NLL / sqrt(count), propagated).
//
// The first half of a chunk is prefilled in batches (forward_batch, logits of its last token);
// the scored positions run token by token (forward), so this also exercises the decode path.

/** log softmax(logits)[id], in f64 */
export function logProb(logits, id) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - max);
  return logits[id] - max - Math.log(sum);
}

/**
 * @param engine createEngine() result (uses engine.raw)
 * @param {number[]} tokens  the whole text, tokenized
 * @returns {{ ppl, pplErr, nll, count, chunks, perChunk: number[], ms }}
 */
export async function perplexity(engine, tokens, { nCtx = 512, maxChunks = Infinity, onChunk = () => {} } = {}) {
  const nChunks = Math.min(Math.floor(tokens.length / nCtx), maxChunks);
  if (nChunks < 1) throw new Error(`need at least ${nCtx} tokens, got ${tokens.length}`);
  const first = nCtx >> 1, t0 = performance.now(), perChunk = [];
  let nll = 0, nll2 = 0, count = 0;
  for (let c = 0; c < nChunks; c++) {
    const chunk = tokens.slice(c * nCtx, (c + 1) * nCtx);
    await engine.raw.prefill(chunk.slice(0, first + 1), 0); // batches of <= engine batch; logits at position `first`
    for (let j = first; j < nCtx - 1; j++) {
      if (j > first) await engine.raw.forward(chunk[j], j);
      const v = -logProb(engine.raw.logits(), chunk[j + 1]);
      nll += v; nll2 += v * v; count++;
    }
    perChunk.push(Math.exp(nll / count));
    onChunk(c + 1, nChunks, perChunk.at(-1));
  }
  const mean = nll / count, varMean = (nll2 / count - mean * mean) / (count - 1);
  const ppl = Math.exp(mean);
  return { ppl, pplErr: ppl * Math.sqrt(Math.max(0, varMean)), nll: mean, count, chunks: nChunks, perChunk, ms: performance.now() - t0 };
}
