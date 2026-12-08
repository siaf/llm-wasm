// QSA (sparse attention) check against llama.cpp: compares our log-probs with a llama-perplexity
// --kl-divergence-base dump of the same model (tokens taken from the dump), position by position.
//   tools/llama.cpp/llama-perplexity -m <part 1> -f <text> -c 128 --chunks 2 \
//     --override-kv qwen4exp.attention.indexer.top_k=int:16 --kl-divergence-base results/qsa-k16-c128.bin
//   node scripts/qsa-check.mjs results/qsa-k16-c128.bin --engine ref|wasm|webgpu [--top-k 16] [--chunks 1] [--model <part 1>]
// --top-k must match the dump's override (a small top_k makes the indexer select from the first few dozen tokens on).
// webgpu: the backend runs in the installed Chrome (scripts/lib/remote-gpu-engine.mjs).
import { openSource, readHeader } from '../src/js/model.js';
import { readKlBase, logSoftmax, compareLogProbs } from './lib/kl-base.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const file = args[0];
const engineKind = opt('--engine', 'wasm'), topK = opt('--top-k') ? +opt('--top-k') : undefined, nChunks = +opt('--chunks', 1);
const modelPath = opt('--model', 'models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
const kb = readKlBase(file);
console.log(`${file}: n_ctx ${kb.nCtx}, ${kb.nChunk} chunks, vocab ${kb.nVocab}; engine ${engineKind}, top_k ${topK ?? 'model'}`);

let run; // (tokens of a chunk) -> async iterator of logits at positions first .. n_ctx-2
let close = async () => {};
if (engineKind === 'ref') {
  const { createQwen4Reference } = await import('../src/js/reference-qwen4.js');
  const { openSync, readSync } = await import('node:fs');
  const src = await openSource(modelPath), header = await readHeader(src);
  const fds = (src.parts ?? [src]).map((_, i) => openSync(src.parts ? modelPath.replace(/-\d{5}-of-/, `-${String(i + 1).padStart(5, '0')}-of-`) : modelPath, 'r'));
  const bases = src.bases ?? [0];
  const read = (t, off, len) => {
    const b = Buffer.allocUnsafe(len);
    let o = t.offset + off, i = bases.length - 1;
    while (bases[i] > o) i--;
    o -= bases[i];
    for (let done = 0; done < len;) done += readSync(fds[i], b, done, Math.min(len - done, 1 << 30), o + done);
    return new Uint8Array(b.buffer, b.byteOffset, len);
  };
  const model = createQwen4Reference(header, read, { maxSeq: kb.nCtx, qsa: { ...(topK ? { topK } : {}), bf16: args.includes('--bf16') } });
  run = async function* (toks) {
    model.reset();
    for (let p = 0; p < kb.nCtx - 1; p++) {
      const l = model.forward(toks[p], p);
      if (p >= kb.first) yield l;
    }
  };
  close = () => src.close();
} else {
  let e;
  if (engineKind === 'webgpu') {
    const { createRemoteGpuEngine } = await import('./lib/remote-gpu-engine.mjs');
    e = await createRemoteGpuEngine({ model: modelPath, ctx: kb.nCtx, qsa: args.includes('--dense') ? false : topK ? { topK } : undefined, onLog: (m) => /error|fail/i.test(m) && console.log('[page]', m) });
  } else {
    const { createEngine } = await import('../src/js/engine.js');
    e = await createEngine({ model: modelPath, backend: engineKind, ctx: kb.nCtx, qsa: args.includes('--dense') ? false : topK ? { topK } : undefined });
  }
  run = async function* (toks) {
    // --decode: every token through the decode program (else the first half + 1 as one prefill)
    const p0 = args.includes('--decode') ? 0 : kb.first;
    if (p0) await e.raw.prefill(toks.slice(0, p0), 0);
    for (let p = p0; p < kb.nCtx - 1; p++) { await e.raw.forward(toks[p], p); if (p >= kb.first) yield e.raw.logits(); }
  };
  close = () => e.dispose();
}

const t0 = performance.now();
let n = 0, kl = 0, klMax = 0, dMax = 0, dSum = 0, same = 0, nll = 0, nllRef = 0;
for (let c = 0; c < Math.min(nChunks, kb.nChunk); c++) {
  const toks = kb.chunkTokens(c);
  let j = 0;
  for await (const logits of run(toks)) {
    const r = compareLogProbs(kb.logProbs(c, j), logSoftmax(logits), toks[kb.first + j + 1]);
    n++; kl += r.kl; klMax = Math.max(klMax, r.kl); dMax = Math.max(dMax, r.dNext); dSum += r.dNext; same += r.same; nll += r.nll; nllRef += r.nllRef;
    if (args.includes('-v')) console.log(c, kb.first + j, r);
    j++;
  }
  console.log(`chunk ${c + 1}: ${n} positions, mean KL ${(kl / n).toExponential(3)}, max KL ${klMax.toExponential(3)}, mean / max |dlogp(next)| ${(dSum / n).toFixed(4)} / ${dMax.toFixed(4)}, same argmax ${same}/${n}, PPL ours ${Math.exp(nll / n).toFixed(4)} llama.cpp ${Math.exp(nllRef / n).toFixed(4)} (${((performance.now() - t0) / 1e3).toFixed(0)} s)`);
}
await close();
