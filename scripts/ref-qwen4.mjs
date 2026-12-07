// test/fixtures/reference-logits-qwen4.json from the pure-JS Qwen4 MoE reference (src/js/reference-qwen4.js):
// top-5 logits at 10 positions of "The capital of France is" + its greedy continuation, and the experts picked
// at position 0. ~1 min to dequantize the dense weights (~9 GB of f32) + ~5 s per token.
// Usage: node --max-old-space-size=8192 scripts/ref-qwen4.mjs [models/Qwen4-35B-A3B/<part 1>.gguf]
import { writeFileSync } from 'node:fs';
import { openSource, readHeader } from '../src/js/model.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { createQwen4Reference } from '../src/js/reference-qwen4.js';
import { argmax, topK } from '../src/js/reference.js';

const path = process.argv[2] ?? 'models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';
const src = await openSource(path);
const header = await readHeader(src);
// synchronous reads for the reference: Node file handles of the parts (virtual offsets -> part)
const { openSync, readSync } = await import('node:fs');
const parts = src.parts ?? [src];
const fds = Array.from({ length: parts.length }, (_, i) => openSync(src.parts ? path.replace(/-\d{5}-of-/, `-${String(i + 1).padStart(5, '0')}-of-`) : path, 'r'));
const bases = src.bases ?? [0];
const read = (t, off, len) => {
  const b = Buffer.allocUnsafe(len);
  let o = t.offset + off, i = bases.length - 1;
  while (bases[i] > o) i--;
  o -= bases[i];
  for (let done = 0; done < len;) done += readSync(fds[i], b, done, Math.min(len - done, 1 << 30), o + done);
  return new Uint8Array(b.buffer, b.byteOffset, len);
};
const tok = Tokenizer.fromGGUF(header.metadata);
const model = createQwen4Reference(header, read);
const PROMPT = 'The capital of France is', N_POS = 10;
const r6 = (v) => Math.round(v * 1e6) / 1e6;
const tokens = tok.encode(PROMPT), positions = [];
let routes0;
for (let pos = 0; pos < N_POS; pos++) {
  const routes = [];
  const logits = model.forward(tokens[pos], pos, { routes });
  if (pos === 0) routes0 = routes.map((r) => r.map(([e, w]) => [e, r6(w)]));
  const next = argmax(logits);
  positions.push({ pos, token: tokens[pos], argmax: next, top5: topK(logits, 5).map((e) => ({ id: e.id, logit: r6(e.logit) })) });
  if (pos + 1 >= tokens.length) tokens.push(next);
  console.log(pos, JSON.stringify(tok.decode([next])));
}
writeFileSync('test/fixtures/reference-logits-qwen4.json', JSON.stringify({
  model: path.split(/[\\/]/).pop(), prompt: PROMPT, tokens: tokens.slice(0, N_POS), text: tok.decode(tokens), positions, routesPos0: routes0,
}, null, 1) + '\n');
await src.close();
