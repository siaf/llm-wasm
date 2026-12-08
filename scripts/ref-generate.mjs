// Generate test/fixtures/reference-logits.json from the pure-JS reference
// forward pass. The WAT forward pass is later compared against this fixture.
// Usage: node scripts/ref-generate.mjs [models/Qwen3-0.6B-Q8_0.gguf | models/Qwen3.5-0.8B-Q8_0.gguf ...] [out.json]
// (default out: test/fixtures/reference-logits.json for the Q8_0 model, else reference-logits-<quant>.json)
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { parseGGUFHeader } from '../src/js/gguf.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { createReferenceModel, argmax, topK } from '../src/js/reference.js';

const PROMPT = 'The capital of France is';
const N_POS = 10;
const SAMPLE_IDS = [0, 1, 13, 220, 1000, 9625, 12095, 50000, 100000, 151643, 151644, 151645, 151935];
const TRACE_LAYERS = [0, 13, 27];

const path = process.argv[2] ?? 'models/Qwen3-0.6B-Q8_0.gguf';
const quant = /-((?:UD-)?I?Q\w+?)\.gguf$/i.exec(path)?.[1] ?? 'Q8_0';
const q35 = /Qwen3\.5/i.test(path);
const outPath = process.argv[3] ?? (q35 ? `test/fixtures/reference-logits-qwen35-${quant}.json`
  : quant === 'Q8_0' ? 'test/fixtures/reference-logits.json' : `test/fixtures/reference-logits-${quant}.json`);
const bytes = readFileSync(path);
const header = parseGGUFHeader(bytes);
const tok = Tokenizer.fromGGUF(header.metadata);
const model = createReferenceModel(bytes, header);
const SAMPLES = q35 ? [0, 1, 13, 220, 1000, 9625, 12095, 50000, 100000, 248044, 248045, 248046, 248319] : SAMPLE_IDS;
const TRACE = q35 ? [0, 3, 23] : TRACE_LAYERS;

const r6 = (v) => Math.round(v * 1e6) / 1e6;
const tokens = tok.encode(PROMPT);
const positions = [];
const t0 = performance.now();
for (let pos = 0; pos < N_POS; pos++) {
  const trace = {};
  const traced = pos === 0 || pos === N_POS - 1;
  const logits = model.forward(tokens[pos], pos, {
    onLayer: traced ? (l, x) => { if (TRACE.includes(l)) trace[l] = Array.from(x.subarray(0, 16), r6); } : undefined,
  });
  let sum = 0, sumSq = 0, min = Infinity, max = -Infinity;
  for (const v of logits) { sum += v; sumSq += v * v; if (v < min) min = v; if (v > max) max = v; }
  const mean = sum / logits.length;
  const next = argmax(logits);
  positions.push({
    pos,
    token: tokens[pos],
    argmax: next,
    top5: topK(logits, 5).map((e) => ({ id: e.id, logit: r6(e.logit) })),
    stats: { mean: r6(mean), std: r6(Math.sqrt(sumSq / logits.length - mean * mean)), min: r6(min), max: r6(max) },
    samples: Object.fromEntries(SAMPLES.map((i) => [i, r6(logits[i])])),
    ...(traced ? { residualFirst16: trace } : {}),
  });
  if (pos + 1 >= tokens.length) tokens.push(next);
}
const msPerToken = (performance.now() - t0) / N_POS;

const out = {
  model: path.split(/[\\/]/).pop(),
  prompt: PROMPT,
  note: 'tokens = encode(prompt) followed by greedy continuation; positions[i].token is fed at position i',
  tokens: tokens.slice(0, N_POS),
  text: tok.decode(tokens),
  traceLayers: TRACE,
  positions,
};
mkdirSync('test/fixtures', { recursive: true });
writeFileSync(outPath, JSON.stringify(out, null, 1) + '\n');
console.log(`wrote ${outPath}: ${JSON.stringify(out.text)}`);
console.log(`reference forward: ${msPerToken.toFixed(0)} ms/token`);
