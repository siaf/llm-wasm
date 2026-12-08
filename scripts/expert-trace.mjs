// MoE routing traces (expert offload design): the experts each token picks in every layer, recorded on the WebGPU
// backend (installed Chrome, all weights resident, gpu.trace) for a few texts: prefill tokens and greedy decode steps.
//   node scripts/expert-trace.mjs [--model models/Qwen4-35B-A3B/...-00001-of-00002.gguf] [--gen 256] [--out results/expert-trace-qwen4.json]
// Output: per text { prompt tokens, prefill: base64 of u8 [token][layer][k], decode: base64 of u8 [step][layer][k] }.
// scripts/offload-sim.mjs replays them through cache policies; --usage writes the per-layer expert counts of the
// calibration texts (the hot-expert table used to pin experts, src/js/expert-usage/).
import { chromium } from 'playwright';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { parseArgs, startServer, modelParts, resolveModel, root } from './lib/common.mjs';

const a = parseArgs();
const model = resolveModel(a.model ?? 'models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
const gen = +(a.gen ?? 256), out = a.out ?? 'results/expert-trace-qwen4.json';
const alice = readFileSync(`${root}/bench/ppl/alice-ch1-2.txt`, 'utf8');
// calibration texts (--usage) are disjoint from the eval texts the offload bench uses (bench/prompts/prompt-128.txt + chat)
const TEXTS = a.usage ? [
  { name: 'alice-2', raw: alice.slice(12000, 15000) },
  { name: 'chat-story', chat: 'Write a short story about a lighthouse keeper who finds a message in a bottle.' },
  { name: 'chat-math', chat: 'A train leaves at 14:05 and arrives at 17:50. How long is the trip? Explain step by step, then give a general formula.' },
  { name: 'chat-js', chat: 'Write a JavaScript function that debounces another function, with tests.' },
  { name: 'chat-de', chat: 'Erkläre auf Deutsch, wie eine Wärmepumpe funktioniert.' },
] : [
  { name: 'prompt-128', raw: readFileSync(`${root}/bench/prompts/prompt-128.txt`, 'utf8') },
  { name: 'chat-code', chat: 'Write a Python function that parses a CSV file and computes the average of every numeric column. Explain the code.' },
  { name: 'chat-explain', chat: 'Explain the difference between TCP and UDP, with examples of when to use each.' },
  { name: 'alice', raw: alice.slice(0, 2400) },
];

const server = await startServer();
const browser = await chromium.launch({ channel: process.env.LLM_WASM_GPU_CHANNEL || 'chrome' });
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('page error: ' + e.message));
  await page.goto(`${server.origin}/test/fixtures/webgpu.html`);
  await page.waitForFunction(() => window.ready === true);
  await page.setInputFiles('#file', modelParts(model));
  const t0 = Date.now();
  const info = await page.evaluate(() => window.load('gpu', { backend: 'webgpu', ctx: 2048, gpu: { trace: true } }));
  console.log(`loaded in ${((Date.now() - t0) / 1000).toFixed(1)} s (${info.gpu?.adapter?.vendor} ${info.gpu?.adapter?.architecture})`);
  const res = { model: model.replace(root, '').replaceAll('\\', '/'), nLayers: info.config?.nLayers, date: new Date().toISOString(), gen, texts: [] };
  for (const T of TEXTS) {
    const r = await page.evaluate(async ([T, gen]) => {
      const e = window.engines.gpu, be = e.raw.be;
      const { formatChat } = await import('/src/js/chat-template.js');
      const ids = e.tokenizer.encode(T.chat ? formatChat([{ role: 'user', content: T.chat }], { template: 'qwen4', enableThinking: false }) : T.raw);
      e.reset();
      const nl = be.info.config?.nLayers;
      const u8 = (r, T, L, K) => { // [layer][t][k] -> [t][layer][k]
        const o = new Uint8Array(T * L * K);
        for (let l = 0; l < L; l++) for (let t = 0; t < T; t++) for (let k = 0; k < K; k++) o[(t * L + l) * K + k] = r[(l * T + t) * K + k];
        return o;
      };
      const b64 = (u) => { let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000)); return btoa(s); };
      const pre = [];
      let L = 0;
      for (let i = 0; i < ids.length; i += 256) {
        const part = ids.slice(i, i + 256);
        await be.prefill(part, i, null, 'argmax');
        const r = be.routing();
        K = r.length / part.length / (r.length / part.length / 8 | 0) | 0; // 8
        L = r.length / part.length / 8;
        pre.push(u8(r, part.length, L, 8));
      }
      K = 8;
      const dec = new Uint8Array(gen * L * K);
      let tok = be.argmax(), pos = ids.length;
      const t0 = performance.now();
      for (let s = 0; s < gen; s++) {
        await be.forward(tok, pos++, 'argmax');
        dec.set(u8(be.routing(), 1, L, K), s * L * K);
        tok = be.argmax();
      }
      const prefill = new Uint8Array(pre.reduce((n, x) => n + x.length, 0));
      let o = 0;
      for (const x of pre) { prefill.set(x, o); o += x.length; }
      return { tokens: ids.length, L, K, prefill: b64(prefill), decode: b64(dec), decodeMs: performance.now() - t0 };
    }, [T, gen]);
    console.log(`${T.name}: ${r.tokens} prompt tokens, ${gen} decode steps in ${(r.decodeMs / 1000).toFixed(1)} s`);
    res.nLayers = r.L;
    res.k = r.K;
    res.texts.push({ name: T.name, tokens: r.tokens, prefill: r.prefill, decode: r.decode });
  }
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify(res));
  console.log(`wrote ${out}`);
} finally {
  await browser.close();
  server.close();
}
