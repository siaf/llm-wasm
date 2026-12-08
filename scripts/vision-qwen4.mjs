// Qwen4-35B-A3B image input vs llama.cpp b13041: per test image the prompt token count (vision markers + one token per
// merged patch), the greedy description and the top logits after the prompt, image encode ms and time to first token.
//   node scripts/vision-qwen4.mjs [--backends webgpu,wasm] [--llama [vulkan]] [--images gradient,shapes,text,newspaper] [--n 32]
//     [--fixture test/fixtures/vision-qwen4.json] [--out results/vision-qwen4-<date>.json]
// --llama: llama-server (CPU, -t 8) with --mmproj, a raw /completion prompt per image (multimodal_data: a PNG of the same
// RGB pixels our engines get) -> greedy tokens, n_probs, prompt token count, timings; written to --fixture (used by the
// Qwen4 tests). Then each backend (one at a time: ~23 GB each): the same raw prompt with the image (generate(raw,
// { images })), greedy, compared with the fixture. Encoder embeddings vs libmtmd: scripts/vision-oracle.mjs with a 2048-dim
// text model (the embeddings depend only on the projector), e.g. --model models/Qwen3.5-2B-Q4_K_M.gguf
// --mmproj models/Qwen4-35B-A3B/mmproj-F16.gguf --dir results/vision-oracle-qwen4.
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { deflateSync, crc32 } from 'node:zlib';
import { join, dirname } from 'node:path';
import { root, parseArgs, list, resolveModel, machineInfo, today, sleep } from './lib/common.mjs';
import { scrubbedJson } from './lib/scrub.mjs';
import { IMAGES, loadImage } from './vision-oracle.mjs';
import { gradient } from '../test/fixtures/images.js';

const a = parseArgs();
const model = resolveModel(a.model ?? 'models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
const mmproj = resolveModel(a.mmproj ?? 'models/Qwen4-35B-A3B/mmproj-F16.gguf');
const backends = list(a.backends, ['webgpu', 'wasm']), names = list(a.images, ['gradient', 'shapes', 'text', 'newspaper']), N = Number(a.n ?? 32);
const fixture = resolveModel(a.fixture ?? 'test/fixtures/vision-qwen4.json'), out = resolveModel(a.out ?? `results/vision-qwen4-${today()}.json`);
const VK = a.llama === 'vulkan', LLAMA = process.env.LLAMA_CPP_DIR || join(root, 'tools', VK ? 'llama.cpp-b13041-vulkan' : 'llama.cpp');
export const qwen4Prompt = (q, marker) => `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n${marker}${q}<|im_end|>\n<|im_start|>assistant\n<think></think>`;
const OURS = '<|vision_start|><|image_pad|><|vision_end|>';
const log = (s) => console.log(s);

function png({ width, height, data }) {
  const raw = Buffer.alloc((width * 3 + 1) * height);
  for (let y = 0; y < height; y++) Buffer.from(data.buffer, data.byteOffset + y * width * 3, width * 3).copy(raw, y * (width * 3 + 1) + 1);
  const chunk = (type, body) => {
    const b = Buffer.alloc(12 + body.length), t = Buffer.from(type, 'ascii');
    b.writeUInt32BE(body.length, 0); t.copy(b, 4); body.copy(b, 8);
    b.writeUInt32BE(crc32(Buffer.concat([t, body])) >>> 0, 8 + body.length);
    return b;
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0); ihdr.writeUInt32BE(height, 4); ihdr[8] = 8; ihdr[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

const images = {}, warm = gradient(80, 48);
for (const n of names) images[n] = await loadImage(n);
const res = { date: new Date().toISOString(), machine: machineInfo(), model, mmproj, n: N, runs: [] };
const save = () => { mkdirSync(dirname(out), { recursive: true }); writeFileSync(out, scrubbedJson(res)); };

if (a.llama) {
  const port = 18000 + Math.floor(Math.random() * 1000);
  const p = spawn(join(LLAMA, process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'), ['-m', model, '--mmproj', mmproj, '--port', String(port),
    '-c', '4096', '-np', '1', ...(VK ? ['-ngl', '99'] : ['-t', '8', '-ngl', '0']), '--no-warmup', '--spec-type', 'none'],
    { stdio: 'ignore', windowsHide: true, env: { ...process.env, LLAMA_MEDIA_MARKER: '<__media__>' } }); // (else a random marker per process)
  const fx = { llamaCpp: `b13041, llama-server ${VK ? 'Vulkan' : 'CPU'}, raw /completion prompt with multimodal_data`, model: model.split(/[\\/]/).pop(), mmproj: mmproj.split(/[\\/]/).pop(), n: N, images: {} };
  try {
    let up = false;
    for (let i = 0; i < 900 && !up; i++) { try { up = (await fetch(`http://127.0.0.1:${port}/health`)).ok; } catch {} if (!up) await sleep(1000); }
    if (!up) throw new Error('llama-server did not start');
    for (const n of names) {
      const img = images[n], q = IMAGES[n].question;
      const body = { prompt: { prompt_string: qwen4Prompt(q, '<__media__>'), multimodal_data: [png(img).toString('base64')] }, n_predict: N, temperature: 0,
        n_probs: 5, return_tokens: true, cache_prompt: false };
      const t0 = performance.now();
      const j = await fetch(`http://127.0.0.1:${port}/completion`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }).then((r) => r.json());
      if (j.content == null) throw new Error(`llama-server: ${JSON.stringify(j).slice(0, 400)}`);
      const wall = performance.now() - t0, t = j.timings ?? {};
      // per generated token the top 5 (log p): near-ties explain divergences
      const top = (j.completion_probabilities ?? []).map((c) => (c.top_logprobs ?? c.top_probs ?? []).map((x) => [x.id, Math.round((x.logprob ?? Math.log(x.prob)) * 1e4) / 1e4]));
      fx.images[n] = { width: img.width, height: img.height, question: q, promptTokens: t.prompt_n ?? j.tokens_evaluated, greedy: j.tokens, text: j.content, top };
      res.runs.push({ backend: `llama.cpp ${VK ? 'Vulkan' : 'CPU'}`, image: n, promptTokens: fx.images[n].promptTokens, promptMs: t.prompt_ms, ttftMs: t.prompt_ms, decodeTokS: t.predicted_per_second, wallMs: wall, text: j.content });
      log(`llama.cpp ${n}: ${fx.images[n].promptTokens} prompt tokens, prompt ${t.prompt_ms?.toFixed(0)} ms, ${JSON.stringify(j.content.slice(0, 80))}`);
      save();
    }
  } finally { p.kill(); await sleep(3000); }
  // + the encoder oracle's embedding digests (scripts/vision-oracle.mjs output, --enc), for the encoder checks in the tests
  const enc = resolveModel(a.enc ?? 'results/vision-oracle-qwen4-enc.json');
  if (existsSync(enc)) for (const [n, x] of Object.entries(JSON.parse(readFileSync(enc, 'utf8')).images)) if (fx.images[n]) Object.assign(fx.images[n], { nx: x.nx, ny: x.ny }, list(a.embd, ['text']).includes(n) ? { embd: x.embd } : {});
  writeFileSync(fixture, JSON.stringify(fx, null, 1) + '\n');
  log(`wrote ${fixture}`);
}

const fx = existsSync(fixture) ? JSON.parse(readFileSync(fixture, 'utf8')) : null;
for (const backend of backends.filter((b) => b === 'webgpu' || b === 'wasm')) {
  let e, gen;
  if (backend === 'webgpu') {
    const { createRemoteGpuEngine } = await import('./lib/remote-gpu-engine.mjs');
    e = await createRemoteGpuEngine({ model, ctx: 4096 });
    await e.page.setInputFiles('#mmproj', mmproj);
    await e.page.evaluate(() => window.loadVision('gpu'));
    gen = (img, prompt) => e.page.evaluate(async ([x, prompt, n]) => {
      const eng = window.engines.gpu, im = { width: x.width, height: x.height, data: Uint8Array.from(x.data) };
      eng.reset();
      const ids = [], t0 = performance.now();
      let ttft = 0, stats, top = null;
      for await (const ev of eng.generate(prompt, { raw: true, images: [im], temperature: 0, maxTokens: n, ignoreEos: true })) {
        if (ev.type === 'token' && ev.id >= 0) { if (!ttft) ttft = performance.now() - t0; ids.push(ev.id); } else if (ev.type === 'done') stats = ev.stats;
      }
      return { ids, ttft, stats, top };
    }, [{ width: img.width, height: img.height, data: Array.from(img.data) }, prompt, N]);
  } else {
    const { createEngine } = await import('../src/js/engine.js');
    e = await createEngine({ model, backend: 'wasm', ctx: 4096, mmproj });
    gen = async (img, prompt) => {
      e.reset();
      const ids = [], t0 = performance.now();
      let ttft = 0, stats;
      for await (const ev of e.generate(prompt, { raw: true, images: [img], temperature: 0, maxTokens: N, ignoreEos: true })) {
        if (ev.type === 'token' && ev.id >= 0) { if (!ttft) ttft = performance.now() - t0; ids.push(ev.id); } else if (ev.type === 'done') stats = ev.stats;
      }
      return { ids, ttft, stats };
    };
  }
  for (const n of names) {
    const img = images[n], q = IMAGES[n].question, o = fx?.images[n];
    await gen(warm, qwen4Prompt(IMAGES.gradient.question, OURS)); // warm-up (pipelines, image buffers; another image: no encode cache hit)
    const r = await gen(img, qwen4Prompt(q, OURS));
    let k = 0;
    while (o && k < r.ids.length && r.ids[k] === o.greedy[k]) k++;
    const text = e.tokenizer.decode(r.ids);
    const run = { backend, image: n, promptTokens: r.stats.promptTokens, imageTokens: r.stats.imageTokens, encodeMs: r.stats.imageEncodeMs, ttftMs: r.ttft,
      prefillTokS: r.stats.prefillTokS, decodeTokS: r.stats.decodeTokS, sameTokensAsLlama: o ? k : null, promptTokensMatch: o ? o.promptTokens === r.stats.promptTokens : null, text };
    res.runs.push(run);
    log(`${backend} ${n}: ${run.promptTokens} prompt tokens (${run.imageTokens} image${o ? `, llama.cpp ${o.promptTokens}` : ''}), encode ${run.encodeMs?.toFixed(0)} ms, TTFT ${run.ttftMs.toFixed(0)} ms, greedy = llama.cpp for ${k}/${N}: ${JSON.stringify(text.slice(0, 80))}`);
    save();
  }
  await e.dispose();
}
save();
log(`-> ${out}`);
