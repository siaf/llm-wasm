// Vision oracle fixtures: llama.cpp's libmtmd (b13041, scripts/oracle/mtmd-oracle.cpp built in WSL with
// scripts/oracle/build-oracle.sh) on the test images -> test/fixtures/vision-oracle.json (image token grid,
// prompt chunks, a digest of the image embeddings, top logits after the prompt, greedy tokens).
// The full embeddings go to results/vision-oracle/<image>.bin (gitignored).
// Usage: node scripts/vision-oracle.mjs [--model models/Qwen3.5-0.8B-Q8_0.gguf] [--mmproj models/Qwen3.5-0.8B-mmproj-F16.gguf]
//        [--images gradient,shapes,text,newspaper] [--n 32] [--threads 8] [--out test/fixtures/vision-oracle.json] [--dir results/vision-oracle]
import { writeFileSync, readFileSync, mkdirSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import { gradient, shapes, text } from '../test/fixtures/images.js';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const model = arg('model', 'models/Qwen3.5-0.8B-Q8_0.gguf'), mmproj = arg('mmproj', 'models/Qwen3.5-0.8B-mmproj-F16.gguf');
const names = arg('images', 'gradient,shapes,text,newspaper').split(','), N = +arg('n', 32), threads = arg('threads', '8');
const out = arg('out', 'test/fixtures/vision-oracle.json'), oracle = arg('oracle', '/root/oracle/mtmd-oracle'), dir = arg('dir', 'results/vision-oracle');
const wsl = (p) => '/mnt/' + resolve(p).replace(/^([A-Za-z]):/, (_, d) => d.toLowerCase()).replace(/\\/g, '/');

export const IMAGES = {
  gradient: { make: () => gradient(96, 64), question: 'What colors are in this image?' },
  shapes: { make: () => shapes(640, 400), question: 'Describe this image in one sentence.' },
  text: { make: () => text(['HELLO', 'WORLD 42']), question: 'What does the text in the image say?' },
  newspaper: { file: 'test/fixtures/newspaper.jpg', question: 'What is the headline of this newspaper?' },
};
export const prompt = (q) => `<|im_start|>user\n<__media__>${q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`;

// JPEG -> RGB exactly as the browser UI decodes it (createImageBitmap, no color conversion)
async function decodeInChromium(file) {
  const { chromium } = await import('playwright');
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    const b64 = readFileSync(file).toString('base64');
    const r = await page.evaluate(async (b64) => {
      const blob = new Blob([Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))], { type: 'image/jpeg' });
      const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      const cv = new OffscreenCanvas(bmp.width, bmp.height), ctx = cv.getContext('2d');
      ctx.drawImage(bmp, 0, 0);
      const d = ctx.getImageData(0, 0, bmp.width, bmp.height).data, rgb = [];
      for (let i = 0; i < d.length; i += 4) rgb.push(d[i], d[i + 1], d[i + 2]);
      return { width: bmp.width, height: bmp.height, data: rgb };
    }, b64);
    return { width: r.width, height: r.height, data: Uint8Array.from(r.data) };
  } finally { await browser.close(); }
}
export async function loadImage(name) {
  const spec = IMAGES[name];
  return spec.file ? decodeInChromium(spec.file) : spec.make();
}

if (import.meta.url === `file:///${process.argv[1].replace(/\\/g, '/')}`) {
  mkdirSync(dir, { recursive: true });
  const fx = existsSync(out) ? JSON.parse(readFileSync(out, 'utf8')) : { images: {} };
  fx.model = model.split(/[\\/]/).pop();
  fx.mmproj = mmproj.split(/[\\/]/).pop();
  fx.llamaCpp = 'b13041 (56354d9), libmtmd CPU, scripts/oracle/mtmd-oracle.cpp';
  const r6 = (v) => Math.round(v * 1e6) / 1e6, r4 = (v) => Math.round(v * 1e4) / 1e4;
  for (const name of names) {
    const img = await loadImage(name);
    const rgb = `${dir}/${name}.rgb`, bin = `${dir}/${name}.bin`, ptxt = `${dir}/${name}.prompt.txt`;
    writeFileSync(rgb, img.data);
    writeFileSync(ptxt, prompt(IMAGES[name].question));
    const q = IMAGES[name].question;
    const t0 = performance.now();
    const json = execFileSync('wsl', ['-d', 'Ubuntu', '-u', 'root', '--', oracle, wsl(model), wsl(mmproj), wsl(rgb), String(img.width), String(img.height),
      '@' + wsl(ptxt), String(N), wsl(bin), threads], { encoding: 'utf8', maxBuffer: 1 << 26 });
    const r = JSON.parse(json);
    const im = r.chunks.find((c) => c.image).image, D = im.n_embd;
    const emb = new Float32Array(readFileSync(bin).buffer.slice(0));
    const dims = Array.from({ length: 8 }, (_, i) => (i * 131) % D);
    fx.images[name] = {
      width: img.width, height: img.height, question: q, prompt: prompt(q), nx: im.nx, ny: im.ny, nTokens: im.n_tokens, nPos: im.n_pos,
      chunks: r.chunks.map((c) => (c.text ? { text: c.text } : { image: c.image.n_tokens })), nPast: r.n_past, encodeMs: r.encode_ms,
      embd: {
        dims,
        rows: Array.from({ length: im.n_tokens }, (_, t) => dims.map((d) => r4(emb[t * D + d]))),
        norms: Array.from({ length: im.n_tokens }, (_, t) => { let s = 0; for (let d = 0; d < D; d++) s += emb[t * D + d] ** 2; return r4(Math.sqrt(s)); }),
        first: Array.from(emb.subarray(0, D), r4),
      },
      top: r.top.map(([id, logit]) => ({ id, logit: r6(logit) })), greedy: r.greedy, text: r.text,
    };
    console.log(`${name}: ${img.width}x${img.height} -> ${im.nx}x${im.ny} tokens (${im.n_tokens}), encode ${r.encode_ms} ms, ${((performance.now() - t0) / 1000).toFixed(1)} s total: ${JSON.stringify(r.text)}`);
  }
  writeFileSync(out, JSON.stringify(fx, null, 1) + '\n');
  console.log(`wrote ${out}`);
}
