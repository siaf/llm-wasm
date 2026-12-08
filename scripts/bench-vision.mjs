// Vision benchmark (Qwen3.5 + mmproj): image encode time, image tokens and time to first token with an
// image, for llm.wasm in the installed Chrome (wasm 4 threads / auto, WebGPU) and native llama.cpp
// (llama-mtmd-cli from tools/: CPU 4 threads / default, Vulkan). Images: a synthetic 768×768 PNG
// (576 image tokens) and test/fixtures/newspaper.jpg (640×488 → 300 tokens). Median of --runs runs.
//
//   node scripts/bench-vision.mjs [--model models/Qwen3.5-0.8B-Q8_0.gguf] [--mmproj models/Qwen3.5-0.8B-mmproj-F16.gguf]
//                                 [--runs 3] [--skip-native] [--skip-browser] [--out results/compare-vision]
import { spawn, spawnSync } from 'node:child_process';
import { createServer } from 'node:net';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join, dirname, resolve, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { cpus } from 'node:os';
import { shapes, encodePNG } from '../test/fixtures/images.js';

import { scrubbedJson } from './lib/scrub.mjs';
const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : d; };
const flag = (k) => args.includes(`--${k}`);
const MODEL = resolve(root, opt('model', 'models/Qwen3.5-0.8B-Q8_0.gguf'));
const MMPROJ = resolve(root, opt('mmproj', 'models/Qwen3.5-0.8B-mmproj-F16.gguf'));
const RUNS = +opt('runs', 3);
const OUT = resolve(root, opt('out', 'results/compare-vision'));
const QUESTION = 'Describe this image.';
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[(s.length - 1) >> 1] : NaN; };

mkdirSync(join(root, 'results', 'scratch'), { recursive: true });
const sq = shapes(768, 768);
const SQ_PNG = join(root, 'results', 'scratch', 'bench-shapes-768.png');
writeFileSync(SQ_PNG, encodePNG(sq));
const IMAGES = [
  { name: '768×768 PNG (synthetic shapes)', file: SQ_PNG, raw: sq },
  { name: '640×488 JPEG (newspaper photo)', file: join(root, 'test', 'fixtures', 'newspaper.jpg') },
];
const rows = [];

// ---------------------------------------------------------------- native llama.cpp (llama-mtmd-cli)
function mtmdRun(exe, image, extra) {
  const r = spawnSyncBoth(exe, ['-m', MODEL, '--mmproj', MMPROJ, '--image', image, '-p', QUESTION, '-n', '1', '--temp', '0', '-v', ...extra]);
  const num = (re) => { const m = r.match(re); return m ? +m[1] : NaN; };
  return {
    encodeMs: num(/mtmd batch encoding done in (\d+) ms/) || num(/image slice encoded in (\d+) ms/),
    imagePrefillMs: num(/image decoded \(batch 1\/1\) in (\d+) ms/),
    ttftMs: num(/prompt eval time =\s+([\d.]+) ms/),
    tokens: num(/image_tokens->nx = (\d+)/) * num(/image_tokens->ny = (\d+)/),
  };
}
function spawnSyncBoth(exe, a) {
  const r = spawnSync(exe, a, { encoding: 'utf8', maxBuffer: 64 << 20 });
  if (r.status !== 0) throw new Error(`${basename(exe)} exited ${r.status}: ${(r.stderr || '').slice(-400)}`);
  return `${r.stdout}\n${r.stderr}`;
}

if (!flag('skip-native')) {
  const builds = [
    ['llama.cpp CPU, 4 threads', join(root, 'tools', 'llama.cpp', 'llama-mtmd-cli.exe'), ['-t', '4', '-ngl', '0', '--no-mmproj-offload']],
    ['llama.cpp CPU, default threads', join(root, 'tools', 'llama.cpp', 'llama-mtmd-cli.exe'), ['-ngl', '0', '--no-mmproj-offload']],
    ['llama.cpp Vulkan', join(root, 'tools', 'llama.cpp-b13041-vulkan', 'llama-mtmd-cli.exe'), ['-ngl', '99']],
  ];
  for (const [name, exe, extra] of builds) {
    if (!existsSync(exe)) { console.log(`skip ${name}: ${exe} missing`); continue; }
    for (const im of IMAGES) {
      const rs = [];
      for (let i = 0; i < RUNS; i++) rs.push(mtmdRun(exe, im.file, extra));
      const row = { engine: name, image: im.name, tokens: rs[0].tokens, encodeMs: median(rs.map((x) => x.encodeMs)), imagePrefillMs: median(rs.map((x) => x.imagePrefillMs)), ttftMs: median(rs.map((x) => x.ttftMs)), runs: rs };
      rows.push(row);
      console.log(`${name} | ${im.name}: ${row.tokens} tokens, encode ${row.encodeMs} ms, TTFT ${row.ttftMs} ms`);
    }
  }
}

// ---------------------------------------------------------------- llm.wasm in Chrome
if (!flag('skip-browser')) {
  const { chromium } = await import('playwright');
  const browser = await chromium.launch({ channel: process.env.LLM_WASM_GPU_CHANNEL || 'chrome' });
  const port = await new Promise((res) => { const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => res(p)); }); });
  const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((res, rej) => { server.stdout.on('data', (d) => { if (String(d).includes('http://')) res(); }); server.on('exit', (c) => rej(new Error(`server exited ${c}`))); });
  try {
    for (const [name, load] of [['llm.wasm wasm, 4 threads', { backend: 'wasm', threads: 4 }], ['llm.wasm wasm, auto threads', { backend: 'wasm' }], ['llm.wasm WebGPU', { backend: 'webgpu' }]]) {
      const page = await browser.newPage();
      page.on('pageerror', (e) => console.error('[page error]', e.message));
      await page.goto(`http://localhost:${port}/test/fixtures/webgpu.html`);
      await page.waitForFunction(() => window.ready === true);
      await page.setInputFiles('#file', MODEL);
      await page.setInputFiles('#mmproj', MMPROJ);
      const info = await page.evaluate((o) => window.load('e', { ctx: 4096, ...o }), load);
      const vi = await page.evaluate(() => window.loadVision('e'));
      const label = load.backend === 'wasm' ? `${name} (decode ${info.threads}t / prefill ${info.prefillThreads ?? info.threads}t / vision ${vi.threads}t)` : name;
      for (const im of IMAGES) {
        if (!im.raw) await page.setInputFiles('#image', im.file);
        const x = im.raw ? { width: im.raw.width, height: im.raw.height, data: Array.from(im.raw.data) } : 'file';
        // one warm-up (shaders / activation buffers), then timed runs: encode alone, then a fresh chat with the image (TTFT)
        await page.evaluate(([x]) => window.encodeImage('e', x), [x]);
        const rs = [];
        for (let i = 0; i < RUNS; i++) {
          const r = await page.evaluate(async ([x, q, run]) => {
            const e = window.engines.e;
            const { decodeImage } = await import('/src/js/vision.js');
            const img = x === 'file' ? await decodeImage(document.getElementById('image').files[0]) : { ...x, data: Uint8Array.from(x.data) };
            // a different image per run (one pixel changed): generate() encodes it instead of reusing its embeddings
            img.data = Uint8Array.from(img.data);
            img.data[0] ^= run + 1;
            const enc = await e.encodeImage(img);
            e.reset();
            const t0 = performance.now();
            let ttft = 0, stats;
            for await (const ev of e.generate([{ role: 'user', content: [{ type: 'image', image: img }, { type: 'text', text: q }] }], { temperature: 0, maxTokens: 1 })) {
              if (ev.type === 'token' && !ttft) ttft = performance.now() - t0;
              if (ev.type === 'done') stats = ev.stats;
            }
            return { encodeMs: enc.ms, tokens: enc.nTokens, ttftMs: ttft, imageEncodeMs: stats.imageEncodeMs, prefillMs: stats.prefillMs, promptTokens: stats.promptTokens };
          }, [x, QUESTION, i]);
          rs.push(r);
        }
        const row = { engine: label, image: im.name, tokens: rs[0].tokens, encodeMs: median(rs.map((r) => r.encodeMs)), imagePrefillMs: null, promptPrefillMs: median(rs.map((r) => r.prefillMs)), ttftMs: median(rs.map((r) => r.ttftMs)), promptTokens: rs[0].promptTokens, vision: vi, runs: rs };
        rows.push(row);
        console.log(`${label} | ${im.name}: ${row.tokens} tokens, encode ${row.encodeMs.toFixed(0)} ms, prompt prefill ${row.promptPrefillMs.toFixed(0)} ms, TTFT ${row.ttftMs.toFixed(0)} ms`);
      }
      await page.evaluate(() => window.unload('e'));
      await page.close();
    }
  } finally {
    await browser.close();
    server.kill();
  }
}

const f0 = (x) => (x == null || Number.isNaN(x) ? '–' : Math.round(x).toLocaleString('en-US'));
const L = [
  `# Vision benchmark: ${basename(MODEL)} + ${basename(MMPROJ)}`, '',
  `${new Date().toISOString().slice(0, 10)}, ${cpus()[0].model.trim()} (${cpus().length} logical CPUs). Median of ${RUNS} runs after a warm-up; prompt "${QUESTION}" with one image, greedy, 1 token.`,
  'encode = vision tower + merger (image → LLM embeddings); prefill = the whole chat prompt incl. the image tokens (llama.cpp: image batch only);',
  'TTFT = wall time from generate() to the first token incl. preprocessing, encode and prefill, image file already decoded to RGB (llama.cpp: "prompt eval time").', '',
  '| engine | image | image tokens | encode ms | prefill ms | TTFT ms |', '|---|---|---:|---:|---:|---:|',
  ...rows.map((r) => `| ${r.engine} | ${r.image} | ${r.tokens} | ${f0(r.encodeMs)} | ${f0(r.promptPrefillMs ?? r.imagePrefillMs)} | ${f0(r.ttftMs)} |`),
];
writeFileSync(`${OUT}.md`, `${L.join('\n')}\n`);
writeFileSync(`${OUT}.json`, scrubbedJson({ model: basename(MODEL), mmproj: basename(MMPROJ), runs: RUNS, rows }, 1));
console.log(`\n${L.join('\n')}\n\nwrote ${OUT}.md / .json`);
