// WebGPU prefill: per-kernel GPU time (timestamp queries) of a 128-token prefill for each prefill matmul tile config
// (gpu.matmul, fixed: no autotune) plus the autotuned default, in the installed Chrome; effective matmul TFLOPS per
// projection (Qwen3: qkv, o, gate_up, down). Writes results/<out>.json.
// usage: node scripts/gpu-prefill-sweep.mjs --models a.gguf,b.gguf [--configs JSON] [--reps 3] [--out prefill-<date>-webgpu]
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import net from 'node:net';
import os from 'node:os';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const { chromium } = createRequire(join(root, 'package.json'))('playwright');
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const models = arg('models', 'models/Qwen3-0.6B-Q8_0.gguf,models/Qwen3-1.7B-Q4_K_M.gguf').split(',');
const reps = Number(arg('reps', 3)), out = arg('out', `prefill-${new Date().toISOString().slice(0, 10)}-webgpu`);
const configs = JSON.parse(arg('configs', JSON.stringify([
  null, // the autotuned default (tune 'always')
  { bm: 64, bn: 64, bk: 32, f16: true }, { bm: 64, bn: 128, bk: 32, f16: true }, { bm: 128, bn: 64, bk: 32, f16: true },
  { bm: 32, bn: 64, bk: 32, f16: true }, { bm: 64, bn: 64, bk: 64, f16: true }, { bm: 64, bn: 64, bk: 32 }, { bm: 64, bn: 64, bk: 32, i8: true },
])));

const port = await new Promise((r) => { const s = net.createServer().listen(0, () => { const p = s.address().port; s.close(() => r(p)); }); });
const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((r) => server.stdout.on('data', (d) => { if (String(d).includes('http://')) r(); }));
const browser = await chromium.launch({ channel: 'chrome' });
const prompt = readFileSync(join(root, 'bench/prompts/prompt-128.txt'), 'utf8');
const runs = [];
try {
  for (const file of models) {
    for (const mm of configs) {
      const page = await browser.newPage();
      await page.goto(`http://localhost:${port}/test/fixtures/webgpu.html`);
      await page.waitForFunction(() => window.ready === true);
      await page.setInputFiles('#file', join(root, file));
      const r = await page.evaluate(async ([mm, text, reps]) => {
        let info;
        try { info = await window.load('e', { backend: 'webgpu', ctx: 2048, speculative: false, gpu: mm ? { matmul: mm, tune: false } : { tune: 'always' } }); } catch (e) { return { error: String(e.message ?? e).slice(0, 200) }; }
        const e = window.engines.e, c = e.info.config, ids = e.tokenizer.encode(text).slice(0, 128), T = ids.length;
        for (let i = 0; i < 2; i++) { e.reset(); await e.raw.prefill(ids, 0); } // warm-up
        const t0 = performance.now();
        const prof = await e.raw.gpuProfile(async () => { for (let i = 0; i < reps; i++) { e.reset(); await e.raw.prefill(ids, 0); } });
        const wallMs = (performance.now() - t0) / reps;
        const t1 = performance.now();
        for (let i = 0; i < reps; i++) { e.reset(); await e.raw.prefill(ids, 0); }
        const untimedMs = (performance.now() - t1) / reps; // one compute pass per step (no per-dispatch timestamps)
        const qd = c.nHeads * c.headDim, kv = c.nKvHeads * c.headDim, L = c.nLayers;
        const flops = { qkv: 2 * T * c.dim * (qd + 2 * kv) * L, o: 2 * T * qd * c.dim * L, gate_up: 2 * T * c.dim * 2 * c.hiddenDim * L, down: 2 * T * c.hiddenDim * c.dim * L };
        const kernels = Object.fromEntries(Object.entries(prof).map(([k, ms]) => [k, ms / reps]));
        return { T, matmul: info.gpu.kernels.matmul, tuning: info.gpu.tuning?.matmul ?? null, kernels, wallMs, untimedMs, prefillTokS: (1000 * T) / untimedMs, flops };
      }, [mm, prompt, reps]);
      await page.evaluate(() => window.unload('e')).catch(() => {});
      await page.close();
      if (!r.error) {
        const gpuMs = Object.values(r.kernels).reduce((a, b) => a + b, 0), mmMs = ['qkv', 'o', 'gate_up', 'down'].reduce((a, k) => a + (r.kernels[k] ?? 0), 0);
        r.gpuMs = gpuMs; r.matmulShare = mmMs / gpuMs;
        r.tflops = Object.fromEntries(Object.entries(r.flops).map(([k, f]) => [k, r.kernels[k] ? f / (r.kernels[k] * 1e9) : null]));
      }
      runs.push({ model: basename(file), config: mm ?? 'autotuned', ...r });
      const x = runs.at(-1);
      console.log(`${x.model} ${JSON.stringify(x.config)}: ${x.error ?? `prefill ${x.prefillTokS.toFixed(0)} tok/s, GPU ${x.gpuMs.toFixed(2)} ms (matmuls ${(100 * x.matmulShare).toFixed(0)}%), TFLOPS ${Object.entries(x.tflops).map(([k, v]) => `${k} ${v?.toFixed(2)}`).join(' ')}`}`);
    }
  }
} finally {
  server.kill();
  await Promise.race([browser.close(), new Promise((r) => setTimeout(r, 5000))]);
}
mkdirSync(join(root, 'results'), { recursive: true });
const machine = { platform: os.platform(), arch: os.arch(), cpu: os.cpus()[0]?.model, logicalCpus: os.cpus().length, ramBytes: os.totalmem(), node: process.version };
writeFileSync(join(root, 'results', `${out}.json`), JSON.stringify({ kind: 'gpu-prefill-sweep', date: new Date().toISOString(), machine, reps, prompt: 'bench/prompts/prompt-128.txt (128 tokens)', runs }, null, 1) + '\n');
console.log(`results/${out}.json`);
process.exit(0);
