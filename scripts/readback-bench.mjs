// WebGPU decode readback benchmark (docs/technical-notes.md "Readbacks: polled devices and multi-step decode"): per
// browser and model, interleaved runs of greedy generation (128-token raw prompt, EOS ignored) under several gpu
// options - mapPoll (poke the device while a readback is pending) x steps (greedy forwards per readback) - with decode
// tok/s from the engine (stats) and from the wall clock (first token -> done, what a user sees), and the greedy ids
// checked against the first variant's.
//   node scripts/readback-bench.mjs --browser chrome|firefox [--models qwen3-0.6b-q8_0,...] [--variants base,poll,poll+s8]
//     [--runs 3] [--gen 128] [--out results/readback-<date>-<browser>]
// variants: base = { mapPoll: false, steps: 1 } (the old behavior), poll = { mapPoll: true, steps: 1 },
// poll+sN = { mapPoll: true, steps: N }, sN = { mapPoll: false, steps: N }, auto = the defaults.
// Firefox: Playwright's build (`npx playwright install firefox`), headed (its headless mode has no WebGPU adapter).
import { chromium, firefox } from 'playwright';
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs, list, startServer, resolveModel, modelParts, root, stats } from './lib/common.mjs';
import { scrubbedJson } from './lib/scrub.mjs';

const a = parseArgs();
const browserName = a.browser ?? 'chrome';
const MODELS = { 'qwen3-0.6b-q8_0': 'models/Qwen3-0.6B-Q8_0.gguf', 'qwen3.5-0.8b-q8_0': 'models/Qwen3.5-0.8B-Q8_0.gguf', 'qwen3-1.7b-q4_k_m': 'models/Qwen3-1.7B-Q4_K_M.gguf', 'qwen4-35b-a3b-ud-q4_k_m': 'models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf' };
const models = list(a.models, ['qwen3-0.6b-q8_0', 'qwen3.5-0.8b-q8_0']);
const variants = list(a.variants, ['base', 'poll', 'poll+s8', 'auto']);
const runs = +(a.runs ?? 3), gen = +(a.gen ?? 128);
const date = new Date().toISOString().slice(0, 10);
const out = a.out ?? `results/readback-${date}-${browserName}`;
const prompt = readFileSync(`${root}/bench/prompts/prompt-128.txt`, 'utf8');
const gpuOpts = (v) => {
  if (v === 'auto') return {};
  const m = /^(poll\+)?s(\d+)$/.exec(v);
  if (v === 'base') return { mapPoll: false, steps: 1 };
  if (v === 'poll') return { mapPoll: true, steps: 1 };
  if (m) return { mapPoll: !!m[1], steps: +m[2] };
  throw new Error(`unknown variant ${v}`);
};

const server = await startServer();
const launch = () => (browserName === 'firefox'
  ? firefox.launch({ headless: false, firefoxUserPrefs: { 'dom.webgpu.enabled': true, 'gfx.webgpu.ignore-blocklist': true } })
  : chromium.launch({ channel: browserName === 'edge' ? 'msedge' : 'chrome' }));
const results = [];
try {
  for (const id of models) {
    const browser = await launch();
    try {
      const page = await browser.newPage();
      page.on('pageerror', (e) => console.log('page error: ' + e.message));
      await page.goto(`${server.origin}/test/fixtures/webgpu.html`);
      await page.waitForFunction(() => window.ready === true);
      await page.setInputFiles('#file', modelParts(resolveModel(MODELS[id] ?? id)));
      const R = { model: id, variants: {} };
      const infos = {};
      for (const v of variants) {
        const info = await page.evaluate(([v, g]) => window.load(v, { backend: 'webgpu', ctx: 2048, gpu: g }), [v, gpuOpts(v)]);
        infos[v] = { mapPoll: info.gpu?.mapPoll ?? info.mapPoll, greedy: info.gpu?.kernels?.greedy, loadMs: info.loadMs };
        await page.evaluate((v) => window.gen(v, 'Hello', { maxTokens: 8, ignoreEos: true, raw: true }), v); // warm-up
        R.variants[v] = { gpu: gpuOpts(v), info: infos[v], runs: [] };
      }
      R.userAgent = await page.evaluate(() => navigator.userAgent);
      for (let r = 0; r < runs; r++) {
        for (const v of variants) {
          const x = await page.evaluate(async ([v, prompt, gen]) => {
            const e = window.engines[v];
            e.reset();
            const ids = [];
            let first = 0, stats;
            const t0 = performance.now();
            for await (const ev of e.generate(prompt, { raw: true, maxTokens: gen, ignoreEos: true, temperature: 0 })) {
              if (ev.type === 'token' && ev.id >= 0) { if (!ids.length) first = performance.now(); ids.push(ev.id); } else if (ev.type === 'done') stats = ev.stats;
            }
            const end = performance.now();
            return { ids, decodeTokS: stats.decodeTokS, prefillTokS: stats.prefillTokS, ttftMs: first - t0, wallTokS: ((ids.length - 1) * 1000) / (end - first) };
          }, [v, prompt, gen]);
          R.variants[v].runs.push(x);
          console.log(`${id} ${v} run ${r + 1}: decode ${x.decodeTokS.toFixed(1)} tok/s (wall ${x.wallTokS.toFixed(1)}), prefill ${x.prefillTokS.toFixed(0)}, TTFT ${x.ttftMs.toFixed(0)} ms`);
        }
      }
      const ref = R.variants[variants[0]].runs[0].ids;
      for (const v of variants) {
        const V = R.variants[v];
        V.decode = stats(V.runs.map((x) => x.decodeTokS)); V.wall = stats(V.runs.map((x) => x.wallTokS)); V.prefill = stats(V.runs.map((x) => x.prefillTokS)); V.ttft = stats(V.runs.map((x) => x.ttftMs));
        V.sameIds = V.runs.every((x) => x.ids.length === ref.length && x.ids.every((t, i) => t === ref[i]));
        V.ids = V.runs[0].ids;
        for (const x of V.runs) delete x.ids;
      }
      results.push(R);
    } finally {
      await browser.close();
    }
  }
} finally {
  server.close();
}
const f1 = (s) => (s ? `${s.median.toFixed(1)} (${s.min.toFixed(1)}–${s.max.toFixed(1)})` : '–');
const rows = results.flatMap((R) => Object.entries(R.variants).map(([v, V]) => `| ${R.model} | ${v} | ${V.info.mapPoll?.enabled ? 'on' : 'off'} (${V.info.mapPoll?.probeMs ?? '–'} ms) | ${V.info.greedy ?? ''} | ${f1(V.decode)} | ${f1(V.wall)} | ${V.prefill ? V.prefill.median.toFixed(0) : '–'} | ${V.ttft ? V.ttft.median.toFixed(0) : '–'} | ${V.sameIds ? 'yes' : 'NO'} |`));
const md = `### WebGPU readbacks, ${browserName} (${date}, ${runs} runs, ${gen} greedy tokens, prompt-128)\n\n${results[0]?.userAgent ?? ''}\n\n`
  + '| model | variant | map poll (probe) | greedy | decode tok/s (engine) | decode tok/s (wall clock) | prefill tok/s | TTFT ms | greedy = first variant |\n|---|---|---|---|---|---|---|---|---|\n' + rows.join('\n') + '\n';
writeFileSync(out + '.json', scrubbedJson({ date, browser: browserName, runs, gen, results }, 1));
writeFileSync(out + '.md', md);
console.log(md);
