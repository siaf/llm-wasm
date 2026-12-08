// Expert offload benchmark (docs/technical-notes.md "Expert offload"): Qwen4-35B-A3B on the WebGPU backend (installed Chrome) under
// GPU memory budgets. Per budget, a fresh browser loads the model with createEngine({ gpu: { budgetBytes } }), then
// prefills a prompt (top-5 logits kept) and decodes greedily token by token through the backend (the engine's greedy
// path: on-device argmax), on two texts in a row (the cache stays warm across them, as in a conversation). Reports
// decode / prefill tok/s, TTFT, the decode hit rate, misses / stops / syncs / upload bytes per token and a PCIe model,
// and checks the greedy tokens against the first budget's run (put 'inf' first: all experts resident).
//   node scripts/offload-bench.mjs [--budgets inf,16,12,8] (GiB) [--gen 128] [--policy lfu|lru] [--decode resume|sync]
//     [--model ...] [--out results/offload-<date>]
//   node scripts/offload-bench.mjs --merge results/offload-a.json,results/offload-b.json --out results/offload-<date>
//     (runs of the same budgets -> one markdown table: best decode / prefill / TTFT, range, deterministic cache counts)
import { chromium } from 'playwright';
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs, list, startServer, modelParts, resolveModel, root } from './lib/common.mjs';

import { scrubbedJson } from './lib/scrub.mjs';
const a = parseArgs();
const model = resolveModel(a.model ?? 'models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
const budgets = list(a.budgets, ['inf', '16', '12', '8']);
const gen = +(a.gen ?? 128), GiB = 2 ** 30;
const date = new Date().toISOString().slice(0, 10);
const out = a.out ?? `results/offload-${date}`;
const TEXTS = [
  { name: 'prompt-128', raw: readFileSync(`${root}/bench/prompts/prompt-128.txt`, 'utf8') },
  { name: 'chat-code', chat: 'Write a Python function that parses a CSV file and computes the average of every numeric column. Explain the code.' },
];
const PCIE = [16e9, 25e9];

if (a.merge) {
  const runs = list(a.merge, []).map((f) => JSON.parse(readFileSync(f, 'utf8')));
  const rows = [], f1 = (x) => (x == null ? '–' : x.toFixed(1)), f0 = (x) => (x == null ? '–' : Math.round(x).toString());
  const range = (xs, f) => (xs.length > 1 ? ` (${f(Math.min(...xs))}–${f(Math.max(...xs))})` : '');
  for (const R of runs[0].results) {
    for (const T of R.texts) {
      const all = runs.map((x) => x.results.find((y) => y.budget === R.budget)?.texts.find((y) => y.name === T.name)).filter(Boolean);
      const dec = all.map((x) => x.decodeTokS), pre = all.map((x) => x.prefillTokS), ttft = all.map((x) => x.ttftMs), best = all.reduce((p, x) => (x.decodeTokS > p.decodeTokS ? x : p));
      const bytes = best.uploadMBPerTok ? best.uploadMBPerTok * 1e6 : 0, t = 1 / Math.max(...dec);
      rows.push([R.budget === 'inf' ? 'all resident' : `${R.budget} GiB`, T.name, f1(Math.max(...dec)) + range(dec, f1), f0(Math.max(...pre)) + range(pre, f0), f0(Math.min(...ttft)),
        best.hitRate == null ? '–' : (best.hitRate * 100).toFixed(1) + '%', f1(best.missesPerTok), f1(best.stopsPerTok), f1(best.uploadMBPerTok),
        ...PCIE.map((bw) => (bytes ? `${f0(bw / bytes)} / ${f1(1 / (t + bytes / bw))}` : '–')),
        best.prefillUploadGB == null ? '–' : best.prefillUploadGB.toFixed(2), all.every((x) => x.sameTokens == null || x.sameTokens === x.ids.length) ? 'yes' : 'NO']);
    }
  }
  const head = ['budget', 'text', 'decode tok/s', 'prefill tok/s', 'TTFT ms', 'decode hit', 'misses / tok', 'stops / tok', 'MB up / tok', 'PCIe 16 GB/s: bound / est tok/s', 'PCIe 25 GB/s: bound / est tok/s', 'prefill upload GB', 'greedy = all resident'];
  const md = [`| ${head.join(' | ')} |`, `|${head.map(() => '---').join('|')}|`, ...rows.map((r) => `| ${r.join(' | ')} |`)].join('\n');
  writeFileSync(out + '.md', `### Expert offload, Qwen4-35B-A3B UD-Q4_K_M (${runs.map((x) => x.date).join(', ')}, ${runs.length} runs, ${runs[0].gen} greedy tokens)\n\n${md}\n`);
  console.log(md);
  process.exit(0);
}

const server = await startServer();
const results = [];
let ref = null;
try {
  for (const b of budgets) {
    const budgetBytes = b === 'inf' ? Infinity : +b * GiB;
    const browser = await chromium.launch({ channel: process.env.LLM_WASM_GPU_CHANNEL || 'chrome' });
    try {
      const page = await browser.newPage();
      page.on('pageerror', (e) => console.log('page error: ' + e.message));
      await page.goto(`${server.origin}/test/fixtures/webgpu.html`);
      await page.waitForFunction(() => window.ready === true);
      await page.setInputFiles('#file', modelParts(model));
      const gpu = { ...(Number.isFinite(budgetBytes) ? { budgetBytes } : {}), offload: { ...(a.policy ? { policy: a.policy } : {}), ...(a.decode ? { decode: a.decode } : {}), ...(a.force ? { force: true } : {}), ...(a.predict != null ? { predict: +a.predict } : {}), ...(a.window ? { window: +a.window } : {}), ...(a.seg ? { segLayers: +a.seg } : {}) } };
      const info = await page.evaluate((g) => window.load('gpu', { backend: 'webgpu', ctx: 2048, gpu: g }), gpu);
      const off = info.gpu?.offload;
      const R = {
        budget: b, budgetBytes: Number.isFinite(budgetBytes) ? budgetBytes : null, loadMs: info.loadMs,
        gpuBytes: info.gpuBytes, offload: off ? { ...off, stats: undefined } : null, texts: [],
      };
      console.log(`budget ${b}: loaded in ${(info.loadMs / 1000).toFixed(1)} s, GPU ${(info.gpuBytes / GiB).toFixed(2)} GiB${off?.active ? `, ${off.slotsPerLayer}+ slots/layer (${off.expertsResident}/${off.expertsTotal} experts), host ${(off.hostBytes / GiB).toFixed(1)} GiB` : ''}`);
      // warm-up (pipelines, first-use costs): a few tokens, not measured
      await page.evaluate(async () => { const e = window.engines.gpu, be = e.raw.be; e.reset(); const w = e.tokenizer.encode('Hello there, how are you today?'); await be.prefill(w, 0, null, 'argmax'); for (let p = w.length; p < w.length + 4; p++) await be.forward(be.argmax(), p, 'argmax'); });
      for (const T of TEXTS) {
        const r = await page.evaluate(async ([T, gen]) => {
          const e = window.engines.gpu, be = e.raw.be;
          const { formatChat } = await import('/src/js/chat-template.js');
          const ids = e.tokenizer.encode(T.chat ? formatChat([{ role: 'user', content: T.chat }], { template: 'qwen4', enableThinking: false }) : T.raw);
          const snap = () => JSON.parse(JSON.stringify(be.counters.offload ?? {}));
          e.reset();
          const c0 = snap(), t0 = performance.now();
          await be.prefill(ids, 0, null, 'logits');
          const prefillMs = performance.now() - t0, c1 = snap();
          const l = be.logits(), top = [...l.keys()].sort((x, y) => l[y] - l[x]).slice(0, 5).map((i) => [i, l[i]]);
          let tok = top[0][0], pos = ids.length;
          const out = [tok], t1 = performance.now();
          for (let s = 1; s < gen; s++) {
            await be.forward(tok, pos++, 'argmax');
            tok = be.argmax();
            out.push(tok);
          }
          const decodeMs = performance.now() - t1, c2 = snap();
          const d = (x, y) => Object.fromEntries(Object.keys(y).filter((k) => typeof y[k] === 'number').map((k) => [k, y[k] - (x[k] ?? 0)]));
          return { tokens: ids.length, prefillMs, decodeMs, top, ids: out, text: e.tokenizer.decode(out), pre: d(c0, c1), dec: d(c1, c2) };
        }, [T, gen]);
        const steps = gen - 1, dec = r.dec;
        const x = {
          name: T.name, promptTokens: r.tokens, prefillTokS: (r.tokens * 1000) / r.prefillMs, ttftMs: r.prefillMs, decodeTokS: (steps * 1000) / r.decodeMs,
          top: r.top, ids: r.ids, text: r.text,
        };
        if (off?.active) {
          const sel = dec.hits + dec.misses;
          Object.assign(x, {
            hitRate: dec.hits / sel, missesPerTok: dec.misses / steps, stopsPerTok: (dec.passes - steps) / steps, syncsPerTok: dec.syncs / steps,
            syncMsPerTok: dec.syncMs / steps, encodeMsPerTok: dec.encodeMs / steps, gpuMsPerTok: dec.gpuMs / steps, serveMsPerTok: dec.serveMs / steps, uploadMBPerTok: dec.uploadBytes / steps / 1e6, prefetchedPerTok: dec.prefetched / steps, prefetchUsed: dec.prefetched ? dec.prefetchUsed / dec.prefetched : null,
            prefillHitRate: r.pre.prefillHits / (r.pre.prefillHits + r.pre.prefillMisses), prefillUploadGB: r.pre.uploadBytes / 1e9, prefillSyncs: r.pre.syncs,
          });
          const tok = 1 / x.decodeTokS, bytes = dec.uploadBytes / steps;
          x.pcie = PCIE.map((bw) => ({ GBs: bw / 1e9, boundTokS: bytes ? bw / bytes : null, estTokS: 1 / (tok + bytes / bw) }));
          x.prefillPcie = PCIE.map((bw) => ({ GBs: bw / 1e9, estTokS: r.tokens / (r.prefillMs / 1000 + r.pre.uploadBytes / bw) }));
        }
        if (!ref) ref = {};
        if (!ref[T.name]) ref[T.name] = r;
        else {
          const rr = ref[T.name];
          let same = 0;
          while (same < r.ids.length && r.ids[same] === rr.ids[same]) same++;
          x.sameTokens = same;
          x.topDiff = Math.max(...r.top.map(([i, v]) => { const j = rr.top.find((q) => q[0] === i); return j ? Math.abs(j[1] - v) : Infinity; }));
        }
        R.texts.push(x);
        console.log(`  ${T.name}: prefill ${x.prefillTokS.toFixed(1)} tok/s (TTFT ${x.ttftMs.toFixed(0)} ms), decode ${x.decodeTokS.toFixed(2)} tok/s`
          + (off?.active ? `, hit ${(x.hitRate * 100).toFixed(1)}%, ${x.missesPerTok.toFixed(1)} misses / ${x.stopsPerTok.toFixed(1)} stops / ${x.syncsPerTok.toFixed(1)} syncs (wait ${x.syncMsPerTok.toFixed(1)} ms, encode ${x.encodeMsPerTok.toFixed(1)} ms, serve ${x.serveMsPerTok.toFixed(1)} ms, GPU ${x.gpuMsPerTok.toFixed(1)} ms) / ${x.uploadMBPerTok.toFixed(1)} MB per token, prefetched ${x.prefetchedPerTok.toFixed(1)} (${x.prefetchUsed == null ? '-' : (x.prefetchUsed * 100).toFixed(0) + '% used'}); prefill hit ${(x.prefillHitRate * 100).toFixed(0)}%, ${x.prefillUploadGB.toFixed(2)} GB uploaded` : '')
          + (x.sameTokens != null ? `; greedy ${x.sameTokens}/${r.ids.length} = ref, top-5 max |d| ${x.topDiff.toFixed(4)}` : ''));
      }
      results.push(R);
    } finally {
      await browser.close();
    }
  }
} finally {
  server.close();
}
writeFileSync(out + '.json', scrubbedJson({ date, model: model.replace(root, '').replaceAll('\\', '/'), gen, results }, 1));
console.log(`wrote ${out}.json`);
