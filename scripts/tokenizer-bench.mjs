// Tokenizer cost benchmark: encode / decode throughput of src/js/tokenizer.js vs input size and content type, the
// tokenizer build at load, and the same inputs through llama.cpp's and Hugging Face's tokenizers.
//
//   node scripts/tokenizer-bench.mjs [--engines node,llama,hf,transformersjs,chrome,firefox,safari] [--vocab qwen35]
//     [--sizes 1024,4096,...] [--cats prose-en,html-raw,...] [--label m4] [--smoke] [--worker] [--python path]
//
// Inputs (web/tokenizer-bench.js): English prose (Moby Dick, Project Gutenberg), raw / minified / pretty HTML (the
// Wikipedia "World War II" page), code (this repo's JS), JSON (this repo's results/*.json), CJK (紅樓夢, Project
// Gutenberg) and synthetic adversarial cases, each cut to ~1K-256K tokens. Page sources: bench/pages/ (fetched by
// scripts/fetch-pages.mjs). Engines:
//   node            the JS tokenizer in this Node process (cold: pre-token cache cleared; warm: same text again)
//   chrome|firefox  the JS tokenizer in a browser main thread (web/tokenizer-bench.html via Playwright; Chrome channel)
//   safari          the same page in real Safari (`open -a Safari`); results come back through scripts/serve.mjs
//   llama           llama.cpp (tools/llama.cpp-<build>-metal/llama-server, CPU, Qwen3.5-0.8B): /tokenize round trip
//                   minus the round trip of a 1-character request (llama-tokenize's process start is too noisy)
//   hf              HF `tokenizers` (Rust) via scripts/tokenizer-bench-hf.py (pip install tokenizers)
//   transformersjs  @huggingface/transformers' tokenizer (also JS) in this Node process
// Output: results/tokenizer-<date>-<label>.json and .md.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, openSync, readFileSync, readSync, closeSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { join, relative, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import { root, parseArgs, list, sleep, startServer, today } from './lib/common.mjs';
import { describeMachine } from './lib/machine.mjs';
import { scrubbedJson } from './lib/scrub.mjs';
import { loadManifest, ensurePage } from './fetch-pages.mjs';
import { parseGGUFHeader, NeedMoreDataError } from '../src/js/gguf.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { htmlToText } from '../src/js/tools/builtin.js';
import { baseTexts, runSweep, benchBuild, sizedInput, SIZES, CATS } from '../web/tokenizer-bench.js';

const args = parseArgs();
const smoke = !!args.smoke;
const engines = list(args.engines, ['node']);
const sizes = list(args.sizes, smoke ? ['1024', '16384'] : SIZES.map(String)).map(Number);
const cats = list(args.cats, smoke ? ['prose-en', 'html-raw', 'cjk', 'adv-letters', 'adv-spaces'] : CATS);
const vocab = args.vocab ?? 'qwen35';
const label = args.label ?? (smoke ? 'm4-smoke' : 'm4');
const modelsDir = process.env.LLM_WASM_MODELS || join(root, 'models');
const MODELS = {
  qwen3: { file: 'Qwen3-0.6B-Q8_0.gguf', hf: 'Qwen/Qwen3-0.6B' },
  qwen35: { file: 'Qwen3.5-0.8B-Q8_0.gguf', hf: 'Qwen/Qwen3.5-0.8B' },
  qwen4: { file: 'Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', hf: null },
};
const LLAMA = join(root, 'tools', `llama.cpp-${args.build ?? 'b13041'}-metal`, 'llama-server');
const median = (a) => { const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const idsHash = (ids) => createHash('sha256').update(Array.from(ids).join(',')).digest('hex').slice(0, 16);
const r1 = (x) => (x == null ? null : +x.toFixed(x < 10 ? 2 : 1));

function readHeader(path) {
  const fd = openSync(path, 'r');
  try {
    for (let n = 8 << 20; ; n *= 2) {
      const buf = new Uint8Array(n);
      const got = readSync(fd, buf, 0, n, 0);
      const t0 = performance.now();
      try { const h = parseGGUFHeader(buf.subarray(0, got)); return { h, parseMs: performance.now() - t0 }; } catch (e) { if (!(e instanceof NeedMoreDataError)) throw e; }
    }
  } finally { closeSync(fd); }
}

async function buildSources() {
  const pages = Object.fromEntries(await Promise.all(loadManifest().pages.map(async (p) => [p.id, (await ensurePage(p)).toString('utf8')])));
  const walk = (d, re) => readdirSync(join(root, d), { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(d, e.name), re) : re.test(e.name) ? [join(d, e.name)] : [])).sort();
  const code = [...walk('src/js', /\.js$/), ...walk('web', /\.js$/), ...walk('scripts', /\.mjs$/)]
    .map((f) => `// ---- ${f.replaceAll('\\', '/')} ----\n${readFileSync(join(root, f), 'utf8')}`).join('\n');
  let json = '';
  for (const f of walk('results', /\.json$/)) { if (json.length > 3e6) break; json += readFileSync(join(root, f), 'utf8') + '\n'; }
  const hlm = pages['gutenberg-hlm'];
  const cjk = hlm.slice(Math.max(0, hlm.indexOf('\n', hlm.indexOf('*** START OF')) + 1), hlm.indexOf('*** END OF') > 0 ? hlm.indexOf('*** END OF') : undefined);
  const src = { prose: htmlToText(pages['gutenberg-moby-dick']).text, html: pages['wiki-wwii'], code, json, cjk };
  mkdirSync(join(root, 'bench', 'pages', 'cache'), { recursive: true });
  writeFileSync(join(root, 'bench', 'pages', 'cache', 'tokbench-sources.json'), JSON.stringify(src));
  return src;
}

const out = { kind: 'llm-wasm-tokenizer-bench', date: new Date().toISOString(), label, machine: describeMachine({ label }), vocab, sizes, cats, build: {}, engines: {} };
const outBase = join(root, 'results', `tokenizer-${today()}-${label}`);
const save = () => { mkdirSync(join(root, 'results'), { recursive: true }); writeFileSync(outBase + '.json', scrubbedJson(out, 1)); writeFileSync(outBase + '.md', report(out)); };

const src = await buildSources();
const toks = {};
for (const [k, m] of Object.entries(MODELS)) {
  const p = join(modelsDir, m.file);
  if (!existsSync(p)) { console.log(`skip ${k}: ${m.file} not found`); continue; }
  const { h, parseMs } = readHeader(p);
  out.build[k] = { model: m.file.split('/').pop(), headerParseMs: r1(parseMs), node: benchBuild(Tokenizer, h.metadata) };
  toks[k] = Tokenizer.fromGGUF(h.metadata);
  console.log(`build ${k}: parse ${parseMs.toFixed(0)} ms, fromGGUF ${out.build[k].node.buildMs} ms (vocab ${out.build[k].node.vocab})`);
}
const tok = toks[vocab];
if (!tok) throw new Error(`no tokenizer for --vocab ${vocab}`);
const bases = baseTexts(src);

// the exact inputs every engine gets (cut with the JS tokenizer)
const inputs = [];
for (const cat of cats) {
  if (!bases[cat]) continue;
  for (const target of sizes) {
    const { text, short } = sizedInput(tok, bases[cat], target);
    const ids = tok.encode(text, { allowSpecial: false });
    inputs.push({ key: `${cat}@${target}`, cat, target, text, tokens: ids.length, hash: idsHash(ids), short });
    if (short) break;
  }
}
tok.cache.clear();
const reps = (n) => (n <= 20000 ? 5 : n <= 80000 ? 3 : 2);

for (const eng of engines) {
  console.log(`\n== ${eng}`);
  if (eng === 'node') {
    const rows = await runSweep(tok, bases, { sizes, cats, onRow: (r) => console.log(`${r.cat.padEnd(12)} ${String(r.tokens).padStart(7)} tok  cold ${r.coldMs.toFixed(1)} ms (${r.tokPerS} tok/s) warm ${r.warmMs.toFixed(1)}  nfc ${r.nfcMs.toFixed(1)} regex ${r.regexMs.toFixed(1)} rest ${r.restMs.toFixed(1)}  decode ${r.decodeMs.toFixed(1)} ms stream ${r.streamUsPerTok} us/tok`) });
    out.engines.node = { version: process.version, rows };
  } else if (eng === 'llama') {
    const server = LLAMA;
    if (!existsSync(server)) { console.log(`skip: ${server} missing (node scripts/native-bench.mjs --machine m4 downloads it)`); continue; }
    const port = 18000 + (process.pid % 1000);
    const proc = spawn(server, ['-m', join(modelsDir, MODELS[vocab].file), '--port', String(port), '-ngl', '0', '-c', '512', '-np', '1', '--no-warmup', '--log-disable'], { stdio: 'ignore' });
    try {
      const base = `http://127.0.0.1:${port}`;
      for (let i = 0; ; i++) {
        try { if ((await fetch(`${base}/health`)).ok) break; } catch { /* starting */ }
        if (i > 300) throw new Error('llama-server did not start');
        await sleep(200);
      }
      const tokenize = async (content) => {
        const body = JSON.stringify({ content, add_special: false, parse_special: false });
        const t0 = performance.now();
        const r = await (await fetch(`${base}/tokenize`, { method: 'POST', headers: { 'content-type': 'application/json' }, body })).json();
        return { ms: performance.now() - t0, ids: r.tokens };
      };
      for (let i = 0; i < 20; i++) await tokenize('warm up');
      const tiny = [];
      for (let i = 0; i < 21; i++) tiny.push((await tokenize('a')).ms);
      const rtt = median(tiny);
      const rows = [];
      for (const inp of inputs) {
        let r;
        const ms = [];
        for (let i = 0; i < reps(inp.tokens); i++) { r = await tokenize(inp.text); ms.push(r.ms); }
        const row = { cat: inp.cat, target: inp.target, tokens: r.ids.length, ms: r1(Math.max(0, median(ms) - rtt)), rawMs: r1(median(ms)), idsMatch: idsHash(r.ids) === inp.hash };
        row.tokPerS = Math.round((row.tokens * 1000) / Math.max(0.01, row.ms));
        rows.push(row);
        console.log(`${row.cat.padEnd(12)} ${String(row.tokens).padStart(7)} tok  ${row.ms} ms (raw ${row.rawMs}; ${row.tokPerS} tok/s)  ids ${row.idsMatch ? '=' : '≠'} JS`);
      }
      out.engines.llama = { release: args.build ?? 'b13041', method: 'llama-server /tokenize round trip minus a 1-character request', tinyRoundTripMs: r1(rtt), rows };
    } finally { proc.kill(); }
  } else if (eng === 'hf') {
    const py = args.python ?? process.env.LLM_WASM_PYTHON ?? 'python3';
    const dir = join(tmpdir(), 'llm-wasm-tokbench-hf');
    mkdirSync(dir, { recursive: true });
    const job = { inputs: inputs.map((inp, i) => { const path = join(dir, `${i}.txt`); writeFileSync(path, inp.text); return { key: inp.key, path, reps: reps(inp.tokens) }; }) };
    writeFileSync(join(dir, 'job.json'), JSON.stringify(job));
    const p = spawnSync(py, [join(root, 'scripts', 'tokenizer-bench-hf.py'), MODELS[vocab].hf, join(dir, 'job.json')], { encoding: 'utf8', maxBuffer: 1 << 26 });
    rmSync(dir, { recursive: true, force: true });
    if (p.status !== 0) { console.log(`skip hf: ${p.stderr.slice(-400)}`); continue; }
    const res = JSON.parse(p.stdout.trim().split('\n').pop());
    const rows = res.rows.map((r) => {
      const inp = inputs.find((x) => x.key === r.key);
      const ms = median(r.ms);
      return { cat: inp.cat, target: inp.target, tokens: r.tokens, ms: r1(ms), warmMs: r1(median(r.warmMs)), tokPerS: Math.round((r.tokens * 1000) / ms), idsMatch: r.idsHash === inp.hash };
    });
    for (const row of rows) console.log(`${row.cat.padEnd(12)} ${String(row.tokens).padStart(7)} tok  ${row.ms} ms (${row.tokPerS} tok/s) warm ${row.warmMs}  ids ${row.idsMatch ? '=' : '≠'} JS`);
    out.engines.hf = { version: res.version, repo: MODELS[vocab].hf, buildMs: r1(res.buildMs), rows };
  } else if (eng === 'transformersjs') {
    if (!MODELS[vocab].hf) continue;
    const { AutoTokenizer, env } = await import('@huggingface/transformers');
    const { version } = JSON.parse(readFileSync(join(root, 'node_modules', '@huggingface', 'transformers', 'package.json'), 'utf8'));
    let t0 = performance.now();
    const ht = await AutoTokenizer.from_pretrained(MODELS[vocab].hf);
    const loadMs = performance.now() - t0;
    const clear = () => ht.model?.cache?.clear?.();
    const rows = [];
    for (const inp of inputs) {
      const ids = Array.from(ht.encode(inp.text, { add_special_tokens: false }));
      const ms = [], warm = [];
      for (let i = 0; i < reps(inp.tokens); i++) {
        clear();
        t0 = performance.now(); ht.encode(inp.text, { add_special_tokens: false }); ms.push(performance.now() - t0);
        t0 = performance.now(); ht.encode(inp.text, { add_special_tokens: false }); warm.push(performance.now() - t0);
      }
      const row = { cat: inp.cat, target: inp.target, tokens: ids.length, ms: r1(median(ms)), warmMs: r1(median(warm)), idsMatch: idsHash(ids) === inp.hash };
      row.tokPerS = Math.round((row.tokens * 1000) / row.ms);
      rows.push(row);
      console.log(`${row.cat.padEnd(12)} ${String(row.tokens).padStart(7)} tok  ${row.ms} ms (${row.tokPerS} tok/s) warm ${row.warmMs}  ids ${row.idsMatch ? '=' : '≠'} JS`);
    }
    out.engines.transformersjs = { version, env: env?.backends ? 'node' : undefined, loadMs: r1(loadMs), cacheCleared: !!ht.model?.cache, rows };
  } else if (['chrome', 'firefox', 'safari'].includes(eng)) {
    out.engines[eng] = await browserRun(eng);
  } else console.log(`unknown engine ${eng}`);
  save();
}
save();
console.log(`\nwrote ${relative(root, outBase)}.json / .md`);
process.exit(0);

async function browserRun(name) {
  const server = await startServer();
  const id = `tb${Date.now().toString(36)}`;
  const lbl = `tokbench-${name}`;
  const file = join(root, 'results', `kit-browser-${lbl}-tokbench-${id}.json`);
  const models = ['qwen3', 'qwen35', 'qwen4'].filter((k) => toks[k]).map((k) => '/models/' + MODELS[k].file.split('/').map(encodeURIComponent).join('/'));
  models.sort((a, b) => (a.includes(MODELS[vocab].file.split('/').pop()) ? -1 : b.includes(MODELS[vocab].file.split('/').pop()) ? 1 : 0));
  const url = `${server.origin}/web/tokenizer-bench.html?id=${id}&label=${lbl}&model=${models.join(',')}&sizes=${sizes.join(',')}&cats=${cats.join(',')}${args.worker ? '&worker=1' : ''}`;
  let browser, closeSafari;
  try {
    if (name === 'safari') {
      spawnSync('open', ['-a', 'Safari', url]);
      closeSafari = () => spawnSync('osascript', ['-e', `tell application "Safari" to close (every tab of every window whose URL contains "${id}")`]);
    } else {
      const pw = await import('playwright');
      browser = name === 'chrome' ? await pw.chromium.launch({ channel: 'chrome' }) : await pw.firefox.launch();
      const page = await browser.newPage();
      page.on('console', (m) => console.log(`[${name}] ${m.text()}`));
      await page.goto(url);
    }
    const t0 = Date.now();
    for (;;) {
      await sleep(2000);
      let d = null;
      try { d = JSON.parse(readFileSync(file, 'utf8')); } catch { /* not yet */ }
      if (d?.error) throw new Error(`${name}: ${d.error}`);
      if (d?.done) {
        rmSync(file, { force: true });
        if (name === 'safari') for (const r of d.rows) console.log(`[safari] ${r.cat.padEnd(12)} ${r.tokens} tok cold ${r.coldMs} ms (${r.tokPerS} tok/s)`);
        return { userAgent: d.userAgent, build: d.build, rows: d.rows, worker: d.worker };
      }
      if (Date.now() - t0 > 60 * 60e3) throw new Error(`${name}: timed out`);
    }
  } finally {
    await browser?.close();
    closeSafari?.();
    server.close();
  }
}

function report(o) {
  const L = [];
  const engs = Object.keys(o.engines);
  L.push(`# Tokenizer cost: ${o.label} (${o.date.slice(0, 10)})`, '');
  L.push(`Machine: ${o.machine.cpu}, ${(o.machine.ramBytes / 2 ** 30).toFixed(0)} GB, ${o.machine.os}, Node ${o.machine.node}. Encode sweep vocab: \`${o.vocab}\`. Raw data: \`${relative(root, outBase)}.json\`.`, '');
  L.push('## Tokenizer build at load (`Tokenizer.fromGGUF`, median of 5)', '', '| vocab | model file | vocab size | merges | header parse ms (Node) | build ms Node | ' + engs.filter((e) => Array.isArray(o.engines[e].build)).map((e) => `build ms ${e}`).join(' | ') + ' |');
  L.push('|---|---|---:|---:|---:|---:|' + engs.filter((e) => Array.isArray(o.engines[e].build)).map(() => '---:|').join(''));
  for (const [k, b] of Object.entries(o.build)) {
    const br = engs.filter((e) => Array.isArray(o.engines[e].build)).map((e) => o.engines[e].build.find((x) => x.model === b.model)?.buildMs ?? '–');
    L.push(`| ${k} | ${b.model} | ${b.node.vocab} | ${b.node.merges} | ${b.headerParseMs} | ${b.node.buildMs} | ${br.join(' | ')}${br.length ? ' |' : ''}`);
  }
  L.push('');
  const js = engs.filter((e) => o.engines[e].rows?.[0]?.coldMs != null);
  if (js.length) {
    L.push('## Encode throughput, JS tokenizer (tokens/s, cold: pre-token cache cleared)', '');
    const keys = [...new Map(o.engines[js[0]].rows.map((r) => [`${r.cat}@${r.target}`, r])).values()];
    L.push(`| input | tokens | ${js.map((e) => `${e} ms | ${e} tok/s`).join(' | ')} | ${js[0]} warm ms | ${js[0]} NFC / regex / rest ms | ${js[0]} decode ms | ${js[0]} stream µs/tok |`);
    L.push(`|---|---:|${js.map(() => '---:|---:|').join('')}---:|---|---:|---:|`);
    for (const k of keys) {
      const cells = js.map((e) => { const r = o.engines[e].rows.find((x) => x.cat === k.cat && x.target === k.target); return r ? `${r.coldMs} | ${r.tokPerS}` : '– | –'; });
      L.push(`| ${k.cat} ~${k.target / 1024}K | ${k.tokens} | ${cells.join(' | ')} | ${k.warmMs} | ${k.nfcMs} / ${k.regexMs} / ${k.restMs} | ${k.decodeMs} | ${k.streamUsPerTok} |`);
    }
    L.push('');
    L.push('### Scaling (µs per token at the largest vs the smallest size; ~1.0 = linear)', '', `| input | ${js.join(' | ')} |`, `|---|${js.map(() => '---:|').join('')}`);
    for (const cat of [...new Set(keys.map((k) => k.cat))]) {
      const cells = js.map((e) => {
        const rs = o.engines[e].rows.filter((r) => r.cat === cat).sort((a, b) => a.tokens - b.tokens);
        return rs.length > 1 ? (rs.at(-1).usPerTok / rs[0].usPerTok).toFixed(2) + ` (${rs[0].usPerTok} → ${rs.at(-1).usPerTok} µs)` : '–';
      });
      L.push(`| ${cat} | ${cells.join(' | ')} |`);
    }
    L.push('');
  }
  if (js.length) {
    // prefill tok/s of the M4 consolidated kit run (pp128: short prompts; long prompts prefill slower, so these shares
    // are upper bounds): results/kit-2026-12-08-m4-consolidated-summary.md
    const PREFILL = { 'Qwen3.5-0.8B WebGPU': 4216, 'Qwen3.5-0.8B CPU': 1722, 'Qwen3.5-2B WebGPU': 1951, 'Qwen3.5-4B WebGPU': 858, 'Qwen3.5-4B CPU': 178, 'Qwen4 WebGPU': 402, 'Qwen4 CPU': 210 };
    L.push('## Tokenization as a share of TTFT (cold tokenize ÷ (tokenize + prefill at the kit\'s pp128 rate); upper bound)', '');
    L.push(`| engine | input | tokens | tokenize ms | ${Object.keys(PREFILL).join(' | ')} |`, `|---|---|---:|---:|${Object.keys(PREFILL).map(() => '---:|').join('')}`);
    for (const e of js) for (const r of o.engines[e].rows.filter((x) => ['prose-en', 'html-raw', 'html-pretty', 'code', 'cjk'].includes(x.cat) && x.target >= 4096 && x.target <= 65536)) {
      const cells = Object.values(PREFILL).map((rate) => `${((100 * r.coldMs) / (r.coldMs + (r.tokens * 1000) / rate)).toFixed(2)} %`);
      L.push(`| ${e} | ${r.cat} ~${r.target / 1024}K | ${r.tokens} | ${r.coldMs} | ${cells.join(' | ')} |`);
    }
    L.push('', 'Main thread: `web/app.js` runs the engine (and so `encode()`) on the page\'s main thread; one encode is one uninterrupted task of the tokenize time above.', '');
  }
  const cmp = engs.filter((e) => ['llama', 'hf', 'transformersjs'].includes(e));
  if (cmp.length && o.engines.node) {
    L.push('## Same inputs through other tokenizers (ms, cold; ids = token ids identical to the JS tokenizer)', '');
    L.push(`| input | tokens | JS (Node) | ${cmp.map((e) => `${e} | ids`).join(' | ')} |`, `|---|---:|---:|${cmp.map(() => '---:|:-:|').join('')}`);
    for (const r of o.engines.node.rows) {
      const cells = cmp.map((e) => { const x = o.engines[e].rows.find((y) => y.cat === r.cat && y.target === r.target); return x ? `${x.ms} | ${x.idsMatch ? '=' : '≠'}` : '– | –'; });
      L.push(`| ${r.cat} ~${r.target / 1024}K | ${r.tokens} | ${r.coldMs} | ${cells.join(' | ')} |`);
    }
    L.push('');
    if (o.engines.llama) L.push(`llama.cpp ${o.engines.llama.release}: \`llama-server\` \`/tokenize\` round trip minus a 1-character request (${o.engines.llama.tinyRoundTripMs} ms; includes JSON in / out).`);
    if (o.engines.hf) L.push(`HF tokenizers ${o.engines.hf.version} (${o.engines.hf.repo}); build from tokenizer.json ${o.engines.hf.buildMs} ms.`);
    if (o.engines.transformersjs) L.push(`transformers.js ${o.engines.transformersjs.version} (JS, like ours); load ${o.engines.transformersjs.loadMs} ms.`);
    L.push('');
  }
  for (const e of engs) if (o.engines[e].worker) {
    L.push(`## ${e}: the same encode in a dedicated worker`, '', `Worker build ${o.engines[e].worker.buildMs?.toFixed?.(0)} ms.`, '', '| input | tokens | round trip ms (text in, ids out) | encode in worker ms |', '|---|---:|---:|---:|');
    for (const r of o.engines[e].worker.rows) L.push(`| ${r.cat} | ${r.tokens} | ${r.roundTripMs} | ${r.workerEncodeMs} |`);
    L.push('');
  }
  return L.join('\n');
}
