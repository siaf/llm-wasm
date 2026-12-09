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
import { tmpdir, loadavg } from 'node:os';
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
const r3 = (x) => +x.toFixed(3);
// prefill tok/s of the quiet-machine M4 consolidated kit run (results/kit-2026-12-08-m4-consolidated-summary.md; pp128,
// Chrome): long prompts prefill slower, so shares computed with these rates are upper bounds
const PREFILL = { 'Qwen3-0.6B GPU': 4864, 'Qwen3.5-0.8B GPU': 4216, 'Qwen3.5-2B GPU': 1951, 'Qwen3.5-4B GPU': 858, 'Qwen4 GPU': 402, 'Qwen3.5-0.8B CPU': 1722, 'Qwen3.5-4B CPU': 178, 'Qwen4 CPU': 210 };
const NATIVE = ['llama', 'hf', 'transformersjs'];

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
  const pages = Object.fromEntries(await Promise.all(loadManifest().pages.map(async (p) => [p.id, (await ensurePage(p, { offline: true })).toString('utf8')])));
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
const reps = (n) => (n <= 20000 ? 7 : n <= 80000 ? 5 : 3);
const rounds = Number(args.rounds ?? (smoke ? 1 : 3));
const la = () => loadavg().map((x) => +x.toFixed(1));
out.rounds = rounds;
out.note = args.note ?? null;
out.load = [];
const raw = {};
// engines interleaved in rounds (the order rotates each round): background load drifts, so each engine sees it alike
for (let round = 0; round < rounds; round++) {
  const order = engines.map((_, i) => engines[(i + round) % engines.length]);
  for (const eng of order) {
    console.log(`\n== round ${round + 1}/${rounds}: ${eng} (load ${la().join(' ')})`);
    const load0 = la(), t0 = Date.now();
    const res = await runEngine(eng);
    out.load.push({ round: round + 1, engine: eng, loadStart: load0, loadEnd: la(), minutes: +((Date.now() - t0) / 60e3).toFixed(1) });
    if (!res) continue;
    (raw[eng] ??= []).push(res);
    out.engines[eng] = aggregate(raw[eng]);
    save();
  }
}
save();
console.log(`\nwrote ${relative(root, outBase)}.json / .md`);
process.exit(0);

/** One engine's rounds -> one result: median over every cold sample of every round, min of all, per-round medians. */
function aggregate(list) {
  const last = list.at(-1), groups = new Map();
  for (const v of list) for (const r of v.rows) { const k = `${r.cat}@${r.target}`; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); }
  const rows = [...groups.values()].map((rs) => {
    const r0 = { ...rs[0] };
    if (r0.coldMs != null) {
      const all = rs.flatMap((r) => r.coldAll ?? [r.coldMs]);
      for (const f of ['warmMs', 'nfcMs', 'regexMs', 'decodeMs', 'streamUsPerTok']) r0[f] = r3(median(rs.map((r) => r[f])));
      Object.assign(r0, { coldMs: r3(median(all)), coldMin: r3(Math.min(...all)), coldMax: r3(Math.max(...all)), n: all.length, roundMedians: rs.map((r) => r.coldMs) });
      r0.restMs = r3(r0.coldMs - r0.nfcMs - r0.regexMs);
      r0.tokPerS = Math.round((r0.tokens * 1000) / r0.coldMs);
      r0.tokPerSBest = Math.round((r0.tokens * 1000) / r0.coldMin);
      r0.warmTokPerS = Math.round((r0.tokens * 1000) / r0.warmMs);
      r0.usPerTok = r3((r0.coldMs * 1000) / r0.tokens);
      r0.usPerTokBest = r3((r0.coldMin * 1000) / r0.tokens);
      delete r0.coldAll; delete r0.reps;
    } else {
      const all = rs.flatMap((r) => r.msAll ?? [r.ms]);
      Object.assign(r0, { ms: r1(median(all)), msMin: r1(Math.min(...all)), n: all.length, idsMatch: rs.every((r) => r.idsMatch), roundMedians: rs.map((r) => r.ms) });
      if (r0.warmMs != null) r0.warmMs = r1(median(rs.map((r) => r.warmMs)));
      r0.tokPerS = Math.round((r0.tokens * 1000) / Math.max(0.01, r0.ms));
      r0.tokPerSBest = Math.round((r0.tokens * 1000) / Math.max(0.01, r0.msMin));
      delete r0.msAll; delete r0.rawMs;
    }
    return r0;
  });
  const res = { ...last, rounds: list.length, rows };
  if (Array.isArray(last.build)) res.build = last.build.map((b) => ({ ...b, buildMs: r1(median(list.map((v) => v.build.find((x) => x.model === b.model)?.buildMs).filter((x) => x != null))), buildMin: r1(Math.min(...list.map((v) => v.build.find((x) => x.model === b.model)?.buildMin ?? Infinity))) }));
  if (last.worker) {
    res.worker = { buildMs: median(list.map((v) => v.worker?.buildMs).filter((x) => x != null)), rows: last.worker.rows.map((w) => {
      const ws = list.map((v) => v.worker?.rows.find((x) => x.tokens === w.tokens)).filter(Boolean);
      return { ...w, roundTripMs: r1(median(ws.map((x) => x.roundTripMs))), roundTripMin: r1(Math.min(...ws.map((x) => x.roundTripMs))), workerEncodeMs: r1(median(ws.map((x) => x.workerEncodeMs))) };
    }) };
  }
  return res;
}

async function runEngine(eng) {
  if (eng === 'node') {
    const rows = await runSweep(tok, bases, { sizes, cats, onRow: (r) => console.log(`${r.cat.padEnd(12)} ${String(r.tokens).padStart(7)} tok  cold ${r.coldMs.toFixed(1)} ms (${r.tokPerS} tok/s) warm ${r.warmMs.toFixed(1)}  nfc ${r.nfcMs.toFixed(1)} regex ${r.regexMs.toFixed(1)} rest ${r.restMs.toFixed(1)}  decode ${r.decodeMs.toFixed(1)} ms stream ${r.streamUsPerTok} us/tok`) });
    return { version: process.version, rows };
  } else if (eng === 'llama') {
    const server = LLAMA;
    if (!existsSync(server)) { console.log(`skip: ${server} missing (node scripts/native-bench.mjs --machine m4 downloads it)`); return null; }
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
        const row = { cat: inp.cat, target: inp.target, tokens: r.ids.length, ms: r1(Math.max(0, median(ms) - rtt)), msAll: ms.map((x) => Math.max(0, x - rtt)), rawMs: r1(median(ms)), idsMatch: idsHash(r.ids) === inp.hash };
        row.tokPerS = Math.round((row.tokens * 1000) / Math.max(0.01, row.ms));
        rows.push(row);
        console.log(`${row.cat.padEnd(12)} ${String(row.tokens).padStart(7)} tok  ${row.ms} ms (raw ${row.rawMs}; ${row.tokPerS} tok/s)  ids ${row.idsMatch ? '=' : '≠'} JS`);
      }
      return { release: args.build ?? 'b13041', method: 'llama-server /tokenize round trip minus a 1-character request', tinyRoundTripMs: r1(rtt), rows };
    } finally { proc.kill(); }
  } else if (eng === 'hf') {
    const py = args.python ?? process.env.LLM_WASM_PYTHON ?? 'python3';
    const dir = join(tmpdir(), 'llm-wasm-tokbench-hf');
    mkdirSync(dir, { recursive: true });
    const job = { inputs: inputs.map((inp, i) => { const path = join(dir, `${i}.txt`); writeFileSync(path, inp.text); return { key: inp.key, path, reps: reps(inp.tokens) }; }) };
    writeFileSync(join(dir, 'job.json'), JSON.stringify(job));
    const p = spawnSync(py, [join(root, 'scripts', 'tokenizer-bench-hf.py'), MODELS[vocab].hf, join(dir, 'job.json')], { encoding: 'utf8', maxBuffer: 1 << 26 });
    rmSync(dir, { recursive: true, force: true });
    if (p.status !== 0) { console.log(`skip hf: ${p.stderr.slice(-400)}`); return null; }
    const res = JSON.parse(p.stdout.trim().split('\n').pop());
    const rows = res.rows.map((r) => {
      const inp = inputs.find((x) => x.key === r.key);
      const ms = median(r.ms);
      return { cat: inp.cat, target: inp.target, tokens: r.tokens, ms: r1(ms), msAll: r.ms, warmMs: r1(median(r.warmMs)), tokPerS: Math.round((r.tokens * 1000) / ms), idsMatch: r.idsHash === inp.hash };
    });
    for (const row of rows) console.log(`${row.cat.padEnd(12)} ${String(row.tokens).padStart(7)} tok  ${row.ms} ms (${row.tokPerS} tok/s) warm ${row.warmMs}  ids ${row.idsMatch ? '=' : '≠'} JS`);
    return { version: res.version, repo: MODELS[vocab].hf, buildMs: r1(res.buildMs), rows };
  } else if (eng === 'transformersjs') {
    if (!MODELS[vocab].hf) return null;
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
      const row = { cat: inp.cat, target: inp.target, tokens: ids.length, ms: r1(median(ms)), msAll: ms, warmMs: r1(median(warm)), idsMatch: idsHash(ids) === inp.hash };
      row.tokPerS = Math.round((row.tokens * 1000) / row.ms);
      rows.push(row);
      console.log(`${row.cat.padEnd(12)} ${String(row.tokens).padStart(7)} tok  ${row.ms} ms (${row.tokPerS} tok/s) warm ${row.warmMs}  ids ${row.idsMatch ? '=' : '≠'} JS`);
    }
    return { version, loadMs: r1(loadMs), cacheCleared: !!ht.model?.cache, rows };
  } else if (['chrome', 'firefox', 'safari'].includes(eng)) {
    return browserRun(eng);
  }
  console.log(`unknown engine ${eng}`);
  return null;
}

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
  const js = engs.filter((e) => o.engines[e].rows?.[0]?.coldMs != null);
  const cmp = engs.filter((e) => NATIVE.includes(e));
  const ms = (x) => (x == null ? '–' : x < 10 ? x.toFixed(2) : x < 100 ? x.toFixed(1) : x.toFixed(0));
  const kt = (x) => (x == null ? '–' : x >= 1e6 ? (x / 1e6).toFixed(2) + ' M' : (x / 1e3).toFixed(1) + ' K');
  const find = (e, cat, target) => o.engines[e]?.rows.find((r) => r.cat === cat && r.target === target);
  const minOf = (r) => r?.coldMin ?? r?.msMin;
  const loads = o.load.map((l) => l.loadStart[0]).concat(o.load.map((l) => l.loadEnd[0]));
  L.push(`# Tokenizer cost: ${o.label} (${o.date.slice(0, 10)})`, '');
  if (o.note) L.push(`**${o.note}**`, '');
  L.push(`Machine: ${o.machine.cpu}, ${(o.machine.ramBytes / 2 ** 30).toFixed(0)} GB, ${o.machine.os}, Node ${o.machine.node}. Encode sweep vocab: \`${o.vocab}\` (Qwen3.5 / Qwen4, 248k tokens).`
    + ` ${o.rounds} round(s); engines interleaved, order rotated each round. Cells: median of every cold sample of every round, with the minimum (best of N) in parentheses. 1-minute load average during the runs: ${loads.length ? `${Math.min(...loads).toFixed(0)}–${Math.max(...loads).toFixed(0)}` : '–'} (${o.machine.logicalCpus} logical CPUs). Raw data: \`${relative(root, outBase)}.json\`.`, '');
  const uas = engs.filter((e) => o.engines[e].userAgent).map((e) => `${e}: \`${o.engines[e].userAgent}\``);
  if (uas.length) L.push(`Browsers (main thread unless noted): ${uas.join('; ')}. Firefox is Playwright's Firefox build.`, '');
  L.push('Cold = the tokenizer\'s pre-token cache cleared before each run (a new page); warm = the same text again. Inputs: `prose-en` Moby Dick (Project Gutenberg), `html-*` the Wikipedia "World War II" page (raw / minified / one tag per line), `code` this repo\'s JS, `json` `results/*.json`, `cjk` 紅樓夢 (Project Gutenberg); `adv-*` synthetic (letters without spaces, base64, runs of 16–4096 spaces between words, one 1M-character space run, digits, one punctuation run, `aaaa…`).', '');

  L.push('## Tokenizer build at load (`Tokenizer.fromGGUF`, ms)', '');
  const bEngs = engs.filter((e) => Array.isArray(o.engines[e].build));
  L.push(`| vocab | vocab size | merges | GGUF header parse (Node) | Node | ${bEngs.join(' | ')} |`, `|---|---:|---:|---:|---:|${bEngs.map(() => '---:|').join('')}`);
  for (const [k, b] of Object.entries(o.build)) L.push(`| ${k} | ${b.node.vocab} | ${b.node.merges} | ${b.headerParseMs} | ${b.node.buildMs} | ${bEngs.map((e) => o.engines[e].build.find((x) => x.model === b.model)?.buildMs ?? '–').join(' | ')} |`);
  L.push('');

  if (js.length) {
    L.push('## Encode, JS tokenizer: ms (best) and tokens/s', '');
    const keys = o.engines[js[0]].rows;
    L.push(`| input | tokens | ${js.map((e) => `${e} ms`).join(' | ')} | ${js.map((e) => `${e} tok/s (best)`).join(' | ')} |`, `|---|---:|${js.map(() => '---:|').join('')}${js.map(() => '---:|').join('')}`);
    for (const k of keys) {
      const rs = js.map((e) => find(e, k.cat, k.target));
      L.push(`| ${k.cat} ~${k.target / 1024}K${k.short ? ' (all)' : ''} | ${k.tokens} | ${rs.map((r) => (r ? `${ms(r.coldMs)} (${ms(r.coldMin)})` : '–')).join(' | ')} | ${rs.map((r) => (r ? `${kt(r.tokPerS)} (${kt(r.tokPerSBest)})` : '–')).join(' | ')} |`);
    }
    L.push('');
    const n0 = js[0];
    L.push(`### ${n0}: where the time goes (cold medians, ms), warm re-encode, decode`, '');
    L.push('| input | tokens | NFC | pre-tokenizer regex | BPE + rest | warm (cache hit) | decode all | streaming decode µs/token |', '|---|---:|---:|---:|---:|---:|---:|---:|');
    for (const r of o.engines[n0].rows) L.push(`| ${r.cat} ~${r.target / 1024}K | ${r.tokens} | ${ms(r.nfcMs)} | ${ms(r.regexMs)} | ${ms(r.restMs)} | ${ms(r.warmMs)} | ${ms(r.decodeMs)} | ${r.streamUsPerTok} |`);
    L.push('');
    L.push('### Scaling: best µs per token at each size (flat = linear)', '');
    const sz = o.sizes;
    for (const e of js) {
      L.push(`${e}:`, '', `| input | ${sz.map((x) => `~${x / 1024}K`).join(' | ')} | largest ÷ smallest |`, `|---|${sz.map(() => '---:|').join('')}---:|`);
      for (const cat of [...new Set(o.engines[e].rows.map((r) => r.cat))]) {
        const rs = sz.map((t) => find(e, cat, t));
        const have = rs.filter(Boolean);
        L.push(`| ${cat} | ${rs.map((r) => (r ? r.usPerTokBest.toFixed(2) : '–')).join(' | ')} | ${have.length > 1 ? (have.at(-1).usPerTokBest / have[0].usPerTokBest).toFixed(2) : '–'} |`);
      }
      L.push('');
    }
  }

  if (cmp.length && o.engines.node) {
    L.push('## The same inputs through other tokenizers (ms, best in parentheses; ratio = JS best ÷ other best, > 1: JS slower)', '');
    const jsE = ['node', ...js.filter((e) => e !== 'node')];
    L.push(`| input | tokens | ${jsE.map((e) => `JS ${e}`).join(' | ')} | ${cmp.map((e) => `${e} | ids | node ÷ ${e} | ${jsE.includes('chrome') ? `chrome ÷ ${e}` : ''}`).join(' | ')} |`,
      `|---|---:|${jsE.map(() => '---:|').join('')}${cmp.map(() => '---:|:-:|---:|---:|').join('')}`);
    for (const r of o.engines.node.rows) {
      const ch = find('chrome', r.cat, r.target);
      const cells = cmp.map((e) => {
        const x = find(e, r.cat, r.target);
        if (!x) return '– | – | – | –';
        return `${ms(x.ms)} (${ms(x.msMin)}) | ${x.idsMatch ? '=' : '≠'} | ${(r.coldMin / Math.max(0.01, x.msMin)).toFixed(2)} | ${ch ? (ch.coldMin / Math.max(0.01, x.msMin)).toFixed(2) : ''}`;
      });
      L.push(`| ${r.cat} ~${r.target / 1024}K | ${r.tokens} | ${jsE.map((e) => { const y = find(e, r.cat, r.target); return y ? `${ms(y.coldMs)} (${ms(y.coldMin)})` : '–'; }).join(' | ')} | ${cells.join(' | ')} |`);
    }
    L.push('');
    if (o.engines.llama) L.push(`- llama.cpp ${o.engines.llama.release}: \`llama-server\` \`/tokenize\` (CPU), round trip minus a 1-character request (${o.engines.llama.tinyRoundTripMs} ms; still includes JSON in / out of the ids).`);
    if (o.engines.hf) L.push(`- HF tokenizers ${o.engines.hf.version} (Rust, Python binding; ${o.engines.hf.repo}), BPE cache cleared per cold run; special-token text encoded as text (\`encode_special_tokens\`).`);
    if (o.engines.transformersjs) L.push(`- transformers.js ${o.engines.transformersjs.version}: also JS (an alternative, not a native baseline); it matches \`<|im_end|>\` text in the code input as a special token, hence ≠ there.`);
    L.push('');
  }

  const browserMain = js.filter((e) => e !== 'node');
  const shareEngs = browserMain.length ? browserMain : js;
  if (shareEngs.length) {
    L.push('## Tokenization as a share of TTFT', '');
    L.push('share = tokenize ÷ (tokenize + prompt tokens ÷ prefill rate). Prefill rates from the quiet-machine M4 consolidated run (Chrome, pp128; long prompts prefill slower, so these are upper bounds); tokenize = this run\'s median (inflated by the background load) and, in parentheses, its best.', '');
    L.push(`| engine | input | tokens | tokenize ms | ${Object.entries(PREFILL).map(([k, v]) => `${k} (${v} tok/s)`).join(' | ')} |`, `|---|---|---:|---:|${Object.keys(PREFILL).map(() => '---:|').join('')}`);
    for (const e of shareEngs) for (const r of o.engines[e].rows.filter((x) => ['prose-en', 'html-raw', 'html-pretty', 'code', 'json', 'cjk'].includes(x.cat) && x.target >= 4096 && x.target <= 65536)) {
      const sh = (t, rate) => (100 * t) / (t + (r.tokens * 1000) / rate);
      L.push(`| ${e} | ${r.cat} ~${r.target / 1024}K | ${r.tokens} | ${ms(r.coldMs)} (${ms(r.coldMin)}) | ${Object.values(PREFILL).map((rate) => `${sh(r.coldMs, rate).toFixed(2)} % (${sh(r.coldMin, rate).toFixed(2)})`).join(' | ')} |`);
    }
    L.push('');
    L.push('## Main thread', '');
    L.push('`web/app.js` imports `engine.js` directly, so `encode()` runs on the page\'s main thread: one uninterrupted task per prompt (input events and rendering wait). Cold encode as one task, median (best):', '');
    L.push(`| input | ${browserMain.map((e) => `${e} ms`).join(' | ')} |`, `|---|${browserMain.map(() => '---:|').join('')}`);
    for (const r of o.engines[shareEngs[0]].rows.filter((x) => ['prose-en', 'html-raw', 'cjk', 'adv-spaces'].includes(x.cat) && x.target >= 16384)) {
      L.push(`| ${r.cat} ~${r.target / 1024}K (${r.tokens} tok) | ${browserMain.map((e) => { const y = find(e, r.cat, r.target); return y ? `${ms(y.coldMs)} (${ms(y.coldMin)})` : '–'; }).join(' | ')} |`);
    }
    L.push('');
  }
  for (const e of engs) if (o.engines[e].worker) {
    L.push(`### ${e}: the same encode in a dedicated worker`, '', `Worker build ${ms(o.engines[e].worker.buildMs)} ms.`, '', '| input | tokens | round trip ms, median (best) (text in, ids out) | encode in the worker ms |', '|---|---:|---:|---:|');
    for (const r of o.engines[e].worker.rows) L.push(`| ${r.cat} | ${r.tokens} | ${ms(r.roundTripMs)} (${ms(r.roundTripMin)}) | ${ms(r.workerEncodeMs)} |`);
    L.push('');
  }
  if (o.load.length) {
    L.push('## Load during the runs', '', '| round | engine | minutes | load avg 1 / 5 / 15 min, start → end |', '|---:|---|---:|---|');
    for (const l of o.load) L.push(`| ${l.round} | ${l.engine} | ${l.minutes} | ${l.loadStart.join(' / ')} → ${l.loadEnd.join(' / ')} |`);
    L.push('');
  }
  return L.join('\n');
}
