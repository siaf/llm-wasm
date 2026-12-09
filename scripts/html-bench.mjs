// Large-HTML browser use cases: page → extraction → tokens → tokenize → prefill → TTFT → short answer, per model and
// backend, plus the use-case tasks (gist, page Q&A, schema-constrained JSON extraction, two-tab comparison) scored
// against hand labels (bench/pages/tasks.json).
//
//   node scripts/html-bench.mjs [--engines static,chrome-webgpu,chrome-wasm,llama-metal] [--models qwen3.5-0.8b,...]
//     [--pages id,id] [--ctx 65536] [--wasm-budget 16384] [--multi] [--label m4] [--extract reader|h2t]
//
// static         Node: per page HTML bytes, extraction time (fetch_page_text's htmlToText and the reader-mode
//                web/html-reader.js), tokens of raw / pretty-printed / extracted text, tokenize time, and where the
//                tokenize time goes by pre-token class (whitespace runs, CJK, words, digits, other)
// chrome-webgpu  llm.wasm in Chrome (web/html-bench.html, Playwright `chrome` channel), WebGPU, ctx --ctx; pages
//                longer than the context are truncated (flagged)
// chrome-wasm    the same on the wasm backend; pages over --wasm-budget tokens are skipped (CPU prefill)
// llama-metal    llama.cpp b13041 llama-server, Metal (-ngl 99), the same prompt token ids (/completion, prompt
//                cache on, json_schema for extraction): TTFT parity
// Pages are fetched by scripts/fetch-pages.mjs. Output: results/html-<date>-<label>.json and .md.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { root, parseArgs, list, sleep, startServer, today } from './lib/common.mjs';
import { describeMachine } from './lib/machine.mjs';
import { scrubbedJson } from './lib/scrub.mjs';
import { loadManifest, ensurePage } from './fetch-pages.mjs';
import { parseGGUFHeader, NeedMoreDataError } from '../src/js/gguf.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { formatChat, templateFor } from '../src/js/chat-template.js';
import { htmlToText } from '../src/js/tools/builtin.js';
import { readerText } from '../web/html-reader.js';
import { prettyHtml } from '../web/tokenizer-bench.js';
import { messagesFor, scoreTask, fitText, MAX_TOKENS } from '../web/html-bench.js';
import { openSync, readSync, closeSync } from 'node:fs';

const args = parseArgs();
const engines = list(args.engines, ['static']);
const MODELS = {
  'qwen3.5-0.8b': { file: 'Qwen3.5-0.8B-Q8_0.gguf', arch: 'qwen35' },
  'qwen3.5-2b': { file: 'Qwen3.5-2B-Q4_K_M.gguf', arch: 'qwen35' },
  'qwen3.5-4b': { file: 'Qwen3.5-4B-Q4_K_M.gguf', arch: 'qwen35' },
  qwen4: { file: 'Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', arch: 'qwen4exp' },
};
const models = list(args.models, Object.keys(MODELS));
const ctx = Number(args.ctx ?? 65536);
const wasmBudget = Number(args['wasm-budget'] ?? 16384);
const label = args.label ?? 'm4';
const extract = args.extract ?? 'reader';
const modelsDir = process.env.LLM_WASM_MODELS || join(root, 'models');
const LLAMA = join(root, 'tools', `llama.cpp-${args.build ?? 'b13041'}-metal`, 'llama-server');
const tasks = JSON.parse(readFileSync(join(root, 'bench', 'pages', 'tasks.json'), 'utf8'));
const manifest = loadManifest();
const pageIds = list(args.pages, Object.keys(tasks.pages));
const now = () => performance.now();
const r2 = (x) => +x.toFixed(2);

function readHeader(path) {
  const fd = openSync(path, 'r');
  try {
    for (let n = 8 << 20; ; n *= 2) {
      const buf = new Uint8Array(n);
      const got = readSync(fd, buf, 0, n, 0);
      try { return parseGGUFHeader(buf.subarray(0, got)); } catch (e) { if (!(e instanceof NeedMoreDataError)) throw e; }
    }
  } finally { closeSync(fd); }
}
const tok = Tokenizer.fromGGUF(readHeader(join(modelsDir, MODELS['qwen3.5-0.8b'].file)).metadata); // Qwen3.5 and Qwen4 share the vocab

const out = { kind: 'llm-wasm-html-bench', date: new Date().toISOString(), label, machine: describeMachine({ label }), ctx, wasmBudget, extract, static: [], runs: [] };
const outBase = join(root, 'results', `html-${today()}-${label}`);
const save = () => { mkdirSync(join(root, 'results'), { recursive: true }); writeFileSync(outBase + '.json', scrubbedJson(out, 1)); writeFileSync(outBase + '.md', report(out)); };

const pages = {};
for (const pid of pageIds) {
  const p = manifest.pages.find((x) => x.id === pid);
  if (!p) throw new Error(`unknown page ${pid}`);
  const html = (await ensurePage(p, { offline: true })).toString('utf8');
  const h2t = htmlToText(html), rd = readerText(html);
  pages[pid] = { p, html, h2t, rd, chosen: extract === 'h2t' ? h2t : rd };
}

// ---- where tokenize time goes, by pre-token class (the per-piece steps of Tokenizer._encodeOrdinary, cold cache)
const CJK = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
function classBreakdown(text) {
  let t0 = now();
  const norm = text.normalize('NFC');
  const nfcMs = now() - t0;
  t0 = now();
  const pieces = [...norm.matchAll(new RegExp(tok.preRe.source, 'gu'))].map((m) => m[0]);
  const regexMs = now() - t0;
  const cls = { ws: [], cjk: [], word: [], digit: [], other: [] };
  for (const s of pieces) cls[/^\s+$/u.test(s) ? 'ws' : CJK.test(s) ? 'cjk' : /\p{L}/u.test(s) ? 'word' : /^\p{N}$/u.test(s) ? 'digit' : 'other'].push(s);
  const res = { chars: text.length, pieces: pieces.length, nfcMs: r2(nfcMs), regexMs: r2(regexMs), classes: {} };
  for (const [k, list] of Object.entries(cls)) {
    const cache = new Map();
    let n = 0, chars = 0, longest = 0;
    t0 = now();
    for (const s of list) {
      let ids = cache.get(s);
      if (!ids) {
        let mapped = '';
        for (const b of tok.utf8.encode(s)) mapped += tok.byteEnc[b];
        ids = tok._bpe(mapped);
        cache.set(s, ids);
      }
      n += ids.length;
    }
    const ms = now() - t0;
    for (const s of list) { chars += s.length; if (s.length > longest) longest = s.length; }
    res.classes[k] = { pieces: list.length, chars, tokens: n, ms: r2(ms), longest };
  }
  res.bpeMs = r2(Object.values(res.classes).reduce((a, c) => a + c.ms, 0));
  res.tokens = Object.values(res.classes).reduce((a, c) => a + c.tokens, 0);
  return res;
}

for (const eng of engines) {
  console.log(`\n== ${eng}`);
  if (eng === 'static') {
    for (const [pid, { p, html, h2t, rd }] of Object.entries(pages)) {
      const time = (f, reps = 5) => { const t = []; let r; for (let i = 0; i < reps; i++) { const t0 = now(); r = f(); t.push(now() - t0); } t.sort((a, b) => a - b); return [r, r2(t[reps >> 1])]; };
      const [, h2tMs] = time(() => htmlToText(html));
      const [, readerMs] = time(() => readerText(html));
      const pretty = prettyHtml(html);
      const row = { id: pid, kind: p.kind, htmlBytes: Buffer.byteLength(html), h2tChars: h2t.text.length, readerChars: rd.text.length, h2tMs, readerMs, forms: {} };
      for (const [k, s] of [['raw', html], ['pretty', pretty], ['h2t', h2t.text], ['reader', rd.text]]) {
        const [n, ms] = time(() => { tok.cache.clear(); return tok.encode(s, { allowSpecial: false }).length; }, 3);
        row.forms[k] = { chars: s.length, tokens: n, tokenizeMs: ms, breakdown: classBreakdown(s) };
      }
      tok.cache.clear();
      out.static.push(row);
      const f = row.forms;
      console.log(`${pid.padEnd(20)} ${(row.htmlBytes / 1024).toFixed(0).padStart(5)} KB  tokens raw ${f.raw.tokens} pretty ${f.pretty.tokens} h2t ${f.h2t.tokens} reader ${f.reader.tokens}  tokenize raw ${f.raw.tokenizeMs} / reader ${f.reader.tokenizeMs} ms  extract ${h2tMs} / ${readerMs} ms  ws share raw ${(100 * f.raw.breakdown.classes.ws.ms / f.raw.breakdown.bpeMs).toFixed(0)} % pretty ${(100 * f.pretty.breakdown.classes.ws.ms / f.pretty.breakdown.bpeMs).toFixed(0)} %`);
    }
  } else if (eng === 'chrome-webgpu' || eng === 'chrome-wasm') {
    const backend = eng.split('-')[1];
    for (const m of models) {
      const r = await browserRun(m, backend);
      out.runs.push({ engine: eng, model: m, ...r });
      save();
    }
  } else if (eng === 'llama-metal') {
    for (const m of models) {
      const r = await llamaRun(m);
      out.runs.push({ engine: eng, model: m, ...r });
      save();
    }
  } else console.log(`unknown engine ${eng}`);
  save();
}
save();
console.log(`\nwrote ${relative(root, outBase)}.json / .md`);
process.exit(0);

async function browserRun(m, backend) {
  const server = await startServer();
  const id = `hb${Date.now().toString(36)}`;
  const lbl = `htmlbench-${backend}`;
  const file = join(root, 'results', `kit-browser-${lbl}-htmlbench-${id}.json`);
  const qs = new URLSearchParams({
    id, label: lbl, model: '/models/' + MODELS[m].file.split('/').map(encodeURIComponent).join('/'), backend,
    ctx: String(backend === 'wasm' ? Math.min(ctx, wasmBudget + 2048) : ctx), budget: String(backend === 'wasm' ? wasmBudget : ctx - 1024),
    truncate: backend === 'wasm' ? '0' : '1', extract, pages: pageIds.join(','), multi: args.multi ? '1' : '0',
  });
  const { chromium } = await import('playwright');
  const browser = await chromium.launch({ channel: process.env.LLM_WASM_GPU_CHANNEL || 'chrome', args: ['--enable-unsafe-webgpu'] });
  try {
    const page = await browser.newPage();
    page.on('console', (msg) => console.log(`[${m} ${backend}] ${msg.text()}`));
    await page.goto(`${server.origin}/web/html-bench.html?${qs}`);
    const t0 = Date.now();
    for (;;) {
      await sleep(3000);
      let d = null;
      try { d = JSON.parse(readFileSync(file, 'utf8')); } catch { /* not yet */ }
      if (d?.done || d?.error) {
        rmSync(file, { force: true });
        const { kind, label: _l, model: _m, machine: _x, engine: info, ...rest } = d;
        return { ...rest, engineInfo: info };
      }
      if (Date.now() - t0 > 3 * 3600e3) throw new Error('timed out');
    }
  } finally {
    await browser.close();
    server.close();
  }
}

async function llamaRun(m) {
  if (!existsSync(LLAMA)) { console.log(`skip: ${LLAMA} missing`); return { error: 'llama-server missing' }; }
  const port = 19000 + (process.pid % 1000);
  const proc = spawn(LLAMA, ['-m', join(modelsDir, MODELS[m].file), '--port', String(port), '-ngl', '99', '-c', String(ctx), '-np', '1', '--log-disable', '-fa', 'on'], { stdio: 'ignore' });
  const base = `http://127.0.0.1:${port}`;
  const res = { pages: [], multi: [] };
  try {
    const t0 = now();
    for (let i = 0; ; i++) {
      try { if ((await fetch(`${base}/health`)).ok) break; } catch { /* starting */ }
      if (i > 1500) throw new Error('llama-server did not start');
      await sleep(200);
    }
    res.loadMs = Math.round(now() - t0);
    const template = templateFor({ arch: MODELS[m].arch });
    const run = async (pgs, task) => {
      const ids = tok.encode(formatChat(messagesFor(pgs, task), { enableThinking: false, template }));
      const body = { prompt: ids, n_predict: MAX_TOKENS[task.kind], temperature: 0, top_k: 1, cache_prompt: true, ...(task.kind === 'extract' ? { json_schema: task.schema } : {}) };
      const t1 = now();
      const r = await (await fetch(`${base}/completion`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })).json();
      const wall = now() - t1;
      const tm = r.timings ?? {};
      const answer = (r.content ?? '').trim();
      return {
        promptTokens: ids.length, cachedTokens: tm.cache_n ?? r.tokens_cached ?? null, prefillMs: r2(tm.prompt_ms ?? 0), prefillTokS: Math.round(tm.prompt_per_second ?? 0),
        ttftMs: r2((tm.prompt_ms ?? 0) + (tm.predicted_n ? tm.predicted_ms / tm.predicted_n : 0)), genTokens: tm.predicted_n ?? 0, decodeTokS: r2(tm.predicted_per_second ?? 0),
        totalMs: r2(wall), answer, ...scoreTask(task, answer), ...(r.error ? { error: r.error.message ?? String(r.error) } : {}),
      };
    };
    const budget = ctx - 1024, texts = {};
    for (const [pid, { p, html, h2t, chosen }] of Object.entries(pages)) {
      const fit = fitText(tok, chosen.text, budget);
      const page = { title: chosen.title || h2t.title, url: p.url, text: fit.text };
      texts[pid] = page;
      const row = { id: pid, usedTokens: fit.tokens, truncated: fit.truncated, tasks: [] };
      let first = true;
      for (const task of tasks.pages[pid] ?? []) {
        let pg = page;
        if (task.raw) {
          const rf = fitText(tok, html, budget);
          if (rf.truncated) { row.tasks.push({ task: task.id, raw: true, skipped: 'raw HTML over the budget' }); continue; }
          pg = { ...page, text: rf.text };
        }
        const r = await run([pg], task);
        row.tasks.push({ task: task.id, kind: task.kind, ...(task.raw ? { raw: true } : {}), cold: first || !!task.raw, ...r });
        if (!task.raw) first = false;
        console.log(`[${m} metal] ${pid} ${task.id}: prompt ${r.promptTokens} (cached ${r.cachedTokens}) TTFT ${r.ttftMs} ms, prefill ${r.prefillTokS} tok/s, ${r.pass ? 'PASS' : 'fail'}: ${JSON.stringify(r.answer.slice(0, 120))}`);
      }
      res.pages.push(row);
    }
    if (args.multi) for (const mt of tasks.multi) {
      if (!mt.pages.every((pid) => texts[pid])) continue;
      const pgs = mt.pages.map((pid) => ({ ...texts[pid], text: fitText(tok, pages[pid].chosen.text, Math.floor(budget / mt.pages.length) - 64).text }));
      res.multi.push({ task: mt.id, pages: mt.pages, ...(await run(pgs, mt)) });
    }
  } finally { proc.kill(); }
  return res;
}

function report(o) {
  const L = [];
  const pct = (a, b) => (b ? `${((100 * a) / b).toFixed(0)} %` : '–');
  L.push(`# Large-HTML browser use cases: ${o.label} (${o.date.slice(0, 10)})`, '');
  L.push(`Machine: ${o.machine.cpu}, ${(o.machine.ramBytes / 2 ** 30).toFixed(0)} GB, ${o.machine.os}. Extraction for the prompts: \`${o.extract}\`. Raw data: \`${relative(root, outBase)}.json\`.`, '');
  if (o.static.length) {
    L.push('## Pages: extraction and tokens (Qwen3.5 / Qwen4 vocab, Node)', '');
    L.push('| page | kind | HTML KB | tokens raw | pretty | htmlToText | reader | htmlToText / reader ms | tokenize raw ms | tokenize reader ms |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|');
    for (const r of o.static) L.push(`| ${r.id} | ${r.kind} | ${(r.htmlBytes / 1024).toFixed(0)} | ${r.forms.raw.tokens} | ${r.forms.pretty.tokens} | ${r.forms.h2t.tokens} | ${r.forms.reader.tokens} | ${r.h2tMs} / ${r.readerMs} | ${r.forms.raw.tokenizeMs} | ${r.forms.reader.tokenizeMs} |`);
    L.push('', '### Where tokenize time goes on real pages (share of BPE time by pre-token class; tokens in parentheses)', '');
    L.push('| page | form | BPE ms | whitespace runs | CJK | words | digits | other | longest whitespace run (chars) | regex ms |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|');
    for (const r of o.static) for (const k of ['raw', 'pretty', 'reader']) {
      const b = r.forms[k].breakdown, c = b.classes;
      const cell = (x) => `${pct(c[x].ms, b.bpeMs)} (${pct(c[x].tokens, b.tokens)})`;
      L.push(`| ${r.id} | ${k} | ${b.bpeMs} | ${cell('ws')} | ${cell('cjk')} | ${cell('word')} | ${cell('digit')} | ${cell('other')} | ${c.ws.longest} | ${b.regexMs} |`);
    }
    L.push('');
  }
  for (const run of o.runs) {
    L.push(`## ${run.engine}: ${run.model}`, '');
    if (run.error) { L.push(`Error: ${run.error}`, ''); }
    const ei = run.engineInfo;
    if (ei) L.push(`Backend ${ei.backend}${ei.gpuFallback ? ` (fallback: ${ei.gpuFallback})` : ''}, ctx ${ei.ctx}${ei.ctxClamped ? ` (clamped from ${ei.requestedCtx})` : ''}; weights ${((ei.weightBytes ?? 0) / 2 ** 30).toFixed(2)} GB, KV ${((ei.kvBytes ?? 0) / 2 ** 30).toFixed(2)} GB, state ${((ei.stateBytes ?? 0) / 2 ** 20).toFixed(0)} MB${ei.gpuBytes ? `, GPU total ${(ei.gpuBytes / 2 ** 30).toFixed(2)} GB` : ''}${ei.memoryBytes ? `, wasm memory ${(ei.memoryBytes / 2 ** 30).toFixed(2)} GB` : ''}.`);
    if (run.loadMs != null) L.push(`Load ${run.loadMs} ms.${run.jsHeapBytes ? ` JS heap ${(run.jsHeapBytes / 2 ** 20).toFixed(0)} MB.` : ''}${run.uaMemoryBytes ? ` measureUserAgentSpecificMemory ${(run.uaMemoryBytes / 2 ** 30).toFixed(2)} GB.` : ''}`, '');
    L.push('| page | task | prompt tok | cached | tokenize ms | TTFT ms | prefill tok/s | total ms | score | answer |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---|');
    for (const p of run.pages ?? []) {
      if (p.skipped) { L.push(`| ${p.id} | – | ${p.readerTokens ?? ''} | | | | | | | skipped: ${p.skipped} |`); continue; }
      for (const t of p.tasks) {
        if (t.skipped) { L.push(`| ${p.id}${p.truncated ? ' (truncated)' : ''} | ${t.task} | | | | | | | | skipped: ${t.skipped} |`); continue; }
        L.push(`| ${p.id}${p.truncated ? ' (truncated)' : ''} | ${t.task}${t.cold ? ' (cold)' : ''} | ${t.promptTokens} | ${t.cachedTokens ?? ''} | ${t.tokenizeMs ?? ''} | ${t.ttftMs} | ${t.prefillTokS} | ${t.totalMs} | ${t.pass ? '✓' : '✗'} ${t.score} | ${String(t.answer).replace(/\|/g, '&#124;').replace(/\s+/g, ' ').slice(0, 90)} |`);
      }
    }
    for (const t of run.multi ?? []) L.push(`| ${t.pages.join(' + ')} | ${t.task} | ${t.promptTokens} | ${t.cachedTokens ?? ''} | ${t.tokenizeMs ?? ''} | ${t.ttftMs} | ${t.prefillTokS} | ${t.totalMs} | ${t.pass ? '✓' : '✗'} ${t.score} | ${String(t.answer).replace(/\|/g, '&#124;').replace(/\s+/g, ' ').slice(0, 90)} |`);
    L.push('');
  }
  return L.join('\n');
}
