// Model-quality evals: the same EleutherAI lm-evaluation-harness tasks against llm.wasm (scripts/eval-server.mjs) and
// llama.cpp's llama-server (same GGUF, same chat template, greedy, same limits), then a side-by-side comparison.
// How to set up and run: docs/evals.md.
//
//   node scripts/eval-run.mjs --model models/Qwen3-0.6B-Q8_0.gguf [--engines llmwasm,llamacpp] [--suite smoke|standard]
//     [--tasks gsm8k_cot_llama:50,ifeval:20] [--loglik arc_challenge:100] [--backend wasm|webgpu] [--ngl 0|99]
//     [--threads 6] [--ctx 8192] [--label m4] [--out results/eval-<date>-<model>.json]
//   node scripts/eval-run.mjs --report results/eval-....json [--llama-version 'b13041 56354d960']   (re-render only)
//
// Engines: llmwasm = scripts/eval-server.mjs (--backend wasm: Node CPU; webgpu: the installed Chrome);
// llamacpp = llama-server from tools/llama.cpp-<build>-* (scripts/native-bench.mjs fetches it; --llama-dir to override),
// -ngl --ngl (default 0: CPU), behind a small proxy that (1) sets chat_template_kwargs.enable_thinking like ours and
// (2) drops the assistant-prefill text llama-server repeats at the start of its reply (b13041; vLLM / OpenAI / HF
// return only the continuation, and lm-eval scores the reply as is: gen_prefix tasks).
// Generative tasks run through local-chat-completions (--apply_chat_template --fewshot_as_multiturn, thinking off);
// --loglik tasks through local-completions with echo log-probs and the server's tokenizer (llm.wasm only:
// llama-server ignores echo). --limit is per task: lm-eval's first N documents (no shuffling), seed 1234.
// lm-eval comes from tools/lm-eval-venv (see docs/evals.md) or --lm-eval <path>.
// Output: one JSON (per engine and task: metrics, wall time, per-sample score + response hash) and a Markdown table.
import { spawn, spawnSync, execFileSync } from 'node:child_process';
import { createServer, request } from 'node:http';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync, statSync } from 'node:fs';
import { basename, join, resolve, dirname } from 'node:path';
import { createHash } from 'node:crypto';
import { root, parseArgs, list, machineInfo, today, sleep } from './lib/common.mjs';
import { scrubbedJson } from './lib/scrub.mjs';

// fixed task sets: name -> per-task document limit (lm-eval --limit, first N docs); group tasks (mmlu_llama: 57
// subjects) take the limit per subject
const SUITES = {
  smoke: { gsm8k_cot_llama: 20, arc_challenge_chat: 20, mmlu_llama: 1, ifeval: 10 },
  standard: { gsm8k_cot_llama: 250, arc_challenge_chat: 250, mmlu_llama: 5, ifeval: 150 },
};
const LOGLIK_SUITES = { smoke: { arc_challenge: 20 }, standard: { arc_challenge: 250, hellaswag: 250 } };

const a = parseArgs();
// --report results/eval-....json: re-render the comparison and the Markdown of an earlier run (no servers)
const OLD = typeof a.report === 'string' ? JSON.parse(readFileSync(resolve(root, a.report), 'utf8')) : null;
if (OLD) Object.assign(a, { model: OLD.file, out: a.report, engines: Object.keys(OLD.engines).join(',') });
if (!a.model) { console.error('usage: node scripts/eval-run.mjs --model <gguf> [--engines llmwasm,llamacpp] [--suite smoke|standard] [--tasks t:n,...] [--loglik t:n,...]'); process.exit(1); }
const model = resolve(root, a.model);
const modelName = basename(model, '.gguf').replace(/-\d{5}-of-\d{5}$/, '');
const engines = list(a.engines, ['llmwasm', 'llamacpp']);
const suite = a.suite ?? 'smoke';
const parseTasks = (s) => Object.fromEntries(list(s, []).map((t) => { const [k, n] = t.split(':'); return [k, n == null ? null : Number(n)]; }));
const tasks = OLD ? OLD.settings.tasks : a.tasks ? parseTasks(a.tasks) : SUITES[suite];
const loglik = OLD ? OLD.settings.loglik : a.loglik === 'none' ? {} : a.loglik ? parseTasks(a.loglik) : LOGLIK_SUITES[suite] ?? {};
const threads = Number(a.threads ?? 6), ctx = Number(a.ctx ?? 8192), ngl = Number(a.ngl ?? 0), backend = a.backend ?? 'wasm';
const lmEval = resolve(root, a['lm-eval'] ?? join('tools', 'lm-eval-venv', 'bin', 'lm_eval'));
if (!OLD && !existsSync(lmEval)) { console.error(`${lmEval} not found: see docs/evals.md (python venv with lm_eval[api,ifeval])`); process.exit(1); }
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const workDir = resolve(root, a.work ?? join('tools', 'eval-out', `${modelName}-${stamp}`));
const label = a.label ?? null;
const out = resolve(root, a.out ?? `results/eval-${today()}-${(label ? label + '-' : '')}${modelName.toLowerCase()}.json`);
if (!OLD) mkdirSync(workDir, { recursive: true });

const freePort = () => new Promise((r) => { const s = createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
async function waitHealthy(url, proc, ms = 15 * 60e3) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) {
    if (proc.exitCode != null) throw new Error(`server exited (${proc.exitCode})`);
    try { const r = await fetch(url); if (r.ok) return; } catch { /* not up yet */ }
    await sleep(500);
  }
  throw new Error(`server not healthy after ${ms / 1000} s`);
}
function findLlamaServer() {
  if (a['llama-dir']) return join(resolve(root, a['llama-dir']), 'llama-server');
  const tools = join(root, 'tools');
  for (const d of existsSync(tools) ? readdirSync(tools).filter((x) => x.startsWith('llama.cpp-')).sort().reverse() : []) {
    const f = join(tools, d, 'llama-server');
    if (existsSync(f)) return f;
  }
  return null;
}

// llama-server proxy: enable_thinking like ours; strip a repeated assistant prefill
function startProxy(upstreamPort, stats) {
  return new Promise((res) => {
    const srv = createServer(async (req, resp) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      let body = Buffer.concat(chunks), prefill = null;
      if (req.method === 'POST' && req.url.startsWith('/v1/chat/completions')) {
        const j = JSON.parse(body.toString('utf8'));
        j.chat_template_kwargs = { enable_thinking: false, ...j.chat_template_kwargs };
        const last = j.messages?.at(-1);
        if (last?.role === 'assistant') prefill = typeof last.content === 'string' ? last.content : last.content?.map((p) => p.text ?? '').join('');
        body = Buffer.from(JSON.stringify(j));
      }
      const up = request({ host: '127.0.0.1', port: upstreamPort, path: req.url, method: req.method, headers: { 'content-type': 'application/json', 'content-length': body.length } }, async (ur) => {
        const rc = [];
        for await (const c of ur) rc.push(c);
        let rb = Buffer.concat(rc);
        if (prefill && ur.statusCode === 200) {
          const j = JSON.parse(rb.toString('utf8'));
          for (const ch of j.choices ?? []) {
            const c = ch.message?.content;
            if (typeof c === 'string' && c.startsWith(prefill)) { ch.message.content = c.slice(prefill.length); stats.prefillStripped++; }
          }
          rb = Buffer.from(JSON.stringify(j));
        }
        resp.writeHead(ur.statusCode, { 'content-type': 'application/json', 'content-length': rb.length }).end(rb);
      });
      up.on('error', (e) => resp.writeHead(502).end(String(e)));
      up.end(body);
    });
    srv.listen(0, '127.0.0.1', () => res({ port: srv.address().port, close: () => srv.close() }));
  });
}

async function startEngine(kind) {
  const port = await freePort();
  if (kind === 'llmwasm') {
    const args = [join(root, 'scripts', 'eval-server.mjs'), '--model', model, '--backend', backend, '--port', String(port), '--ctx', String(ctx), '--threads', String(threads)];
    const p = spawn(process.execPath, args, { stdio: ['ignore', 'pipe', 'pipe'], cwd: root });
    const log = [];
    p.stdout.on('data', (d) => log.push(String(d))); p.stderr.on('data', (d) => log.push(String(d)));
    await waitHealthy(`http://127.0.0.1:${port}/health`, p);
    const health = await (await fetch(`http://127.0.0.1:${port}/health`)).json();
    return { base: `http://127.0.0.1:${port}`, info: { engine: 'llm.wasm', ...health }, close: () => p.kill(), log };
  }
  if (kind === 'llamacpp') {
    const exe = findLlamaServer();
    if (!exe) throw new Error('llama-server not found: node scripts/native-bench.mjs --machine m4 --quick fetches tools/llama.cpp-<build>-<backend>/ (or --llama-dir)');
    const env = { ...process.env, DYLD_LIBRARY_PATH: dirname(exe), LD_LIBRARY_PATH: dirname(exe) };
    const vr = spawnSync(exe, ['--version'], { env, encoding: 'utf8' }), version = `${vr.stdout ?? ''}${vr.stderr ?? ''}`; // printed on stderr
    const args = ['-m', model, '--host', '127.0.0.1', '--port', String(port), '-c', String(ctx), '-ngl', String(ngl), '-t', String(threads), '-np', '1', '--jinja', '--no-webui'];
    const p = spawn(exe, args, { stdio: ['ignore', 'pipe', 'pipe'], cwd: dirname(exe), env });
    const log = [];
    p.stdout.on('data', (d) => log.push(String(d))); p.stderr.on('data', (d) => log.push(String(d)));
    await waitHealthy(`http://127.0.0.1:${port}/health`, p);
    const stats = { prefillStripped: 0 };
    const proxy = await startProxy(port, stats);
    const v = /build (\d+), commit ([0-9a-f]+)/.exec(version)?.slice(1).map((x, i) => (i ? x : `b${x}`)).join(' ') ?? version.split('\n')[0];
    return { base: `http://127.0.0.1:${proxy.port}`, info: { engine: 'llama.cpp llama-server', version: v, ngl, threads, ctx }, stats, close: () => { proxy.close(); p.kill(); }, log };
  }
  throw new Error(`unknown engine ${kind}`);
}

function runLmEval(args) {
  return new Promise((res, rej) => {
    const p = spawn(lmEval, args, { stdio: ['ignore', 'pipe', 'pipe'], cwd: workDir, env: { ...process.env, TOKENIZERS_PARALLELISM: 'false' } });
    const tail = [];
    const keep = (d) => { const s = String(d); tail.push(s); if (tail.length > 200) tail.shift(); if (a.verbose) process.stderr.write(s); };
    p.stdout.on('data', keep); p.stderr.on('data', keep);
    p.on('error', rej);
    p.on('close', (code) => (code === 0 ? res(tail.join('')) : rej(new Error(`lm_eval exited ${code}:\n${tail.join('').slice(-3000)}`))));
  });
}
const walk = (d) => readdirSync(d).flatMap((f) => { const p = join(d, f); return statSync(p).isDirectory() ? walk(p) : [p]; });
const sha = (s) => createHash('sha1').update(String(s)).digest('hex').slice(0, 12);

/** lm-eval output of one task run: headline metrics (group entry for groups) + per-sample rows */
function collect(dir, task) {
  const files = walk(dir);
  const rf = files.filter((f) => /results_.*\.json$/.test(basename(f))).sort().at(-1);
  const R = JSON.parse(readFileSync(rf, 'utf8'));
  const head = R.groups?.[task] ?? R.results[task];
  const metrics = Object.fromEntries(Object.entries(head).filter(([k, v]) => typeof v === 'number' && k.includes(',') && !k.includes('stderr')));
  const stderr = Object.fromEntries(Object.entries(head).filter(([k, v]) => typeof v === 'number' && k.includes('stderr')));
  const samples = [];
  for (const f of files.filter((x) => /samples_.*\.jsonl$/.test(basename(x)))) {
    const sub = /samples_(.+)_\d{4}-\d\d-\d\dT[\d-.]+\.jsonl$/.exec(basename(f))?.[1] ?? basename(f);
    for (const line of readFileSync(f, 'utf8').split('\n').filter(Boolean)) {
      const s = JSON.parse(line);
      const resp = s.resps?.flat?.(2)?.map((x) => (Array.isArray(x) ? x.join('|') : String(x))).join('||') ?? '';
      const m = Object.fromEntries((s.metrics ?? []).map((k) => [k, s[k]]));
      samples.push({ task: sub, doc: s.doc_id, filter: s.filter, score: m, hash: sha(resp), len: resp.length, head: resp.slice(0, 80) });
    }
  }
  // per-sample rows of the first filter only (the one compared), to keep the result file small
  const first = samples[0]?.filter;
  samples.splice(0, samples.length, ...samples.filter((x) => x.filter === first));
  const nSamples = R['n-samples'] ?? {};
  const n = Object.values(nSamples).reduce((x, v) => x + (v.effective ?? 0), 0);
  return { metrics, stderr, n, configs: Object.fromEntries(Object.entries(R.configs ?? {}).map(([k, c]) => [k, { num_fewshot: c.num_fewshot, generation_kwargs: c.generation_kwargs }])), version: R.lm_eval_version ?? R.versions?.[task], samples };
}

const sh = (cmd, args) => { try { return execFileSync(cmd, args, { cwd: root, encoding: 'utf8' }).trim(); } catch { return null; } };
const R = OLD ?? {
  kind: 'llm-wasm-eval', date: new Date().toISOString(), label, model: modelName, file: basename(model), suite: a.tasks ? 'custom' : suite,
  commit: sh('git', ['rev-parse', '--short', 'HEAD']), lmEval: sh(join(dirname(lmEval), 'python'), ['-c', 'import lm_eval; print(lm_eval.__version__)']),
  settings: { greedy: true, thinking: false, chatTemplate: 'GGUF template (llm.wasm: src/js/tools-template.js; llama-server --jinja)', fewshotAsMultiturn: true, seed: 1234, ctx, threads, ngl, backend, tasks, loglik },
  machine: machineInfo(), engines: {},
};
const save = () => { mkdirSync(dirname(out), { recursive: true }); writeFileSync(out, scrubbedJson(R, 1)); };

for (const kind of OLD ? [] : engines) {
  console.log(`\n== ${kind}: starting server (${modelName})`);
  const t0 = Date.now();
  const E = await startEngine(kind);
  const ER = R.engines[kind] = { info: E.info, loadSeconds: (Date.now() - t0) / 1000, tasks: {} };
  console.log(`   ${JSON.stringify(E.info)} at ${E.base} (${ER.loadSeconds.toFixed(0)} s)`);
  try {
    const jobs = [
      ...Object.entries(tasks).map(([t, n]) => ({ t, n, type: 'chat' })),
      ...(kind === 'llmwasm' ? Object.entries(loglik).map(([t, n]) => ({ t, n, type: 'loglik' })) : []),
    ];
    for (const { t, n, type } of jobs) {
      const dir = join(workDir, kind, t);
      mkdirSync(dir, { recursive: true });
      const common = ['--tasks', t, '--seed', '1234', '--output_path', dir, '--log_samples', ...(n != null ? ['--limit', String(n)] : [])];
      const args = type === 'chat'
        ? ['--model', 'local-chat-completions', '--model_args', `base_url=${E.base}/v1/chat/completions,model=${modelName},num_concurrent=1,max_retries=2,timeout=7200`, '--apply_chat_template', '--fewshot_as_multiturn', ...common]
        : ['--model', 'local-completions', '--model_args', `base_url=${E.base}/v1/completions,model=${modelName},num_concurrent=1,max_retries=2,timeout=7200,tokenizer_backend=remote,tokenized_requests=True`, ...common];
      const ts = Date.now();
      process.stdout.write(`   ${t}${n != null ? ` (limit ${n})` : ''} [${type}] ... `);
      try {
        await runLmEval(args);
        const c = collect(dir, t);
        ER.tasks[t] = { type, limit: n, seconds: (Date.now() - ts) / 1000, ...c };
        console.log(`${Object.entries(c.metrics).map(([k, v]) => `${k} ${v.toFixed(3)}`).join(', ')}  (n ${c.n}, ${ER.tasks[t].seconds.toFixed(0)} s)`);
      } catch (e) {
        ER.tasks[t] = { type, limit: n, seconds: (Date.now() - ts) / 1000, error: String(e.message).slice(-1500) };
        console.log(`FAILED\n${String(e.message).slice(-1500)}`);
      }
      if (E.stats) ER.proxy = { ...E.stats };
      save();
    }
  } finally {
    E.close();
    await sleep(1000);
  }
}

// ---------------------------------------------------------------- comparison + report
for (const E of Object.values(R.engines)) {
  for (const T of Object.values(E.tasks)) if (T.samples?.length) T.samples = T.samples.filter((x) => x.filter === T.samples[0].filter);
  if (E.info.engine?.startsWith('llama.cpp') && !E.info.version && a['llama-version']) E.info.version = a['llama-version'];
}
function compare(A, B) {
  const key = (s) => `${s.task}#${s.doc}#${s.filter}`;
  const bm = new Map(B.samples.map((s) => [key(s), s]));
  let same = 0, n = 0, both = 0, onlyA = 0, onlyB = 0, neither = 0;
  const filter = A.samples[0]?.filter; // right / wrong: the task's first filter and first metric
  for (const s of A.samples) {
    const t = bm.get(key(s));
    if (!t || s.filter !== filter) continue;
    n++;
    if (s.hash === t.hash) same++;
    const m = Object.keys(s.score)[0];
    const x = !!s.score[m], y = !!t.score[m];
    if (x && y) both++; else if (x) onlyA++; else if (y) onlyB++; else neither++;
  }
  return { docs: n, identicalResponses: same, both, onlyA, onlyB, neither };
}
const [ka, kb] = engines;
if (ka && kb) {
  R.comparison = {};
  for (const t of Object.keys(tasks)) {
    const A = R.engines[ka]?.tasks[t], B = R.engines[kb]?.tasks[t];
    if (A?.samples && B?.samples) R.comparison[t] = compare(A, B);
  }
}
save();
const L = [];
const pct = (x) => (x == null ? '–' : `${(100 * x).toFixed(1)}`);
L.push(`# Model-quality evals: ${modelName} (${R.date.slice(0, 10)})`, '');
L.push(`lm-evaluation-harness ${R.lmEval}, llm.wasm \`${R.commit}\`; greedy, thinking off, the GGUF chat template, few-shot as multi-turn, seed 1234; limit = lm-eval's first N docs per task (per subject for mmlu_llama). `
  + Object.entries(R.engines).map(([k, e]) => `${k}: ${e.info.engine}${e.info.version ? ` ${e.info.version}` : ''}${e.info.backend === 'webgpu' ? ' (WebGPU in Chrome)' : e.info.build ? ` (${e.info.build}, ${e.info.backend}), ${e.info.threads} threads` : ''}${e.info.ngl != null ? ` -ngl ${e.info.ngl}${e.info.ngl ? ' (Metal / GPU)' : ''}, ${e.info.threads} threads` : ''}`).join('; ') + '.', '');
L.push(`| task | metric | n | ${engines.join(' | ')} | ${ka && kb ? 'identical responses | both right / only ' + ka + ' / only ' + kb + ' |' : ''}`);
L.push(`|---|---|---:|${engines.map(() => '---:').join('|')}|${ka && kb ? '---:|---:|' : ''}`);
for (const t of [...Object.keys(tasks), ...Object.keys(loglik)]) {
  const ms = [...new Set(engines.flatMap((k) => Object.keys(R.engines[k]?.tasks[t]?.metrics ?? {})))];
  for (const m of ms) {
    const vals = engines.map((k) => { const T = R.engines[k]?.tasks[t]; const v = T?.metrics?.[m]; const se = T?.stderr?.[m.replace(',', '_stderr,')]; return v == null ? (T ? '–' : 'n/a') : `${pct(v)}${se != null ? ` ± ${pct(se)}` : ''}`; });
    const C = R.comparison?.[t];
    const n = engines.map((k) => R.engines[k]?.tasks[t]?.n).find((x) => x);
    L.push(`| ${t} | ${m} | ${n ?? '–'} | ${vals.join(' | ')} | ${C ? `${C.identicalResponses}/${C.docs} | ${C.both} / ${C.onlyA} / ${C.onlyB} |` : ka && kb ? ' | |' : ''}`);
  }
}
L.push('', `Wall time per task (s): ${engines.map((k) => `${k} ${Object.entries(R.engines[k]?.tasks ?? {}).map(([t, x]) => `${t} ${x.seconds.toFixed(0)}`).join(', ')}`).join('; ')}.`);
if (R.engines.llamacpp?.proxy) L.push(`llama-server replies that repeated the assistant prefill (stripped by the proxy): ${R.engines.llamacpp.proxy.prefillStripped}.`);
writeFileSync(out.replace(/\.json$/, '.md'), L.join('\n') + '\n');
console.log('\n' + L.join('\n') + `\n\nwrote ${out} (+ .md)${OLD ? '' : `; lm-eval outputs in ${workDir}`}`);
