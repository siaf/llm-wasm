// One OpenAI-compatible endpoint for the browser-agent benchmark (scripts/agent-bench/run.py), over three engines:
//   --backend webgpu | wasm  llm.wasm in the installed Chrome (web/agent-host.html): the whole agent step runs in the
//                            page - template, tokenize, prefix reuse, prefill, constrained tool-call decoding, parsing
//   --backend llama          llama.cpp llama-server (tools/llama.cpp-<build>-*/, --jinja; its own tool-call grammar)
// Dev / benchmark tool: one request at a time, no auth, binds 127.0.0.1.
//
//   node scripts/agent-server.mjs --model models/Qwen3-0.6B-Q8_0.gguf [--backend webgpu|wasm|llama] [--port 8091]
//     [--ctx 16384] [--mmproj models/.../mmproj-F16.gguf] [--budget none|<GB>] [--threads N] [--speculative 0]
//     [--ngl 99] [--headed]
//
// POST /v1/chat/completions  tools, tool_choice (auto | required | none | {function: {name}}), parallel_tool_calls,
//      temperature (0 = greedy), max_tokens, images as image_url data: URLs; llm.wasm extensions: x_constraint_tools
//      (grammar-only schemas), x_constrained: false (unconstrained decoding). Responses carry llama-server-style
//      `timings`; llm.wasm adds `x_timings` (tokenize / prefill / TTFT / decode / mask ms).
// POST /reset (llm.wasm: forget the KV cache), GET /health (load info), GET /memory (peak / current resident memory of
//      the engine's process tree, sampled every 500 ms; macOS / Linux `ps` RSS; POST /memory/reset restarts the peak).
import { createServer, request } from 'node:http';
import { spawn, spawnSync, execFileSync } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import { join, dirname, resolve, basename } from 'node:path';
import { createServer as netServer } from 'node:net';
import { parseArgs, root, startServer, modelParts, CHROMIUM_ARGS, sleep } from './lib/common.mjs';

const a = parseArgs();
if (!a.model) { console.error('usage: node scripts/agent-server.mjs --model <gguf> [--backend webgpu|wasm|llama] [--port 8091] [--ctx N] [--mmproj <gguf>]'); process.exit(1); }
const model = resolve(root, a.model), mmproj = a.mmproj ? resolve(root, a.mmproj) : null;
const backend = a.backend ?? 'webgpu';
const port = Number(a.port ?? 8091), host = '127.0.0.1';
const ctx = a.ctx ? Number(a.ctx) : undefined;
const name = basename(model, '.gguf').replace(/-\d{5}-of-\d{5}$/, '');
const freePort = () => new Promise((r) => { const s = netServer().listen(0, () => { const p = s.address().port; s.close(() => r(p)); }); });

// ---- resident memory of a process tree (ps: macOS / Linux) ----
function treeRss(rootPid, skip = new Set()) {
  let out;
  try { out = execFileSync('ps', ['-A', '-o', 'pid=,ppid=,rss='], { encoding: 'utf8' }); } catch { return null; }
  const kids = new Map(), rss = new Map();
  for (const line of out.split('\n')) {
    const [pid, ppid, kb] = line.trim().split(/\s+/).map(Number);
    if (!pid) continue;
    rss.set(pid, kb * 1024);
    if (!kids.has(ppid)) kids.set(ppid, []);
    kids.get(ppid).push(pid);
  }
  let total = 0, n = 0;
  const stack = [rootPid];
  while (stack.length) {
    const p = stack.pop();
    if (skip.has(p)) continue;
    if (p !== process.pid || rootPid !== process.pid) { total += rss.get(p) ?? 0; n++; }
    stack.push(...(kids.get(p) ?? []));
  }
  return { bytes: total, procs: n };
}
const mem = { peak: 0, current: 0, procs: 0, since: Date.now() };
let memRoot = process.pid, memSkip = new Set();
setInterval(() => {
  const r = treeRss(memRoot, memSkip);
  if (!r) return;
  mem.current = r.bytes; mem.procs = r.procs;
  if (r.bytes > mem.peak) mem.peak = r.bytes;
}, 500).unref();

// ---- engines ----
let engine;
async function startPage() {
  const { chromium } = await import('playwright');
  const server = await startServer();
  const browser = await chromium.launch({ channel: process.env.LLM_WASM_GPU_CHANNEL || 'chrome', headless: !a.headed, args: CHROMIUM_ARGS });
  const page = await browser.newPage();
  page.on('console', (m) => { if (/error|fail|warn/i.test(m.text())) console.log('[page]', m.text()); });
  page.on('pageerror', (e) => console.log('[page error]', e.message));
  await page.goto(`${server.origin}/web/agent-host.html`);
  await page.waitForFunction(() => window.ready === true);
  await page.setInputFiles('#file', modelParts(model));
  if (mmproj) await page.setInputFiles('#mmproj', mmproj);
  const budget = a.budget == null ? undefined : a.budget === 'none' ? 'none' : Number(a.budget) * 2 ** 30;
  const opts = {
    backend, ...(ctx ? { ctx } : {}), ...(a.threads ? { threads: Number(a.threads) } : {}),
    ...(a.speculative != null ? { speculative: a.speculative === '0' || a.speculative === 'false' ? false : a.speculative } : {}),
  };
  const info = await page.evaluate(([o, b]) => window.load({ ...o, ...(b != null ? { gpu: { budgetBytes: b === 'none' ? Infinity : b } } : {}) }), [opts, budget]);
  return {
    info: { engine: 'llm.wasm', backend: info.backend, model: name, ...info },
    chat: (body) => page.evaluate((b) => window.chat(b), body),
    reset: () => page.evaluate(() => window.reset()),
    close: async () => { await browser.close(); server.close(); },
  };
}
function findLlamaServer() {
  const tools = join(root, 'tools');
  for (const d of existsSync(tools) ? readdirSync(tools).filter((x) => x.startsWith('llama.cpp-')).sort().reverse() : []) {
    const f = join(tools, d, 'llama-server');
    if (existsSync(f)) return f;
  }
  return null;
}
async function startLlama() {
  const exe = a['llama-server'] ? resolve(root, a['llama-server']) : findLlamaServer();
  if (!exe) throw new Error('llama-server not found: node scripts/native-bench.mjs --machine m4 --quick fetches tools/llama.cpp-<build>-<backend>/');
  const env = { ...process.env, DYLD_LIBRARY_PATH: dirname(exe), LD_LIBRARY_PATH: dirname(exe) };
  const vr = spawnSync(exe, ['--version'], { env, encoding: 'utf8' }), version = `${vr.stdout ?? ''}${vr.stderr ?? ''}`;
  const up = await freePort();
  const args = ['-m', model, '--host', '127.0.0.1', '--port', String(up), '-c', String(ctx ?? 16384), '-ngl', String(a.ngl ?? 99), '-np', '1', '--jinja', '--no-webui'];
  if (mmproj) args.push('--mmproj', mmproj);
  if (a.threads) args.push('-t', String(a.threads));
  const t0 = performance.now();
  const p = spawn(exe, args, { stdio: ['ignore', 'pipe', 'pipe'], cwd: dirname(exe), env });
  const log = [];
  p.stdout.on('data', (d) => log.push(String(d))); p.stderr.on('data', (d) => log.push(String(d)));
  memRoot = p.pid; memSkip = new Set();
  for (;;) {
    if (p.exitCode != null) throw new Error(`llama-server exited (${p.exitCode}): ${log.join('').slice(-2000)}`);
    try { if ((await fetch(`http://127.0.0.1:${up}/health`)).ok) break; } catch { /* not up yet */ }
    await sleep(500);
  }
  const v = /build (\d+), commit ([0-9a-f]+)/.exec(version)?.slice(1).map((x, i) => (i ? x : `b${x}`)).join(' ') ?? version.split('\n')[0];
  const forward = (path, body) => new Promise((res, rej) => {
    const buf = Buffer.from(JSON.stringify(body));
    const r = request({ host: '127.0.0.1', port: up, path, method: 'POST', headers: { 'content-type': 'application/json', 'content-length': buf.length } }, async (ur) => {
      const rc = [];
      for await (const c of ur) rc.push(c);
      const txt = Buffer.concat(rc).toString('utf8');
      if (ur.statusCode !== 200) rej(Object.assign(new Error(txt), { status: ur.statusCode }));
      else res(JSON.parse(txt));
    });
    r.on('error', rej);
    r.end(buf);
  });
  return {
    info: { engine: 'llama.cpp llama-server', backend: `llama-${Number(a.ngl ?? 99) > 0 ? 'gpu' : 'cpu'}`, model: name, version: v, ngl: Number(a.ngl ?? 99), ctx: ctx ?? 16384, loadMs: performance.now() - t0 },
    chat: (body) => {
      const { x_constraint_tools, x_constrained, ...rest } = body;
      return forward('/v1/chat/completions', { cache_prompt: true, ...rest, chat_template_kwargs: { enable_thinking: false, ...rest.chat_template_kwargs } });
    },
    reset: async () => {},
    close: async () => { p.kill(); },
  };
}

const t0 = performance.now();
engine = backend === 'llama' ? await startLlama() : await startPage();
console.log(`loaded ${name} (${backend}) in ${((performance.now() - t0) / 1000).toFixed(1)} s`);

let queue = Promise.resolve();
const srv = createServer(async (req, res) => {
  const send = (code, obj) => { const s = JSON.stringify(obj); res.writeHead(code, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(s) }).end(s); };
  const path = new URL(req.url, 'http://x').pathname;
  const chunks = [];
  for await (const c of req) chunks.push(c);
  let body = {};
  try { if (chunks.length) body = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch { send(400, { error: { message: 'invalid JSON' } }); return; }
  if (req.method === 'GET' && path === '/health') { send(200, { status: 'ok', ...engine.info, pid: process.pid }); return; }
  if (req.method === 'GET' && path === '/memory') { send(200, { peakBytes: mem.peak, currentBytes: mem.current, procs: mem.procs, sinceMs: Date.now() - mem.since }); return; }
  if (req.method === 'POST' && path === '/memory/reset') { Object.assign(mem, { peak: mem.current, since: Date.now() }); send(200, { ok: true }); return; }
  const route = req.method === 'POST' && path === '/v1/chat/completions' ? () => engine.chat(body) : req.method === 'POST' && path === '/reset' ? async () => { await engine.reset(); return { ok: true }; } : null;
  if (!route) { send(404, { error: { message: `no route ${req.method} ${path}` } }); return; }
  if (body.stream) { send(400, { error: { message: 'stream is not supported' } }); return; }
  const job = queue.then(async () => {
    const t = performance.now();
    try {
      const out = await route();
      if (out && typeof out === 'object') out.x_server_ms = performance.now() - t;
      send(200, out);
    } catch (e) {
      console.error(`${path}: ${e.stack || e}`);
      send(e.status ?? 500, { error: { message: String(e.message || e) } });
    }
  });
  queue = job.catch(() => {});
}).listen(port, host, () => console.log(`agent endpoint: http://${host}:${port}/v1 (${name}, ${backend})`));

const stop = async () => { srv.close(); await engine.close().catch(() => {}); process.exit(0); };
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
