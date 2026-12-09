// OpenAI-compatible HTTP endpoint backed by llm.wasm, for model-quality evals with standard harnesses
// (EleutherAI lm-evaluation-harness: local-chat-completions / local-completions). Dev / eval tool only: one request
// at a time, no auth, binds 127.0.0.1. How to run the evals: docs/evals.md.
//
//   node scripts/eval-server.mjs --model models/Qwen3-0.6B-Q8_0.gguf [--backend wasm|webgpu] [--port 8090]
//     [--ctx 8192] [--threads N] [--thinking] [--name served-model-name] [--log requests.jsonl]
//
// --backend wasm: the Node wasm engine (CPU). webgpu: the WebGPU backend in the installed Chrome, driven from here
// (scripts/lib/remote-gpu-engine.mjs; the tokenizer, template, prefix reuse and sampling run in Node).
//
// Endpoints:
//   POST /v1/chat/completions  messages (string or [{type:'text'}] content), max_tokens / max_completion_tokens,
//        temperature (0 = greedy), top_p, top_k, stop (strings), seed, logprobs + top_logprobs,
//        chat_template_kwargs.enable_thinking (default: --thinking). A final assistant message is continued
//        (assistant prefill, as llama-server / HF continue_final_message: lm-eval's gen_prefix).
//   POST /v1/completions  prompt: string | token ids | a list of those; echo + logprobs: per-token log-probs of the
//        prompt (lm-eval loglikelihood tasks; llama-server ignores echo). Raw prompts: no template.
//   POST /tokenize {prompt|content} -> {tokens}, POST /detokenize {tokens} -> {prompt|content},
//        GET /tokenizer_info (lm-eval tokenizer_backend=remote: no Hugging Face tokenizer download)
//   POST /apply-template {messages} -> {prompt} (as llama-server: to check both servers render the same prompt)
//   GET /v1/models, GET /health
import { createServer } from 'node:http';
import { appendFileSync } from 'node:fs';
import { basename, resolve } from 'node:path';
import { parseArgs, root } from './lib/common.mjs';
import { openSource, readHeader } from '../src/js/model.js';
import { createOpenAiApi } from './lib/openai-api.mjs';
import { templateFor } from '../src/js/chat-template.js';

const a = parseArgs();
if (!a.model) { console.error('usage: node scripts/eval-server.mjs --model <gguf> [--backend wasm|webgpu] [--port 8090] [--ctx 8192] [--threads N] [--thinking]'); process.exit(1); }
const model = resolve(root, a.model);
const backend = a.backend ?? 'wasm';
const port = Number(a.port ?? 8090), host = process.env.HOST || '127.0.0.1';
const ctx = Number(a.ctx ?? 8192);
const thinkingDefault = !!a.thinking;
const name = a.name ?? basename(model, '.gguf').replace(/-\d{5}-of-\d{5}$/, '');
const logFile = typeof a.log === 'string' ? resolve(a.log) : null;

const src = await openSource(model);
const meta = (await readHeader(src)).metadata;
await src.close();
const metaGet = (k) => (meta.get ? meta.get(k) : meta[k]);

const t0 = performance.now();
let engine;
if (backend === 'webgpu') {
  const { createRemoteGpuEngine } = await import('./lib/remote-gpu-engine.mjs');
  engine = await createRemoteGpuEngine({ model, ctx, onLog: (m) => /error|fail/i.test(m) && console.log('[page]', m) });
} else if (backend === 'wasm') {
  const { createEngine } = await import('../src/js/engine.js');
  engine = await createEngine({ model, backend: 'wasm', ctx, threads: a.threads ? Number(a.threads) : 'auto' });
} else { console.error(`unknown --backend ${backend} (wasm, webgpu)`); process.exit(1); }
const template = templateFor(engine.info.config);
const info = { model: name, backend, ctx: engine.info.ctx, template, threads: engine.info.threads, build: engine.info.build ?? engine.info.remote ?? engine.info.backend };
console.log(`loaded ${name} in ${((performance.now() - t0) / 1000).toFixed(1)} s: ${JSON.stringify(info)}`);

// SIGTERM / SIGINT (eval-run.mjs stops the server): release the engine (WebGPU: Chrome and its static server) and exit
for (const sig of ['SIGTERM', 'SIGINT']) process.on(sig, () => { engine.dispose().catch(() => {}).finally(() => process.exit(0)); setTimeout(() => process.exit(0), 10e3).unref(); });

const { routes } = createOpenAiApi({ engine, name, info, meta: metaGet, thinking: thinkingDefault });

let queue = Promise.resolve();
createServer(async (req, res) => {
  const send = (code, obj) => { const s = JSON.stringify(obj); res.writeHead(code, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(s) }).end(s); };
  const route = routes[`${req.method} ${new URL(req.url, 'http://x').pathname}`];
  if (!route) { send(404, { error: { message: `no route ${req.method} ${req.url}` } }); return; }
  const chunks = [];
  for await (const c of req) chunks.push(c);
  let body = {};
  try { if (chunks.length) body = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch { send(400, { error: { message: 'invalid JSON' } }); return; }
  if (body.stream) { send(400, { error: { message: 'stream is not supported' } }); return; }
  // one engine: requests run one after another
  const job = queue.then(async () => {
    const t = performance.now();
    try {
      const out = await route(body);
      if (logFile && req.method === 'POST' && req.url.startsWith('/v1/')) appendFileSync(logFile, JSON.stringify({ url: req.url, ms: performance.now() - t, request: body, response: out }) + '\n');
      send(200, out);
    } catch (e) {
      console.error(`${req.url}: ${e.stack || e}`);
      send(e.message?.includes('ctx') ? 400 : 500, { error: { message: String(e.message || e) } });
    }
  });
  queue = job.catch(() => {});
}).listen(port, host, () => console.log(`llm.wasm eval server: http://${host}:${port}/v1 (model ${name}, ${backend})`));
