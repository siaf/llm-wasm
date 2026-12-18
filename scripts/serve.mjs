// Zero-dependency static server with cross-origin isolation (needed for SharedArrayBuffer).
// Usage: node scripts/serve.mjs [port] [--models-dir dir]   (env PORT, HOST and LLM_WASM_MODELS also honoured;
// binds 127.0.0.1 by default). /models/* is served from the models directory (default: models/).
// GET /api/models lists the .gguf files in models/ for the chat UI's model picker.
// GET /api/machine, POST /api/bench-results (?id=: overwrite that result file) and GET /api/bench-results?label=
// (saved results of a label, for resuming) serve the benchmark kit (web/bench-kit.html). In a repo checkout
// /version.json (the kit zip's build id, recorded in every result) is the current commit and /RUNS.md is bench/RUNS.md.
import { execFileSync } from 'node:child_process';
import { createServer } from 'node:http';
import { createReadStream, existsSync, statSync, readdirSync, readFileSync, mkdirSync, writeFileSync, renameSync } from 'node:fs';
import { open } from 'node:fs/promises';
import { join, extname, normalize, dirname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

import { scrubbedJson } from './lib/scrub.mjs';
const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const mi = argv.indexOf('--models-dir');
const modelsDir = resolve(root, (mi >= 0 && argv[mi + 1]) || process.env.LLM_WASM_MODELS || 'models');
const port = Number(argv.find((x, i) => /^\d+$/.test(x) && (mi < 0 || i !== mi + 1)) || process.env.PORT || 8080);
const host = process.env.HOST || '127.0.0.1';
let machineInfo = null;
/** The build id of a repo checkout: version + commit, "-dirty" when the engine, the pages or the kernels are modified. */
function checkoutVersion() {
  const git = (...a) => execFileSync('git', a, { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
  try {
    const dirty = git('status', '--porcelain', '--untracked-files=no', '--', 'src', 'web') ? '-dirty' : '';
    return { version: JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')).version, sha: git('rev-parse', '--short=7', 'HEAD') + dirty };
  } catch { return null; }
}
const types = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.gguf': 'application/octet-stream', '.md': 'text/plain; charset=utf-8', '.txt': 'text/plain; charset=utf-8',
};

createServer((req, res) => {
  const headers = {
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
    'Cross-Origin-Resource-Policy': 'same-origin',
    'Cache-Control': 'no-cache',
  };
  let path;
  try { path = decodeURIComponent(new URL(req.url, 'http://x').pathname); }
  catch { res.writeHead(400, headers).end('bad request'); return; }
  if (path === '/api/models') {
    let models = [];
    try {
      // .gguf files in models/ and one directory level below (e.g. models/Qwen4-35B-A3B/); a split GGUF
      // (name-00001-of-0000N.gguf + its parts) is listed once, as its first part with the total size
      const entries = [];
      for (const d of readdirSync(modelsDir, { withFileTypes: true })) {
        if (d.isFile()) entries.push(d.name);
        else if (d.isDirectory()) for (const f of readdirSync(join(modelsDir, d.name))) entries.push(`${d.name}/${f}`);
      }
      models = entries
        .filter((n) => n.toLowerCase().endsWith('.gguf') && !/-(?!00001-)\d{5}-of-\d{5}\.gguf$/i.test(n))
        .map((name) => {
          const st = statSync(join(modelsDir, name));
          const m = /^(.*)-00001-of-(\d{5})\.gguf$/i.exec(name);
          let size = st.size;
          const parts = m ? +m[2] : 1;
          for (let i = 2; i <= parts; i++) { try { size += statSync(join(modelsDir, `${m[1]}-${String(i).padStart(5, '0')}-of-${m[2]}.gguf`)).size; } catch { /* part missing */ } }
          return { name, size, mtime: Math.floor(st.mtimeMs), url: '/models/' + name.split('/').map(encodeURIComponent).join('/'), ...(parts > 1 ? { parts } : {}) };
        })
        .sort((a, b) => a.name.localeCompare(b.name));
    } catch { /* no models/ directory */ }
    const body = JSON.stringify({ models });
    res.writeHead(200, { ...headers, 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) });
    res.end(req.method === 'HEAD' ? undefined : body);
    return;
  }
  if (path === '/api/machine' || path === '/api/bench-results') {
    // Benchmark kit (web/bench-kit.html): machine description, and saving results to results/kit-*.json
    import('./lib/machine.mjs').then(async ({ describeMachine }) => {
      const send = (code, obj) => {
        const body = JSON.stringify(obj);
        res.writeHead(code, { ...headers, 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) }).end(body);
      };
      machineInfo ??= describeMachine();
      if (path === '/api/machine') { send(200, machineInfo); return; }
      const slug = (s) => String(s).replace(/[^\w.-]+/g, '_').slice(0, 60);
      if (req.method === 'GET') {
        // saved kit results of one label (resume after a crash / reload)
        const label = new URL(req.url, 'http://x').searchParams.get('label');
        const results = [];
        let names = [];
        try { names = readdirSync(join(root, 'results')).filter((f) => /^kit-browser-.*\.json$/.test(f)); } catch { /* no results yet */ }
        for (const f of names) {
          try {
            const d = JSON.parse(readFileSync(join(root, 'results', f), 'utf8'));
            if (d.kind === 'llm-wasm-bench-kit' && (!label || d.label === label)) results.push({ file: `results/${f}`, ...d, machine: undefined });
          } catch { /* partial write / not ours */ }
        }
        send(200, { results });
        return;
      }
      if (req.method !== 'POST') { send(405, { error: 'GET or POST only' }); return; }
      const chunks = [];
      let size = 0;
      for await (const c of req) { size += c.length; if (size > 32 << 20) { send(413, { error: 'too large' }); return; } chunks.push(c); }
      let data;
      try { data = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch { send(400, { error: 'invalid JSON' }); return; }
      // ?id=<run id>: one file per (label, model, run), rewritten after every step (a crash keeps the finished steps)
      const id = new URL(req.url, 'http://x').searchParams.get('id');
      if (id != null && !/^[\w-]{1,40}$/.test(id)) { send(400, { error: 'bad id' }); return; }
      const name = id
        ? `kit-browser-${slug(data.label || 'machine')}-${slug(data.model?.id ?? 'model')}-${id}.json`
        : `kit-browser-${slug(data.label || 'machine')}-${new Date().toISOString().replace(/[:.]/g, '-')}.json`;
      mkdirSync(join(root, 'results'), { recursive: true });
      writeFileSync(join(root, 'results', name + '.tmp'), scrubbedJson({ ...data, machine: { ...machineInfo, hostname: data.machineLabel || data.label || 'machine' } }, 1));
      renameSync(join(root, 'results', name + '.tmp'), join(root, 'results', name));
      send(200, { file: `results/${name}` });
    }).catch((e) => { res.writeHead(500, headers).end(String(e)); });
    return;
  }
  if (path === '/version.json' && !existsSync(join(root, 'version.json'))) {
    const v = checkoutVersion();
    if (!v) { res.writeHead(404, headers).end('not found'); return; }
    res.writeHead(200, { ...headers, 'Content-Type': 'application/json' }).end(JSON.stringify(v));
    return;
  }
  if (path === '/RUNS.md' && !existsSync(join(root, 'RUNS.md'))) path = '/bench/RUNS.md';
  if (path === '/') path = '/web/index.html';
  const base = path.startsWith('/models/') ? modelsDir : root;
  const file = normalize(join(base, base === root ? path : path.slice('/models/'.length)));
  if (file !== base && !file.startsWith(base + sep)) { res.writeHead(403, headers).end(); return; }
  let st;
  try { st = statSync(file); } catch { res.writeHead(404, headers).end('not found'); return; }
  if (st.isDirectory()) { res.writeHead(404, headers).end('not found'); return; }
  headers['Content-Type'] = types[extname(file)] || 'application/octet-stream';
  // pre-compressed wasm (scripts/build.mjs writes dist/*.wasm.br): brotli when the client accepts it
  if (file.endsWith('.wasm') && !req.headers.range && /\bbr\b/.test(req.headers['accept-encoding'] || '')) {
    let br;
    try { br = statSync(file + '.br'); } catch { /* no compressed copy */ }
    if (br && br.mtimeMs >= st.mtimeMs) {
      res.writeHead(200, { ...headers, 'Content-Encoding': 'br', Vary: 'Accept-Encoding', 'Content-Length': br.size,
        ETag: `"br-${br.size.toString(16)}-${Math.floor(br.mtimeMs).toString(16)}"` });
      if (req.method === 'HEAD') { res.end(); return; }
      createReadStream(file + '.br').pipe(res);
      return;
    }
  }
  headers['Accept-Ranges'] = 'bytes';
  headers['ETag'] = `"${st.size.toString(16)}-${Math.floor(st.mtimeMs).toString(16)}"`;
  headers['Last-Modified'] = st.mtime.toUTCString();
  const ifRange = req.headers['if-range'];
  const rangeOk = !ifRange || ifRange === headers['ETag'] || ifRange === headers['Last-Modified'];
  // several ranges (bytes=a-b,c-d,...: Qwen4's per-token PLE rows, src/js/model.js readMany): one multipart/byteranges
  // response instead of one request per row (browsers run at most 6 HTTP/1.1 requests per host at a time)
  const multi = rangeOk && /^bytes=\d+-\d+(,\s*\d+-\d+)+$/.test(req.headers.range || '') ? req.headers.range.slice(6).split(',').map((s) => s.trim().split('-').map(Number)) : null;
  if (multi && multi.length <= 256 && multi.every(([a, b]) => a <= b && a < st.size)) {
    const boundary = `llmwasm${Date.now().toString(36)}`, ct = headers['Content-Type'];
    const parts = multi.map(([a, b]) => [a, Math.min(b, st.size - 1)]);
    const heads = parts.map(([a, b]) => `\r\n--${boundary}\r\nContent-Type: ${ct}\r\nContent-Range: bytes ${a}-${b}/${st.size}\r\n\r\n`);
    const tail = `\r\n--${boundary}--\r\n`;
    const len = heads.reduce((n, h, i) => n + Buffer.byteLength(h) + parts[i][1] - parts[i][0] + 1, Buffer.byteLength(tail));
    res.writeHead(206, { ...headers, 'Content-Type': `multipart/byteranges; boundary=${boundary}`, 'Content-Length': len });
    if (req.method === 'HEAD') { res.end(); return; }
    (async () => {
      const fh = await open(file, 'r');
      try {
        for (const [i, [a, b]] of parts.entries()) {
          res.write(heads[i]);
          for (let o = a; o <= b;) {
            const buf = Buffer.alloc(Math.min(b - o + 1, 1 << 20)), { bytesRead } = await fh.read(buf, 0, buf.length, o);
            if (!bytesRead) throw new Error('short read');
            if (!res.write(buf.subarray(0, bytesRead))) await new Promise((r) => res.once('drain', r));
            o += bytesRead;
          }
        }
        res.end(tail);
      } finally { await fh.close(); }
    })().catch(() => res.destroy());
    return;
  }
  const range = rangeOk && /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || '');
  if (range && (range[1] || range[2])) {
    const start = range[1] ? Number(range[1]) : Math.max(0, st.size - Number(range[2]));
    const end = range[1] && range[2] ? Math.min(Number(range[2]), st.size - 1) : st.size - 1;
    if (start > end || start >= st.size) { res.writeHead(416, { ...headers, 'Content-Range': `bytes */${st.size}` }).end(); return; }
    res.writeHead(206, { ...headers, 'Content-Range': `bytes ${start}-${end}/${st.size}`, 'Content-Length': end - start + 1 });
    if (req.method === 'HEAD') { res.end(); return; }
    createReadStream(file, { start, end }).pipe(res);
    return;
  }
  res.writeHead(200, { ...headers, 'Content-Length': st.size });
  if (req.method === 'HEAD') { res.end(); return; }
  createReadStream(file).pipe(res);
}).listen(port, host, () => console.log(`llm.wasm dev server: http://localhost:${port}/  (COOP/COEP on)${modelsDir !== join(root, 'models') ? `, models from ${modelsDir}` : ''}`));
