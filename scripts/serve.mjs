// Zero-dependency static server with cross-origin isolation (needed for SharedArrayBuffer).
// Usage: node scripts/serve.mjs [port]   (env PORT and HOST also honoured; binds 127.0.0.1 by default)
// GET /api/models lists the .gguf files in models/ for the chat UI's model picker.
// GET /api/machine and POST /api/bench-results serve the benchmark kit (web/bench-kit.html).
import { createServer } from 'node:http';
import { createReadStream, statSync, readdirSync, mkdirSync, writeFileSync } from 'node:fs';
import { join, extname, normalize, dirname, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const port = Number(process.argv[2] || process.env.PORT || 8080);
const host = process.env.HOST || '127.0.0.1';
let machineInfo = null;
const types = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.gguf': 'application/octet-stream',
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
      for (const d of readdirSync(join(root, 'models'), { withFileTypes: true })) {
        if (d.isFile()) entries.push(d.name);
        else if (d.isDirectory()) for (const f of readdirSync(join(root, 'models', d.name))) entries.push(`${d.name}/${f}`);
      }
      models = entries
        .filter((n) => n.toLowerCase().endsWith('.gguf') && !/-(?!00001-)\d{5}-of-\d{5}\.gguf$/i.test(n))
        .map((name) => {
          const st = statSync(join(root, 'models', name));
          const m = /^(.*)-00001-of-(\d{5})\.gguf$/i.exec(name);
          let size = st.size;
          const parts = m ? +m[2] : 1;
          for (let i = 2; i <= parts; i++) { try { size += statSync(join(root, 'models', `${m[1]}-${String(i).padStart(5, '0')}-of-${m[2]}.gguf`)).size; } catch { /* part missing */ } }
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
      if (req.method !== 'POST') { send(405, { error: 'POST only' }); return; }
      const chunks = [];
      let size = 0;
      for await (const c of req) { size += c.length; if (size > 32 << 20) { send(413, { error: 'too large' }); return; } chunks.push(c); }
      let data;
      try { data = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch { send(400, { error: 'invalid JSON' }); return; }
      const name = `kit-browser-${String(data.label || machineInfo.hostname).replace(/[^\w.-]+/g, '_').slice(0, 60)}-${new Date().toISOString().replace(/[:.]/g, '-')}.json`;
      mkdirSync(join(root, 'results'), { recursive: true });
      writeFileSync(join(root, 'results', name), JSON.stringify({ ...data, machine: machineInfo }, null, 1));
      send(200, { file: `results/${name}` });
    }).catch((e) => { res.writeHead(500, headers).end(String(e)); });
    return;
  }
  if (path === '/') path = '/web/index.html';
  const file = normalize(join(root, path));
  if (file !== root && !file.startsWith(root + sep)) { res.writeHead(403, headers).end(); return; }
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
}).listen(port, host, () => console.log(`llm.wasm dev server: http://localhost:${port}/  (COOP/COEP on)`));
