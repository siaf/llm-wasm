// Zero-dependency static server with cross-origin isolation (needed for SharedArrayBuffer).
// Usage: node scripts/serve.mjs [port]   (env PORT and HOST also honoured; binds 127.0.0.1 by default)
// GET /api/models lists the .gguf files in models/ for the chat UI's model picker.
import { createServer } from 'node:http';
import { createReadStream, statSync, readdirSync } from 'node:fs';
import { join, extname, normalize, dirname, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const port = Number(process.argv[2] || process.env.PORT || 8080);
const host = process.env.HOST || '127.0.0.1';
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
      models = readdirSync(join(root, 'models'), { withFileTypes: true })
        .filter((d) => d.isFile() && d.name.toLowerCase().endsWith('.gguf'))
        .map((d) => {
          const st = statSync(join(root, 'models', d.name));
          return { name: d.name, size: st.size, mtime: Math.floor(st.mtimeMs), url: '/models/' + encodeURIComponent(d.name) };
        })
        .sort((a, b) => a.name.localeCompare(b.name));
    } catch { /* no models/ directory */ }
    const body = JSON.stringify({ models });
    res.writeHead(200, { ...headers, 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) });
    res.end(req.method === 'HEAD' ? undefined : body);
    return;
  }
  if (path === '/') path = '/web/index.html';
  const file = normalize(join(root, path));
  if (file !== root && !file.startsWith(root + sep)) { res.writeHead(403, headers).end(); return; }
  let st;
  try { st = statSync(file); } catch { res.writeHead(404, headers).end('not found'); return; }
  if (st.isDirectory()) { res.writeHead(404, headers).end('not found'); return; }
  headers['Content-Type'] = types[extname(file)] || 'application/octet-stream';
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
