// Build a self-contained zip for testing on another machine (e.g. an Apple Silicon Mac):
// built wasm + web pages + JS runtime + the tiny COOP/COEP server. No model, no node_modules.
// Usage: npm run pack         ->  results/llm-wasm-<version>-<sha>.zip
//        npm run pack:bench   ->  results/llm-wasm-bench-<version>-<sha>.zip: + the benchmark kit (web/bench-kit.html,
//        vendored wllama wasm/JS, scripts/native-bench.mjs, scripts/kit-report.mjs, bench/prompts)
import { execFileSync } from 'node:child_process';
import { readdirSync, readFileSync, statSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateRawSync, crc32 } from 'node:zlib';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
execFileSync(process.execPath, [join(root, 'scripts', 'build.mjs')], { stdio: 'inherit' });

const benchKit = process.argv.includes('--bench');
const include = ['dist', 'src/js', 'web', 'scripts/serve.mjs', 'scripts/lib/machine.mjs', 'README.md', 'LICENSE'];
if (benchKit) {
  include.push('bench/prompts', 'scripts/native-bench.mjs', 'scripts/kit-report.mjs',
    // wllama, vendored at the path web/compare-wllama.html imports it from (MIT, see its LICENCE)
    'node_modules/@wllama/wllama/esm/index.js', 'node_modules/@wllama/wllama/esm/wasm/wllama.wasm',
    'node_modules/@wllama/wllama/LICENCE', 'node_modules/@wllama/wllama/package.json');
}
const skip = (p) => /(^|\/)(\.|results\/|models\/)/.test(p) || p.endsWith('.gguf') || p.startsWith('dist/wat/');

function walk(p, out) {
  let st;
  try { st = statSync(join(root, p)); } catch { return out; }
  if (st.isDirectory()) for (const f of readdirSync(join(root, p))) walk(`${p}/${f}`, out);
  else if (!skip(p)) out.push(p);
  return out;
}
const files = include.flatMap((p) => walk(p, []));

const version = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')).version;
let sha = 'dev';
try { sha = execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: root }).toString().trim(); } catch {}
const top = `llm-wasm-${benchKit ? 'bench-' : ''}${version}-${sha}`;

const extra = {
  'start.sh': '#!/bin/sh\ncd "$(dirname "$0")" && exec node scripts/serve.mjs "${1:-8080}"\n',
  'start.cmd': '@echo off\r\ncd /d "%~dp0"\r\nnode scripts\\serve.mjs %1\r\n',
  'models/README.txt':
    'Put Qwen3-0.6B-Q8_0.gguf here, e.g.:\n' +
    '  curl -L -C - -o models/Qwen3-0.6B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf\n' +
    'or paste that Hugging Face URL into the chat page\'s model URL field.\n' +
    'Optional (bench kit "model URL" field, e.g. /models/Qwen3-1.7B-Q4_K_M.gguf; the WebGPU backend shines on bigger models):\n' +
    '  curl -L -C - -o models/Qwen3-0.6B-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf\n' +
    '  curl -L -C - -o models/Qwen3-1.7B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf\n' +
    '  curl -L -C - -o models/Qwen3-1.7B-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf\n',
};
if (benchKit) {
  extra['version.json'] = JSON.stringify({ version, sha, packed: new Date().toISOString() });
  extra['start-bench.sh'] = '#!/bin/sh\ncd "$(dirname "$0")" && echo "open http://localhost:${1:-8080}/web/bench-kit.html" && exec node scripts/serve.mjs "${1:-8080}"\n';
  extra['start-bench.cmd'] = '@echo off\r\ncd /d "%~dp0"\r\necho open http://localhost:8080/web/bench-kit.html\r\nnode scripts\\serve.mjs %1\r\n';
}

// Minimal zip writer (deflate, no zip64; total size is a few hundred KB).
const local = [], central = [];
let offset = 0;
const dosTime = (d) => ((d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1)) & 0xffff;
const dosDate = (d) => (((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate()) & 0xffff;
function add(name, data, mode = 0o644) {
  const nameBuf = Buffer.from(`${top}/${name}`);
  const comp = deflateRawSync(data, { level: 9 });
  const crc = crc32(data);
  const now = new Date();
  const h = Buffer.alloc(30);
  h.writeUInt32LE(0x04034b50, 0); h.writeUInt16LE(20, 4); h.writeUInt16LE(0x0800, 6); h.writeUInt16LE(8, 8);
  h.writeUInt16LE(dosTime(now), 10); h.writeUInt16LE(dosDate(now), 12); h.writeUInt32LE(crc, 14);
  h.writeUInt32LE(comp.length, 18); h.writeUInt32LE(data.length, 22); h.writeUInt16LE(nameBuf.length, 26);
  local.push(h, nameBuf, comp);
  const c = Buffer.alloc(46);
  c.writeUInt32LE(0x02014b50, 0); c.writeUInt16LE((3 << 8) | 20, 4); c.writeUInt16LE(20, 6); c.writeUInt16LE(0x0800, 8);
  c.writeUInt16LE(8, 10); c.writeUInt16LE(dosTime(now), 12); c.writeUInt16LE(dosDate(now), 14); c.writeUInt32LE(crc, 16);
  c.writeUInt32LE(comp.length, 20); c.writeUInt32LE(data.length, 24); c.writeUInt16LE(nameBuf.length, 28);
  c.writeUInt32LE(((0o100000 | mode) << 16) >>> 0, 38); c.writeUInt32LE(offset, 42);
  central.push(c, nameBuf);
  offset += h.length + nameBuf.length + comp.length;
}
for (const f of files) add(f.split(sep).join('/'), readFileSync(join(root, f)));
for (const [name, text] of Object.entries(extra)) add(name, Buffer.from(text), name.endsWith('.sh') ? 0o755 : 0o644);

const cd = Buffer.concat(central);
const end = Buffer.alloc(22);
end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(files.length + Object.keys(extra).length, 8);
end.writeUInt16LE(files.length + Object.keys(extra).length, 10); end.writeUInt32LE(cd.length, 12); end.writeUInt32LE(offset, 16);

mkdirSync(join(root, 'results'), { recursive: true });
const out = join(root, 'results', `${top}.zip`);
writeFileSync(out, Buffer.concat([...local, cd, end]));
console.log(`${relative(root, out)}: ${files.length + Object.keys(extra).length} files, ${(statSync(out).size / 1024).toFixed(0)} KB`);
console.log(benchKit
  ? `On the target machine: unzip, add the model (see models/README.txt), run ./start-bench.sh, open http://localhost:8080/web/bench-kit.html; native: node scripts/native-bench.mjs`
  : `On the target machine: unzip, add the model (see models/README.txt), run ./start.sh, open http://localhost:8080/`);
