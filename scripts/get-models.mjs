// Benchmark kit: download the model files of a machine profile (web/bench-kit-profiles.js) from Hugging Face.
// Zero dependencies (Node 18+). Resumable: partial downloads are kept as <file>.part and continued with HTTP Range
// requests (also after Ctrl+C); every file is checked for its size and the GGUF magic (--sha256: also its hash).
//
//   node scripts/get-models.mjs --machine minimal|4090|m4|strix-halo [--dry-run] [--curl] [--models-dir dir] [--only id,id] [--skip id,id]
//     [--sha256] [--verify]
//
//   --dry-run   print the plan (files, sizes, what is already there, total to download, free disk space) and exit
//   --curl      print equivalent curl commands (resumable: curl -L -C -) instead of downloading
//   --verify    only check the files that are already there (size, GGUF magic; with --sha256 the hash too)
//   --models-dir  where the models go (default: models/ next to this kit; the kit server takes the same option)
import { createWriteStream, existsSync, mkdirSync, openSync, readSync, closeSync, renameSync, statSync, statfsSync, createReadStream, unlinkSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import os from 'node:os';
import { MODELS, PROFILES, modelBytes, hfUrl } from '../web/bench-kit-profiles.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const arg = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 && argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : d; };
const flag = (k) => argv.includes(`--${k}`);
const GB = (b) => `${(b / 1e9).toFixed(2)} GB`;
const machine = arg('machine');
if (!PROFILES[machine]) {
  console.error(`usage: node scripts/get-models.mjs --machine ${Object.keys(PROFILES).join('|')} [--dry-run] [--curl] [--models-dir dir] [--only id,...] [--skip id,...] [--sha256] [--verify]`);
  for (const [k, p] of Object.entries(PROFILES)) console.error(`  ${k.padEnd(8)} ${p.title}: ${p.downloads.length} files, ${GB(p.downloads.reduce((a, id) => a + modelBytes(id), 0))}`);
  process.exit(1);
}
const dir = resolve(root, arg('models-dir', process.env.LLM_WASM_MODELS || 'models'));
const only = arg('only')?.split(','), skip = arg('skip')?.split(',') ?? [];
const ids = PROFILES[machine].downloads.filter((id) => (!only || only.includes(id)) && !skip.includes(id));
for (const id of [...(only ?? []), ...skip]) if (!MODELS[id]) { console.error(`unknown model id ${id} (known: ${Object.keys(MODELS).join(', ')})`); process.exit(1); }

const files = ids.flatMap((id) => MODELS[id].files.map((f) => ({ id, ...f, dest: join(dir, ...f.local.split('/')) })));
const have = (f) => { try { return statSync(f.dest).size; } catch { return -1; } };
const part = (f) => { try { return statSync(f.dest + '.part').size; } catch { return 0; } };
const total = files.reduce((a, f) => a + f.size, 0);
const missing = files.filter((f) => have(f) !== f.size);
const toGet = missing.reduce((a, f) => a + f.size - Math.min(part(f), f.size), 0);

console.log(`profile ${machine}: ${PROFILES[machine].title}`);
console.log(`models dir: ${dir}\n`);
for (const f of files) {
  const h = have(f), p = part(f);
  const state = h === f.size ? 'present' : h >= 0 ? `WRONG SIZE (${h} B, expected ${f.size})` : p ? `partial (${GB(p)} of ${GB(f.size)})` : 'missing';
  console.log(`  ${f.local.padEnd(64)} ${GB(f.size).padStart(10)}  ${state}`);
}
console.log(`\ntotal ${GB(total)} in ${files.length} files; to download: ${GB(toGet)}`);
try {
  mkdirSync(dir, { recursive: true });
  const s = statfsSync(dir);
  const free = s.bavail * s.bsize;
  console.log(`free disk space in ${dir}: ${GB(free)}${free < toGet + 2e9 ? '  <-- NOT ENOUGH (need the download + ~2 GB)' : ''}`);
} catch { /* statfs: Node >= 18.15 */ }
if (ids.includes('qwen4-35b-a3b-ud-q4_k_m')) {
  const ram = os.totalmem() / 2 ** 30;
  console.log(`RAM: ${ram.toFixed(0)} GiB${ram < 30 ? '  <-- Qwen4-35B-A3B needs >= 32 GB of RAM (WebGPU expert offload keeps a RAM copy of every expert; wasm: ~24 GB of memories); skip it with --skip qwen4-35b-a3b-ud-q4_k_m' : ''}`);
}

if (flag('curl')) {
  console.log('\n# resumable downloads (curl -C - continues a partial file):');
  for (const f of missing) console.log(`curl -L -C - --create-dirs -o "${f.dest}" "${hfUrl(f)}"`);
  process.exit(0);
}
if (flag('dry-run')) { console.log(missing.length ? `\n--dry-run: would download ${missing.length} file(s); run again without --dry-run` : '\nall files present'); process.exit(0); }

function checkMagic(path) {
  const fd = openSync(path, 'r'), b = Buffer.alloc(4);
  try { readSync(fd, b, 0, 4, 0); } finally { closeSync(fd); }
  return b.toString('latin1') === 'GGUF';
}
async function sha256(path) {
  const h = createHash('sha256');
  for await (const c of createReadStream(path, { highWaterMark: 8 << 20 })) h.update(c);
  return h.digest('hex');
}
async function verify(f) {
  const size = have(f);
  if (size !== f.size) return `size ${size} != ${f.size}`;
  if (!checkMagic(f.dest)) return 'not a GGUF file (magic)';
  if (flag('sha256')) {
    process.stdout.write(`  sha256 ${f.local} ... `);
    const h = await sha256(f.dest);
    console.log(h === f.sha256 ? 'ok' : 'MISMATCH');
    if (h !== f.sha256) return `sha256 ${h} != ${f.sha256}`;
  }
  return null;
}

async function download(f) {
  const tmp = f.dest + '.part';
  mkdirSync(dirname(f.dest), { recursive: true });
  for (let attempt = 1; ; attempt++) {
    let at = part(f);
    if (at > f.size) { unlinkSync(tmp); at = 0; }
    if (at === f.size) break;
    try {
      const res = await fetch(hfUrl(f), { headers: at ? { Range: `bytes=${at}-` } : {} });
      if (at && res.status === 200) { at = 0; console.log('  server ignored the range request: restarting'); }
      else if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText}`);
      const ws = createWriteStream(tmp, { flags: at ? 'a' : 'w' });
      const t0 = Date.now(), start = at;
      let last = 0;
      try {
        for await (const chunk of res.body) {
          if (!ws.write(chunk)) await new Promise((r) => ws.once('drain', r));
          at += chunk.length;
          const now = Date.now();
          if (now - last > 2000) {
            last = now;
            const rate = (at - start) / ((now - t0) / 1000);
            process.stdout.write(`\r  ${f.local}: ${GB(at)} / ${GB(f.size)} (${((at / f.size) * 100).toFixed(1)}%), ${(rate / 1e6).toFixed(1)} MB/s, ETA ${rate ? Math.round((f.size - at) / rate / 60) : '?'} min   `);
          }
        }
      } finally { await new Promise((r) => ws.end(r)); }
      process.stdout.write('\n');
      if (part(f) !== f.size) throw new Error(`incomplete: ${part(f)} of ${f.size} bytes`);
      break;
    } catch (e) {
      process.stdout.write('\n');
      if (attempt >= 8) throw e;
      const wait = Math.min(60, 2 ** attempt);
      console.log(`  ${e.message || e}; retrying in ${wait} s (attempt ${attempt + 1}/8, resuming at ${GB(part(f))})`);
      await new Promise((r) => setTimeout(r, wait * 1000));
    }
  }
  renameSync(tmp, f.dest);
}

let bad = 0;
if (!flag('verify')) {
  for (const f of missing) {
    if (have(f) >= 0) { console.log(`\n${f.local}: wrong size, downloading again`); renameSync(f.dest, f.dest + '.bad'); }
    console.log(`\ndownloading ${hfUrl(f)}\n  -> ${f.dest}`);
    await download(f);
  }
}
console.log('\nverifying');
for (const f of files) {
  if (flag('verify') && have(f) < 0) { console.log(`  ${f.local}: missing`); bad++; continue; }
  const err = await verify(f);
  console.log(`  ${f.local}: ${err ? `BAD (${err})` : 'ok'}`);
  if (err) bad++;
}
if (bad) { console.error(`\n${bad} file(s) missing or bad`); process.exit(1); }
console.log(`\nall ${files.length} files ok. Next: start the kit server (start-bench.cmd / ./start-bench.sh; in a repo checkout: npm run serve) and open /web/bench-kit.html?profile=${machine}`);
