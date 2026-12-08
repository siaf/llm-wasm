// Fetch the page corpus listed in bench/pages/manifest.json and check each file's sha256.
//   node scripts/fetch-pages.mjs              fetch missing pages (commit: false → bench/pages/cache/, git-ignored)
//   node scripts/fetch-pages.mjs --update     (re)download every page and record sha256 / bytes in the manifest
//   node scripts/fetch-pages.mjs --only id,id
// Pages with commit: true are openly licensed (attribution in bench/pages/ATTRIBUTION.md) and are stored in the repo;
// the others are fetched by URL and verified against the recorded hash (a mismatch means the site changed the page).
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { root, parseArgs, list } from './lib/common.mjs';

const UA = 'llm-wasm-bench/1.0 (https://github.com/siaf/llm-wasm; page corpus for benchmarks)';
const dir = join(root, 'bench', 'pages');
const manifestPath = join(dir, 'manifest.json');

export const loadManifest = () => JSON.parse(readFileSync(manifestPath, 'utf8'));
export const pageExt = (p) => (/\.txt$/.test(new URL(p.url).pathname) ? 'txt' : 'html');
export const pagePath = (p) => join(dir, ...(p.commit ? [] : ['cache']), `${p.id}.${pageExt(p)}`);
const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');

/** The page's bytes, fetching it first if missing (cache pages are verified against the manifest hash). */
export async function ensurePage(p, { update = false } = {}) {
  const path = pagePath(p);
  if (existsSync(path) && !update) {
    const buf = readFileSync(path);
    if (p.sha256 && sha256(buf) !== p.sha256) console.warn(`${p.id}: sha256 differs from the manifest (${path})`);
    return buf;
  }
  const res = await fetch(p.url, { headers: { 'user-agent': UA, accept: 'text/html,text/plain;q=0.9,*/*;q=0.5' }, redirect: 'follow' });
  if (!res.ok) throw new Error(`${p.id}: HTTP ${res.status} for ${p.url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  const h = sha256(buf);
  if (p.sha256 && h !== p.sha256 && !update) console.warn(`${p.id}: fetched page differs from the recorded sha256 (the site changed it)`);
  mkdirSync(join(path, '..'), { recursive: true });
  writeFileSync(path, buf);
  return Object.assign(buf, { fetchedSha256: h });
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith('fetch-pages.mjs')) {
  const args = parseArgs();
  const only = list(args.only, null);
  const manifest = loadManifest();
  for (const p of manifest.pages) {
    if (only && !only.includes(p.id)) continue;
    const buf = await ensurePage(p, { update: !!args.update });
    if (args.update) { p.sha256 = sha256(buf); p.bytes = buf.length; }
    console.log(`${p.id.padEnd(22)} ${(buf.length / 1024).toFixed(0).padStart(6)} KB  ${p.commit ? 'repo ' : 'cache'}  ${sha256(buf).slice(0, 12)}`);
  }
  if (args.update) writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n');
}
