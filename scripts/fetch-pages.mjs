// Fetch the page corpus listed in bench/pages/manifest.json and check each file's sha256.
//   node scripts/fetch-pages.mjs              fetch missing pages (commit: false → bench/pages/cache/, git-ignored)
//   node scripts/fetch-pages.mjs --update     (re)download every page and record sha256 / bytes in the manifest
//   node scripts/fetch-pages.mjs --only id,id [--delay 5]   (seconds between requests)
// Pages with commit: true are openly licensed (attribution in bench/pages/ATTRIBUTION.md) and are stored in the repo;
// the others are fetched by URL and verified against the recorded hash (a mismatch means the site changed the page).
// Polite by design (no bot-like traffic): only this script touches the network, once per missing page, sequentially,
// --delay seconds apart (default 5), with an identifying user agent, and only where the site's robots.txt allows it.
// Benchmarks (scripts/tokenizer-bench.mjs, scripts/html-bench.mjs, web/html-bench.html) read the local copies only and
// fail if a page is missing. For a refresh, prefer official APIs / dumps (e.g. the Wikimedia REST API
// /api/rest_v1/page/html/<title>/<revision>, MDN's content repository on GitHub) over page scraping.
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
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let lastRequest = 0;
const robotsCache = new Map();

/** Wait so requests are at least `delayMs` apart (sequential callers only). */
async function pace(delayMs) {
  const wait = lastRequest + delayMs - Date.now();
  if (wait > 0) await sleep(wait);
  lastRequest = Date.now();
}

/** robots.txt Disallow / Allow rules for `*` and our agent token; longest match wins, Allow on ties. */
async function robotsAllows(url, delayMs) {
  const u = new URL(url);
  if (!robotsCache.has(u.origin)) {
    await pace(delayMs);
    let rules = [];
    try {
      const res = await fetch(`${u.origin}/robots.txt`, { headers: { 'user-agent': UA } });
      if (res.ok) {
        let applies = false, inAgents = false;
        for (const raw of (await res.text()).split(/\r?\n/)) {
          const line = raw.replace(/#.*/, '').trim();
          const m = /^([A-Za-z-]+)\s*:\s*(.*)$/.exec(line);
          if (!m) continue;
          const [k, v] = [m[1].toLowerCase(), m[2].trim()];
          if (k === 'user-agent') { if (!inAgents) applies = false; inAgents = true; if (v === '*' || /llm-wasm-bench/i.test(v)) applies = true; continue; }
          inAgents = false;
          if (applies && (k === 'disallow' || k === 'allow') && v) rules.push({ allow: k === 'allow', re: new RegExp('^' + v.replace(/[.+?^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\\\$$/, '$')), len: v.length });
        }
      }
    } catch { rules = null; }
    robotsCache.set(u.origin, rules);
  }
  const rules = robotsCache.get(u.origin);
  if (rules == null) return false; // robots.txt unreachable: don't fetch
  const path = u.pathname + u.search;
  let best = null;
  for (const r of rules) if (r.re.test(path) && (!best || r.len > best.len || (r.len === best.len && r.allow))) best = r;
  return !best || best.allow;
}

/** The page's bytes, fetching it first if missing (cache pages are verified against the manifest hash). */
export async function ensurePage(p, { update = false, offline = false, delayMs = 5000 } = {}) {
  const path = pagePath(p);
  if (existsSync(path) && !update) {
    const buf = readFileSync(path);
    if (p.sha256 && sha256(buf) !== p.sha256) console.warn(`${p.id}: sha256 differs from the manifest (${path})`);
    return buf;
  }
  if (offline) throw new Error(`${p.id}: ${path} is missing; fetch the corpus first (node scripts/fetch-pages.mjs). Benchmarks never fetch live pages.`);
  if (!(await robotsAllows(p.url, delayMs))) throw new Error(`${p.id}: robots.txt of ${new URL(p.url).origin} disallows ${p.url} (or is unreachable); not fetched`);
  await pace(delayMs);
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
    let buf;
    try { buf = await ensurePage(p, { update: !!args.update, delayMs: 1000 * Number(args.delay ?? 5) }); } catch (e) { console.warn(e.message); continue; }
    if (args.update) { p.sha256 = sha256(buf); p.bytes = buf.length; }
    console.log(`${p.id.padEnd(22)} ${(buf.length / 1024).toFixed(0).padStart(6)} KB  ${p.commit ? 'repo ' : 'cache'}  ${sha256(buf).slice(0, 12)}`);
  }
  if (args.update) writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n');
}
