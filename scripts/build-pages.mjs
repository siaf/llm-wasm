// Assemble the static chat UI for GitHub Pages in _site/ (run `npm run build` first for dist/*.wasm).
// Usage: node scripts/build-pages.mjs [out-dir]
//
// The site keeps the repo's layout (web/, src/js/, dist/), so every relative import resolves as it does under
// scripts/serve.mjs. index.html moves to the site root with its root-absolute /web/ paths made relative (a project
// site is served under /<repo>/), and coi-sw.js sits next to it: GitHub Pages can't send COOP / COEP headers, so
// that service worker adds them (web/coi.js registers it) and the engine still gets threads. The page has no
// models/ folder or /api/ endpoints here: catalog models download from Hugging Face. Benchmark and comparison pages
// aren't published (they need the dev server); the kernel benchmark (web/bench.html, linked from the UI) is.
import { cpSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const out = resolve(process.argv[2] ?? join(root, '_site'));
const dist = join(root, 'dist');
if (!existsSync(dist) || !readdirSync(dist).some((f) => f.endsWith('.wasm'))) {
  console.error('dist/*.wasm missing: run `npm run build` first');
  process.exit(1);
}

rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, 'web'), { recursive: true });
mkdirSync(join(out, 'dist'), { recursive: true });

// web/: the chat UI's scripts, styles and icon, plus the kernel benchmark page; not the other bench / harness pages
for (const f of readdirSync(join(root, 'web'))) {
  if (/\.(js|css|svg)$/.test(f) || f === 'bench.html') cpSync(join(root, 'web', f), join(out, 'web', f));
}
cpSync(join(root, 'src', 'js'), join(out, 'src', 'js'), { recursive: true });
// wasm modules (not the .wasm.br copies: Pages compresses on its own)
for (const f of readdirSync(dist)) if (f.endsWith('.wasm')) cpSync(join(dist, f), join(out, 'dist', f));

const html = readFileSync(join(root, 'web', 'index.html'), 'utf8').replaceAll('"/web/', '"web/');
if (/(src|href)="\/(?!\/)/.test(html)) throw new Error('index.html still has a root-absolute path');
writeFileSync(join(out, 'index.html'), html);
cpSync(join(root, 'web', 'coi-sw.js'), join(out, 'coi-sw.js'));
writeFileSync(join(out, '.nojekyll'), ''); // serve files as they are (no Jekyll processing)

const count = (d) => readdirSync(d, { withFileTypes: true }).reduce((n, e) => n + (e.isDirectory() ? count(join(d, e.name)) : 1), 0);
console.log(`wrote ${out}: ${count(out)} files`);
