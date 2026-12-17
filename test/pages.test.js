// GitHub Pages build (scripts/build-pages.mjs): the chat UI as a static site under a sub-path, with the service
// worker that makes it cross-origin isolated (web/coi-sw.js, registered by web/coi.js).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

test('build-pages: root index.html with relative paths, coi-sw.js beside it, the modules it imports', () => {
  const out = mkdtempSync(join(tmpdir(), 'llmwasm-pages-'));
  try {
    execFileSync(process.execPath, [join(root, 'scripts', 'build-pages.mjs'), out], { stdio: 'pipe' });
    const html = readFileSync(join(out, 'index.html'), 'utf8');
    assert.doesNotMatch(html, /(src|href)="\/(?!\/)/, 'no root-absolute paths (a project site lives under /<repo>/)');
    assert.match(html, /<script src="web\/coi\.js"><\/script>\s*<script type="module" src="web\/app\.js">/, 'coi.js runs before the app');
    for (const f of ['coi-sw.js', '.nojekyll', 'web/app.js', 'web/coi.js', 'web/style.css', 'web/icon.svg', 'web/bench.html', 'src/js/engine.js']) {
      assert.ok(existsSync(join(out, f)), f);
    }
    assert.ok(readdirSync(join(out, 'dist')).some((f) => f.endsWith('.wasm')));
    assert.ok(!readdirSync(join(out, 'dist')).some((f) => f.endsWith('.br')));
    // harness pages that need the dev server aren't published
    for (const f of ['bench-kit.html', 'compare-wllama.html', 'smoke.html']) assert.ok(!existsSync(join(out, 'web', f)), f);
    // every module the chat UI imports (statically, from web/) is in the site
    for (const f of readdirSync(join(root, 'web')).filter((x) => x.endsWith('.js'))) {
      for (const [, p] of readFileSync(join(root, 'web', f), 'utf8').matchAll(/from '(\.{1,2}\/[^']+)'/g)) {
        assert.ok(existsSync(join(out, 'web', p)), `${f} imports ${p}`);
      }
    }
  } finally { rmSync(out, { recursive: true, force: true }); }
});
