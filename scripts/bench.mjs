// Browser bench: serve the repo with COOP/COEP, open web/bench.html in headless Chromium
// (Playwright), run it and print / save the results.
// Usage: node scripts/bench.mjs [--quick] [--headed] [--shapes q,lm_head] [--variants relaxed,simd]
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { formatResults } from '../src/js/bench.js';

import { scrubbedJson } from './lib/scrub.mjs';
const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const quick = process.argv.includes('--quick');
const opt = (name) => { const i = process.argv.indexOf(name); return i >= 0 ? process.argv[i + 1] : undefined; };
const partial = opt('--shapes') || opt('--variants');

const port = await new Promise((resolve) => {
  const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => resolve(p)); });
});
const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((resolve, reject) => {
  server.stdout.on('data', (d) => { if (String(d).includes('dev server')) resolve(); });
  server.on('exit', (c) => reject(new Error(`server exited ${c}`)));
});

const browser = await chromium.launch({ headless: !process.argv.includes('--headed') });
try {
  const page = await browser.newPage();
  page.on('console', (m) => { if (!m.text().startsWith('[')) console.log('  [page]', m.text()); });
  page.on('pageerror', (e) => console.error('  [page error]', e.message));
  const url = `http://localhost:${port}/web/bench.html?auto=1${quick ? '&quick=1' : ''}`
    + (opt('--shapes') ? `&shapes=${opt('--shapes')}` : '') + (opt('--variants') ? `&variants=${opt('--variants')}` : '');
  console.log(`Chromium ${browser.version()} -> ${url}`);
  await page.goto(url);
  const coi = await page.evaluate(() => crossOriginIsolated);
  console.log(`crossOriginIsolated=${coi}`);
  if (!coi) throw new Error('page is not cross-origin isolated (COOP/COEP headers missing?)');
  await page.waitForFunction(() => window.benchDone === true, null, { timeout: 30 * 60e3, polling: 1000 });
  const err = await page.evaluate(() => window.benchError);
  if (err) throw new Error(err);
  const res = await page.evaluate(() => window.benchResults);
  res.browser = `Chromium ${browser.version()} (headless, Playwright)`;
  console.log(formatResults(res));
  console.log(`\n${res.seconds.toFixed(0)} s`);
  mkdirSync(join(root, 'results'), { recursive: true });
  const out = join(root, 'results', partial ? 'bench-chromium-partial.json' : quick ? 'bench-chromium-quick.json' : 'bench-chromium.json');
  writeFileSync(out, scrubbedJson(res, 2));
  console.log(`wrote ${out}`);
} finally {
  await browser.close();
  server.kill();
}
