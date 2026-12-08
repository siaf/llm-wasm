// Per-weight-kind kernel bench in headless Chromium: serves the repo (COOP/COEP), opens
// web/bench-quants.html and prints its table (decode GB/s from DRAM and in cache, prefill GMAC/s;
// one thread). Usage: node scripts/bench-quants.mjs [--build llm] [--variant relaxed|simd|scalar] [--json out.json]
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

import { scrubbedJson } from './lib/scrub.mjs';
const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const opt = (name) => { const i = process.argv.indexOf(name); return i >= 0 ? process.argv[i + 1] : undefined; };
const port = await new Promise((resolve) => { const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => resolve(p)); }); });
const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((resolve, reject) => {
  server.stdout.on('data', (d) => { if (String(d).includes('dev server')) resolve(); });
  server.on('exit', (c) => reject(new Error(`server exited ${c}`)));
});
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  page.on('console', (m) => console.log(m.text()));
  const qs = new URLSearchParams(Object.entries({ build: opt('--build'), variant: opt('--variant') }).filter(([, v]) => v));
  await page.goto(`http://localhost:${port}/web/bench-quants.html?${qs}`);
  await page.waitForFunction(() => window.benchDone === true, null, { timeout: 10 * 60e3, polling: 500 });
  const err = await page.evaluate(() => window.benchError);
  if (err) throw new Error(err);
  const res = await page.evaluate(() => window.benchResults);
  res.browser = `Chromium ${browser.version()}`;
  if (opt('--json')) writeFileSync(opt('--json'), scrubbedJson(res, 1));
} finally {
  await browser.close();
  server.kill();
}
