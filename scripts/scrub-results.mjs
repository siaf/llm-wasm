// Scrub machine-specific absolute paths from committed benchmark output (results/*.json, *.md): node scripts/scrub-results.mjs
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { scrubText } from './lib/scrub.mjs';

const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'results');
let n = 0;
for (const f of readdirSync(dir)) {
  if (!/\.(json|md)$/.test(f)) continue;
  const p = join(dir, f), before = readFileSync(p, 'utf8'), after = scrubText(before);
  if (after !== before) { writeFileSync(p, after); n++; console.log('scrubbed', f); }
}
console.log(`${n} file(s) changed`);
