// Committed files must not contain machine-specific absolute paths (home directories / user names).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { homedir, hostname } from 'node:os';
import { join, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { scrubText, scrubbedJson } from '../scripts/lib/scrub.mjs';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

test('scrubbedJson replaces the repo root and home directory in every form', () => {
  const home = homedir();
  const obj = {
    dir: join(root, 'tools', 'llama.cpp'),
    url: 'file:///' + join(root, 'scripts', 'compare.mjs').replaceAll('\\', '/').replace(/^\//, ''),
    other: join(home, 'elsewhere', 'x.txt'),
  };
  const out = JSON.parse(scrubbedJson(obj));
  assert.equal(out.dir.replaceAll('\\', '/'), './tools/llama.cpp');
  assert.equal(out.url, './scripts/compare.mjs');
  assert.equal(out.other.replaceAll('\\', '/'), '~/elsewhere/x.txt');
  assert.equal(scrubText('no paths here'), 'no paths here');
});

test('no home-directory paths or the local user name in tracked files', (t) => {
  let files;
  try { files = execFileSync('git', ['ls-files'], { cwd: root, encoding: 'utf8' }).split('\n').filter(Boolean); }
  catch { return t.skip('not a git checkout'); }
  const user = basename(homedir());
  const patterns = [
    /[A-Za-z]:(\\\\|\\|\/)Users(\\\\|\\|\/)[^\\/"'\s]+/, // C:\Users\x, C:\\Users\\x, C:/Users/x
    /(^|[\s"'(=])\/(Users|home)\/[^/"'\s]+\//, // /Users/x/, /home/x/
    ...(user.length >= 4 ? [new RegExp(`\\b${user.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i')] : []),
    // this machine's host name (P-amd-1: results carry the kit's machine label instead)
    ...(hostname().length >= 4 ? [new RegExp(`\\b${hostname().replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i')] : []),
  ];
  const hits = [];
  for (const f of files) {
    if (/\.(png|jpe?g|gif|webp|wasm|zip|br|ico)$/i.test(f) || f === 'package-lock.json') continue;
    if (f === 'test/no-local-paths.test.js' || f === 'scripts/lib/scrub.mjs') continue; // example paths in comments
    let text;
    try { text = readFileSync(join(root, f), 'utf8'); } catch { continue; }
    const lines = text.split('\n');
    for (let i = 0; i < lines.length && hits.length < 20; i++) {
      if (patterns.some((p) => p.test(lines[i]))) hits.push(`${f}:${i + 1}: ${lines[i].trim().slice(0, 120)}`);
    }
  }
  assert.deepEqual(hits, [], `local paths in tracked files (run: node scripts/scrub-results.mjs):\n${hits.join('\n')}`);
});

// P-amd-1: the kit's machine description (serve.mjs /api/machine + results writer, native-bench.mjs) names a machine by its
// kit label, never by its host name; every committed result's machine.hostname is that label
test('results name machines by their kit label, not their host name', async (t) => {
  const { describeMachine } = await import('../scripts/lib/machine.mjs');
  assert.equal(describeMachine({ label: 'amd' }).hostname, 'amd');
  assert.equal(describeMachine().hostname, 'machine');
  let files;
  try { files = execFileSync('git', ['ls-files', 'results'], { cwd: root, encoding: 'utf8' }).split('\n').filter((f) => f.endsWith('.json')); }
  catch { return t.skip('not a git checkout'); }
  const bad = [];
  for (const f of files) {
    let d;
    try { d = JSON.parse(readFileSync(join(root, f), 'utf8')); } catch { continue; }
    for (const x of Array.isArray(d) ? d : [d]) {
      const h = x?.machine?.hostname;
      if (h == null) continue;
      const labels = [x.machineLabel, x.label].filter(Boolean);
      if (!labels.some((l) => l === h || l.startsWith(`${h}-`))) bad.push(`${f}: machine.hostname "${h}" is not its label (${labels.join(', ') || 'none'})`);
    }
  }
  assert.deepEqual(bad, []);
});