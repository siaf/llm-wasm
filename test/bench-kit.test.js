// Benchmark kit from a repo checkout (scripts/bench-kit.mjs, docs/independent-benchmarks.md): profiles, the server's
// build id, and the runner's argument checks. The measurements themselves: test/kit.e2e.mjs (needs models and a GPU).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { createServer } from 'node:net';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { MODELS, PROFILES } from '../web/bench-kit-profiles.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const kit = (...args) => spawnSync(process.execPath, ['scripts/bench-kit.mjs', ...args], { cwd: root, encoding: 'utf8' });

test('every profile downloads the models it runs and is in the page\'s list', () => {
  const html = readFileSync(join(root, 'web', 'bench-kit.html'), 'utf8');
  for (const [name, p] of Object.entries(PROFILES)) {
    assert.ok(html.includes(`<option value="${name}">`), name);
    for (const id of p.downloads) assert.ok(MODELS[id], `${name}: ${id}`);
    for (const m of p.models) assert.ok(p.downloads.includes(m.model), `${name}: ${m.model}`);
  }
});

test('bench-kit: needs a label and a known profile; --dry-run only lists the downloads', () => {
  assert.match(kit().stderr, /--label <name> is required/);
  assert.match(kit('--label', 'a b').stderr, /--label <name> is required/);
  assert.match(kit('--label', 'x', '--machine', 'nope').stderr, /unknown --machine nope \(/);
  assert.match(kit('--label', 'x', '--models', 'qwen4-35b-a3b-ud-q4_k_m').stderr, /not in profile minimal/);
  const dir = mkdtempSync(join(tmpdir(), 'llmwasm-kit-'));
  try {
    const r = kit('--label', 'x', '--machine', 'strix-halo', '--models', 'qwen3-0.6b-q8_0,qwen3.5-0.8b-q8_0', '--models-dir', dir, '--dry-run');
    assert.equal(r.status, 0, r.stderr);
    assert.match(r.stdout, /llama\.cpp backend (vulkan|metal)/);
    assert.match(r.stdout, /total 1\.66 GB in 3 files/, 'a model brings its vision projector');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('the server gives a checkout\'s commit as the kit build id, and the run list', async (t) => {
  const git = spawnSync('git', ['rev-parse', '--short=7', 'HEAD'], { cwd: root, encoding: 'utf8' });
  if (git.status !== 0 || existsSync(join(root, 'version.json'))) return t.skip('not a git checkout');
  const port = await new Promise((r) => { const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => r(p)); }); });
  const server = spawn(process.execPath, ['scripts/serve.mjs', String(port)], { cwd: root, stdio: ['ignore', 'pipe', 'inherit'] });
  try {
    await new Promise((res, rej) => { server.stdout.on('data', res); server.on('exit', rej); });
    const v = await (await fetch(`http://localhost:${port}/version.json`)).json();
    assert.equal(v.sha.replace(/-dirty$/, ''), git.stdout.trim());
    assert.match(await (await fetch(`http://localhost:${port}/RUNS.md`)).text(), /^# Benchmark kit/);
  } finally { server.kill(); }
});
