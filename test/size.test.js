// Size budget (scripts/size.mjs): the wasm, the minimal runtime and the lazily loaded WebGPU backend must stay
// within scripts/size-budget.json.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

test('wasm + minimal runtime stay within the size budget', () => {
  let out;
  try {
    out = execFileSync(process.execPath, [join(root, 'scripts', 'size.mjs'), '--json'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  } catch (e) {
    assert.fail(`npm run size failed:\n${e.stdout}\n${e.stderr}`);
  }
  const r = JSON.parse(out);
  assert.ok(r.a.raw <= r.budget.wasmRaw);
  assert.ok(r.aLow.raw <= r.budget.wasmLowRaw);
  assert.ok(r.all.raw <= r.budget.wasmAllRaw);
  assert.ok(r.js.brotli <= r.budget.jsBrotli);
  assert.ok(r.b.brotli <= r.budget.totalBrotli);
  assert.ok(r.d.brotli <= r.budget.webgpuBrotli);
  assert.deepEqual(r.forbidden, []);
});
