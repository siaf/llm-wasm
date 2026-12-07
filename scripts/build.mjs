// Assemble every src/wat/*.wat into dist/*.wasm with the wabt CLI.
import { execFileSync } from 'node:child_process';
import { mkdirSync, readdirSync, statSync } from 'node:fs';
import { join, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const srcDir = join(root, 'src', 'wat');
const outDir = join(root, 'dist');
const wat2wasm = join(dirname(createRequire(import.meta.url).resolve('wabt')), 'bin', 'wat2wasm');
const flags = ['--enable-threads', '--enable-relaxed-simd', '--enable-multi-memory'];

mkdirSync(outDir, { recursive: true });
for (const f of readdirSync(srcDir).filter((f) => f.endsWith('.wat'))) {
  const out = join(outDir, basename(f, '.wat') + '.wasm');
  execFileSync(process.execPath, [wat2wasm, ...flags, join(srcDir, f), '-o', out], { stdio: 'inherit' });
  console.log(`${f} -> dist/${basename(out)} (${statSync(out).size} bytes)`);
}
