// Regenerates the tiny feature-probe modules embedded in src/js/features.js.
// Usage: node scripts/gen-probes.mjs   (prints a JS object literal to paste)
import { execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const wat2wasm = join(dirname(createRequire(import.meta.url).resolve('wabt')), 'bin', 'wat2wasm');
const dir = join(root, 'dist', 'probes');
mkdirSync(dir, { recursive: true });

const probes = {
  simd: '(module (func (drop (i8x16.splat (i32.const 0)))))',
  relaxedSimd: '(module (func (drop (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.const i64x2 0 0) (v128.const i64x2 0 0) (v128.const i64x2 0 0)))))',
  threads: '(module (memory 1 1 shared) (func (drop (i32.atomic.load (i32.const 0)))))',
  multiMemory: '(module (memory 0) (memory 0))',
  // mem[32..48) = relaxed_dot(a = mem[0..16), b = mem[16..32), 0)
  relaxedDot: `(module (memory (export "m") 1)
    (func (export "f") (v128.store (i32.const 32)
      (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.load (i32.const 0)) (v128.load (i32.const 16)) (v128.const i64x2 0 0)))))`,
};

const out = {};
for (const [name, wat] of Object.entries(probes)) {
  const src = join(dir, name + '.wat'), bin = join(dir, name + '.wasm');
  writeFileSync(src, wat);
  execFileSync(process.execPath, [wat2wasm, '--enable-threads', '--enable-relaxed-simd', '--enable-multi-memory', src, '-o', bin]);
  out[name] = [...readFileSync(bin)];
}
console.log('const PROBES = {');
for (const [k, v] of Object.entries(out)) console.log(`  ${k}: [${v.join(',')}],`);
console.log('};');
