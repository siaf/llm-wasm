// Assemble every src/wat/*.wat into dist/*.wasm with the wabt CLI.
//
// Files may contain line directives `;;#if FLAG` / `;;#else` / `;;#endif` (nestable).
// Such files are built once per entry in VARIANTS, with the listed FLAGS defined:
//   llm.wasm            simd + relaxed + shared   (default, fastest)
//   llm-simd.wasm       simd + shared             (engines without relaxed SIMD)
//   llm-scalar.wasm     shared                    (engines without SIMD128)
//   llm-st.wasm, llm-simd-st.wasm, llm-scalar-st.wasm
//                       same, non-shared memory   (single thread, page not crossOriginIsolated)
//   llm-prof.wasm       llm + per-phase profiling timers (engine.raw.profile())
import { execFileSync } from 'node:child_process';
import { mkdirSync, readdirSync, readFileSync, writeFileSync, statSync } from 'node:fs';
import { join, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const srcDir = join(root, 'src', 'wat');
const outDir = join(root, 'dist');
const genDir = join(outDir, 'wat');
const wat2wasm = join(dirname(createRequire(import.meta.url).resolve('wabt')), 'bin', 'wat2wasm');
const flags = ['--enable-threads', '--enable-relaxed-simd', '--enable-multi-memory'];

const VARIANTS = [
  { suffix: '', defs: ['simd', 'relaxed', 'shared'] },
  { suffix: '-simd', defs: ['simd', 'shared'] },
  { suffix: '-scalar', defs: ['shared'] },
  { suffix: '-st', defs: ['simd', 'relaxed'] },
  { suffix: '-simd-st', defs: ['simd'] },
  { suffix: '-scalar-st', defs: [] },
  { suffix: '-prof', defs: ['simd', 'relaxed', 'shared', 'prof'] }, // per-phase timers (thread 0)
];

// Keep/drop lines according to ;;#if/;;#else/;;#endif. Dropped lines become blank so
// wat2wasm error line numbers still match the source.
function preprocess(text, defs) {
  const stack = []; // each entry: { active, taken }
  const out = [];
  const lines = text.split(/\r?\n/);
  const live = () => stack.every((e) => e.active);
  lines.forEach((line, i) => {
    const m = /^\s*;;#(if|else|endif)\b\s*(\S*)/.exec(line);
    if (m) {
      if (m[1] === 'if') stack.push({ active: defs.includes(m[2]) });
      else if (m[1] === 'else') { if (!stack.length) throw new Error(`line ${i + 1}: #else without #if`); stack.at(-1).active = !stack.at(-1).active; }
      else { if (!stack.pop()) throw new Error(`line ${i + 1}: #endif without #if`); }
      out.push('');
    } else out.push(live() ? line : '');
  });
  if (stack.length) throw new Error('unterminated #if');
  return out.join('\n');
}

// Builds without relaxed SIMD: lower (f32x4.relaxed_madd a b c) in shared SIMD code to
// (f32x4.add (f32x4.mul a b) c), so one source serves both (no helper call in hot loops).
function lowerMadd(text) {
  const tag = '(f32x4.relaxed_madd';
  let i;
  while ((i = text.indexOf(tag)) >= 0) {
    // collect the three argument s-expressions after the tag
    const args = [];
    let p = i + tag.length;
    while (args.length < 3) {
      while (/\s/.test(text[p])) p++;
      if (text[p] !== '(') throw new Error(`relaxed_madd: expected '(' at ${p}`);
      let depth = 0, q = p;
      do { if (text[q] === '(') depth++; else if (text[q] === ')') depth--; q++; } while (depth > 0);
      args.push(text.slice(p, q));
      p = q;
    }
    while (/\s/.test(text[p])) p++;
    if (text[p] !== ')') throw new Error(`relaxed_madd: expected ')' at ${p}`);
    text = text.slice(0, i) + `(f32x4.add (f32x4.mul ${args[0]} ${args[1]}) ${args[2]})` + text.slice(p + 1);
  }
  return text;
}

function assemble(src, out) {
  execFileSync(process.execPath, [wat2wasm, ...flags, src, '-o', out], { stdio: 'inherit' });
  console.log(`${basename(src)} -> dist/${basename(out)} (${statSync(out).size} bytes)`);
}

mkdirSync(genDir, { recursive: true });
for (const f of readdirSync(srcDir).filter((f) => f.endsWith('.wat'))) {
  const name = basename(f, '.wat');
  const text = readFileSync(join(srcDir, f), 'utf8');
  if (!/^\s*;;#if\b/m.test(text)) { assemble(join(srcDir, f), join(outDir, name + '.wasm')); continue; }
  for (const v of VARIANTS) {
    const gen = join(genDir, name + v.suffix + '.wat');
    let src = preprocess(text, v.defs);
    if (!v.defs.includes('relaxed')) src = lowerMadd(src);
    // Non-shared builds must not contain any atomic opcode (0xFE prefix): Firefox rejects them
    // on pages that are not crossOriginIsolated, exactly where the -st fallback is needed.
    if (!v.defs.includes('shared')) {
      const bad = src.split('\n').map((l, i) => [i + 1, l.replace(/;;.*/, '')]).filter(([, l]) => /\batomic\b|\.atomic\./.test(l));
      if (bad.length) throw new Error(`${name}${v.suffix}: atomic ops in a non-shared build at line(s) ${bad.map(([i]) => i).join(', ')}`);
    }
    writeFileSync(gen, src);
    assemble(gen, join(outDir, name + v.suffix + '.wasm'));
  }
}
