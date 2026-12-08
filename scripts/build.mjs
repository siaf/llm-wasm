// Assemble every src/wat/*.wat into dist/*.wasm with the wabt CLI.
//
// Files may contain line directives `;;#if FLAG` / `;;#else` / `;;#endif` (nestable).
// Such files are built once per entry in VARIANTS, with the listed FLAGS defined:
//   SIMD tier x threads:
//     (none)      simd + relaxed + shared   (default, fastest)
//     -simd       simd + shared             (engines without relaxed SIMD)
//     -scalar     shared                    (engines without SIMD128)
//     -st         same, non-shared memory   (single thread, page not crossOriginIsolated)
//   quant set (kernels for these matrix kinds only; src/js/quants.js QUANT_SETS) x architecture:
//     llm[-tier][-st]              every kind (Q8_0, Q4_0/Q4_1, Q4_K, Q5_K, Q6_K) and every arch: the fallback
//     llm-qwen3-<set>[-tier][-st]  q8 (Q8_0), q4km (Q4_K + Q6_K), q40 (Q4_0/Q4_1 + Q6_K), q6k (Q6_K)
//     llm-qwen35-<set>[-tier][-st] Qwen3.5 (;;#if qwen35: Gated DeltaNet layers): q8, q4km5 (Q4_K + Q5_K + Q6_K + Q8_0)
//   (ARCH_SETS lists the sets built per arch; qwen3 modules carry no qwen35 code.)
//   llm-prof.wasm       llm + per-phase profiling timers (engine.raw.profile())
//   vision[-simd][-st]  src/wat/vision.wat, the vision encoder (imports the matmul / quantizer / barrier of an llm module)
//   wmem[-simd|-scalar][-st]  multi-memory weight kernels derived from llm.wat (scripts/lib/wmem.mjs): the kernel
//                       table + repack_* with the weights in their own memory, one instance per extra weight memory
//                       (models > 4 GiB; runtime.js addWeightMemories)
// The loader (features.js wasmBuildName) picks the smallest set that covers a file's tensor types.
// Every module is also written as dist/*.wasm.br (brotli, quality 11; scripts/serve.mjs sends it with
// Content-Encoding: br to clients that accept it). --no-br skips that.
import { execFile } from 'node:child_process';
import { mkdirSync, readdirSync, readFileSync, writeFileSync, statSync } from 'node:fs';
import { join, dirname, basename, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { availableParallelism } from 'node:os';
import { promisify } from 'node:util';
import { brotliCompressSync, constants } from 'node:zlib';
import { QUANT_SETS, ARCH_SETS, ARCH_FLAGS, buildFileName } from '../src/js/quants.js';
import { weightKernelModule } from './lib/wmem.mjs';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const srcDir = join(root, 'src', 'wat');
// --out dir: build somewhere else (e.g. an A/B copy) instead of dist/
const outDir = process.argv.includes('--out') ? resolve(process.argv[process.argv.indexOf('--out') + 1]) : join(root, 'dist');
const genDir = join(outDir, 'wat');
const wat2wasm = join(dirname(createRequire(import.meta.url).resolve('wabt')), 'bin', 'wat2wasm');
const flags = ['--enable-threads', '--enable-relaxed-simd', '--enable-multi-memory'];
const brotli = !process.argv.includes('--no-br');

const TIERS = [
  { tier: 'relaxed', defs: ['simd', 'relaxed'] },
  { tier: 'simd', defs: ['simd'] },
  { tier: 'scalar', defs: [] },
];
const VARIANTS = [];
const sets = [['all', null], ...Object.entries(ARCH_SETS).flatMap(([arch, ss]) => ss.map((s) => [s, arch]))];
for (const [set, arch] of sets) {
  const archDefs = arch ? ARCH_FLAGS[arch] : Object.values(ARCH_FLAGS).flat(); // llm.wasm runs every arch
  for (const { tier, defs } of TIERS) {
    for (const st of [false, true]) {
      VARIANTS.push({ name: buildFileName({ set, tier, st, arch }), defs: [...defs, ...(st ? [] : ['shared']), ...QUANT_SETS[set], ...archDefs] });
    }
  }
}
// vision.wat (the lazily loaded vision encoder, imports the LLM module's matmul): per SIMD tier x threads only;
// it needs SIMD128 (vision[-simd][-st].wasm)
const VISION_VARIANTS = TIERS.filter((t) => t.tier !== 'scalar').flatMap(({ tier, defs }) => [false, true].map((st) => ({
  name: `vision${tier === 'relaxed' ? '' : '-' + tier}${st ? '-st' : ''}`, defs: [...defs, ...(st ? [] : ['shared'])],
})));
VARIANTS.push({ name: 'llm-prof', defs: ['simd', 'relaxed', 'shared', 'prof', ...QUANT_SETS.all, ...Object.values(ARCH_FLAGS).flat()] }); // per-phase timers (thread 0)
// wmem[-simd|-scalar][-st]: the kernel table + repack_* of llm.wasm (every kind) with the weight accesses in a second
// memory (scripts/lib/wmem.mjs); loaded only for models whose weights exceed one wasm32 memory
const WMEM_VARIANTS = TIERS.flatMap(({ tier, defs }) => [false, true].map((st) => ({
  name: `wmem${tier === 'relaxed' ? '' : '-' + tier}${st ? '-st' : ''}`, defs: [...defs, ...(st ? [] : ['shared']), ...QUANT_SETS.all],
})));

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

const run = promisify(execFile);
async function assemble(src, out) {
  await run(process.execPath, [wat2wasm, ...flags, src, '-o', out]).catch((e) => { throw new Error(`${basename(src)}: ${e.stderr || e.message}`); });
  if (brotli) writeFileSync(out + '.br', brotliCompressSync(readFileSync(out), { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }));
  return `${basename(src)} -> dist/${basename(out)} (${statSync(out).size} bytes)`;
}

mkdirSync(genDir, { recursive: true });
const jobs = [];
for (const f of readdirSync(srcDir).filter((f) => f.endsWith('.wat'))) {
  const name = basename(f, '.wat');
  const text = readFileSync(join(srcDir, f), 'utf8');
  if (!/^\s*;;#if\b/m.test(text)) { jobs.push(() => assemble(join(srcDir, f), join(outDir, name + '.wasm'))); continue; }
  for (const v of name === 'vision' ? VISION_VARIANTS : VARIANTS) {
    const out = v.name.replace(/^llm/, name);
    const gen = join(genDir, out + '.wat');
    let src = preprocess(text, v.defs);
    if (!v.defs.includes('relaxed')) src = lowerMadd(src);
    // Non-shared builds must not contain any atomic opcode (0xFE prefix): Firefox rejects them
    // on pages that are not crossOriginIsolated, exactly where the -st fallback is needed.
    if (!v.defs.includes('shared')) {
      const bad = src.split('\n').map((l, i) => [i + 1, l.replace(/;;.*/, '')]).filter(([, l]) => /\batomic\b|\.atomic\./.test(l));
      if (bad.length) throw new Error(`${out}: atomic ops in a non-shared build at line(s) ${bad.map(([i]) => i).join(', ')}`);
    }
    writeFileSync(gen, src);
    jobs.push(() => assemble(gen, join(outDir, out + '.wasm')));
  }
  if (name === 'llm') {
    for (const v of WMEM_VARIANTS) {
      let src = preprocess(text, v.defs);
      if (!v.defs.includes('relaxed')) src = lowerMadd(src);
      const gen = join(genDir, v.name + '.wat');
      writeFileSync(gen, weightKernelModule(src).wat);
      jobs.push(() => assemble(gen, join(outDir, v.name + '.wasm')));
    }
  }
}
// wat2wasm runs as separate processes, a few at a time
const width = Math.max(2, Math.min(8, availableParallelism() >> 1));
for (let i = 0; i < jobs.length; i += width) {
  for (const line of await Promise.all(jobs.slice(i, i + width).map((j) => j()))) console.log(line);
}
