// Run the matvec bench in Node (worker_threads). Usage:
//   node scripts/bench-node.mjs [--quick] [--shapes q,lm_head] [--variants relaxed,simd] [--threads N] [--build llm-simd]
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRuntime } from '../src/js/runtime.js';
import { runBench, formatResults, SHAPES } from '../src/js/bench.js';

import { scrubbedJson } from './lib/scrub.mjs';
const argv = process.argv.slice(2);
const opt = (name) => { const i = argv.indexOf(name); return i >= 0 ? argv[i + 1] : undefined; };
const root = join(dirname(fileURLToPath(import.meta.url)), '..');

const rt = await createRuntime({ threads: opt('--threads') ? Number(opt('--threads')) : undefined, build: opt('--build'), initialMB: 256 });
try {
  console.log('features:', JSON.stringify(rt.features));
  const shapes = opt('--shapes') ? SHAPES.filter((s) => opt('--shapes').split(',').includes(s.name)) : SHAPES;
  const variants = opt('--variants')?.split(',');
  const res = await runBench(rt, { quick: argv.includes('--quick'), shapes, variants, log: (m) => console.log(m) });
  console.log(formatResults(res));
  console.log(`\n(${res.seconds.toFixed(1)} s)`);
  if (shapes === SHAPES && !variants) {
    mkdirSync(join(root, 'results'), { recursive: true });
    writeFileSync(join(root, 'results', 'bench-node.json'), scrubbedJson(res, 2));
    console.log('wrote results/bench-node.json');
  }
} finally {
  rt.close();
}
