// Benchmark kit, native side: download the matching prebuilt llama.cpp release for this machine and run
// llama-bench / llama-batched-bench on the same GGUF files as the browser kit. Zero dependencies (Node 18+, uses the
// system `tar`, which also unpacks .zip on Windows 10+ and macOS).
//
//   node scripts/native-bench.mjs --machine minimal|4090|m4|strix-halo [--backend cpu|cuda|cuda13|vulkan|metal] [--label name]
//     [--models id,id] [--n-cpu-moe 16,20,30] [--quick] [--gpu-only] [--reps 3] [--models-dir dir] [--build b13041] [--dir tools/...]
//   node scripts/native-bench.mjs --model models/Qwen3-0.6B-Q8_0.gguf [--backend ...] [--threads 1,4,8,auto]   (one file)
//
// Backends (release b13041): Windows x64: cpu, cuda (CUDA 12.4 build + runtime DLLs, ~770 MB), cuda13 (CUDA 13.5),
// vulkan; macOS arm64: metal (the same build also runs CPU-only with -ngl 0); Linux x64: cpu, vulkan. With --machine
// the default backend is the profile's (4090: cuda, m4: metal, strix-halo: vulkan, minimal: the platform's CPU build / Metal on a Mac).
//
// Per model: CPU (-ngl 0 -dev none: with -ngl 0 alone, a GPU build still runs large prompt batches on the GPU) and, on GPU backends, all layers on the GPU (-ngl 99): pp128 / tg128, --reps (3) repetitions.
// The baseline model (Qwen3-0.6B Q8_0, or the single --model) also gets threads 1/4/8/auto, a prefill sweep
// (32-2048), decode at depth 2K/8K/16K and llama-batched-bench (unless --quick). MoE models on a GPU backend are run once
// per --n-cpu-moe value (llama.cpp -ncmoe n: the experts of the first n layers stay in RAM; profile 4090: 16, 20, 30 —
// Qwen4-35B-A3B needs ~23 GB with every layer on the GPU; 0 = all on the GPU), each in its own llama-bench process so a
// configuration that doesn't fit doesn't stop the others.
// Output: results/kit-native-<label>-<backend>-<time>.json (machine info + every llama-bench row), rewritten after
// every model.
import { spawn } from 'node:child_process';
import { createWriteStream, existsSync, mkdirSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join, dirname, basename, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { describeMachine } from './lib/machine.mjs';
import { MODELS, PROFILES } from '../web/bench-kit-profiles.js';

import { scrubbedJson } from './lib/scrub.mjs';
const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const arg = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 && argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : d; };
const flag = (k) => argv.includes(`--${k}`);
const plat = `${process.platform}-${process.arch}`;
const defaults = { 'win32-x64': 'cpu', 'darwin-arm64': 'metal', 'linux-x64': 'cpu', 'darwin-x64': 'cpu' };
const profile = arg('machine', null);
if (profile && !PROFILES[profile]) { console.error(`unknown --machine ${profile} (${Object.keys(PROFILES).join(', ')})`); process.exit(1); }
const build = arg('build', 'b13041');
const backend = arg('backend', PROFILES[profile]?.native?.backend?.[process.platform] ?? defaults[plat] ?? 'cpu');
const modelsDir = resolve(root, arg('models-dir', process.env.LLM_WASM_MODELS || 'models'));
const quick = flag('quick');
const reps = Number(arg('reps', quick ? 1 : 3));
const threads = arg('threads', '1,4,8,auto').split(',').map((s) => (s === 'auto' ? 'auto' : Number(s)));
const dir = resolve(root, arg('dir', `tools/llama.cpp-${build}-${backend}`));
const ncmoeList = (arg('n-cpu-moe', null)?.split(',').map(Number)) ?? PROFILES[profile]?.native?.nCpuMoe ?? [0];

const ASSETS = {
  'win32-x64': {
    cpu: ['bin-win-cpu-x64.zip'], cuda: ['bin-win-cuda-12.4-x64.zip', 'cudart:cudart-llama-bin-win-cuda-12.4-x64.zip'],
    cuda13: ['bin-win-cuda-13.5-x64.zip', 'cudart:cudart-llama-bin-win-cuda-13.5-x64.zip'], vulkan: ['bin-win-vulkan-x64.zip'],
  },
  'darwin-arm64': { metal: ['bin-macos-arm64.tar.gz'], cpu: ['bin-macos-arm64.tar.gz'] },
  'darwin-x64': { cpu: ['bin-macos-x64.tar.gz'] },
  'linux-x64': { cpu: ['bin-ubuntu-x64.tar.gz'], vulkan: ['bin-ubuntu-vulkan-x64.tar.gz'], cuda: ['bin-ubuntu-cuda-12.8-x64.tar.gz', `cudart:cudart-llama-${build}-bin-ubuntu-cuda-12.8-x64.tar.gz`] },
};
const assets = ASSETS[plat]?.[backend];
if (!assets && !arg('dir')) { console.error(`no prebuilt llama.cpp for ${plat} / ${backend} (known: ${JSON.stringify(Object.keys(ASSETS[plat] ?? {}))})`); process.exit(1); }

// models: { id, path, moe, baseline }
let models;
if (profile && !arg('model')) {
  const only = arg('models')?.split(',');
  models = PROFILES[profile].downloads.filter((id) => !MODELS[id].projector && (!only || only.includes(id)))
    .map((id) => ({ id, path: join(modelsDir, ...MODELS[id].files[0].local.split('/')), moe: !!MODELS[id].moe, baseline: id === 'qwen3-0.6b-q8_0' }));
} else {
  const m = arg('model', 'models/Qwen3-0.6B-Q8_0.gguf');
  const path = existsSync(resolve(root, m)) ? resolve(root, m) : join(modelsDir, m.replace(/^models[\\/]/, ''));
  const id = Object.keys(MODELS).find((k) => MODELS[k].files[0].local.split('/').pop() === basename(path));
  models = [{ id: id ?? basename(path), path, moe: !!MODELS[id]?.moe, baseline: true }];
}
const missing = models.filter((m) => !existsSync(m.path));
for (const m of missing) console.log(`skipping ${m.id}: ${m.path} not found (node scripts/get-models.mjs --machine ${profile ?? 'minimal'})`);
models = models.filter((m) => existsSync(m.path));
if (!models.length) { console.error('no model files found (see models/README.txt)'); process.exit(1); }

function run(cmd, args, opts = {}) {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, args, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true, ...opts });
    const o = [], e = [];
    p.stdout.on('data', (d) => o.push(d));
    p.stderr.on('data', (d) => { e.push(d); if (opts.echo) process.stderr.write(d); });
    p.on('error', reject);
    p.on('close', (code) => resolve({ code, stdout: Buffer.concat(o).toString('utf8'), stderr: Buffer.concat(e).toString('utf8') }));
  });
}
function find(d, name) {
  for (const f of readdirSync(d)) {
    const p = join(d, f);
    if (statSync(p).isDirectory()) { const r = find(p, name); if (r) return r; } else if (f === name) return p;
  }
  return null;
}

// 1. download + unpack (once)
const exe = (n) => (process.platform === 'win32' ? `${n}.exe` : n);
if (!existsSync(dir) || !find(dir, exe('llama-bench'))) {
  if (!assets) { console.error(`${dir}: no llama-bench`); process.exit(1); }
  mkdirSync(dir, { recursive: true });
  for (const a of assets) {
    const file = a.startsWith('cudart:') ? a.slice(7) : `llama-${build}-${a}`;
    const url = `https://github.com/ggml-org/llama.cpp/releases/download/${build}/${file}`;
    const dest = join(dir, file);
    console.log(`downloading ${url}`);
    const res = await fetch(url);
    if (!res.ok) { console.error(`download failed: HTTP ${res.status}`); process.exit(1); }
    await pipeline(Readable.fromWeb(res.body), createWriteStream(dest));
    const x = await run('tar', ['-xf', dest, '-C', dir]);
    if (x.code !== 0) { console.error(`tar failed: ${x.stderr}`); process.exit(1); }
  }
}
const bench = find(dir, exe('llama-bench'));
const bbench = find(dir, exe('llama-batched-bench'));
const binDir = dirname(bench);
const env = { ...process.env, LD_LIBRARY_PATH: `${binDir}:${process.env.LD_LIBRARY_PATH ?? ''}`, DYLD_LIBRARY_PATH: `${binDir}:${process.env.DYLD_LIBRARY_PATH ?? ''}` };
const ver = await run(find(dir, exe('llama-cli')) ?? bench, ['--version'], { env, cwd: binDir });
const version = `${/version:\s*(.+)/.exec(ver.stdout + ver.stderr)?.[1] ?? build} ${/built with (.+)/.exec(ver.stdout + ver.stderr)?.[1] ?? ''}`.trim();
const gpu = backend !== 'cpu';
console.log(`llama.cpp ${version} (${backend}) in ${binDir}`);
console.log(`models: ${models.map((m) => m.id).join(', ')}; ${reps} reps${gpu && models.some((m) => m.moe) ? `; MoE --n-cpu-moe ${ncmoeList.join(', ')}` : ''}`);

// 2. benchmarks
const label = arg('label', profile ?? null);
const out = {
  kind: 'llm-wasm-bench-kit-native', version: 2, date: new Date().toISOString(), label, profile, machine: describeMachine({ label }),
  llamacpp: { build, backend, version }, models: models.map((m) => m.id), model: basename(models[0].path), rows: [], batched: [], logs: [],
};
mkdirSync(join(root, 'results'), { recursive: true });
const name = `kit-native-${String(out.label || 'machine').replace(/[^\w.-]+/g, '_')}-${backend}-${out.date.replace(/[:.]/g, '-')}.json`;
const write = () => writeFileSync(join(root, 'results', name), scrubbedJson(out, 1));
const CPU_ONLY = ['-ngl', '0', '-dev', 'none'];
const lb = async (m, suite, args, extra = {}) => {
  console.log(`[${m.id}] llama-bench ${suite}: ${args.join(' ')}`);
  const t0 = Date.now();
  const r = await run(bench, ['-m', m.path, '-o', 'json', '-r', String(reps), ...args], { env, cwd: binDir });
  out.logs.push({ model: m.id, suite, args, code: r.code, seconds: (Date.now() - t0) / 1000, backendLine: /loaded \w+ backend from .*/g.exec(r.stderr)?.[0] ?? null, stderrTail: r.stderr.slice(-800) });
  try {
    const rows = JSON.parse(r.stdout.slice(r.stdout.indexOf('[')));
    for (const x of rows) {
      out.rows.push({ model: m.id, file: basename(m.path), suite, ngl: x.n_gpu_layers, threads: x.n_threads, nPrompt: x.n_prompt, nGen: x.n_gen, depth: x.n_depth ?? 0, tokS: x.avg_ts, samples: x.samples_ts, backends: x.backends, gpu: x.gpu_info, cpu: x.cpu_info, ...extra });
      console.log(`  ${x.n_prompt ? `pp${x.n_prompt}` : `tg${x.n_gen}`}${x.n_depth ? ` @ d${x.n_depth}` : ''} ngl=${x.n_gpu_layers} t=${x.n_threads}: ${x.avg_ts.toFixed(1)} tok/s`);
    }
  } catch (e) {
    console.error(`  failed (exit ${r.code}): ${e.message}\n${r.stderr.slice(-800)}`);
    out.rows.push({ model: m.id, file: basename(m.path), suite, error: `exit ${r.code}: ${r.stderr.slice(-300).trim()}`, ...extra });
  }
  write();
};
for (const m of models) {
  const full = m.baseline && !quick;
  if (flag('gpu-only') && gpu) { /* no CPU rows */ } else if (full) {
    for (const t of threads) await lb(m, `cpu t=${t}`, [...CPU_ONLY, '-p', '128', '-n', '128', ...(t === 'auto' ? [] : ['-t', String(t)])]);
    await lb(m, 'cpu prefill sweep', [...CPU_ONLY, '-p', '32,128,512,2048', '-n', '0']);
    await lb(m, 'cpu depth', [...CPU_ONLY, '-p', '0', '-n', '32', '-d', '2048,8192,16384']);
  } else {
    await lb(m, 'cpu', [...CPU_ONLY, '-p', '128', '-n', '128']);
  }
  if (gpu) {
    for (const n of m.moe ? ncmoeList : [0]) {
      const moe = n ? ['-ncmoe', String(n)] : [];
      const sfx = m.moe ? ` ncmoe=${n}` : '';
      await lb(m, `gpu${sfx}`, ['-ngl', '99', ...moe, '-p', full ? '32,128,512,2048' : '128', '-n', '128'], m.moe ? { nCpuMoe: n } : {});
      if (full) await lb(m, 'gpu depth', ['-ngl', '99', '-p', '0', '-n', '32', '-d', '2048,8192,16384']);
    }
  }
  if (full && bbench) {
    for (const ngl of !gpu ? [0] : flag('gpu-only') ? [99] : [0, 99]) {
      console.log(`[${m.id}] llama-batched-bench ngl=${ngl}`);
      const r = await run(bbench, ['-m', m.path, '-c', '8192', '-b', '2048', '-ub', '512', '-npp', '128', '-ntg', '128', '-npl', '1,2,4,8,16', ...(ngl ? ['-ngl', String(ngl)] : CPU_ONLY), '--output-format', 'jsonl'], { env, cwd: binDir });
      for (const l of r.stdout.split(/\r?\n/).filter((x) => x.startsWith('{'))) {
        const x = JSON.parse(l);
        out.batched.push({ model: m.id, ngl, sequences: x.pl, tgTokS: x.speed_tg, ppTokS: x.speed_pp });
        console.log(`  ${x.pl} sequences: decode ${x.speed_tg.toFixed(1)} tok/s total`);
      }
      write();
    }
  }
}
out.done = new Date().toISOString();
write();
console.log(`wrote results/${name}`);
