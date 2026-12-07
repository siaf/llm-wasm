// Benchmark kit, native side: download the matching prebuilt llama.cpp release for this machine and
// run llama-bench / llama-batched-bench on the same GGUF as the browser kit. Zero dependencies
// (Node 18+, uses the system `tar`, which also unpacks .zip on Windows 10+ and macOS).
//
//   node scripts/native-bench.mjs [--backend cpu|cuda|vulkan|metal] [--build b13041] [--model models/Qwen3-0.6B-Q8_0.gguf]
//     [--threads 1,4,8,auto] [--reps 3] [--quick] [--label name] [--dir tools/llama.cpp-<build>-<backend>] [--n-cpu-moe n]
//
// Backends: Windows x64: cpu (default), cuda (CUDA 12.4 build + runtime DLLs, ~770 MB download),
// vulkan; macOS arm64: metal (default; the same build also runs CPU-only with -ngl 0); Linux x64: cpu, vulkan.
// GPU backends are measured twice: all layers on the GPU (-ngl 99) and CPU only (-ngl 0). --n-cpu-moe n keeps the MoE
// experts of the first n layers in CPU memory on the GPU runs (llama.cpp -ncmoe; MoE models larger than the VRAM, e.g.
// Qwen4-35B-A3B on a 16 GB GPU).
// Output: results/kit-native-<label>-<date>.json (machine info + every llama-bench row).
import { spawn } from 'node:child_process';
import { createWriteStream, existsSync, mkdirSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { describeMachine } from './lib/machine.mjs';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const arg = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 && argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : d; };
const flag = (k) => argv.includes(`--${k}`);
const plat = `${process.platform}-${process.arch}`;
const defaults = { 'win32-x64': 'cpu', 'darwin-arm64': 'metal', 'linux-x64': 'cpu', 'darwin-x64': 'cpu' };
const build = arg('build', 'b13041');
const backend = arg('backend', defaults[plat] ?? 'cpu');
const model = join(root, arg('model', 'models/Qwen3-0.6B-Q8_0.gguf'));
const quick = flag('quick');
const reps = Number(arg('reps', quick ? 1 : 3));
const threads = arg('threads', '1,4,8,auto').split(',').map((s) => (s === 'auto' ? 'auto' : Number(s)));
const dir = join(root, arg('dir', `tools/llama.cpp-${build}-${backend}`));
const ncmoe = arg('n-cpu-moe', null), moeArgs = ncmoe ? ['-ncmoe', String(Number(ncmoe))] : [];

const ASSETS = {
  'win32-x64': { cpu: ['bin-win-cpu-x64.zip'], cuda: ['bin-win-cuda-12.4-x64.zip', 'cudart:cudart-llama-bin-win-cuda-12.4-x64.zip'], vulkan: ['bin-win-vulkan-x64.zip'] },
  'darwin-arm64': { metal: ['bin-macos-arm64.tar.gz'], cpu: ['bin-macos-arm64.tar.gz'] },
  'darwin-x64': { cpu: ['bin-macos-x64.tar.gz'] },
  'linux-x64': { cpu: ['bin-ubuntu-x64.tar.gz'], vulkan: ['bin-ubuntu-vulkan-x64.tar.gz'] },
};
const assets = ASSETS[plat]?.[backend];
if (!assets) { console.error(`no prebuilt llama.cpp for ${plat} / ${backend} (known: ${JSON.stringify(Object.keys(ASSETS[plat] ?? {}))})`); process.exit(1); }
if (!existsSync(model)) { console.error(`model not found: ${model} (see models/README.txt)`); process.exit(1); }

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
console.log(`llama.cpp ${version} (${backend}) in ${binDir}`);

// 2. benchmarks
const out = { kind: 'llm-wasm-bench-kit-native', version: 1, date: new Date().toISOString(), label: arg('label', null), machine: describeMachine(), llamacpp: { build, backend, version, nCpuMoe: ncmoe ? Number(ncmoe) : null }, model: basename(model), rows: [], batched: [], logs: [] };
const gpu = backend !== 'cpu';
const lb = async (name, args) => {
  console.log(`llama-bench ${name}: ${args.join(' ')}`);
  const r = await run(bench, ['-m', model, '-o', 'json', '-r', String(reps), ...args], { env, cwd: binDir });
  out.logs.push({ name, backendLine: /loaded \w+ backend from .*/g.exec(r.stderr)?.[0] ?? null, stderrTail: r.stderr.slice(-600) });
  try {
    const rows = JSON.parse(r.stdout.slice(r.stdout.indexOf('[')));
    for (const x of rows) {
      out.rows.push({ suite: name, ngl: x.n_gpu_layers, threads: x.n_threads, nPrompt: x.n_prompt, nGen: x.n_gen, depth: x.n_depth ?? 0, tokS: x.avg_ts, samples: x.samples_ts, backends: x.backends, gpu: x.gpu_info, cpu: x.cpu_info });
      console.log(`  ${x.n_prompt ? `pp${x.n_prompt}` : `tg${x.n_gen}`}${x.n_depth ? ` @ d${x.n_depth}` : ''} ngl=${x.n_gpu_layers} t=${x.n_threads}: ${x.avg_ts.toFixed(1)} tok/s`);
    }
  } catch (e) { console.error(`  failed: ${e.message}\n${r.stderr.slice(-800)}`); }
};
for (const t of threads) await lb(`cpu t=${t}`, ['-ngl', '0', '-p', '128', '-n', '128', ...(t === 'auto' ? [] : ['-t', String(t)])]);
await lb('cpu prefill sweep', ['-ngl', '0', '-p', '32,128,512,2048', '-n', '0']);
if (!quick) await lb('cpu depth', ['-ngl', '0', '-p', '0', '-n', '32', '-d', '2048,8192,16384']);
if (gpu) {
  await lb('gpu', ['-ngl', '99', ...moeArgs, '-p', '32,128,512,2048', '-n', '128']);
  if (!quick) await lb('gpu depth', ['-ngl', '99', ...moeArgs, '-p', '0', '-n', '32', '-d', '2048,8192,16384']);
}
if (bbench && !quick) {
  for (const ngl of gpu ? [0, 99] : [0]) {
    console.log(`llama-batched-bench ngl=${ngl}`);
    const r = await run(bbench, ['-m', model, '-c', '8192', '-b', '2048', '-ub', '512', '-npp', '128', '-ntg', '128', '-npl', '1,2,4,8,16', '-ngl', String(ngl), ...(ngl ? moeArgs : []), '--output-format', 'jsonl'], { env, cwd: binDir });
    for (const l of r.stdout.split(/\r?\n/).filter((x) => x.startsWith('{'))) {
      const x = JSON.parse(l);
      out.batched.push({ ngl, sequences: x.pl, tgTokS: x.speed_tg, ppTokS: x.speed_pp });
      console.log(`  ${x.pl} sequences: decode ${x.speed_tg.toFixed(1)} tok/s total`);
    }
  }
}
mkdirSync(join(root, 'results'), { recursive: true });
const name = `kit-native-${String(out.label || out.machine.hostname).replace(/[^\w.-]+/g, '_')}-${backend}-${out.date.replace(/[:.]/g, '-')}.json`;
writeFileSync(join(root, 'results', name), JSON.stringify(out, null, 1));
console.log(`wrote results/${name}`);
