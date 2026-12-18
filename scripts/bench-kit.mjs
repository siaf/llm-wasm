// One-command benchmark run from a repo checkout, for independent measurements (docs/independent-benchmarks.md):
// build -> check that the browser gets a hardware WebGPU adapter -> download the profile's models -> native llama.cpp
// (scripts/native-bench.mjs) -> llm.wasm and wllama in the installed Chrome (web/bench-kit.html, driven by Playwright)
// -> optional fidelity check against llama.cpp (scripts/eval-kl.mjs) -> report + one archive to send back.
//
//   npm run bench:kit -- --label my-pc [--machine minimal|4090|m4|strix-halo] [--backend cpu|vulkan|cuda|cuda13|metal]
//     [--fidelity] [--channel chrome|msedge] [--headed] [--budget auto|none|GB] [--models id,id] [--quick] [--models-dir dir]
//     [--skip-native] [--skip-browser] [--no-webgpu] [--gpu-only] [--n-cpu-moe 0] [--chrome-arg=--flag ...] [--dry-run]
//
// --gpu-only measures llm.wasm's WebGPU engine and llama.cpp on the GPU (rented machines with a few shared CPU cores).
// Before each part the script waits up to 90 s for the CPU to be idle (< 10 % busy); a busy machine is reported and recorded.
// The browser runs headless (works over SSH) with a fresh profile under results/scratch/, deleted afterwards. A browser
// run that stopped resumes when the same command is started again. Nothing is uploaded: the archive stays in results/.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { join, resolve } from 'node:path';
import { root, parseArgs, today, waitForIdle, WEBGPU_ARGS } from './lib/common.mjs';
import { scrubbedJson } from './lib/scrub.mjs';
import { MODELS, PROFILES } from '../web/bench-kit-profiles.js';

const a = parseArgs();
const profile = a.machine ?? 'minimal';
const stop = (m) => { console.error(m); process.exit(1); };
if (!PROFILES[profile]) stop(`unknown --machine ${profile} (${Object.keys(PROFILES).join(', ')})`);
if (typeof a.label !== 'string' || !/^[\w-]{1,40}$/.test(a.label)) stop('--label <name> is required: letters, digits, - and _ (it names the machine in the results, e.g. --label strix-halo-evo-x2)');
const label = a.label;
// the Vulkan build covers CPU and GPU on every vendor; the minimal profile's own default is the CPU-only build
const backend = a.backend ?? (profile === 'minimal' && process.platform !== 'darwin' ? 'vulkan' : PROFILES[profile].native?.backend?.[process.platform] ?? (process.platform === 'darwin' ? 'metal' : 'vulkan'));
const channel = a.channel ?? 'chrome';
const modelsDir = resolve(root, a['models-dir'] ?? process.env.LLM_WASM_MODELS ?? 'models');
const only = a.models ? String(a.models).split(',') : null;
for (const id of only ?? []) if (!PROFILES[profile].models.some((m) => m.model === id)) stop(`--models: ${id} is not in profile ${profile} (${PROFILES[profile].models.map((m) => m.model).join(', ')})`);
const chromeArgs = [...WEBGPU_ARGS, ...process.argv.filter((x) => x.startsWith('--chrome-arg=')).map((x) => x.slice('--chrome-arg='.length))];
const results = join(root, 'results'), scratch = join(results, 'scratch', `kit-${label}`);
const downloads = only ? only.flatMap((id) => [id, ...(MODELS[id].mmproj && PROFILES[profile].downloads.includes(MODELS[id].mmproj) ? [MODELS[id].mmproj] : [])]) : null;

const failed = [];
const idle = {};
/** llama.cpp and the wasm engine spin on every core: with other work running their numbers collapse (measured: 1000x). */
async function quiet(part) {
  const r = await waitForIdle();
  idle[part] = { busy: Number(r.busy.toFixed(3)), quiet: r.quiet };
  if (!r.quiet) console.log(`WARNING: the CPU is ${Math.round(r.busy * 100)} % busy with other work; close other programs and run again for usable numbers`);
}
/** Run a script of this repo with its output shown; a failure is reported at the end. */
const step = (name, args, { fatal = false } = {}) => {
  console.log(`\n=== ${name}`);
  const r = spawnSync(process.execPath, args, { cwd: root, stdio: 'inherit' });
  if (r.status === 0) return true;
  if (fatal) stop(`${name} failed (exit ${r.status})`);
  failed.push(name);
  return false;
};
const getModels = ['scripts/get-models.mjs', '--machine', profile, '--models-dir', modelsDir, ...(downloads ? ['--only', downloads.join(',')] : [])];

console.log(`profile ${profile}: ${PROFILES[profile].title}\nlabel ${label}, llama.cpp backend ${backend}, browser ${channel}${chromeArgs.length ? ` ${chromeArgs.join(' ')}` : ''}`);
if (a['dry-run']) { step('models (dry run)', [...getModels, '--dry-run'], { fatal: true }); process.exit(0); }

step('build', ['scripts/build.mjs'], { fatal: true });

// ---------------------------------------------------------------- browser + kit server
let server, context;
const closeAll = async () => { await context?.close().catch(() => {}); server?.kill(); rmSync(scratch, { recursive: true, force: true }); };
process.on('SIGINT', () => closeAll().finally(() => process.exit(130)));
async function openBrowser() {
  const port = await new Promise((r) => { const s = createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
  server = spawn(process.execPath, ['scripts/serve.mjs', String(port), '--models-dir', modelsDir], { cwd: root, stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((res, rej) => { server.stdout.on('data', (d) => { if (String(d).includes('http://')) res(); }); server.on('exit', (c) => rej(new Error(`server exited ${c}`))); });
  const { chromium } = await import('playwright');
  rmSync(scratch, { recursive: true, force: true });
  mkdirSync(scratch, { recursive: true });
  // a persistent profile on disk: OPFS gets the disk-based quota (an incognito-like context has a small one)
  context = await chromium.launchPersistentContext(join(scratch, 'profile'), { channel, headless: !a.headed, args: chromeArgs });
  return `http://localhost:${port}`;
}

if (!a['skip-browser']) {
  console.log('\n=== browser check');
  let adapter;
  try {
    const base = await openBrowser();
    const page = await context.newPage();
    await page.goto(`${base}/web/bench-kit.html?profile=${profile}`);
    adapter = await page.evaluate(async () => {
      const ad = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
      return ad ? { vendor: ad.info?.vendor, architecture: ad.info?.architecture, description: ad.info?.description, fallback: !!(ad.info?.isFallbackAdapter ?? ad.isFallbackAdapter), f16: ad.features.has('shader-f16') } : null;
    });
  } catch (e) { await closeAll(); stop(`could not start ${channel}: ${e.message}\n(install Google Chrome, or use --channel msedge)`); }
  await closeAll();
  const hw = adapter && !adapter.fallback && !/swiftshader/i.test(`${adapter.architecture} ${adapter.description}`);
  console.log(hw ? `WebGPU adapter: ${adapter.vendor} ${adapter.architecture} ${adapter.description ?? ''} (shader-f16: ${adapter.f16 ? 'yes' : 'no'})` : `no hardware WebGPU adapter (${adapter ? `software: ${adapter.vendor} ${adapter.architecture}` : 'none'})`);
  if (!hw && !a['no-webgpu']) stop('Stopping before the downloads: without a hardware adapter the WebGPU engine is not measured.\nSee "No WebGPU adapter" in docs/independent-benchmarks.md, or pass --no-webgpu to measure the CPU engines only.');
}

step('models', getModels, { fatal: true });

// ---------------------------------------------------------------- native llama.cpp
const t0 = Date.now();
const made = (re) => (existsSync(results) ? readdirSync(results) : []).filter((f) => re.test(f) && statSync(join(results, f)).mtimeMs >= t0);
if (!a['skip-native']) {
  await quiet('native');
  step(`native llama.cpp (${backend})`, ['scripts/native-bench.mjs', '--machine', profile, '--label', label, '--backend', backend, '--models-dir', modelsDir, ...(only ? ['--models', only.join(',')] : []), ...(a['n-cpu-moe'] ? ['--n-cpu-moe', a['n-cpu-moe']] : []), ...(a['gpu-only'] ? ['--gpu-only'] : []), ...(a.quick ? ['--quick'] : [])]);
}

// ---------------------------------------------------------------- browser engines
const files = new Set();
if (!a['skip-browser']) {
  console.log('\n=== browser engines');
  await quiet('browser');
  try {
    const base = await openBrowser();
    const page = await context.newPage();
    page.on('console', (m) => { if (m.text().startsWith('[kit] ')) console.log(m.text().slice(6)); });
    page.on('pageerror', (e) => console.log(`[page error] ${e.message}`));
    const q = new URLSearchParams({ profile, machine: label, label: `${label}-${channel}`, auto: '1' });
    if (a.budget) q.set('budget', a.budget);
    if (only) q.set('models', only.join(','));
    if (a['gpu-only']) q.set('engines', 'llmwasm-webgpu');
    if (a.quick) { q.set('runs', '1'); q.set('threads', 'auto'); q.set('regimes', '0'); q.set('vision', '0'); }
    await page.goto(`${base}/web/bench-kit.html?${q}`);
    const crash = new Promise((_, rej) => { page.on('crash', () => rej(new Error('the page crashed'))); context.on('close', () => rej(new Error('the browser closed'))); });
    await Promise.race([page.waitForFunction(() => window.kitDone === true, null, { timeout: 0, polling: 2000 }), crash]);
    const docs = await page.evaluate(() => window.kitResult.map((d) => ({ file: d.file, name: d.model.name, complete: d.complete, errors: [...Object.entries(d.engines).filter(([, v]) => v.error).map(([e, v]) => `${e}: ${v.error}`), ...d.runs.filter((r) => r.error).map((r) => `${r.engine}: ${r.error}`)] })));
    for (const d of docs) { if (d.file) files.add(d.file.replace(/^results\//, '')); for (const e of d.errors) failed.push(`${d.name} ${e}`); }
  } catch (e) { console.error(e.message); failed.push(`browser engines (${e.message}); start the same command again to resume`); }
  await closeAll();
}

// ---------------------------------------------------------------- fidelity (KL divergence vs llama.cpp on the same tokens)
if (a.fidelity) {
  const ids = a.fidelity === true ? ['qwen3-0.6b-q8_0'] : String(a.fidelity).split(',');
  for (const id of ids) {
    if (!MODELS[id]) { failed.push(`--fidelity: unknown model ${id}`); continue; }
    for (const be of a['no-webgpu'] ? ['wasm'] : a['gpu-only'] ? ['webgpu'] : ['wasm', 'webgpu']) {
      step(`fidelity: ${MODELS[id].name}, ${be}`, ['scripts/eval-kl.mjs', '--model', join(modelsDir, MODELS[id].files[0].local), '--backend', be, '--label', label, '--llama-dir', `tools/llama.cpp-b13041-${backend}`, ...(backend === 'cpu' ? ['--no-gpu-floor'] : []), ...(a.quick ? ['--chunks', '2'] : [])]);
    }
  }
}

// ---------------------------------------------------------------- report + archive
for (const f of made(new RegExp(`^(kit-native-${label}-${backend}-.*\\.json|eval-kl-.*-${label}-.*\\.(json|md))$`))) files.add(f);
const kit = [...files].filter((f) => /^kit-.*\.json$/.test(f));
if (kit.length && step('report', ['scripts/kit-report.mjs', ...kit.map((f) => join('results', f)), '--out', `results/kit-report-${label}.md`])) {
  for (const f of made(new RegExp(`^kit-report-${label}.*\\.(md|svg)$`))) files.add(f);
}
if (files.size) {
  const run = `kit-run-${label}.json`;
  writeFileSync(join(results, run), scrubbedJson({ kind: 'llm-wasm-bench-kit-run', date: new Date().toISOString(), label, profile, args: process.argv.slice(2), backend, channel, chromeArgs, idle, failed }));
  files.add(run);
  const out = `bench-${label}-${today()}.tgz`;
  const tar = spawnSync('tar', ['-czf', out, ...files], { cwd: results, stdio: 'inherit' });
  if (tar.status !== 0) failed.push('archive');
  else console.log(`\nresults: results/${out} (${files.size} files; nothing was uploaded)\nTo share them, open an issue with the "Benchmark results" form and attach that file: https://github.com/siaf/llm-wasm/issues/new/choose`);
}
const busy = Object.entries(idle).filter(([, v]) => !v.quiet);
if (busy.length) console.log(`\nWARNING: the machine was busy before: ${busy.map(([k, v]) => `${k} (${Math.round(v.busy * 100)} %)`).join(', ')}. Don't use these numbers.`);
if (failed.length) { console.error(`\nnot everything ran:\n${[...new Set(failed)].map((f) => `  - ${f}`).join('\n')}`); process.exitCode = 1; }
