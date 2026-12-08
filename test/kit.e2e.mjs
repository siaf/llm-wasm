// End-to-end check of the benchmark kit zip (npm run pack:bench) on this machine: unzip it, dry-run the model
// download, serve the kit with the repo's models (--models-dir, no copy), run web/bench-kit.html headless in the
// installed Chrome (real GPU) for a profile — first a crash / resume check (the page is reloaded in the middle of a
// step, then resumed), then the whole profile — run native-bench with a local llama.cpp build for one model, and merge
// everything with kit-report.
//
//   node test/kit.e2e.mjs [--zip results/llm-wasm-bench-*.zip] [--profile minimal] [--quick] [--channel chrome|msedge]
//     [--native-dir tools/llama.cpp-b13041-vulkan --native-backend vulkan] [--skip-native] [--skip-resume] [--headed]
import { spawn, spawnSync } from 'node:child_process';
import { createServer } from 'node:net';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : d; };
const flag = (k) => args.includes(`--${k}`);
const zips = readdirSync(join(root, 'results')).filter((f) => /^llm-wasm-bench-.*\.zip$/.test(f)).map((f) => join(root, 'results', f)).sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs);
const zip = resolve(opt('zip', zips[0] ?? ''));
const profile = opt('profile', 'minimal');
const modelsDir = resolve(root, opt('models-dir', 'models'));
const channel = opt('channel', 'chrome');
const nativeDir = resolve(root, opt('native-dir', 'tools/llama.cpp-b13041-vulkan'));
const nativeBackend = opt('native-backend', 'vulkan');
const out = join(root, 'results', 'scratch', 'kit-e2e');
const fail = (m) => { console.error(`FAIL: ${m}`); process.exitCode = 1; };
const ok = (c, m) => { if (c) console.log(`ok: ${m}`); else fail(m); };

// 1. unzip
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
console.log(`unzipping ${zip}`);
const tx = spawnSync('tar', ['-xf', zip, '-C', out], { encoding: 'utf8' });
if (tx.status !== 0) throw new Error(`tar: ${tx.stderr}`);
const kit = join(out, readdirSync(out)[0]);
for (const f of ['RUNS.md', 'package.json', 'start-bench.cmd', 'start-bench.sh', 'scripts/get-models.mjs', 'scripts/native-bench.mjs', 'scripts/kit-report.mjs', 'scripts/serve.mjs',
  'web/bench-kit.html', 'web/bench-kit.js', 'web/bench-kit-profiles.js', 'bench/kit-reference.json', 'dist/llm-qwen4exp-q4x.wasm', 'dist/wmem.wasm', 'dist/llm-qwen35-q8.wasm', 'dist/vision.wasm',
  'src/js/webgpu-offload.js', 'node_modules/@wllama/wllama/esm/wasm/wllama.wasm']) ok(existsSync(join(kit, f)), `zip contains ${f}`);
ok(!readdirSync(join(kit, 'models')).some((f) => f.endsWith('.gguf')), 'zip contains no models');
const node = (a, o = {}) => spawnSync(process.execPath, a, { cwd: kit, encoding: 'utf8', ...o });

// 2. model download plan
const dry = node(['scripts/get-models.mjs', '--machine', profile, '--dry-run', '--models-dir', modelsDir]);
console.log(dry.stdout);
ok(dry.status === 0 && /total .* GB/.test(dry.stdout), 'get-models --dry-run prints the plan and the total');
const dry4090 = node(['scripts/get-models.mjs', '--machine', '4090', '--dry-run', '--models-dir', join(out, 'empty-models')]);
ok(/total 46\.45 GB in 9 files/.test(dry4090.stdout), 'get-models --machine 4090: 9 files, 46.45 GB');
const curl = node(['scripts/get-models.mjs', '--machine', '4090', '--curl', '--models-dir', join(out, 'empty-models')]);
ok(/unsloth\/Qwen4-35B-A3B-GGUF\/resolve\/main\/UD-Q4_K_M\/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002\.gguf/.test(curl.stdout), 'get-models --curl prints the Qwen4 shard URLs');
const verify = node(['scripts/get-models.mjs', '--machine', profile, '--verify', '--models-dir', modelsDir]);
ok(verify.status === 0, `get-models --verify: the ${profile} files in ${modelsDir} are complete GGUF files`);

// 3. server
const port = await new Promise((r) => { const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => r(p)); }); });
const server = spawn(process.execPath, ['scripts/serve.mjs', String(port), '--models-dir', modelsDir], { cwd: kit, stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((res, rej) => { server.stdout.on('data', (d) => { if (String(d).includes('http://')) res(); }); server.on('exit', (c) => rej(new Error(`server exited ${c}`))); });
const base = `http://localhost:${port}`;
const br = await fetch(`${base}/dist/llm.wasm`, { headers: { 'Accept-Encoding': 'br' } });
ok(br.headers.get('content-encoding') === 'br', 'kit server sends brotli wasm');
const list = await (await fetch(`${base}/api/models`)).json();
ok(list.models.some((m) => m.name === 'Qwen3-0.6B-Q8_0.gguf'), `/api/models lists ${modelsDir}`);
ok((await fetch(`${base}/models/Qwen3-0.6B-Q8_0.gguf`, { headers: { Range: 'bytes=0-3' } })).status === 206, '/models/ served from --models-dir with Range');
ok((await fetch(`${base}/models/..%2Fpackage.json`)).status !== 200, '/models/ does not escape the models dir');

// a persistent profile, like a real browser: OPFS gets the disk-based quota (an incognito-like context has a small one)
const browser = await chromium.launchPersistentContext(join(out, 'chrome-profile'), { channel, headless: !flag('headed') });
const results = () => readdirSync(join(kit, 'results')).filter((f) => f.startsWith('kit-'));
async function openKit(query) {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log(`[page error] ${e.message}`));
  page.on('console', (m) => { if (m.text().startsWith('[kit] ')) console.log(m.text()); });
  await page.goto(`${base}/web/bench-kit.html?${query}`);
  return page;
}
try {
  // 4a. crash / resume: reload while a step runs, then resume; the engine that was running is skipped and recorded
  if (!flag('skip-resume')) {
    const q = 'profile=minimal&models=qwen3-0.6b-q8_0&runs=2&threads=auto&regimes=0&machine=this-pc&label=e2e-resume';
    let page = await openKit(`${q}&auto=1`);
    let doc = null;
    for (let i = 0; i < 600; i++) {
      await page.waitForTimeout(500);
      const r = (await (await fetch(`${base}/api/bench-results?label=e2e-resume`)).json()).results;
      doc = r[0];
      if (doc?.inProgress?.key?.startsWith('run:1')) break;
    }
    ok(doc?.inProgress, `a step is running (${doc?.inProgress?.key}): reloading the page`);
    const crashed = doc.inProgress.engine;
    await page.close();
    page = await openKit(`${q}&auto=1`);
    await page.waitForFunction(() => window.kitDone === true, null, { timeout: 30 * 60e3 });
    const r = (await (await fetch(`${base}/api/bench-results?label=e2e-resume`)).json()).results;
    ok(r.length === 1 && r[0].complete, 'resumed into the same result file, complete');
    ok(r[0].crashed.includes(crashed) && /crashed or was reloaded/.test(r[0].engines[crashed].error), `${crashed} recorded as crashed and skipped`);
    ok(r[0].summary.some((s) => s.engine !== crashed && s.n === 2), 'the other engines have both runs');
    await page.close();
    // a second start resumes nothing (all saved)
    page = await openKit(`${q}&auto=1`);
    await page.waitForFunction(() => window.kitDone === true, null, { timeout: 60e3 });
    ok(/already done/.test(await page.textContent('#log')), 'a finished model is skipped on resume');
    await page.close();
  }

  // 4b. the whole profile
  const t0 = Date.now();
  const extra = flag('quick') ? '&runs=1&threads=1,auto' : '';
  const page = await openKit(`profile=${profile}&label=e2e-${profile}&machine=this-pc${extra}&auto=1`);
  const budget = await page.$eval('#budget', (e) => e.value);
  ok(budget === 'auto', `profile ${profile}: GPU budget preset ${budget}`);
  await page.waitForFunction(() => window.kitDone === true, null, { timeout: 3 * 3600e3, polling: 2000 });
  const docs = await page.evaluate(() => window.kitResult);
  console.log(`profile ${profile} done in ${((Date.now() - t0) / 60e3).toFixed(1)} min`);
  for (const d of docs) {
    ok(d.complete, `${d.model.name}: complete (${d.file})`);
    for (const e of d.cfg.engines) ok(d.summary.some((s) => s.engine === e) || d.engines[e]?.skipped, `${d.model.name}: ${e} measured${d.engines[e]?.skipped ? ` (skipped: ${d.engines[e].skipped})` : ''}`);
    if (d.cfg.vision) ok(d.vision.length && d.vision.every((v) => !v.error && v.tokens === 576), `${d.model.name}: vision on ${d.vision.map((v) => v.engine).join(', ')} (576 image tokens)`);
    ok(d.browser.webgpu && !d.browser.webgpu.isFallbackAdapter, `WebGPU adapter: ${d.browser.webgpu?.vendor} ${d.browser.webgpu?.architecture}`);
  }
  ok(docs.length === 2, `${docs.length} model result files`);
  await page.screenshot({ path: join(out, 'bench-kit.png'), fullPage: true });
} finally {
  await browser.close();
  server.kill();
}

// 5. native llama.cpp (local build, one model)
if (!flag('skip-native')) {
  const n = node(['scripts/native-bench.mjs', '--machine', profile, '--label', 'this-pc', '--models', 'qwen3-0.6b-q8_0', '--models-dir', modelsDir, '--dir', nativeDir, '--backend', nativeBackend, '--quick'], { stdio: ['ignore', 'inherit', 'inherit'] });
  ok(n.status === 0, `native-bench (${nativeBackend}, ${nativeDir})`);
  ok(results().some((f) => f.startsWith('kit-native-this-pc-')), 'results/kit-native-this-pc-*.json written');
}

// 6. report
const rep = node(['scripts/kit-report.mjs']);
ok(rep.status === 0, 'kit-report runs');
const md = readFileSync(join(kit, 'results', 'kit-report.md'), 'utf8');
ok(/## Decode \/ prefill tok\/s per model/.test(md) && /### Qwen3-0\.6B Q8_0/.test(md) && /### Qwen3\.5-0\.8B Q8_0/.test(md), 'report has the model sections');
ok(/here: Ryzen|here: /.test(md), 'report has the reference column');
const svgs = readdirSync(join(kit, 'results')).filter((f) => f.endsWith('.svg'));
ok(svgs.length >= 2 && svgs.every((f) => readFileSync(join(kit, 'results', f), 'utf8').startsWith('<svg')), `${svgs.length} SVG charts`);
console.log(`\nkit folder: ${kit}\nreport: ${join(kit, 'results', 'kit-report.md')}`);
console.log(process.exitCode ? 'kit e2e: FAILED' : 'kit e2e: all checks passed');
