// Browser engines (llm.wasm, llm.wasm WebGPU, wllama): one fresh headless Chromium per measured run,
// driven through the identical page API in web/compare-common.js (web/compare-<engine>.html).
// The CPU engines run in Playwright's bundled Chromium; 'llmwasm-webgpu' needs a real GPU adapter, which
// the bundled build lacks, so it runs in the installed Chrome (channel 'chrome', or LLM_WASM_GPU_CHANNEL,
// e.g. msedge) with the same flags.
//
// Memory: the Chromium process tree under this Node process is watched by scripts/lib/procmon.mjs;
// `rendererPeakWs` is the exact PeakWorkingSet64 of the renderer (it holds the wasm memory and the
// workers), `totalPeakWs` the sampled max of the summed working sets of all Chromium processes.
import { chromium } from 'playwright';
import { createRequire } from 'node:module';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { root, CHROMIUM_ARGS, fileInfo, sumFiles, jsGraph, modelParts } from '../common.mjs';
import { startMonitor, totals } from '../procmon.mjs';

/** channel 'chromium' = full Chromium in new headless mode (has measureUserAgentSpecificMemory; the
 *  default headless shell does not). */
export async function launchBrowser({ headed = false, userDataDir = null, extraArgs = [], channel = 'chromium' } = {}) {
  const opts = { channel, headless: !headed, args: [...CHROMIUM_ARGS, ...extraArgs] };
  if (userDataDir) {
    const context = await chromium.launchPersistentContext(userDataDir, opts);
    return { context, version: context.browser()?.version() ?? null, close: () => context.close() };
  }
  const browser = await chromium.launch(opts);
  const context = await browser.newContext();
  return { context, version: browser.version(), close: () => browser.close() };
}

export async function openHarness(context, origin, pageName, onLog = () => {}) {
  const page = context.pages()[0] ?? await context.newPage();
  page.on('console', (m) => { const t = m.text(); if (t.startsWith('[cmp]')) onLog(t.slice(6)); else if (m.type() === 'error') onLog('console error: ' + t.slice(0, 300)); });
  page.on('pageerror', (e) => onLog('page error: ' + e.message));
  await page.goto(`${origin}/web/${pageName}.html`);
  await page.waitForFunction(() => window.benchReady === true, null, { timeout: 60000 });
  if (!(await page.evaluate(() => crossOriginIsolated))) throw new Error(`${pageName} is not cross-origin isolated`);
  return page;
}

export const browserMonitor = () => startMonitor({ root: process.pid, intervalMs: 200, treeMs: 3000, maxTreeRefreshes: 4 });
export const rendererOf = (snap) => totals(snap, ['renderer']);

const wllamaDir = () => {
  const req = createRequire(import.meta.url);
  return join(req.resolve('@wllama/wllama/package.json'), '..');
};

export const ENGINE_PAGES = { llmwasm: 'compare-llmwasm', 'llmwasm-webgpu': 'compare-llmwasm', wllama: 'compare-wllama' };
export const GPU_CHANNEL = process.env.LLM_WASM_GPU_CHANNEL || 'chrome';

const llmwasmVersion = () => {
  let sha = '';
  try { sha = execFileSync('git', ['-C', root, 'rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim(); } catch { /* not a git checkout */ }
  return `llm.wasm ${JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')).version}${sha ? ` (${sha})` : ''}`;
};

const ENGINES = {
  llmwasm: {
    page: 'compare-llmwasm', label: 'llm.wasm', load: { backend: 'wasm' },
    version: () => {
      let sha = '';
      try { sha = execFileSync('git', ['-C', root, 'rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim(); } catch { /* not a git checkout */ }
      return `llm.wasm ${JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')).version}${sha ? ` (${sha})` : ''}`;
    },
    sizes: () => {
      const js = jsGraph([join(root, 'src', 'js', 'engine.js'), join(root, 'src', 'js', 'worker.js'), join(root, 'src', 'js', 'model-cache.js')]);
      const files = [fileInfo(join(root, 'dist', 'llm-qwen3-q8.wasm')), ...js.map(fileInfo)];
      return { ...sumFiles(files), note: 'dist/llm-qwen3-q8.wasm (the per-model module Chromium loads for a Q8_0 file; Q4_K_M files load llm-qwen3-q4km.wasm) + the engine JS module graph (unminified); fallback builds (-simd, -scalar, -st, all-quants llm.wasm) are fetched only when needed' };
    },
  },
  'llmwasm-webgpu': {
    page: 'compare-llmwasm', label: 'llm.wasm (WebGPU)', load: { backend: 'webgpu' }, channel: GPU_CHANNEL,
    version: () => `llm.wasm WebGPU backend (${llmwasmVersion().replace(/^llm\.wasm /, '')}), browser channel ${GPU_CHANNEL}`,
    sizes: () => {
      const js = jsGraph([join(root, 'src', 'js', 'engine.js'), join(root, 'src', 'js', 'webgpu.js'), join(root, 'src', 'js', 'model-cache.js')]);
      return { ...sumFiles(js.map(fileInfo)), note: 'the engine JS module graph incl. src/js/webgpu.js + webgpu-kernels.js (WGSL generated at load; unminified); no wasm is loaded on the GPU path' };
    },
  },
  wllama: {
    page: 'compare-wllama', label: 'wllama', load: {},
    version: () => {
      const d = wllamaDir();
      const v = JSON.parse(readFileSync(join(d, 'package.json'), 'utf8')).version;
      const lib = /LIBLLAMA_VERSION = "([^"]+)"/.exec(readFileSync(join(d, 'esm', 'index.js'), 'utf8'))?.[1];
      return `@wllama/wllama ${v} (llama.cpp ${lib})`;
    },
    sizes: () => {
      const d = wllamaDir();
      const files = [fileInfo(join(d, 'esm', 'wasm', 'wllama.wasm')), fileInfo(join(d, 'esm', 'index.min.js'))];
      return { ...sumFiles(files), note: 'esm/wasm/wllama.wasm (one build for single + multi-thread; the worker JS is embedded in it) + esm/index.min.js' };
    },
  },
};

export function createBrowserEngine(name, { origin, headed = false, onLog = () => {} }) {
  const E = ENGINES[name];
  if (!E) throw new Error(`unknown browser engine ${name}`);
  return {
    name, label: E.label, kind: 'browser', gpu: E.load?.backend === 'webgpu',
    async probe() {
      let version;
      try { version = E.version(); } catch (e) { return { available: false, reason: e.message }; }
      if (!E.channel) return { available: true, version };
      // GPU engine: the channel's browser must exist and expose a hardware adapter
      let b;
      try {
        b = await launchBrowser({ headed, channel: E.channel });
        const page = await openHarness(b.context, origin, E.page);
        const ad = await page.evaluate(async () => { const x = await navigator.gpu?.requestAdapter(); return x ? { vendor: x.info.vendor, architecture: x.info.architecture, description: x.info.description, fallback: !!x.info.isFallbackAdapter } : null; });
        if (!ad || ad.fallback) return { available: false, reason: `no hardware WebGPU adapter in ${E.channel} (${JSON.stringify(ad)})` };
        return { available: true, version: `${version}, ${b.version}`, adapter: ad };
      } catch (e) { return { available: false, reason: `browser channel ${E.channel}: ${e.message.split('\n')[0]}` }; } finally { await b?.close(); }
    },
    sizes: E.sizes,

    /** Fresh browser: load from a local File (input[type=file]; no network/OPFS), warm-up, one measured run. */
    async bench({ model, threads, prompt, gen, ctx }) {
      const b = await launchBrowser({ headed, channel: E.channel ?? 'chromium' });
      let mon = null;
      try {
        const page = await openHarness(b.context, origin, E.page, (s) => onLog(`[${name}] ${s}`));
        mon = await browserMonitor();
        const base = await mon.sample();
        await page.setInputFiles('#file', modelParts(model));
        const load = await page.evaluate((o) => window.benchLoad(o), { source: 'file', threads, ctx, ...E.load });
        const afterLoad = await mon.sample();
        const run = await page.evaluate((o) => window.benchRun(o), { prompt, maxTokens: gen, warmupTokens: 8 });
        const afterGen = await mon.sample();
        const heap = await page.evaluate(() => window.benchMemory({ ua: false }));
        const info = await page.evaluate(() => window.benchInfo());
        await page.evaluate(() => window.benchUnload());
        const s = await mon.stop();
        mon = null;
        const renderer = s.byProcess.filter((p) => p.type === 'renderer').sort((x, y) => y.peakWs - x.peakWs)[0];
        return {
          engine: name, browser: b.version, loadMs: load.loadMs, info,
          ttftMs: run.ttftMs, prefillTokS: run.prefillTokS, decodeTokS: run.decodeTokS, decodeTokSWall: run.decodeTokSWall,
          promptTokens: run.promptTokens, cachedTokens: run.cachedTokens, genTokens: run.genTokens,
          threadsUsed: info?.backend === 'webgpu' ? 'gpu' : info?.threads ?? threads, prefillThreadsUsed: info?.backend === 'webgpu' ? 'gpu' : info?.prefillThreads ?? info?.threads ?? threads,
          ids: run.ids, idsSource: run.ids?.length ? 'exact' : 'retokenized', text: run.text,
          memory: {
            rendererPeakWs: renderer?.peakWs ?? null, rendererPeakPriv: renderer?.peakPriv ?? null,
            totalPeakWs: s.peakWsSum, totalPeakPriv: s.peakPrivSum,
            baseline: { total: base?.total ?? null, renderer: rendererOf(base) },
            afterLoad: { total: afterLoad?.total ?? null, renderer: rendererOf(afterLoad) },
            afterGen: { total: afterGen?.total ?? null, renderer: rendererOf(afterGen) },
            jsHeap: heap.usedJSHeap, samples: s.samples,
          },
        };
      } finally {
        await mon?.stop();
        await b.close();
      }
    },
  };
}
