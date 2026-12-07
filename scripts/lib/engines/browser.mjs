// Browser engines (llm.wasm, wllama): one fresh headless Chromium per measured run, driven
// through the identical page API in web/compare-common.js (web/compare-<engine>.html).
//
// Memory: the Chromium process tree under this Node process is watched by scripts/lib/procmon.mjs;
// `rendererPeakWs` is the exact PeakWorkingSet64 of the renderer (it holds the wasm memory and the
// workers), `totalPeakWs` the sampled max of the summed working sets of all Chromium processes.
import { chromium } from 'playwright';
import { createRequire } from 'node:module';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { root, CHROMIUM_ARGS, fileInfo, sumFiles, jsGraph } from '../common.mjs';
import { startMonitor, totals } from '../procmon.mjs';

/** channel 'chromium' = full Chromium in new headless mode (has measureUserAgentSpecificMemory; the
 *  default headless shell does not). */
export async function launchBrowser({ headed = false, userDataDir = null, extraArgs = [] } = {}) {
  const opts = { channel: 'chromium', headless: !headed, args: [...CHROMIUM_ARGS, ...extraArgs] };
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

export const ENGINE_PAGES = { llmwasm: 'compare-llmwasm', wllama: 'compare-wllama' };

const ENGINES = {
  llmwasm: {
    page: 'compare-llmwasm', label: 'llm.wasm',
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
  wllama: {
    page: 'compare-wllama', label: 'wllama',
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
    name, label: E.label, kind: 'browser',
    async probe() {
      try { return { available: true, version: E.version() }; } catch (e) { return { available: false, reason: e.message }; }
    },
    sizes: E.sizes,

    /** Fresh browser: load from a local File (input[type=file]; no network/OPFS), warm-up, one measured run. */
    async bench({ model, threads, prompt, gen, ctx }) {
      const b = await launchBrowser({ headed });
      let mon = null;
      try {
        const page = await openHarness(b.context, origin, E.page, (s) => onLog(`[${name}] ${s}`));
        mon = await browserMonitor();
        const base = await mon.sample();
        await page.setInputFiles('#file', model);
        const load = await page.evaluate((o) => window.benchLoad(o), { source: 'file', threads, ctx });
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
          threadsUsed: info?.threads ?? threads, prefillThreadsUsed: info?.prefillThreads ?? info?.threads ?? threads,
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
