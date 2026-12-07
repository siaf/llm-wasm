// Portable benchmark kit, browser side (web/bench-kit.html). Runs llm.wasm (CPU / wasm backend),
// llm.wasm's WebGPU backend (engine 'llmwasm-webgpu', when the browser has a hardware adapter) and
// wllama in the current browser through the same page API as the Playwright harness (web/compare-*.html, one
// fresh same-origin iframe per measurement), then POSTs the results to the kit server
// (scripts/serve.mjs -> results/kit-browser-*.json) and offers them as a download.
//
// Query parameters: ?auto=1 (start immediately), runs, threads (e.g. 1,4,8,auto), gen, engines,
// model (URL), regimes=0 (skip prefill sweep / depth / kernel), depths (e.g. 2048,8192).

const $ = (id) => document.getElementById(id);
const q = new URLSearchParams(location.search);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const logEl = $('log');
const log = (s) => { logEl.textContent += s + '\n'; logEl.scrollTop = logEl.scrollHeight; console.log('[kit] ' + s); };
const median = (xs) => { const a = xs.filter((x) => Number.isFinite(x)).sort((x, y) => x - y); if (!a.length) return null; const m = a.length >> 1; return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2; };
const stat = (xs) => { const a = xs.filter((x) => Number.isFinite(x)); return a.length ? { median: median(a), min: Math.min(...a), max: Math.max(...a), n: a.length } : null; };
const PAGES = { llmwasm: '/web/compare-llmwasm.html', 'llmwasm-webgpu': '/web/compare-llmwasm.html?backend=webgpu', wllama: '/web/compare-wllama.html' };
// benchLoad options per engine: the CPU engine is pinned to the wasm backend even where WebGPU works
const LOAD = { llmwasm: { backend: 'wasm' }, 'llmwasm-webgpu': { backend: 'webgpu' }, wllama: {} };
const GPU_ENGINES = new Set(['llmwasm-webgpu']); // thread counts don't apply: measured once per run

async function browserInfo() {
  const info = {
    userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency, deviceMemoryGB: navigator.deviceMemory ?? null,
    crossOriginIsolated, platform: navigator.platform, uaData: null, webgpu: null,
  };
  try { info.uaData = await navigator.userAgentData?.getHighEntropyValues(['architecture', 'bitness', 'model', 'platformVersion', 'fullVersionList']); } catch { /* not Chromium */ }
  try {
    const ad = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (ad) {
      const i = ad.info ?? (await ad.requestAdapterInfo?.());
      info.webgpu = {
        vendor: i?.vendor, architecture: i?.architecture, device: i?.device, description: i?.description, isFallbackAdapter: !!i?.isFallbackAdapter,
        subgroupMinSize: i?.subgroupMinSize, subgroupMaxSize: i?.subgroupMaxSize, features: [...ad.features].sort(),
        wgslLanguageFeatures: [...(navigator.gpu.wgslLanguageFeatures ?? [])].sort(),
        limits: { maxBufferSize: ad.limits.maxBufferSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize, maxComputeWorkgroupStorageSize: ad.limits.maxComputeWorkgroupStorageSize },
      };
    }
  } catch { /* no WebGPU */ }
  return info;
}

/** A fresh same-origin iframe with an engine page; resolves to its window once benchReady. */
async function openEngine(engine) {
  const f = document.createElement('iframe');
  f.src = PAGES[engine];
  f.style.cssText = 'width:1px;height:1px;border:0;position:absolute;left:-9999px';
  document.body.appendChild(f);
  for (let i = 0; i < 600 && !f.contentWindow?.benchReady; i++) await sleep(100);
  if (!f.contentWindow?.benchReady) { f.remove(); throw new Error(`${engine} page did not load`); }
  if (!f.contentWindow.crossOriginIsolated) log(`warning: ${engine} frame is not cross-origin isolated (single thread only)`);
  return { w: f.contentWindow, close: async () => { try { await f.contentWindow.benchUnload(); } catch { /* */ } f.remove(); await sleep(500); } };
}

async function main() {
  $('start').disabled = true;
  const cfg = {
    engines: (q.get('engines') ?? $('engines').value).split(',').map((s) => s.trim()).filter((e) => PAGES[e]),
    threads: (q.get('threads') ?? $('threads').value).split(',').map((s) => (s.trim() === 'auto' ? 'auto' : Number(s))).filter((t) => t === 'auto' || (t >= 1 && t <= navigator.hardwareConcurrency)),
    runs: Number(q.get('runs') ?? $('runs').value),
    gen: Number(q.get('gen') ?? 128),
    model: q.get('model') ?? $('model').value,
    ctx: 4096,
    regimes: (q.get('regimes') ?? ($('regimes').checked ? '1' : '0')) !== '0',
    prefill: [32, 128, 512, 2048],
    depths: (q.get('depths') ?? '2048,8192').split(',').map(Number),
    label: q.get('label') ?? ($('label').value || null),
  };
  const prompt = await (await fetch('/bench/prompts/prompt-128.txt')).text();
  const longIds = (await (await fetch('/bench/prompts/long.ids')).text()).split(',').map(Number);
  const out = { kind: 'llm-wasm-bench-kit', version: 1, date: new Date().toISOString(), label: cfg.label, cfg, browser: await browserInfo(), machine: null, engines: {}, runs: [], regimes: [] };
  try { out.machine = await (await fetch('/api/machine')).json(); } catch { /* static hosting */ }
  try { out.build = await (await fetch('/version.json')).json(); } catch { /* repo checkout: no version.json */ }
  if (out.build && out.engines) out.llmwasmVersion = `llm.wasm ${out.build.version} (${out.build.sha})`;
  log(`browser: ${out.browser.userAgent}`);
  log(`machine: ${out.machine ? `${out.machine.cpu}, ${(out.machine.ramBytes / 2 ** 30).toFixed(0)} GB, ${out.machine.os}` : 'unknown (no /api/machine)'}`);
  log(`config: engines ${cfg.engines}, threads ${cfg.threads}, ${cfg.runs} runs, ${cfg.gen} tokens, model ${cfg.model}`);

  // 1. first visit: download into each engine's OPFS cache (not part of the timed runs)
  if (cfg.engines.includes('llmwasm-webgpu') && (!out.browser.webgpu || out.browser.webgpu.isFallbackAdapter)) {
    log('llmwasm-webgpu: skipped, no hardware WebGPU adapter in this browser');
    out.engines['llmwasm-webgpu'] = { error: 'no hardware WebGPU adapter' };
    cfg.engines = cfg.engines.filter((e) => e !== 'llmwasm-webgpu');
  }
  for (const e of cfg.engines) {
    try {
      const p = await openEngine(e);
      out.engines[e] = { version: e.startsWith('llmwasm') && out.llmwasmVersion ? out.llmwasmVersion : p.w.benchEngine.version };
      const l = await p.w.benchLoad({ source: cfg.model, threads: 'auto', ctx: 512, ...LOAD[e] });
      if (e === 'llmwasm-webgpu') out.engines[e].gpu = l.info?.gpu;
      out.engines[e].firstVisitMs = l.loadMs;
      log(`${e}: first load (download + OPFS) ${l.loadMs.toFixed(0)} ms`);
      await p.close();
    } catch (err) { out.engines[e] = { error: String(err) }; log(`${e}: ERROR ${err}`); }
  }
  const engines = cfg.engines.filter((e) => !out.engines[e]?.error);

  // 2. interleaved generation runs (load from OPFS -> warm-up -> one measured 128-token generation)
  const gpuThreads = cfg.threads.includes('auto') ? 'auto' : cfg.threads[0];
  for (let r = 0; r < cfg.runs; r++) {
    for (const t of cfg.threads) {
      for (const e of engines.map((_, i) => engines[(i + r) % engines.length]).filter((x) => !GPU_ENGINES.has(x) || t === gpuThreads)) {
        $('status').textContent = `run ${r + 1}/${cfg.runs}, ${e}, threads ${t}`;
        let p;
        try {
          p = await openEngine(e);
          const l = await p.w.benchLoad({ source: cfg.model, threads: t, ctx: cfg.ctx, ...LOAD[e] });
          const g = await p.w.benchRun({ prompt, maxTokens: cfg.gen, warmupTokens: 8 });
          const row = { engine: e, threads: t, run: r, loadMs: l.loadMs, info: l.info, ttftMs: g.ttftMs, prefillTokS: g.prefillTokS, decodeTokS: g.decodeTokS, decodeTokSWall: g.decodeTokSWall, promptTokens: g.promptTokens, genTokens: g.genTokens, text: g.text, ids: g.ids };
          out.runs.push(row);
          log(`run ${r + 1} ${e} t=${t}: prefill ${g.prefillTokS?.toFixed(0)} tok/s, decode ${g.decodeTokS?.toFixed(1)} tok/s, ttft ${g.ttftMs?.toFixed(0)} ms, load ${l.loadMs.toFixed(0)} ms`);
        } catch (err) { out.runs.push({ engine: e, threads: t, run: r, error: String(err) }); log(`run ${r + 1} ${e} t=${t}: ERROR ${err}`); }
        await p?.close();
      }
    }
  }

  // 3. regimes: prefill sweep, decode at depth, in-cache kernels (llm.wasm)
  if (cfg.regimes) {
    const t = Math.min(8, navigator.hardwareConcurrency);
    for (const e of engines) {
      $('status').textContent = `regimes: ${e}`;
      let p;
      const row = { engine: e, threads: t, prefill: [], depth: [], kernel: null };
      try {
        p = await openEngine(e);
        if (e === 'llmwasm') row.kernel = await p.w.benchKernel({ threads: [1, Math.min(4, t), t].filter((x, i, a) => a.indexOf(x) === i) });
        await p.w.benchLoad({ source: cfg.model, threads: t, ctx: Math.max(...cfg.depths, ...cfg.prefill) + 192, ...LOAD[e] });
        await p.w.benchPrefillIds({ ids: longIds.slice(0, 64) });
        for (const n of cfg.prefill) { const x = await p.w.benchPrefillIds({ ids: longIds.slice(0, n) }); row.prefill.push({ tokens: n, tokS: x.tokS }); }
        for (const d of cfg.depths) { const x = await p.w.benchDepthDecode({ ids: longIds.slice(0, d), steps: 32 }); row.depth.push({ depth: d, tokS: x.tokS }); }
        log(`regimes ${e} t=${t}: prefill ${row.prefill.map((x) => `${x.tokens}:${x.tokS.toFixed(0)}`).join(' ')} | depth ${row.depth.map((x) => `${x.depth}:${x.tokS.toFixed(1)}`).join(' ')}`);
      } catch (err) { row.error = String(err); log(`regimes ${e}: ERROR ${err}`); }
      out.regimes.push(row);
      await p?.close();
    }
  }

  // 4. summary + save
  out.summary = [];
  for (const e of engines) {
    for (const t of cfg.threads) {
      if (GPU_ENGINES.has(e) && t !== gpuThreads) continue;
      const rs = out.runs.filter((x) => x.engine === e && x.threads === t && !x.error);
      out.summary.push({ engine: e, threads: t, n: rs.length, decodeTokS: stat(rs.map((x) => x.decodeTokS)), prefillTokS: stat(rs.map((x) => x.prefillTokS)), ttftMs: stat(rs.map((x) => x.ttftMs)), loadMs: stat(rs.map((x) => x.loadMs)) });
    }
  }
  const f = (s, d = 0) => (s ? `${s.median.toFixed(d)} (${s.min.toFixed(d)}–${s.max.toFixed(d)})` : '–');
  log('\n| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load (OPFS) ms |\n|---|---|---:|---:|---:|---:|');
  for (const s of out.summary) log(`| ${s.engine} ${out.engines[s.engine].version} | ${s.threads} | ${f(s.decodeTokS, 1)} | ${f(s.prefillTokS)} | ${f(s.ttftMs)} | ${f(s.loadMs)} |`);
  const blob = new Blob([JSON.stringify(out, null, 1)], { type: 'application/json' });
  const a = $('download');
  a.href = URL.createObjectURL(blob);
  a.download = `kit-browser-${(cfg.label || out.machine?.hostname || 'machine').replace(/[^\w.-]+/g, '_')}-${out.date.slice(0, 10)}.json`;
  a.hidden = false;
  try {
    const r = await (await fetch('/api/bench-results', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(out) })).json();
    log(`saved on the server: ${r.file}`);
  } catch (err) { log(`could not POST the results (${err}); use the download link`); }
  $('status').textContent = 'done';
  window.kitResult = out;
  window.kitDone = true;
}

$('start').onclick = () => main().catch((e) => { log('ERROR ' + (e.stack || e)); $('status').textContent = 'error'; });
fetch('/api/models').then((r) => r.json()).then(({ models }) => {
  if (models?.length && !q.get('model')) {
    const pick = models.find((m) => /0\.6B-Q8_0/i.test(m.name)) ?? models[0];
    $('model').value = pick.url;
  }
}).catch(() => {});
if (!crossOriginIsolated) log('WARNING: this page is not cross-origin isolated: serve it with scripts/serve.mjs (COOP/COEP headers), or threads are unavailable');
if (q.get('auto') === '1') $('start').click();
