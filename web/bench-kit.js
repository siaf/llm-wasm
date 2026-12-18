// Portable benchmark kit, browser side (web/bench-kit.html). Runs the models of a machine profile
// (web/bench-kit-profiles.js: minimal / 4090 / m4 / strix-halo, or a custom model) one after the other on llm.wasm (CPU / wasm
// backend), llm.wasm's WebGPU backend (engine 'llmwasm-webgpu', when the browser has a hardware adapter) and wllama,
// through the same page API as the Playwright harness (web/compare-*.html, one fresh same-origin iframe per
// measurement). Every model's results go to the kit server after each step (POST /api/bench-results?id= ->
// results/kit-browser-<label>-<model>-<id>.json, complete: false until the model is done), so a crash or reload
// loses at most one step; with "resume" the page continues from the saved steps (an engine whose step was running
// when the page died is skipped for that model and recorded as crashed). Only results of the same build are resumed: a
// repo checkout also holds the committed results of other machines, under labels like m4-chrome.
//
// Query parameters: profile (minimal | 4090 | m4 | strix-halo | custom), auto=1 (start immediately), machine, label, budget
// (auto | none | GiB), resume=0, models (subset of model ids), runs, threads (e.g. 1,4,8,auto), gen, engines,
// regimes=0, vision=0, depths (e.g. 2048,8192); custom: model (URL), ctx.

import { MODELS, PROFILES, modelBytes, modelUrl } from './bench-kit-profiles.js';
import { estimateGpuMemory } from '../src/js/gpu-memory.js';
import { deleteCachedModel, storageInfo } from '../src/js/model-cache.js';

const $ = (id) => document.getElementById(id);
const q = new URLSearchParams(location.search);
const GiB = 2 ** 30;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const logEl = $('log');
const log = (s) => { logEl.textContent += s + '\n'; logEl.scrollTop = logEl.scrollHeight; console.log('[kit] ' + s); };
const median = (xs) => { const a = xs.filter((x) => Number.isFinite(x)).sort((x, y) => x - y); if (!a.length) return null; const m = a.length >> 1; return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2; };
const stat = (xs) => { const a = xs.filter((x) => Number.isFinite(x)); return a.length ? { median: median(a), min: Math.min(...a), max: Math.max(...a), n: a.length } : null; };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const fmtGB = (b) => (b == null ? '–' : `${(b / 1e9).toFixed(b < 1e10 ? 2 : 1)} GB`);
const fmtMin = (ms) => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;
const PAGES = { llmwasm: '/web/compare-llmwasm.html', 'llmwasm-webgpu': '/web/compare-llmwasm.html?backend=webgpu', wllama: '/web/compare-wllama.html' };
const GPU_ENGINES = new Set(['llmwasm-webgpu']); // thread counts don't apply: measured once per run
const OURS = new Set(['llmwasm', 'llmwasm-webgpu']);
const PREFILL = [32, 128, 512, 2048];

// ---------------------------------------------------------------- environment
const browserName = (ua = navigator.userAgent) => (/Edg\//.test(ua) ? 'Edge' : /OPR\//.test(ua) ? 'Opera' : /Firefox\//.test(ua) ? 'Firefox' : /Chrome\//.test(ua) ? 'Chrome' : /Version\/.*Safari/.test(ua) ? 'Safari' : 'browser');
// WebAssembly multi-memory (models > 4 GiB on the wasm engine): a module with two memories validates
const multiMemory = (() => { try { return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 5, 2, 0, 1, 0, 1])); } catch { return false; } })();

async function browserInfo() {
  const info = {
    userAgent: navigator.userAgent, browser: browserName(), hardwareConcurrency: navigator.hardwareConcurrency, deviceMemoryGB: navigator.deviceMemory ?? null,
    crossOriginIsolated, platform: navigator.platform, multiMemory, uaData: null, webgpu: null, gpuMemoryEstimate: null,
  };
  try { info.uaData = await navigator.userAgentData?.getHighEntropyValues(['architecture', 'bitness', 'model', 'platformVersion', 'fullVersionList']); } catch { /* not Chromium */ }
  try {
    const ad = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (ad) {
      const i = ad.info ?? (await ad.requestAdapterInfo?.());
      info.webgpu = {
        vendor: i?.vendor, architecture: i?.architecture, device: i?.device, description: i?.description, isFallbackAdapter: !!(i?.isFallbackAdapter ?? ad.isFallbackAdapter),
        subgroupMinSize: i?.subgroupMinSize, subgroupMaxSize: i?.subgroupMaxSize, features: [...ad.features].sort(),
        memoryHeaps: i?.memoryHeaps ? [...i.memoryHeaps].map((h) => ({ size: Number(h.size), properties: h.properties })) : null,
        wgslLanguageFeatures: [...(navigator.gpu.wgslLanguageFeatures ?? [])].sort(),
        limits: { maxBufferSize: ad.limits.maxBufferSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize, maxComputeWorkgroupStorageSize: ad.limits.maxComputeWorkgroupStorageSize },
      };
      info.gpuMemoryEstimate = estimateGpuMemory(info.webgpu);
    }
  } catch { /* no WebGPU */ }
  return info;
}

const env = { browser: null, machine: null, build: null, models: [] };

// ---------------------------------------------------------------- plan
const budgetSetting = () => q.get('budget') ?? $('budget').value;
/** createEngine's gpu.budgetBytes for the setting: 'auto' | Infinity | bytes */
const budgetBytes = (s = budgetSetting()) => (s === 'auto' ? 'auto' : s === 'none' ? Infinity : Number(s) * GiB);
const budgetText = (s = budgetSetting()) => (s === 'auto' ? `Auto (${env.browser?.gpuMemoryEstimate?.bytes ? `${(env.browser.gpuMemoryEstimate.bytes / GiB).toFixed(0)} GB, ${env.browser.gpuMemoryEstimate.source}` : 'no cap'})` : s === 'none' ? 'No limit' : `${s} GB`);
const profileBudget = (p) => { const b = PROFILES[p]?.gpuBudget; return b == null || b === 'auto' ? 'auto' : b === Infinity ? 'none' : String(Math.round(b / GiB)); };
const listParam = (k, d) => (q.get(k) ?? d).split(',').map((s) => s.trim()).filter(Boolean);
const parseThreads = (s) => s.map((x) => (x === 'auto' ? 'auto' : Number(x))).filter((t) => t === 'auto' || (t >= 1 && t <= navigator.hardwareConcurrency));

function present(files) {
  const byName = new Map(env.models.map((m) => [m.name, m]));
  const m = byName.get(files[0].local);
  return !!m && (files.length === 1 ? m.size === files[0].size : m.parts === files.length && m.size === files.reduce((a, f) => a + f.size, 0));
}

function buildPlan(profile) {
  let items;
  if (profile === 'custom') {
    const url = q.get('model') ?? $('model').value;
    const name = decodeURIComponent(url.split('/').pop() || 'model');
    const known = Object.entries(MODELS).find(([, m]) => m.files[0].local.split('/').pop() === name);
    items = [{
      model: known?.[0] ?? `custom-${name.replace(/\.gguf$/i, '').toLowerCase()}`, url, name, custom: !known,
      engines: listParam('engines', $('engines').value), threads: parseThreads(listParam('threads', $('threads').value)),
      runs: Number(q.get('runs') ?? $('runs').value), regimes: (q.get('regimes') ?? ($('regimes').checked ? '1' : '0')) !== '0',
      ctx: Number(q.get('ctx') ?? $('ctx').value), estMin: 15,
    }];
  } else {
    const only = q.get('models')?.split(',');
    items = PROFILES[profile].models.filter((x) => !only || only.includes(x.model)).map((x) => ({ ...x }));
  }
  const engOverride = q.get('engines') && profile !== 'custom' ? listParam('engines', '') : null;
  return items.map((x) => {
    const m = MODELS[x.model];
    const p = {
      ...x, name: x.name ?? m?.name, url: x.url ?? modelUrl(x.model), bytes: m ? modelBytes(x.model) : null, meta: m ?? null,
      engines: x.engines.filter((e) => PAGES[e] && (!engOverride || engOverride.includes(e))),
      threads: q.get('threads') && profile !== 'custom' ? parseThreads(listParam('threads', '')) : parseThreads(x.threads.map(String)),
      runs: q.get('runs') && profile !== 'custom' ? Number(q.get('runs')) : x.runs,
      regimes: !!x.regimes && q.get('regimes') !== '0', vision: !!x.vision && q.get('vision') !== '0' && !!m?.mmproj,
      ctx: x.ctx ?? m?.ctx ?? 4096, gen: Number(q.get('gen') ?? 128), present: m && !x.custom ? present(m.files) : true, skip: {},
    };
    if (p.vision) {
      const mp = MODELS[m.mmproj];
      p.mmprojUrl = modelUrl(m.mmproj);
      if (!present(mp.files)) { p.vision = false; p.visionSkip = `${mp.files[0].local} not in models/`; }
    }
    const ramGiB = env.machine?.ramBytes ? env.machine.ramBytes / GiB : null;
    for (const e of p.engines) {
      if (e === 'llmwasm-webgpu' && (!env.browser?.webgpu || env.browser.webgpu.isFallbackAdapter)) p.skip[e] = 'no hardware WebGPU adapter in this browser';
      else if (e === 'llmwasm' && m?.multiMemory && !multiMemory) p.skip[e] = 'needs WebAssembly multi-memory (model > 4 GiB), not in this browser';
      else if (e === 'wllama' && p.bytes > 3.5 * GiB) p.skip[e] = 'wllama: wasm32 4 GiB limit';
      else if (m?.minRamGiB?.[e] && ramGiB && ramGiB < m.minRamGiB[e]) p.skip[e] = `needs >= ${m.minRamGiB[e]} GB of RAM (this machine: ${ramGiB.toFixed(0)} GB)`;
    }
    return p;
  });
}

function renderPlan(plan) {
  const totalMin = plan.filter((p) => p.present).reduce((a, p) => a + p.estMin, 0);
  const rows = plan.map((p, i) => {
    const eng = p.engines.map((e) => (p.skip[e] ? `<s title="${esc(p.skip[e])}">${e}</s>` : e)).join(', ');
    const extras = [p.regimes && 'regimes', p.vision && 'vision', p.visionSkip && `<s title="${esc(p.visionSkip)}">vision</s>`, p.ctx !== 4096 && `ctx ${p.ctx}`].filter(Boolean).join(', ');
    return `<tr><td>${esc(p.name)}<div class="muted">${esc(p.note ?? '')}</div></td><td class="num">${fmtGB(p.bytes)}</td><td>${eng}<div class="muted">${Object.entries(p.skip).map(([e, r]) => `${e}: ${esc(r)}`).join('<br>')}</div></td>`
      + `<td>${p.threads.join(', ')} × ${p.runs}</td><td>${extras || '–'}</td><td class="num">~${p.estMin} min</td>`
      + `<td id="st-${i}" class="${p.present ? '' : 'st-skip'}">${p.present ? 'pending' : 'missing: run get-models'}</td></tr>`;
  });
  $('plan').innerHTML = `<table><tr><th>model</th><th>size</th><th>engines</th><th>threads × runs</th><th>extras</th><th>est.</th><th>status</th></tr>${rows.join('')}</table>`
    + `<div class="muted">GPU memory budget (llm.wasm WebGPU; only MoE models over it offload experts): <b>${esc(budgetText())}</b>. `
    + `Estimated ≈ ${totalMin} min for the models present (more on first visits: each engine copies the model into its OPFS cache once).</div>`;
}
const setStatus = (i, cls, text) => { const el = $(`st-${i}`); if (el) { el.className = cls; el.textContent = text; } };

function warnings(profile) {
  const w = [];
  if (!crossOriginIsolated) w.push('This page is not cross-origin isolated: serve it with scripts/serve.mjs (start-bench.cmd / start-bench.sh); without it the engines run single-threaded.');
  const gpu = env.browser?.webgpu, want = PROFILES[profile]?.expectGpuVendor;
  if (want && gpu && !gpu.isFallbackAdapter && String(gpu.vendor).toLowerCase() !== want) {
    w.push(`WebGPU adapter is "${gpu.vendor} ${gpu.architecture ?? ''}", not ${want}. ${want === 'nvidia' ? 'Windows: Settings → System → Display → Graphics → add this browser (chrome.exe / msedge.exe) → Options → High performance (NVIDIA), then restart the browser.' : ''}`);
  }
  if (!env.browser?.webgpu) w.push('No WebGPU adapter in this browser: the llm.wasm WebGPU engine is skipped.');
  if (!multiMemory) w.push('No WebAssembly multi-memory in this browser: models over 4 GiB are skipped on the wasm engine.');
  if (!env.machine) w.push('No machine info (/api/machine): is this the kit server?');
  $('warnings').innerHTML = w.map((x) => `<div class="warn">${esc(x)}</div>`).join('');
}

// ---------------------------------------------------------------- engines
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
// ?spec=0: llm.wasm without speculative decoding (Qwen4 MTP is on by default; llama-bench's baseline is non-speculative)
const specOpt = () => (q.get('spec') === '0' ? { speculative: false } : {});
// ?pletable=1 | 0: llm.wasm WebGPU with Qwen4's n-gram (PLE) table on the GPU or not (gpu.pleTable; default 'auto')
const gpuOpt = () => ({ ...(budgetSetting() === 'auto' ? {} : { budgetBytes: budgetBytes() }), ...(q.has('pletable') ? { pleTable: q.get('pletable') === '1' } : {}) });
const loadOpts = (e) => (e === 'llmwasm' ? { backend: 'wasm', ...specOpt() } : e === 'llmwasm-webgpu' ? { backend: 'webgpu', ...specOpt(), ...(Object.keys(gpuOpt()).length ? { gpu: gpuOpt() } : {}) } : {});

/** Expert offload plan + decode-only cache stats (counters at the first generated token -> at the end). */
function offloadSummary(o, gen) {
  if (!o) return null;
  const plan = { active: !!o.active, budgetBytes: Number.isFinite(o.budgetBytes) ? o.budgetBytes : null, slotsPerLayer: o.slotsPerLayer, expertsResident: o.expertsResident, expertsTotal: o.expertsTotal, hostBytes: o.hostBytes, poolBytes: o.poolBytes, fixedBytes: o.fixedBytes };
  const a = gen?.engineStats?.offload?.first, b = gen?.engineStats?.offload?.end;
  if (!o.active || !a || !b) return plan;
  const d = (k) => (b[k] ?? 0) - (a[k] ?? 0), tok = d('tokens') || 1, sel = d('hits') + d('misses');
  return {
    ...plan, decodeTokens: d('tokens'), hitRate: sel ? d('hits') / sel : null, missesPerTok: d('misses') / tok, uploadMBPerTok: d('decodeUploadBytes') / tok / 1e6,
    syncsPerTok: d('syncs') / tok, stopsPerTok: Math.max(0, d('passes') - tok) / tok, prefillHitRate: (b.prefillHits + b.prefillMisses) ? b.prefillHits / (b.prefillHits + b.prefillMisses) : null,
    totalUploadGB: b.uploadBytes / 1e9,
  };
}

// ---------------------------------------------------------------- one model
let saved = []; // the docs of this session (download link)
async function save(doc) {
  try {
    const r = await (await fetch(`/api/bench-results?id=${doc.id}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(doc) })).json();
    doc.file = r.file;
  } catch (err) { if (!doc.saveWarned) { log(`could not save on the server (${err}); use the download link`); doc.saveWarned = true; } }
}

async function runModel(p, i, prev, ctx) {
  const t0 = performance.now();
  const doc = prev ? structuredClone(prev) : {
    kind: 'llm-wasm-bench-kit', version: 2, id: `${Date.now().toString(36)}`, date: new Date().toISOString(), label: ctx.label, machineLabel: ctx.machine,
    profile: ctx.profile, browserName: env.browser.browser,
    model: { id: p.model, name: p.name, url: p.url, bytes: p.bytes, file: p.url.split('/').pop() },
    cfg: { engines: p.engines, threads: p.threads, runs: p.runs, gen: p.gen, ctx: p.ctx, regimes: p.regimes, vision: p.vision, prefill: PREFILL, depths: ctx.depths,
      gpuBudget: { setting: budgetSetting(), bytes: Number.isFinite(budgetBytes()) ? budgetBytes() : null, text: budgetText() } },
    browser: env.browser, build: env.build, engines: {}, runs: [], regimes: [], vision: [], summary: [], doneSteps: [], crashed: [], inProgress: null, complete: false,
  };
  doc.browser = env.browser;
  if (prev?.inProgress) {
    const e = prev.inProgress.engine;
    doc.crashed.push(e);
    doc.engines[e] = { ...doc.engines[e], error: `the page crashed or was reloaded during step ${prev.inProgress.key} (skipped on resume)` };
    log(`${p.name}: ${e} was running ${prev.inProgress.key} when the page died: skipping ${e} for this model`);
    doc.inProgress = null;
  }
  for (const [e, r] of Object.entries(p.skip)) doc.engines[e] = { ...doc.engines[e], skipped: r };
  const engines = p.engines.filter((e) => !p.skip[e]);
  const prompt = ctx.prompt, longIds = ctx.longIds;
  const gpuThreads = p.threads.includes('auto') ? 'auto' : p.threads[0];
  const steps = [];
  if (p.firstVisit !== false) for (const e of engines) steps.push({ key: `first:${e}`, kind: 'first', e });
  for (let r = 0; r < p.runs; r++) {
    for (const t of p.threads) {
      for (const e of engines.map((_, k) => engines[(k + r) % engines.length]).filter((x) => !GPU_ENGINES.has(x) || t === gpuThreads)) steps.push({ key: `run:${r}:${t}:${e}`, kind: 'run', e, r, t });
    }
  }
  if (p.regimes) for (const e of engines) steps.push({ key: `regimes:${e}`, kind: 'regimes', e });
  if (p.vision) for (const e of engines.filter((x) => OURS.has(x))) steps.push({ key: `vision:${e}`, kind: 'vision', e });
  if (p.gpuProfile) for (const e of engines.filter((x) => x === 'llmwasm-webgpu')) steps.push({ key: `gpuprofile:${e}`, kind: 'gpuprofile', e });

  const todo = steps.filter((s) => !doc.doneSteps.includes(s.key));
  if (prev && todo.length < steps.length) log(`${p.name}: resuming, ${steps.length - todo.length} of ${steps.length} steps already saved`);
  let n = steps.length - todo.length;
  for (const s of todo) {
    const { e } = s;
    if (doc.crashed.includes(e) || doc.engines[e]?.error) { doc.doneSteps.push(s.key); n++; continue; }
    setStatus(i, 'st-running', `${n + 1}/${steps.length}: ${s.kind} ${e}${s.t != null ? ` t=${s.t}` : ''}${s.r != null ? ` (run ${s.r + 1}/${p.runs})` : ''}`);
    ctx.tick(s);
    doc.inProgress = { engine: e, key: s.key };
    await save(doc);
    let pg;
    try {
      pg = await openEngine(e);
      doc.engines[e] ??= {};
      doc.engines[e].version ??= e.startsWith('llmwasm') && env.build ? `llm.wasm ${env.build.version} (${env.build.sha})` : pg.w.benchEngine.version;
      if (s.kind === 'first') {
        const l = await pg.w.benchLoad({ source: p.url, threads: 'auto', ctx: 512, ...loadOpts(e) });
        doc.engines[e].firstVisitMs = l.loadMs;
        if (l.info?.gpu) doc.engines[e].gpu = l.info.gpu;
        log(`${p.name} ${e}: first load (download + OPFS) ${(l.loadMs / 1000).toFixed(1)} s`);
      } else if (s.kind === 'run') {
        const l = await pg.w.benchLoad({ source: p.url, threads: s.t, ctx: p.ctx, ...loadOpts(e) });
        if (l.info?.gpu && !doc.engines[e].gpu) doc.engines[e].gpu = l.info.gpu;
        await pg.w.benchGenerate({ prompt, maxTokens: 8 }); // warm-up (same prompt)
        const g = await pg.w.benchGenerate({ prompt, maxTokens: p.gen });
        const info = pg.w.benchInfo();
        const off = offloadSummary(info?.offload, g);
        const row = {
          engine: e, threads: s.t, run: s.r, loadMs: l.loadMs, info: l.info, ttftMs: g.ttftMs, prefillTokS: g.prefillTokS, decodeTokS: g.decodeTokS,
          decodeTokSWall: g.decodeTokSWall, burstGapMs: g.burstGapMs, timerBound: g.timerBound, promptTokens: g.promptTokens, genTokens: g.genTokens, text: g.text, ids: g.ids, ...(off ? { offload: off } : {}),
        };
        doc.runs.push(row);
        log(`${p.name} run ${s.r + 1} ${e} t=${s.t}: prefill ${g.prefillTokS?.toFixed(0)} tok/s, decode ${g.decodeTokS?.toFixed(1)} tok/s (wall ${g.decodeTokSWall?.toFixed(1)}${g.timerBound ? `, TIMER-BOUND: tokens arrive every ${g.burstGapMs} ms` : ''}), ttft ${g.ttftMs?.toFixed(0)} ms, load ${(l.loadMs / 1000).toFixed(1)} s`
          + (off?.active ? ` | offload: budget ${(off.budgetBytes / GiB).toFixed(0)} GB, ${off.expertsResident}/${off.expertsTotal} experts on the GPU, decode hit ${(off.hitRate * 100).toFixed(1)}%, ${off.missesPerTok.toFixed(1)} uploads / ${off.uploadMBPerTok.toFixed(1)} MB per token, ${off.stopsPerTok.toFixed(1)} stops / token` : ''));
      } else if (s.kind === 'regimes') {
        const t = Math.min(8, navigator.hardwareConcurrency);
        const row = { engine: e, threads: t, prefill: [], depth: [], kernel: null };
        if (e === 'llmwasm') row.kernel = await pg.w.benchKernel({ threads: [1, Math.min(4, t), t].filter((x, k, a) => a.indexOf(x) === k) });
        await pg.w.benchLoad({ source: p.url, threads: t, ctx: Math.max(...ctx.depths, ...PREFILL) + 192, ...loadOpts(e) });
        await pg.w.benchPrefillIds({ ids: longIds.slice(0, 64) });
        for (const k of PREFILL) { const x = await pg.w.benchPrefillIds({ ids: longIds.slice(0, k) }); row.prefill.push({ tokens: k, tokS: x.tokS }); }
        for (const d of ctx.depths) { const x = await pg.w.benchDepthDecode({ ids: longIds.slice(0, d), steps: 32 }); row.depth.push({ depth: d, tokS: x.tokS }); }
        doc.regimes.push(row);
        log(`${p.name} regimes ${e} t=${t}: prefill ${row.prefill.map((x) => `${x.tokens}:${x.tokS.toFixed(0)}`).join(' ')} | depth ${row.depth.map((x) => `${x.depth}:${x.tokS.toFixed(1)}`).join(' ')}`);
      } else if (s.kind === 'gpuprofile') {
        // per-kernel GPU time (timestamp queries): prefill of 128 tokens + 32 greedy decode steps; + the autotune's picks
        const l = await pg.w.benchLoad({ source: p.url, threads: 'auto', ctx: p.ctx, ...loadOpts(e) });
        const g = await pg.w.benchGpuProfile({ ids: longIds.slice(0, 128), steps: 32 });
        doc.gpuProfile = { engine: e, tuning: l.info?.gpu?.tuning ?? null, kernels: l.info?.gpu?.kernels ?? null, mapPoll: l.info?.gpu?.mapPoll ?? null, ...(g ?? { error: 'no timestamp-query' }) };
        const top = (o) => Object.entries(o ?? {}).slice(0, 6).map(([k, v]) => `${k} ${v}`).join(', ');
        log(g ? `${p.name} GPU profile: prefill 128 tok ${g.prefillGpuMs} ms GPU / ${g.prefillWallMs} ms wall (${top(g.prefill)}); decode ${g.decodeGpuMsPerTok} ms GPU / ${g.decodeWallMsPerTok} ms wall per token (${top(g.decode)})` : `${p.name} GPU profile: no timestamp-query in this browser`);
      } else if (s.kind === 'vision') {
        await pg.w.benchLoad({ source: p.url, threads: 'auto', ctx: 4096, ...loadOpts(e) });
        const v = await pg.w.benchVision({ mmproj: p.mmprojUrl, runs: 3 });
        const row = { engine: e, image: `${v.width}x${v.height}`, tokens: v.runs[0]?.tokens, loadMs: v.loadMs, vision: v.vision, encodeMs: stat(v.runs.map((x) => x.encodeMs)), ttftMs: stat(v.runs.map((x) => x.ttftMs)), runs: v.runs };
        doc.vision.push(row);
        log(`${p.name} vision ${e}: ${row.tokens} image tokens, encode ${row.encodeMs.median.toFixed(0)} ms, TTFT ${row.ttftMs.median.toFixed(0)} ms (projector load ${(v.loadMs / 1000).toFixed(1)} s)`);
      }
    } catch (err) {
      const msg = String(err?.message ?? err);
      if (s.kind === 'first') doc.engines[e] = { ...doc.engines[e], error: msg };
      else if (s.kind === 'run') doc.runs.push({ engine: e, threads: s.t, run: s.r, error: msg });
      else if (s.kind === 'regimes') doc.regimes.push({ engine: e, error: msg });
      else if (s.kind === 'gpuprofile') doc.gpuProfile = { engine: e, error: msg };
      else doc.vision.push({ engine: e, error: msg });
      log(`${p.name} ${s.key}: ERROR ${msg}`);
    }
    await pg?.close();
    doc.doneSteps.push(s.key);
    doc.inProgress = null;
    n++;
    await save(doc);
  }

  // summary per engine x threads
  doc.summary = [];
  for (const e of engines) {
    for (const t of p.threads) {
      if (GPU_ENGINES.has(e) && t !== gpuThreads) continue;
      const rs = doc.runs.filter((x) => x.engine === e && x.threads === t && !x.error);
      if (!rs.length) continue;
      const offs = rs.map((x) => x.offload).filter((x) => x?.active);
      doc.summary.push({
        engine: e, threads: t, n: rs.length, decodeTokS: stat(rs.map((x) => x.decodeTokS)), prefillTokS: stat(rs.map((x) => x.prefillTokS)), ttftMs: stat(rs.map((x) => x.ttftMs)), loadMs: stat(rs.map((x) => x.loadMs)),
        decodeTokSWall: stat(rs.map((x) => x.decodeTokSWall)), timerBound: rs.some((x) => x.timerBound),
        threadsUsed: [...new Set(rs.map((x) => (x.info?.backend === 'webgpu' ? 'gpu' : x.info?.threads != null ? `${x.info.threads}${x.info.prefillThreads && x.info.prefillThreads !== x.info.threads ? `/${x.info.prefillThreads}` : ''}` : null)).filter(Boolean))].join(','),
        memories: rs[0].info?.memories ?? null,
        ...(offs.length ? { offload: { ...offs[0], hitRate: median(offs.map((x) => x.hitRate)), missesPerTok: median(offs.map((x) => x.missesPerTok)), uploadMBPerTok: median(offs.map((x) => x.uploadMBPerTok)), stopsPerTok: median(offs.map((x) => x.stopsPerTok)), syncsPerTok: median(offs.map((x) => x.syncsPerTok)) } } : {}),
      });
    }
  }
  doc.complete = true;
  doc.elapsedMs = (doc.elapsedMs ?? 0) + (performance.now() - t0);
  await save(doc);
  const f = (s, d = 0) => (s ? `${s.median.toFixed(d)} (${s.min.toFixed(d)}–${s.max.toFixed(d)})` : '–');
  log(`\n${p.name}\n| engine | threads | decode tok/s | decode tok/s (wall) | prefill tok/s | TTFT ms | load ms |\n|---|---|---:|---:|---:|---:|---:|`);
  for (const s of doc.summary) log(`| ${s.engine} | ${s.threads}${s.threadsUsed ? ` (${s.threadsUsed})` : ''} | ${f(s.decodeTokS, 1)} | ${f(s.decodeTokSWall, 1)}${s.timerBound ? ' (timer-bound)' : ''} | ${f(s.prefillTokS)} | ${f(s.ttftMs)} | ${f(s.loadMs)} |`);
  for (const [e, v] of Object.entries(doc.engines)) if (v.error || v.skipped) log(`| ${e} | – | ${v.error ? `error: ${v.error}` : `skipped: ${v.skipped}`} | | | | |`);
  log(`saved: ${doc.file ?? '(not saved on the server)'}\n`);
  return doc;
}

// ---------------------------------------------------------------- main
async function main() {
  $('start').disabled = true;
  const profile = $('profile').value;
  const ctx = {
    profile, machine: $('machine').value.trim() || profile, label: $('label').value.trim() || `${$('machine').value.trim() || profile}-${env.browser.browser.toLowerCase()}`,
    depths: (q.get('depths') ?? '2048,8192').split(',').map(Number),
    prompt: await (await fetch('/bench/prompts/prompt-128.txt')).text(),
    longIds: (await (await fetch('/bench/prompts/long.ids')).text()).split(',').map(Number),
  };
  const plan = buildPlan(profile);
  renderPlan(plan);
  log(`browser: ${env.browser.userAgent}`);
  log(`WebGPU: ${env.browser.webgpu ? `${env.browser.webgpu.vendor} ${env.browser.webgpu.architecture ?? ''} ${env.browser.webgpu.description ?? ''}`.trim() : 'none'}; multi-memory: ${multiMemory ? 'yes' : 'no'}; cores: ${navigator.hardwareConcurrency}; deviceMemory: ${navigator.deviceMemory ?? '?'} GB`);
  log(`machine: ${env.machine ? `${env.machine.cpu}, ${(env.machine.ramBytes / GiB).toFixed(0)} GB RAM, ${env.machine.gpus?.map((g) => g.name).join(' + ') || ''}, ${env.machine.os}` : 'unknown (no /api/machine)'}`);
  log(`profile ${profile}, label ${ctx.label}, GPU memory budget ${budgetText()}`);

  let prevDocs = [];
  if ($('resume').checked && q.get('resume') !== '0') {
    try { prevDocs = (await (await fetch(`/api/bench-results?label=${encodeURIComponent(ctx.label)}`)).json()).results ?? []; } catch { /* static hosting */ }
  }
  // storage: each engine copies a model into this browser's OPFS on its first visit; Firefox gives a fresh profile's site
  // ~10 % of the disk (Quota exceeded after ~6.8 GB on the M4 run). Ask for persistent storage (Firefox: a prompt - Allow)
  // and drop llm.wasm's copy of every finished model (keep=1 keeps them). The prompt waits for a click: an unattended run
  // (auto=1, fresh profile) goes on without persistence after 2 s (results/kit-2026-12-08-m4-firefox-checks.md)
  const persisted = await Promise.race([navigator.storage?.persist?.().catch(() => false), new Promise((r) => setTimeout(() => r('no answer in 2 s'), 2000))]);
  const st0 = await storageInfo();
  log(`storage: ${st0?.quota ? `${(st0.usage / 1e9).toFixed(1)} GB used of ${(st0.quota / 1e9).toFixed(1)} GB` : 'unknown'}, persistent: ${persisted === true ? 'yes' : persisted || 'no'}${q.get('keep') === '1' ? ', keeping model copies' : ''}`);
  const runnable = plan.filter((p) => p.present);
  const t0 = performance.now();
  let stepsDone = 0;
  const estTotal = runnable.reduce((a, p) => a + p.estMin, 0);
  let estDone = 0;
  ctx.tick = (s) => {
    stepsDone++;
    const el = performance.now() - t0;
    $('status').textContent = `${ctx.current}: ${s.kind} ${s.e} · elapsed ${fmtMin(el)} · planned ~${estTotal} min`;
    $('progress').value = Math.min(1, (estDone + (ctx.curEst * (ctx.stepIdx++ / Math.max(1, ctx.curSteps)))) / Math.max(1, estTotal));
  };
  for (const [i, p] of plan.entries()) {
    if (!p.present) { log(`${p.name}: ${p.meta?.files[0].local} not in models/ (node scripts/get-models.mjs --machine ${profile})`); continue; }
    const mine = prevDocs.filter((d) => d.model?.id === p.model && d.version === 2 && (d.build?.sha ?? null) === (env.build?.sha ?? null)).sort((a, b) => a.date.localeCompare(b.date));
    const last = mine.at(-1);
    if (last?.complete) { setStatus(i, 'st-done', `done (saved: ${last.file})`); saved.push(last); estDone += p.estMin; log(`${p.name}: already done for label ${ctx.label} (${last.file}); skipped`); continue; }
    ctx.current = p.name; ctx.curEst = p.estMin; ctx.stepIdx = 0; ctx.curSteps = p.engines.length * (p.runs * p.threads.length + 2);
    const tm = performance.now();
    try {
      const doc = await runModel(p, i, last && !last.complete ? last : null, ctx);
      saved.push(doc);
      const errs = Object.values(doc.engines).filter((v) => v.error).length + doc.runs.filter((r) => r.error).length;
      setStatus(i, errs ? 'st-error' : 'st-done', `done in ${fmtMin(performance.now() - tm)}${errs ? ` (${errs} error${errs > 1 ? 's' : ''})` : ''}`);
    } catch (err) {
      setStatus(i, 'st-error', `error: ${err}`);
      log(`${p.name}: ERROR ${err?.stack ?? err}`);
    }
    if (q.get('keep') !== '1') {
      await deleteCachedModel(p.url).catch(() => {});
      const st = await storageInfo();
      if (st?.quota) log(`${p.name}: OPFS copy deleted; storage ${(st.usage / 1e9).toFixed(1)} GB used of ${(st.quota / 1e9).toFixed(1)} GB`);
    }
    estDone += p.estMin;
    $('progress').value = Math.min(1, estDone / Math.max(1, estTotal));
  }
  const blob = new Blob([JSON.stringify(saved, null, 1)], { type: 'application/json' });
  const a = $('download');
  a.href = URL.createObjectURL(blob);
  a.download = `kit-browser-${ctx.label.replace(/[^\w.-]+/g, '_')}-${new Date().toISOString().slice(0, 10)}.json`;
  a.hidden = false;
  $('progress').value = 1;
  $('status').textContent = `done in ${fmtMin(performance.now() - t0)} — send back the results/kit-*.json files`;
  log(`done: ${saved.length} model result file(s) for label ${ctx.label}`);
  window.kitResult = saved;
  window.kitDone = true;
  $('start').disabled = false;
}

async function init() {
  const [browser, machine, build, models] = await Promise.all([
    browserInfo(),
    fetch('/api/machine').then((r) => r.json()).catch(() => null),
    fetch('/version.json').then((r) => (r.ok ? r.json() : null)).catch(() => null), // the kit zip's build id; in a repo checkout the server answers with the commit
    fetch('/api/models').then((r) => r.json()).then((x) => x.models ?? []).catch(() => []),
  ]);
  Object.assign(env, { browser, machine, build, models });
  const vendor = String(browser.webgpu?.vendor ?? '').toLowerCase();
  const guess = vendor === 'nvidia' ? '4090' : /Mac/.test(navigator.platform) ? 'm4' : 'minimal';
  $('profile').value = q.get('profile') ?? guess;
  const sync = (fromProfile) => {
    const p = $('profile').value;
    $('customBox').hidden = p !== 'custom';
    if (fromProfile) {
      $('budget').value = q.get('budget') ?? profileBudget(p);
      $('machine').value = q.get('machine') ?? (p === 'custom' ? 'machine' : p);
    }
    $('label').value = q.get('label') ?? `${$('machine').value.trim() || p}-${browser.browser.toLowerCase()}`;
    warnings(p);
    renderPlan(buildPlan(p));
  };
  $('profile').onchange = () => sync(true);
  $('machine').oninput = () => sync(false);
  for (const id of ['budget', 'model', 'engines', 'threads', 'runs', 'ctx', 'regimes']) $(id).onchange = () => sync(false);
  if (q.get('model') && !q.get('profile')) $('profile').value = 'custom';
  if (q.get('model')) $('model').value = q.get('model');
  sync(true);
  $('start').onclick = () => main().catch((e) => { log('ERROR ' + (e.stack || e)); $('status').textContent = 'error'; $('start').disabled = false; });
  if (q.get('auto') === '1') $('start').click();
}
init();
