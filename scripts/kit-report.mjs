// Merge benchmark-kit results from several machines into one markdown report.
//
//   node scripts/kit-report.mjs [results/kit-*.json ...] [--out results/kit-report.md]
//
// Inputs: results/kit-browser-*.json (web/bench-kit.html) and results/kit-native-*.json
// (scripts/native-bench.mjs), from any number of machines (copy them into results/ first).
// Machines are grouped by label (or hostname).
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const oi = argv.indexOf('--out');
const outFile = oi >= 0 ? argv[oi + 1] : join(root, 'results', 'kit-report.md');
let files = argv.filter((x, i) => x.endsWith('.json') && i !== oi + 1);
if (!files.length) files = readdirSync(join(root, 'results')).filter((f) => /^kit-(browser|native)-.*\.json$/.test(f)).map((f) => join(root, 'results', f));

const machines = new Map();
for (const f of files) {
  const d = JSON.parse(readFileSync(f, 'utf8'));
  const key = d.label || d.machine?.hostname || 'unknown';
  if (!machines.has(key)) machines.set(key, { key, machine: d.machine, browser: [], native: [] });
  const m = machines.get(key);
  m.machine ??= d.machine;
  (d.kind === 'llm-wasm-bench-kit-native' ? m.native : m.browser).push(d);
}

const f = (s, d = 0) => (s == null ? '–' : typeof s === 'number' ? s.toFixed(d) : `${s.median.toFixed(d)}${s.n > 1 && s.min !== s.max ? ` (${s.min.toFixed(d)}–${s.max.toFixed(d)})` : ''}`);
const best = (rows, k) => rows.reduce((b, r) => (r[k]?.median > (b?.[k]?.median ?? -1) ? r : b), null);
const browserName = (ua = '') => (/Edg\/([\d.]+)/.exec(ua) ? `Edge ${RegExp.$1}` : /Chrome\/([\d.]+)/.exec(ua) ? `Chrome ${RegExp.$1}` : /Firefox\/([\d.]+)/.exec(ua) ? `Firefox ${RegExp.$1}` : /Version\/([\d.]+).*Safari/.exec(ua) ? `Safari ${RegExp.$1}` : ua.slice(0, 40));
const describe = (m) => !m ? 'unknown machine' : [
  m.cpu, m.physicalCores ? `${m.physicalCores} cores / ${m.logicalCpus} threads` : `${m.logicalCpus} threads`,
  m.coreTypes?.performance ? `${m.coreTypes.performance}P + ${m.coreTypes.efficiency}E` : null,
  `${(m.ramBytes / 2 ** 30).toFixed(0)} GB RAM${m.memory?.type ? ` ${m.memory.type}` : ''}${m.memory?.mtPerS ? `-${m.memory.mtPerS}` : ''}${m.memory?.theoreticalGBps ? ` (~${m.memory.theoreticalGBps.toFixed(0)} GB/s theoretical)` : ''}`,
  m.gpus?.map((g) => g.name).filter(Boolean).join(' + ') || null, m.nvidia ? `nvidia-smi: ${m.nvidia.join('; ')}` : null, m.os, m.power ? `power: ${m.power}` : null,
].filter(Boolean).join(', ');

const L = ['# Benchmark kit report', '', `Generated ${new Date().toISOString().slice(0, 10)} from ${files.length} result file(s). Qwen3-0.6B Q8_0 unless noted; median (min–max).`, ''];
const cross = [];
for (const m of machines.values()) {
  L.push(`## ${m.key}`, '', describe(m.machine), '');
  const row = { machine: m.key };
  for (const b of m.browser) {
    L.push(`### Browser: ${browserName(b.browser?.userAgent)} (${b.date.slice(0, 10)}${b.browser?.crossOriginIsolated ? '' : ', NOT cross-origin isolated'})`, '');
    L.push('| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load from OPFS ms |', '|---|---|---:|---:|---:|---:|');
    for (const s of b.summary ?? []) L.push(`| ${s.engine} ${b.engines?.[s.engine]?.version ?? ''} | ${s.threads} | ${f(s.decodeTokS, 1)} | ${f(s.prefillTokS)} | ${f(s.ttftMs)} | ${f(s.loadMs)} |`);
    for (const [e, v] of Object.entries(b.engines ?? {})) if (v.error) L.push(`| ${e} | – | error: ${v.error.slice(0, 80)} | | | |`);
    L.push('');
    const reg = (b.regimes ?? []).filter((r) => !r.error);
    if (reg.length) {
      const ns = reg[0].prefill.map((x) => x.tokens), ds = reg[0].depth.map((x) => x.depth);
      L.push(`Prefill tok/s by prompt length and decode tok/s at depth (${reg[0].threads} threads, 1 run):`, '');
      L.push(`| engine | ${ns.map((n) => `pp${n}`).join(' | ')} | ${ds.map((d) => `tg @ ${d}`).join(' | ')} |`, `|---|${[...ns, ...ds].map(() => '---:').join('|')}|`);
      for (const r of reg) L.push(`| ${r.engine} | ${ns.map((n) => f(r.prefill.find((x) => x.tokens === n)?.tokS)).join(' | ')} | ${ds.map((d) => f(r.depth.find((x) => x.depth === d)?.tokS, 1)).join(' | ')} |`);
      const k = reg.find((r) => r.kernel)?.kernel;
      if (k) L.push('', `llm.wasm in-cache kernel (${k.kernel}): ` + k.results.map((x) => `${x.shape} ${x.threads}t GEMM ${x.gemmGmacs.toFixed(0)} / GEMV ${x.gemvGmacs.toFixed(0)} GMAC/s`).join('; '));
      L.push('');
    }
    for (const e of ['llmwasm', 'llmwasm-webgpu', 'wllama']) {
      const s = best((b.summary ?? []).filter((x) => x.engine === e), 'decodeTokS');
      const p = best((b.summary ?? []).filter((x) => x.engine === e), 'prefillTokS');
      if (s) { row[`${e}Decode`] = s.decodeTokS.median; row[`${e}Prefill`] = p?.prefillTokS?.median; row.browser = browserName(b.browser?.userAgent); }
    }
    const g = b.engines?.['llmwasm-webgpu']?.gpu?.adapter ?? b.browser?.webgpu;
    if (g) row.webgpu = [g.vendor, g.architecture].filter(Boolean).join(' ') || g.description;
  }
  for (const n of m.native) {
    L.push(`### Native llama.cpp ${n.llamacpp.version} (${n.llamacpp.backend}, ${n.date.slice(0, 10)})`, '');
    L.push('| suite | ngl | threads | test | tok/s |', '|---|---:|---:|---|---:|');
    for (const r of n.rows) L.push(`| ${r.suite} | ${r.ngl} | ${r.threads} | ${r.nPrompt ? `pp${r.nPrompt}` : `tg${r.nGen}`}${r.depth ? ` @ d${r.depth}` : ''} | ${r.tokS.toFixed(1)} |`);
    if (n.batched.length) {
      L.push('', '| batched decode: ngl | sequences | decode tok/s (all sequences) |', '|---:|---:|---:|');
      for (const r of n.batched) L.push(`| ${r.ngl} | ${r.sequences} | ${r.tgTokS.toFixed(1)} |`);
    }
    L.push('');
    const cpuTg = n.rows.filter((r) => r.ngl === 0 && r.nGen === 128 && !r.depth);
    const cpuPp = n.rows.filter((r) => r.ngl === 0 && r.nPrompt === 128);
    const gpuTg = n.rows.filter((r) => r.ngl > 0 && r.nGen === 128 && !r.depth);
    const gpuPp = n.rows.filter((r) => r.ngl > 0 && r.nPrompt === 128);
    if (cpuTg.length) row.cpuDecode = Math.max(...cpuTg.map((r) => r.tokS));
    if (cpuPp.length) row.cpuPrefill = Math.max(...cpuPp.map((r) => r.tokS));
    if (gpuTg.length) { row.gpuDecode = Math.max(...gpuTg.map((r) => r.tokS)); row.gpu = n.llamacpp.backend; }
    if (gpuPp.length) row.gpuPrefill = Math.max(...gpuPp.map((r) => r.tokS));
  }
  cross.push(row);
}
L.push('## All machines (best thread count per engine)', '');
L.push('| machine | browser | WebGPU adapter | llm.wasm decode | llm.wasm WebGPU decode | wllama decode | llama.cpp CPU decode | llama.cpp GPU decode | llm.wasm pp128 | llm.wasm WebGPU pp128 | wllama pp128 | llama.cpp CPU pp128 | llama.cpp GPU pp128 |', '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
for (const r of cross) L.push(`| ${r.machine} | ${r.browser ?? '–'} | ${r.webgpu ?? '–'} | ${f(r.llmwasmDecode, 1)} | ${f(r['llmwasm-webgpuDecode'], 1)} | ${f(r.wllamaDecode, 1)} | ${f(r.cpuDecode, 1)} | ${r.gpuDecode ? `${f(r.gpuDecode, 1)} (${r.gpu})` : '–'} | ${f(r.llmwasmPrefill)} | ${f(r['llmwasm-webgpuPrefill'])} | ${f(r.wllamaPrefill)} | ${f(r.cpuPrefill)} | ${f(r.gpuPrefill)} |`);
writeFileSync(outFile, L.join('\n') + '\n');
console.log(L.join('\n'));
console.log(`\nwrote ${outFile}`);
