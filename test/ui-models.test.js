import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, openAsBlob, readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ggufBytes } from './fixtures/gguf-writer.js';
import { quantFromName, quickVerdict, checkModel, readGGUFHeader, blobRangeReader, estimateMemory, CATALOG, sourceLabel, hfFileUrl, baseName, pickProjector, projectorFor } from '../web/models.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

test('quantization tag and quick verdicts from file names', () => {
  assert.equal(quantFromName('Qwen3-0.6B-Q8_0.gguf'), 'Q8_0');
  assert.equal(quantFromName('Llama-3.2-1B-Instruct-Q4_K_M.gguf'), 'Q4_K_M');
  assert.equal(quantFromName('model-IQ4_XS.gguf'), 'IQ4_XS');
  assert.equal(quantFromName('qwen3-1.7b-f16.gguf'), 'F16');
  assert.equal(quantFromName('my-model.gguf'), null);
  assert.equal(quickVerdict('Qwen3-0.6B-Q8_0.gguf').ok, null);
  assert.equal(quickVerdict('Qwen3-0.6B-Q4_K_M.gguf').ok, null);
  assert.equal(quickVerdict('Qwen3-0.6B-Q4_0.gguf').ok, null);
  assert.equal(quickVerdict('Qwen3-0.6B-Q6_K.gguf').ok, null);
  for (const q of ['IQ4_XS', 'IQ4_NL', 'Q3_K_M', 'Q3_K_S', 'Q3_K_L', 'Q2_K', 'Q2_K_L']) assert.equal(quickVerdict(`Qwen3-0.6B-${q}.gguf`).ok, null, q);
  assert.match(quickVerdict('Qwen3-0.6B-UD-IQ2_M.gguf').reason, /IQ2_M: IQ1 \/ IQ2 \/ IQ3 codebook quants aren't supported yet/);
  assert.match(quickVerdict('Qwen3-0.6B-Q5_0.gguf').reason, /Q5_0 isn't supported yet/);
  assert.equal(quickVerdict('Qwen3-0.6B-Q4_K_S.gguf').ok, null); // Q4_K + Q5_K tensors (Q5_K kernels since M5)
  // unsloth dynamic files: the header decides (UD-Q4_K_XL runs, UD-Q2_K_XL / UD-Q3_K_XL have IQ2 / IQ3 tensors)
  assert.equal(quickVerdict('Qwen3-0.6B-UD-Q4_K_XL.gguf').ok, null);
  assert.equal(quickVerdict('Qwen3-0.6B-UD-Q2_K_XL.gguf').ok, null);
  assert.equal(quickVerdict('x-Q8_0-00001-of-00002.gguf').ok, null); // split GGUF: the first part stands for the set
  assert.equal(quickVerdict('x-Q8_0-00002-of-00002.gguf').ok, false);
  assert.match(quickVerdict('x-Q8_0-00002-of-00002.gguf').reason, /first part/);
  assert.equal(quickVerdict('mmproj-model-f16.gguf').ok, false);
  assert.match(quickVerdict('Qwen3.5-0.8B-mmproj-F16.gguf').reason, /Vision projector.*when you attach an image/);
});

test('vision projector pairing: models/ folder by base name, repo-style mmproj files, catalog', () => {
  assert.equal(baseName('Qwen3.5-0.8B-Q8_0.gguf'), 'qwen3.5-0.8b');
  assert.equal(baseName('mmproj-Qwen3.5-0.8B-Q8_0.gguf'), 'qwen3.5-0.8b');
  assert.equal(baseName('Qwen3.5-0.8B-mmproj-F16.gguf'), 'qwen3.5-0.8b');
  assert.equal(baseName('mmproj-F16.gguf'), '');
  assert.equal(pickProjector([{ name: 'mmproj-F32.gguf', size: 4 }, { name: 'mmproj-BF16.gguf', size: 2 }, { name: 'mmproj-F16.gguf', size: 2 }]).name, 'mmproj-F16.gguf');
  const local = [
    { name: 'Qwen3.5-0.8B-Q8_0.gguf', url: '/models/Qwen3.5-0.8B-Q8_0.gguf', size: 1 },
    { name: 'Qwen3.5-0.8B-mmproj-F16.gguf', url: '/models/Qwen3.5-0.8B-mmproj-F16.gguf', size: 205 },
    { name: 'mmproj-Qwen3.5-0.8B-Q8_0.gguf', url: '/models/mmproj-Qwen3.5-0.8B-Q8_0.gguf', size: 116 },
    { name: 'Qwen3-0.6B-Q8_0.gguf', url: '/models/Qwen3-0.6B-Q8_0.gguf', size: 1 },
  ];
  assert.equal(projectorFor({ kind: 'url', url: '/models/Qwen3.5-0.8B-Q4_K_M.gguf' }, local).name, 'mmproj-Qwen3.5-0.8B-Q8_0.gguf'); // same base, smallest
  assert.equal(projectorFor({ kind: 'url', url: '/models/Qwen3-0.6B-Q8_0.gguf' }, local), null);
  const repo = ['Qwen3.5-2B-Q8_0.gguf', 'Qwen3.5-2B-Q4_K_M.gguf', 'mmproj-F16.gguf', 'mmproj-F32.gguf'].map((n) => ({ name: n, url: hfFileUrl('unsloth/Qwen3.5-2B-GGUF', n), size: 1 }));
  assert.equal(projectorFor({ kind: 'url', url: repo[1].url }, repo).name, 'mmproj-F16.gguf');
  const cat = CATALOG.find((e) => e.mmproj);
  assert.equal(projectorFor({ kind: 'url', url: hfFileUrl(cat.repo, cat.file) }).url, hfFileUrl(cat.mmproj.repo, cat.mmproj.file));
  assert.equal(projectorFor({ kind: 'file', file: {} }), null);
  assert.deepEqual(projectorFor({ kind: 'url', url: 'x', mmproj: { url: 'm' } }), { url: 'm' });
});

test('header check: wrong architecture, unsupported weight types, not GGUF', async () => {
  const llama = new Blob([ggufBytes({ 'general.architecture': 'llama' })]);
  llama.name = 'Llama-Q8_0.gguf';
  const rl = await checkModel(llama);
  assert.match(rl.reason, /llama architecture isn't supported/);
  // a big llama header is rejected from the first 64 KB
  const bigLlama = new Blob([ggufBytes({ 'general.architecture': 'llama', pad: 'x'.repeat(5e6) })]);
  const rb = await checkModel(Object.assign(bigLlama, { name: 'big-Q8_0.gguf' }));
  assert.match(rb.reason, /llama architecture/);
  assert.equal(rb.bytesRead, 64 * 1024);
  const q5 = new Blob([ggufBytes(
    { 'general.architecture': 'qwen3', 'qwen3.block_count': 1, 'qwen3.embedding_length': 64, 'qwen3.attention.head_count': 2, 'qwen3.feed_forward_length': 128 },
    [{ name: 'token_embd.weight', dims: [256, 100], type: 18 }, { name: 'output_norm.weight', dims: [64], type: 0 }],
  )]);
  const r = await checkModel(q5);
  assert.equal(r.ok, false);
  assert.match(r.reason, /IQ3_XXS weights aren't supported yet.*IQ1 \/ IQ2 \/ IQ3 codebook quants/);
  assert.match((await checkModel(new Blob([new Uint8Array(64)]))).reason, /Not a GGUF file/);
});

test('header check of unsloth dynamic (UD) files: UD-Q4_K_XL runs (F16 ssm_alpha / ssm_beta re-quantized), UD-Q2_K_XL names its IQ tensors', async (t) => {
  const files = { 'Qwen3.5-0.8B-UD-Q4_K_XL.gguf': true, 'Qwen3-0.6B-UD-Q4_K_XL.gguf': true, 'Qwen3-0.6B-UD-Q2_K_XL.gguf': /IQ3_XXS.*IQ3_S.*IQ2_S|codebook/ };
  let n = 0;
  for (const [name, want] of Object.entries(files)) {
    const path = join(root, 'models', name);
    if (!existsSync(path)) continue;
    const blob = await openAsBlob(path);
    const r = await checkModel(Object.assign(blob, { name }));
    if (want === true) assert.equal(r.ok, true, `: ${r.reason}`);
    else { assert.equal(r.ok, false, name); assert.match(r.reason, want); assert.match(r.reason, /codebook quants/); }
    n++;
  }
  if (!n) t.skip('no UD files in models/');
});

test('header reader asks for more bytes incrementally', async () => {
  const bytes = ggufBytes({ 'general.architecture': 'qwen3', big: 'x'.repeat(300000) });
  const calls = [];
  const read = async (s, e) => { calls.push([s, e]); return bytes.subarray(s, e); };
  const { header } = await readGGUFHeader(read, { size: bytes.length, first: 1000 });
  assert.equal(header.metadata.get('big').length, 300000);
  assert.ok(calls.length >= 2 && calls.every(([s], i) => i === 0 || s === calls[i - 1][1]), JSON.stringify(calls));
});

for (const entry of CATALOG) {
  // models/<file>, or models/<name>/<file> for split files (scripts/get-models.mjs: models/Qwen4-35B-A3B/...)
  const file = [join(root, 'models', entry.file), join(root, 'models', entry.name, entry.file)].find((f) => existsSync(f));
  test(`catalog ${entry.name} ${entry.quant}: header check matches the catalog entry`, { skip: !file && 'model not downloaded' }, async () => {
    const blob = await openAsBlob(file);
    const r = await checkModel(Object.assign(blob, { name: entry.file }));
    assert.equal(r.ok, true, r.reason);
    for (const k of Object.keys(entry.cfg)) {
      // sizes computed from the header (Qwen4): within 1 % of the catalog's
      if (k === 'gpuBytes') assert.ok(Math.abs(r.cfg[k] / entry.cfg[k] - 1) < 0.01, `${k}: ${r.cfg[k]} vs ${entry.cfg[k]}`);
      else assert.deepEqual(r.cfg[k], entry.cfg[k], k);
    }
    const { header } = await readGGUFHeader(blobRangeReader(blob), { size: blob.size });
    assert.ok(header.dataOffset < 12 * 2 ** 20); // Qwen3.5: ~9 MB (248k-token vocabulary + merges)
  });
}

test('repo verdicts from search metadata: architecture, non-chat models, size', async () => {
  const { repoVerdict } = await import('../web/models.js');
  assert.match(repoVerdict({ id: 'a/Qwen4-35B-A3B-GGUF', arch: 'qwen4exp', tags: [] }).reason, /qwen4exp architecture/);
  assert.equal(repoVerdict({ id: 'unsloth/Qwen3.5-0.8B-GGUF', arch: 'qwen35', tags: [], params: 8e8 }).ok, null);
  assert.match(repoVerdict({ id: 'Qwen/Qwen3-Embedding-0.6B-GGUF', arch: 'qwen3', tags: [] }).reason, /Embedding \/ reranker model/);
  assert.match(repoVerdict({ id: 'x/Qwen3-TTS-12Hz-0.6B-GGUF', arch: 'qwen3', tags: [] }).reason, /Speech model/);
  assert.match(repoVerdict({ id: 'x/y', arch: 'qwen3', tags: [], pipeline: 'feature-extraction' }).reason, /not a chat model/);
  const big = repoVerdict({ id: 'x/Qwen3-8B-GGUF', arch: 'qwen3', tags: [], params: 8.19e9 });
  assert.equal(big.near, true);
  assert.deepEqual(repoVerdict({ id: 'Qwen/Qwen3-0.6B-GGUF', arch: 'qwen3', tags: [], params: 7.5e8 }), { ok: null, large: false });
});

test('memory estimates and labels', () => {
  const small = estimateMemory(CATALOG[0].cfg, 4096), big = estimateMemory(CATALOG[1].cfg);
  assert.ok(small.bytes > 1.0e9 && small.bytes < 1.3e9, String(small.bytes));
  assert.ok(big.ctx <= 4096 && big.bytes > 1.9e9, JSON.stringify(big));
  // 4-bit catalog entries: weights from the Q4_K_M type mix (Q4_K + Q6_K), 4096 ctx fits the 2 GiB target for 1.7B
  const q4 = CATALOG.filter((e) => e.quant === 'Q4_K_M').map((e) => estimateMemory(e.cfg, 4096));
  assert.ok(q4[0].bytes < small.bytes - 220e6, JSON.stringify(q4[0]));
  assert.ok(q4[1].ctx === 4096 && q4[1].bytes < 1.75e9, JSON.stringify(q4[1]));
  assert.equal(sourceLabel(hfFileUrl('Qwen/Qwen3-0.6B-GGUF', 'a.gguf'), 'http://localhost:1'), 'Qwen/Qwen3-0.6B-GGUF');
  assert.equal(sourceLabel('/models/a.gguf', 'http://localhost:1'), 'this server');
});

test('models over 4 GiB: run with multi-memory (Tight fit, weights in several memories), else "needs multi-memory"', { skip: !existsSync(join(root, 'models', 'Qwen3.5-4B-Q8_0.gguf')) && 'needs models/Qwen3.5-4B-Q8_0.gguf' }, async () => {
  const { setMultiMemory, fitState, ctxOptions } = await import('../web/models.js');
  const blob = Object.assign(await openAsBlob(join(root, 'models', 'Qwen3.5-4B-Q8_0.gguf')), { name: 'Qwen3.5-4B-Q8_0.gguf' });
  try {
    setMultiMemory(true);
    const r = await checkModel(blob);
    assert.equal(r.ok, true, r.reason);
    const fit = fitState(r.cfg);
    assert.equal(fit.kind, 'tight');
    assert.equal(fit.ctx, 4096);
    assert.match(fit.reason, /split across 2 memories \(multi-memory\)/);
    assert.equal(ctxOptions(r.cfg).find((o) => o.ctx === 4096).fits, true);
    setMultiMemory(false);
    const no = await checkModel(blob);
    assert.equal(no.ok, false);
    assert.match(no.reason, /^Needs multi-memory: .*WebGPU backend or a smaller quant/);
    assert.equal(fitState(r.cfg).kind, 'bad');
    assert.match(fitState(r.cfg).reason, /lacks multi-memory/);
    assert.equal(ctxOptions(r.cfg).find((o) => o.ctx === 4096).fits, false);
    // with WebGPU (Safari): GPU-only instead of unsupported
    const g = await checkModel(blob, { webgpu: true });
    assert.deepEqual([g.ok, g.gpuOnly], [true, true]);
    assert.equal(fitState(r.cfg, undefined, { webgpu: true, tab: null }).kind, 'tight');
  } finally { setMultiMemory(true); }
});

test('no multi-memory (Safari): a dense model over 4 GB is GPU-only with WebGPU, through the per-tab budget; not supported without', async () => {
  const { setMultiMemory, fitState, ctxOptions } = await import('../web/models.js');
  const { tabMemoryLimit } = await import('../src/js/tab-memory.js');
  const SAFARI = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Safari/605.1.15';
  // Qwen3-14B Q6_K: ~12.1 GB of weights
  const cfg = { arch: 'qwen3', nLayers: 40, dim: 5120, hiddenDim: 17408, nHeads: 40, nKvHeads: 8, headDim: 128, valueDim: 128, vocabSize: 151936, ctxLen: 40960, tiedEmbeddings: false, fileType: 'Q6_K' };
  const def = tabMemoryLimit({ ua: SAFARI }), ram128 = tabMemoryLimit({ ua: SAFARI, ramGB: 128 });
  try {
    setMultiMemory(false);
    const cpu = fitState(cfg, undefined, { webgpu: false, tab: def });
    assert.equal(cpu.kind, 'bad');
    assert.match(cpu.reason, /lacks multi-memory\. Try the WebGPU backend/);
    // WebGPU: the tab budget decides (default 6 GB: over, overridable; Mac RAM 128 GB -> 12 GB: fits, tight)
    const over = fitState(cfg, undefined, { webgpu: true, tab: def });
    assert.deepEqual([over.kind, over.tab, over.overridable, over.gpu], ['bad', true, true, true]);
    assert.match(over.reason, /^Doesn't fit in Safari .* Needs ~12\.\d+ GB in this tab, over the ~6\.44 GB Safari budget\.$/);
    const fits = fitState(cfg, undefined, { webgpu: true, tab: ram128 });
    assert.deepEqual([fits.kind, fits.gpu, fits.ctx], ['tight', true, 4096]);
    assert.match(fits.reason, /^Close to Safari's per-tab memory limit .*Runs on the GPU only \(WebGPU, ~12\.\d+ GB\): one WebAssembly memory holds at most 4 GB and this browser lacks multi-memory, so the CPU engine can't load it\.$/);
    // no per-tab limit (a WebGPU browser without multi-memory): GPU-only, tight
    assert.equal(fitState(cfg, undefined, { webgpu: true, tab: null }).kind, 'tight');
    assert.equal(ctxOptions(cfg, [4096], 4, { webgpu: true })[0].fits, true);
    assert.equal(ctxOptions(cfg, [4096], 4, { webgpu: false })[0].fits, false);
  } finally { setMultiMemory(true); }
});

test('Qwen4 MoE (GPU first): catalog entry, fit states with / without WebGPU and multi-memory', async () => {
  const { CATALOG, fitState, GPU_ARCHS, setMultiMemory } = await import('../web/models.js');
  const e = CATALOG.find((x) => x.id === 'qwen4-35b-a3b-ud-q4_k_m');
  assert.ok(e && e.gpu && e.parts === 2 && GPU_ARCHS.includes(e.cfg.arch));
  const f = fitState(e.cfg, undefined, { webgpu: true });
  assert.equal(f.kind, 'tight');
  assert.ok(f.gpu);
  assert.match(f.reason, /Runs on the GPU.*otherwise the CPU \(WebAssembly\) engine/);
  const cpu = fitState(e.cfg, undefined, { webgpu: false });
  assert.equal(cpu.kind, 'tight');
  assert.equal(cpu.memories, 6);
  assert.match(cpu.reason, /No WebGPU here: runs on the CPU/);
  try {
    setMultiMemory(false);
    assert.equal(fitState(e.cfg, undefined, { webgpu: false }).kind, 'bad');
    assert.doesNotMatch(fitState(e.cfg, undefined, { webgpu: true }).reason, /CPU/);
  } finally { setMultiMemory(true); }
});

// Qwen4 files besides the catalog's (UD-Q8_K_XL, Q8_0, ...): the quick architecture peek let them through only after
// the qwen4exp fix, and their sizes come from the header (measured: results/quant-2026-12-08-m4-qwen4-largest.md)
const qwen4Dir = join(root, 'models', 'Qwen4-35B-A3B');
const qwen4Files = existsSync(qwen4Dir) ? readdirSync(qwen4Dir).filter((f) => /^Qwen4-.*-00001-of-\d+\.gguf$/.test(f)) : [];
test('local Qwen4 files pass the header check, sized from their weights', { skip: !qwen4Files.length && 'no Qwen4 files in models/Qwen4-35B-A3B/' }, async () => {
  const { fitState } = await import('../web/models.js');
  for (const f of qwen4Files) {
    const blob = await openAsBlob(join(qwen4Dir, f));
    for (const webgpu of [true, false]) {
      const r = await checkModel(Object.assign(blob, { name: f }), { webgpu });
      assert.equal(r.ok, true, `${f}: ${r.reason}`);
      assert.equal(r.cfg.arch, 'qwen4exp');
      assert.ok(r.cfg.gpuBytes > 20e9 && r.cfg.wasmBytes > 20e9, f);
    }
    const r = await checkModel(Object.assign(blob, { name: f }));
    if (/UD-Q8_K_XL/.test(f)) {
      // measured peaks 44 GB (WebGPU: BF16 matrices as f32) and 37 GB (wasm: BF16 re-quantized to Q8_0)
      assert.ok(r.cfg.gpuBytes > 43e9 && r.cfg.gpuBytes < 48e9, String(r.cfg.gpuBytes));
      assert.ok(r.cfg.wasmBytes > 36e9 && r.cfg.wasmBytes < 40e9, String(r.cfg.wasmBytes));
      assert.equal(fitState(r.cfg, undefined, { webgpu: false }).memories, 10); // measured: Q8_0 used 10
      assert.match(fitState(r.cfg, undefined, { webgpu: true }).reason, /needs ~4[5-9]\.\d+ GB of GPU memory \(a 45 GB\+ GPU, or an integrated GPU \/ Apple Silicon with 61 GB\+ of RAM/);
    }
  }
});

test('fitState: a larger Qwen4 file (UD-Q8_K_XL sizes) needs more GPU memory, wasm memories and expert-offload RAM than the catalog file', async () => {
  const { fitState } = await import('../web/models.js');
  const q4 = CATALOG.find((e) => e.cfg.arch === 'qwen4exp').cfg, GiB = 2 ** 30;
  const q8 = { ...q4, fileType: 'Q8_0', gpuBytes: q4.gpuBytes + 21.73e9, wasmBytes: 24.4e9 + 14.59e9 };
  const a = fitState(q4, undefined, { webgpu: true, gpu: null }), b = fitState(q8, undefined, { webgpu: true, gpu: null });
  assert.ok(b.bytes - a.bytes > 21e9, `${a.bytes} -> ${b.bytes}`);
  assert.equal(fitState(q4, undefined, { webgpu: false }).memories, 6);
  assert.equal(fitState(q8, undefined, { webgpu: false }).memories, 10);
  assert.match(fitState(q8, undefined, { webgpu: false }).reason, /split across 10 memories/);
  // a 24 GiB GPU: the catalog file fits whole, the larger one needs expert offload with more RAM for the expert copies
  const gpu = { bytes: 24 * GiB, source: 'settings' };
  assert.ok(!fitState(q4, undefined, { webgpu: true, gpu, deviceMemory: 8 }).offload);
  const off = fitState(q8, undefined, { webgpu: true, gpu, deviceMemory: 8 });
  assert.equal(off.offload, true);
  assert.ok(off.ram > 30e9, String(off.ram));
});

test('fitState: Qwen4 MoE on a GPU smaller than its weights -> expert offload (RAM shown), too little RAM -> not supported', async () => {
  const { fitState, setMultiMemory, setGpuMemory } = await import('../web/models.js');
  const cfg = CATALOG.find((e) => e.cfg.arch === 'qwen4exp').cfg, GiB = 2 ** 30;
  setMultiMemory(true);
  const at = (bytes, deviceMemory = 8) => fitState(cfg, undefined, { webgpu: true, deviceMemory, gpu: bytes == null ? null : { bytes, note: 'test' } });
  assert.equal(at(null).kind, 'tight'); // unknown size: runs on the GPU (all resident) as before
  assert.equal(at(null).offload, undefined);
  assert.equal(at(32 * GiB).offload, undefined);
  const o = at(16 * GiB);
  assert.equal(o.kind, 'tight');
  assert.equal(o.offload, true);
  assert.match(o.reason, /^GPU \+ offload: hottest experts on GPU, rest in RAM\. .* ~6\d% of the experts; needs ~21\.80 GB of free RAM/);
  assert.equal(at(16 * GiB, 4).kind, 'bad');
  assert.match(at(16 * GiB, 4).reason, /Not enough memory/);
  const cpu = at(3 * GiB); // too small even for offload: the CPU engine (multi-memory)
  assert.equal(cpu.memories, 6);
  assert.match(cpu.reason, /too small even for expert offload/);
  setGpuMemory({ bytes: 12 * GiB, note: 'set' }); // the default for the picker's calls
  assert.equal(fitState(cfg, undefined, { webgpu: true, deviceMemory: 8 }).offload, true);
  setGpuMemory(null);
});

test('Safari / WebKit: detection, per-tab budget, fit states and the Auto GPU budget cap', async () => {
  const { isWebKit, tabMemoryLimit, tabLimitText } = await import('../src/js/tab-memory.js');
  const { estimateGpuMemory } = await import('../src/js/gpu-memory.js');
  const { fitState, tabFit } = await import('../web/models.js');
  const GiB = 2 ** 30;
  const SAFARI = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Safari/605.1.15';
  const CHROME_MAC = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36';
  const FIREFOX_MAC = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:161.0) Gecko/20100101 Firefox/161.0';
  const IOS_CHROME = 'Mozilla/5.0 (iPhone; CPU iPhone OS 27_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/158.0 Mobile/15E148 Safari/604.1';
  assert.equal(isWebKit({ ua: SAFARI }), true);
  assert.equal(isWebKit({ ua: IOS_CHROME }), true, 'every iOS browser is WebKit');
  assert.equal(isWebKit({ ua: CHROME_MAC, multiMemory: true, gpuVendor: 'apple' }), false);
  assert.equal(isWebKit({ ua: FIREFOX_MAC, multiMemory: true, gpuVendor: 'apple' }), false);
  assert.equal(isWebKit({ ua: CHROME_MAC.replace('Chrome/158.0.0.0 ', '') }), true, 'Safari-like UA without Chrome');
  assert.equal(isWebKit({ ua: 'Node.js/22' }), false);
  assert.equal(tabMemoryLimit({ ua: CHROME_MAC }), null);
  const tab = tabMemoryLimit({ ua: SAFARI });
  assert.deepEqual(tab, { bytes: 6 * GiB, browser: 'Safari', limit: '~8–16 GB depending on RAM', source: 'default', note: 'default: Safari doesn\'t tell the page the Mac\'s RAM', ramGB: null });
  assert.equal(tabLimitText(tab), 'Doesn\'t fit in Safari (per-tab memory limit ~8–16 GB depending on RAM) — use Chrome or Firefox');
  assert.equal(tabMemoryLimit({ bytes: 3 * GiB, ua: CHROME_MAC }).bytes, 3 * GiB, 'an explicit budget applies anywhere');
  // the measured budget (web/safari-memory-probe.html) replaces the default
  globalThis.localStorage = { getItem: (k) => (k === 'llmwasm.safariBudgetGB' ? '5' : null) };
  try {
    const m = tabMemoryLimit({ ua: SAFARI });
    assert.deepEqual([m.bytes, m.source, m.note], [5 * GiB, 'measured', 'measured with the memory probe']);
    assert.equal(tabMemoryLimit({ ua: SAFARI, ramGB: 128 }).source, 'measured', 'a measured budget wins over the RAM size');
  } finally { delete globalThis.localStorage; }
  // P-amd-2: the Mac's RAM set by the user: above 16 GB the budget is 12 GB (WebKit's 16 GB limit - 4 GB headroom)
  const { safariTabLimitGB, safariBudgetGB } = await import('../src/js/tab-memory.js');
  assert.deepEqual([8, 16, 18, 128].map(safariTabLimitGB), [8, 8, 16, 16]);
  assert.deepEqual([8, 16, 18, 128].map(safariBudgetGB), [6, 6, 12, 12]);
  const big = tabMemoryLimit({ ua: SAFARI, ramGB: 128 });
  assert.deepEqual(big, { bytes: 12 * GiB, browser: 'Safari', limit: '~16 GB with 128 GB of RAM', source: 'ram', note: 'Mac RAM 128 GB: set by you', ramGB: 128 });
  assert.equal(tabLimitText(big), 'Doesn\'t fit in Safari (per-tab memory limit ~16 GB with 128 GB of RAM) — use Chrome or Firefox');
  assert.equal(tabMemoryLimit({ ua: SAFARI, ramGB: 16 }).bytes, 6 * GiB);
  globalThis.localStorage = { getItem: (k) => (k === 'llmwasm.safariRamGB' ? '64' : null) };
  try { assert.equal(tabMemoryLimit({ ua: SAFARI }).bytes, 12 * GiB, 'the stored RAM size'); } finally { delete globalThis.localStorage; }

  // Qwen4: over the budget whether on the GPU, with expert offload or on the CPU -> doesn't fit, overridable
  const q4 = CATALOG.find((e) => e.cfg.arch === 'qwen4exp').cfg;
  for (const gpu of [null, { bytes: 6 * GiB }]) {
    const f = fitState(q4, undefined, { webgpu: true, deviceMemory: 8, gpu, tab });
    assert.equal(f.kind, 'bad');
    assert.equal(f.tab, true);
    assert.equal(f.overridable, true);
    assert.match(f.reason, /^Doesn't fit in Safari \(per-tab memory limit ~8–16 GB depending on RAM\) — use Chrome or Firefox\. Needs ~\d+\.\d+ GB in this tab, over the ~6\.44 GB Safari budget\.$/);
  }
  assert.equal(fitState(q4, undefined, { webgpu: true, deviceMemory: 8, tab: null }).kind, 'tight', 'Chrome: unchanged');
  // dense models: well under -> unchanged; near the budget -> tight; over -> doesn't fit
  const small = CATALOG.find((e) => e.id === 'qwen3-0.6b-q8_0').cfg;
  assert.deepEqual(fitState(small, undefined, { tab }), fitState(small, undefined, { tab: null }));
  assert.equal(tabFit(4 * GiB, tab), null);
  assert.equal(tabFit(5 * GiB, tab).kind, 'tight');
  assert.match(tabFit(5 * GiB, tab).reason, /^Close to Safari's per-tab memory limit \(~8–16 GB depending on RAM\): needs ~5\.37 GB of the ~6\.44 GB Safari budget; Safari may close the tab/);
  assert.equal(tabFit(7 * GiB, tab).kind, 'bad');
  // Settings -> GPU memory budget Auto: capped at the tab budget on Safari (unified-memory Apple GPU otherwise uncapped)
  assert.deepEqual(estimateGpuMemory({ vendor: 'apple', architecture: 'metal-3' }), { bytes: null, unified: true, source: 'unified', note: 'integrated GPU / unified memory: shares system RAM' });
  const capped = estimateGpuMemory({ vendor: 'apple' }, { tab });
  assert.equal(capped.bytes, 6 * GiB);
  assert.equal(capped.source, 'tab-limit');
  assert.equal(estimateGpuMemory({ vendor: 'nvidia' }, { tab: { bytes: 12 * GiB, browser: 'x' } }).bytes, 8 * GiB, 'a smaller GPU estimate stays');
});

test('engine: a model over the per-tab memory budget is refused before anything is allocated (tabMemory: false loads it)', async () => {
  const { createEngine } = await import('../src/js/engine.js');
  const file = join(root, 'models', 'Qwen3-0.6B-Q8_0.gguf');
  if (!existsSync(file)) return;
  await assert.rejects(createEngine({ model: file, backend: 'wasm', threads: 1, tabMemory: 512 * 2 ** 20 }), (e) => e.code === 'tab-memory' && /^Doesn't fit in this browser \(per-tab memory limit ~0\.5 GB\): this model needs ~0\.9 GB/.test(e.message));
  const e = await createEngine({ model: file, backend: 'wasm', threads: 1, ctx: 256, tabMemory: false });
  await e.dispose();
});
