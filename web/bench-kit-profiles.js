// Benchmark kit: model files and machine profiles (one source of truth for web/bench-kit.js,
// scripts/get-models.mjs, scripts/native-bench.mjs and scripts/kit-report.mjs; plain data, no imports).
//
// A model's files are downloaded from Hugging Face (https://huggingface.co/<repo>/resolve/main/<path>) to
// models/<local> (sizes and sha256 = the Hub's LFS metadata). The kit server serves them as /models/<local>.

const GiB = 2 ** 30;

export const MODELS = {
  'qwen3-0.6b-q8_0': {
    name: 'Qwen3-0.6B Q8_0', arch: 'qwen3',
    files: [{ local: 'Qwen3-0.6B-Q8_0.gguf', repo: 'Qwen/Qwen3-0.6B-GGUF', path: 'Qwen3-0.6B-Q8_0.gguf', size: 639446688, sha256: '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031' }],
  },
  'qwen3.5-0.8b-q8_0': {
    name: 'Qwen3.5-0.8B Q8_0', arch: 'qwen35', mmproj: 'qwen3.5-0.8b-mmproj-f16',
    files: [{ local: 'Qwen3.5-0.8B-Q8_0.gguf', repo: 'unsloth/Qwen3.5-0.8B-GGUF', path: 'Qwen3.5-0.8B-Q8_0.gguf', size: 811843840, sha256: '0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c' }],
  },
  'qwen3.5-0.8b-mmproj-f16': {
    name: 'Qwen3.5-0.8B vision projector (mmproj F16)', projector: true,
    files: [{ local: 'Qwen3.5-0.8B-mmproj-F16.gguf', repo: 'unsloth/Qwen3.5-0.8B-GGUF', path: 'mmproj-F16.gguf', size: 204987232, sha256: '56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453' }],
  },
  'qwen3-1.7b-q4_k_m': {
    name: 'Qwen3-1.7B Q4_K_M', arch: 'qwen3',
    files: [{ local: 'Qwen3-1.7B-Q4_K_M.gguf', repo: 'unsloth/Qwen3-1.7B-GGUF', path: 'Qwen3-1.7B-Q4_K_M.gguf', size: 1107409472, sha256: 'b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897' }],
  },
  'qwen3.5-2b-q4_k_m': {
    name: 'Qwen3.5-2B Q4_K_M', arch: 'qwen35',
    files: [{ local: 'Qwen3.5-2B-Q4_K_M.gguf', repo: 'unsloth/Qwen3.5-2B-GGUF', path: 'Qwen3.5-2B-Q4_K_M.gguf', size: 1280835840, sha256: 'aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223' }],
  },
  'qwen3.5-4b-q4_k_m': {
    name: 'Qwen3.5-4B Q4_K_M', arch: 'qwen35',
    files: [{ local: 'Qwen3.5-4B-Q4_K_M.gguf', repo: 'unsloth/Qwen3.5-4B-GGUF', path: 'Qwen3.5-4B-Q4_K_M.gguf', size: 2740937888, sha256: '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4' }],
  },
  'qwen3.5-4b-q8_0': {
    // 4.5 GB: over wasm32's 4 GiB -> the wasm engine needs multi-memory (not in Safari)
    name: 'Qwen3.5-4B Q8_0', arch: 'qwen35', multiMemory: true,
    files: [{ local: 'Qwen3.5-4B-Q8_0.gguf', repo: 'unsloth/Qwen3.5-4B-GGUF', path: 'Qwen3.5-4B-Q8_0.gguf', size: 4482403488, sha256: '10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1' }],
  },
  'qwen4-35b-a3b-ud-q4_k_m': {
    // M6: MoE, 256 experts / 8 active; split GGUF (the 11.5 GB second part is the n-gram table, read 16 rows per token).
    // WebGPU: ~22 GB of GPU buffers (expert offload under a smaller budget: + ~22 GB of RAM for the expert copies);
    // wasm: 6 memories, ~24 GB of RAM (multi-memory). Dense attention is exact up to 2048 tokens -> ctx 2048.
    name: 'Qwen4-35B-A3B UD-Q4_K_M', arch: 'qwen4exp', multiMemory: true, moe: true, ctx: 2048, minRamGiB: { 'llmwasm-webgpu': 30, llmwasm: 36 },
    files: [
      { local: 'Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', repo: 'unsloth/Qwen4-35B-A3B-GGUF', path: 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', size: 23664328800, sha256: 'd37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433' },
      { local: 'Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf', repo: 'unsloth/Qwen4-35B-A3B-GGUF', path: 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf', size: 11520258240, sha256: '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' },
    ],
  },
};
export const modelBytes = (id) => MODELS[id].files.reduce((a, f) => a + f.size, 0);
export const modelUrl = (id) => '/models/' + MODELS[id].files[0].local.split('/').map(encodeURIComponent).join('/');
export const hfUrl = (f) => `https://huggingface.co/${f.repo}/resolve/main/${f.path}`;

const ALL3 = ['llmwasm', 'llmwasm-webgpu', 'wllama'], OURS = ['llmwasm', 'llmwasm-webgpu'];
// One browser run per model: engines x threads x runs (interleaved), plus optional regimes / vision steps.
// estMin: rough minutes (measured on a Ryzen AI 7 PRO 350 laptop: minimal profile 7.7 min, Qwen4 ~2 min per load + run).
const BASELINE = { model: 'qwen3-0.6b-q8_0', engines: ALL3, threads: [1, 4, 8, 'auto'], runs: 3, regimes: true, estMin: 8,
  note: 'cross-machine baseline: every engine, threads 1/4/8/auto, prefill sweep, decode at depth, in-cache kernels' };
const QWEN35_08 = { model: 'qwen3.5-0.8b-q8_0', engines: ALL3, threads: ['auto'], runs: 3, vision: true, estMin: 4, note: '+ image encode (768x768, 576 tokens) with the F16 mmproj' };
const LARGER = [
  { model: 'qwen3-1.7b-q4_k_m', engines: ALL3, threads: ['auto'], runs: 3, estMin: 3 },
  { model: 'qwen3.5-2b-q4_k_m', engines: OURS, threads: ['auto'], runs: 3, estMin: 3 },
  { model: 'qwen3.5-4b-q4_k_m', engines: OURS, threads: ['auto'], runs: 3, estMin: 4 },
  { model: 'qwen3.5-4b-q8_0', engines: OURS, threads: ['auto'], runs: 3, estMin: 5, note: 'wasm: 2 memories (multi-memory; skipped in Safari)' },
];
// Qwen4: the same-origin /models URL is read with HTTP Range requests (no OPFS copy), so there is no first-visit step;
// each load reads 22+ GB (30-110 s), hence 2 runs.
const QWEN4 = { model: 'qwen4-35b-a3b-ud-q4_k_m', engines: ['llmwasm-webgpu', 'llmwasm'], threads: ['auto'], runs: 2, firstVisit: false, estMin: 12 };

export const PROFILES = {
  minimal: {
    title: 'Minimal (any machine): Qwen3-0.6B Q8_0 + Qwen3.5-0.8B Q8_0 (+ vision)',
    gpuBudget: 'auto', downloads: ['qwen3-0.6b-q8_0', 'qwen3.5-0.8b-q8_0', 'qwen3.5-0.8b-mmproj-f16'],
    models: [BASELINE, QWEN35_08],
    native: { backend: { win32: 'cpu', darwin: 'metal', linux: 'cpu' } },
  },
  '4090': {
    title: 'Intel + RTX 4090 laptop GPU (16 GB VRAM), Windows: Chrome + Edge',
    // WebGPU reports no memory size; Auto assumes 8 GB for NVIDIA (src/js/gpu-memory.js) -> set the real size minus ~1 GB
    gpuBudget: 15 * GiB, expectGpuVendor: 'nvidia',
    downloads: ['qwen3-0.6b-q8_0', 'qwen3.5-0.8b-q8_0', 'qwen3.5-0.8b-mmproj-f16', 'qwen3-1.7b-q4_k_m', 'qwen3.5-2b-q4_k_m', 'qwen3.5-4b-q4_k_m', 'qwen3.5-4b-q8_0', 'qwen4-35b-a3b-ud-q4_k_m'],
    models: [BASELINE, QWEN35_08, ...LARGER, { ...QWEN4, note: 'WebGPU with expert offload (GPU memory budget 15 GB: ~2/3 of the experts on the GPU, all of them in RAM); wasm: 6 memories (needs >= 36 GB RAM)' }],
    // llama.cpp CUDA: Qwen4 needs ~23 GB with every layer on the GPU (> 16 GB): --n-cpu-moe n keeps the experts of the
    // first n layers in RAM (0.47-0.49 GB per layer): 16 -> ~15.4 GB (tight), 20 -> ~13.4 GB, 30 -> ~8.5 GB
    native: { backend: { win32: 'cuda', linux: 'cuda' }, nCpuMoe: [16, 20, 30] },
  },
  m4: {
    title: 'Apple M4 (Max), ~128 GB unified memory, macOS: Safari 26 + Chrome + Firefox',
    gpuBudget: Infinity, expectGpuVendor: 'apple',
    downloads: ['qwen3-0.6b-q8_0', 'qwen3.5-0.8b-q8_0', 'qwen3.5-0.8b-mmproj-f16', 'qwen3-1.7b-q4_k_m', 'qwen3.5-2b-q4_k_m', 'qwen3.5-4b-q4_k_m', 'qwen3.5-4b-q8_0', 'qwen4-35b-a3b-ud-q4_k_m'],
    models: [BASELINE, QWEN35_08, ...LARGER, { ...QWEN4, note: 'everything resident (unified memory, no offload); wasm: 6 memories (not in Safari: no multi-memory)' }],
    native: { backend: { darwin: 'metal' }, nCpuMoe: [0] },
  },
  'strix-halo': {
    // unified memory, so no expert offload; on Windows / Linux the GPU can use system RAM beyond the BIOS's VRAM carve-out
    title: 'AMD Strix Halo (Ryzen AI Max, 64-128 GB unified memory), Windows / Linux: Chrome + Edge',
    gpuBudget: Infinity, expectGpuVendor: 'amd',
    downloads: ['qwen3-0.6b-q8_0', 'qwen3.5-0.8b-q8_0', 'qwen3.5-0.8b-mmproj-f16', 'qwen3-1.7b-q4_k_m', 'qwen3.5-2b-q4_k_m', 'qwen3.5-4b-q4_k_m', 'qwen3.5-4b-q8_0', 'qwen4-35b-a3b-ud-q4_k_m'],
    models: [BASELINE, QWEN35_08, ...LARGER, { ...QWEN4, note: 'everything resident (unified memory, no offload; ~35 GB of GPU memory with the n-gram table); wasm: 6 memories' }],
    native: { backend: { win32: 'vulkan', linux: 'vulkan' }, nCpuMoe: [0] },
  },
  'm4-gpu': {
    // ~10 min: llm.wasm WebGPU only, for validating Apple / Metal WebGPU tuning on the M4 (and any GPU): decode / prefill,
    // the autotune's picks (matvec / matmul tiles) and a per-kernel GPU-time breakdown (timestamp queries) per model
    title: 'GPU subset (~10 min): llm.wasm WebGPU on Qwen3-0.6B, Qwen3.5-0.8B, Qwen4-35B-A3B + autotune picks + per-kernel profile',
    gpuBudget: Infinity, expectGpuVendor: 'apple',
    downloads: ['qwen3-0.6b-q8_0', 'qwen3.5-0.8b-q8_0', 'qwen4-35b-a3b-ud-q4_k_m'],
    models: [
      { model: 'qwen3-0.6b-q8_0', engines: ['llmwasm-webgpu'], threads: ['auto'], runs: 3, regimes: true, gpuProfile: true, estMin: 2, note: '+ prefill sweep / depth, per-kernel profile' },
      { model: 'qwen3.5-0.8b-q8_0', engines: ['llmwasm-webgpu'], threads: ['auto'], runs: 3, gpuProfile: true, estMin: 2, note: '+ per-kernel profile' },
      { ...QWEN4, engines: ['llmwasm-webgpu'], gpuProfile: true, estMin: 5, note: 'WebGPU, everything resident; + per-kernel profile' },
    ],
    native: { backend: { darwin: 'metal' }, nCpuMoe: [0] },
  },
};
export const profileDownloadBytes = (p) => PROFILES[p].downloads.reduce((a, id) => a + modelBytes(id), 0);
