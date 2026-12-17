// Model discovery for the chat UI: curated catalog, models served by the dev server (/api/models),
// Hugging Face search, and GGUF compatibility checks that read only the file header (HTTP Range
// requests / Blob.slice). No DOM here (unit-tested in Node).
import { parseGGUFHeader, NeedMoreDataError, modelConfig, inprojParts, ARCHS } from '../src/js/gguf.js';
import { planMemory, chooseCtx, HARD_LIMIT, SOFT_LIMIT } from '../src/js/model.js';
import { SUPPORTED_TYPES } from '../src/js/quants.js';
import { hasMultiMemory } from '../src/js/features.js';
import { tabMemoryLimit, tabLimitText } from '../src/js/tab-memory.js';

// WebAssembly multi-memory: models over one 4 GiB wasm32 memory can still run (weights split across memories)
let multiMemory = hasMultiMemory();
/** Override the multi-memory detection (tests). */
export const setMultiMemory = (on) => { multiMemory = !!on; };
const memOpt = () => (multiMemory ? 'auto' : 1);
const GB4 = 'one WebAssembly memory holds at most 4 GB';

export const HF = 'https://huggingface.co';
const MB = 1e6;

const QWEN3_BASE = { arch: 'qwen3', nHeads: 16, nKvHeads: 8, headDim: 128, valueDim: 128, vocabSize: 151936, ctxLen: 40960, tiedEmbeddings: true };
// Qwen3.5-0.8B: 24 layers, every 4th full attention (gated, partial RoPE), the others Gated DeltaNet
const QWEN35_08B = {
  arch: 'qwen35', nLayers: 24, dim: 1024, nHeads: 8, nKvHeads: 2, headDim: 256, valueDim: 256, hiddenDim: 3584, vocabSize: 248320,
  ctxLen: 262144, tiedEmbeddings: true, ropeDims: 64, attnGate: true,
  layerTypes: Array.from({ length: 24 }, (_, i) => ((i + 1) % 4 ? 'deltanet' : 'attn')),
  ssm: { convKernel: 4, headK: 128, headV: 128, nK: 16, nV: 16, inner: 2048, convDim: 6144 },
};

// vision projector of the Qwen3.5-0.8B entries (downloaded when the first image is attached; Q8_0: the encoders
// quantize F16 projectors to Q8_0 anyway, so this is the smallest download with the same result)
const QWEN35_08B_MMPROJ = { repo: 'ggml-org/Qwen3.5-0.8B-GGUF', file: 'mmproj-Qwen3.5-0.8B-Q8_0.gguf', size: 115923616 };
// Qwen4-35B-A3B's projector (qwen3vl_merger, 27 blocks, 0.45 B parameters; the repo has F16 / BF16 / F32 only)
const QWEN4_MMPROJ = { repo: 'unsloth/Qwen4-35B-A3B-GGUF', file: 'mmproj-F16.gguf', size: 899283200 };

// Qwen4-35B-A3B (arch qwen4exp: MoE, 256 experts / 8 active, hyper-connections, PLE n-gram embeddings): GPU first
// (~23.7 GB of WebGPU buffers incl. activations; the 11 GB n-gram table stays in the file and 16 rows are read per
// token); without WebGPU the CPU engine runs it with the weights over 6 WebAssembly memories (~23.8 GB, multi-memory).
// (sizes at a 2,048-token context; the default context is 16,384 tokens - QSA sparse attention - and each token of
// context adds ~26 KB: f16 K / V of the 10 attention layers + the MTP block's + the indexer's raw / pooled keys;
// + 0.6 GB: the MTP draft block of speculative decoding, on by default)
const QWEN4_MTP_BYTES = 0.6e9, QWEN4_GPU_BYTES = 23.7e9 + QWEN4_MTP_BYTES, QWEN4_WASM_BYTES = 23.8e9 + QWEN4_MTP_BYTES, QWEN4_CTX = 16384, QWEN4_TOKEN_BYTES = 26624;
const q4ctx = (ctx, cfg) => Math.min(ctx || QWEN4_CTX, cfg.ctxLen || QWEN4_CTX);
const q4grow = (c) => (c - 2048) * QWEN4_TOKEN_BYTES;
const QWEN4_35B = { arch: 'qwen4exp', nLayers: 40, dim: 2048, nHeads: 16, nKvHeads: 2, headDim: 256, valueDim: 256, hiddenDim: 512, vocabSize: 248320, ctxLen: 1048576, tiedEmbeddings: false, gpuBytes: QWEN4_GPU_BYTES };
/** Architectures that run on the GPU by default and need ~24 GB either way (see fitState). */
export const GPU_ARCHS = ['qwen4exp'];
// Expert offload (src/js/webgpu-offload.js) for GPUs smaller than that (no MTP block): ~3.4 GB of non-expert weights, KV
// cache and activations stay on the GPU, 20.3 GB of experts (GPU layout) are cached by use; every expert is copied to RAM
const QWEN4_EXPERT_BYTES = 20.3e9, QWEN4_FIXED_BYTES = 3.4e9 + 0.27e9, QWEN4_OFFLOAD_MIN = QWEN4_FIXED_BYTES + 1.3e9, QWEN4_HOST_BYTES = 20.3e9 + 1.5e9;
// The sizes above are the catalog file's (UD-Q4_K_M, whose weights take 23.72 GB on the GPU and 23.55 GB in wasm). Another
// Qwen4 file (UD-Q8_K_XL, Q8_0, ...) adds its own weight difference, from the header (qwen4Weights): measured on the M4
// Max, UD-Q8_K_XL peaks at 44 GB on WebGPU (estimate 45.5) and 37 GB in wasm (38.1); results/quant-2026-12-08-m4-qwen4-largest.md
const QWEN4_Q4_GPU_WEIGHTS = 23.72e9, QWEN4_Q4_WASM_WEIGHTS = 23.55e9;
/** A Qwen4 config's GPU / wasm bytes at a 2,048-token context, scale vs the catalog file, and wasm memories. */
function qwen4Size(cfg) {
  const gpu = cfg.gpuBytes ?? QWEN4_GPU_BYTES, wasm = cfg.wasmBytes ?? QWEN4_WASM_BYTES;
  return { gpu, wasm, scale: gpu / QWEN4_GPU_BYTES, memories: Math.ceil(wasm / 2 ** 32) };
}
/**
 * Weight bytes of a Qwen4 file on each backend, from its header (the n-gram table excluded: it stays in the file):
 * F16 / BF16 / F32 matrices are stored as f32 on the GPU and re-quantized to Q8_0 by the wasm loader.
 */
function qwen4Weights(tensors) {
  const FLOAT = new Set(['F32', 'F16', 'BF16']);
  let gpu = 0, wasm = 0;
  for (const t of tensors) {
    if (t.name === 'per_layer_token_embd.weight') continue;
    const float = t.dims.length >= 2 && FLOAT.has(t.typeName);
    gpu += float ? t.nelements * 4 : t.nbytes;
    wasm += float ? (t.nelements * 34) / 32 : t.nbytes;
  }
  return { gpu, wasm };
}
// GPU memory for those fits: { bytes (null = no cap / unknown), source, note } - app.js sets it from Settings -> GPU memory
// budget or the adapter estimate (src/js/gpu-memory.js)
let gpuMemory = null;
export const setGpuMemory = (m) => { gpuMemory = m || null; };
// per-tab memory budget of this browser (Safari / WebKit: tab-memory.js tabMemoryLimit) or null
let tabLimit = tabMemoryLimit({ multiMemory });
/** Override the per-tab memory budget (tests; app.js once the adapter vendor is known): { bytes, browser, limit } | null. */
export const setTabLimit = (t) => { tabLimit = t || null; };
export const getTabLimit = () => tabLimit;
const TAB_TIGHT = 0.75; // "Tight fit" above this share of the tab budget

/** Weight files this engine runs (file-name tags; the header check is authoritative). */
export const SUPPORTED_QUANTS = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q5_K_S', 'Q4_K_M', 'Q4_K_S', 'Q4_0', 'Q4_1', 'IQ4_XS', 'IQ4_NL',
  'Q3_K_L', 'Q3_K_M', 'Q3_K_S', 'Q2_K', 'Q2_K_L'];
export const RUNS = 'this engine runs Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, IQ4_XS / IQ4_NL, Q3_K and Q2_K files';
/** Codebook quants (IQ1_* / IQ2_* / IQ3_*: 256-512-entry grids of 8-value vectors): not supported (docs/future-ideas.md). */
export const CODEBOOK_TYPES = /^IQ[123]_/;
const CODEBOOK_REASON = 'IQ1 / IQ2 / IQ3 codebook quants aren\'t supported yet';

/**
 * Curated models known to work with this engine (cfg = dims from the GGUF, for RAM estimates).
 * family groups them in the picker; caps: what the model can do besides text ('images', 'tools');
 * default: the "Start here" model (DEFAULT_ID).
 */
export const CATALOG = [
  {
    id: 'qwen3-0.6b-q8_0', name: 'Qwen3-0.6B', quant: 'Q8_0', repo: 'Qwen/Qwen3-0.6B-GGUF', file: 'Qwen3-0.6B-Q8_0.gguf',
    size: 639446688, supported: true, family: 'qwen3', caps: ['tools'], blurb: 'Fastest. Good for quick questions, rewriting and simple code.',
    cfg: { ...QWEN3_BASE, nLayers: 28, dim: 1024, hiddenDim: 3072, fileType: 'Q8_0' },
  },
  {
    id: 'qwen3-1.7b-q8_0', name: 'Qwen3-1.7B', quant: 'Q8_0', repo: 'Qwen/Qwen3-1.7B-GGUF', file: 'Qwen3-1.7B-Q8_0.gguf',
    size: 1834426016, supported: true, family: 'qwen3', caps: ['tools'], blurb: 'Noticeably smarter, about 3× slower; needs more memory.',
    cfg: { ...QWEN3_BASE, nLayers: 28, dim: 2048, hiddenDim: 6144, fileType: 'Q8_0' },
  },
  {
    id: 'qwen3-0.6b-q4_k_m', name: 'Qwen3-0.6B', quant: 'Q4_K_M', repo: 'unsloth/Qwen3-0.6B-GGUF', file: 'Qwen3-0.6B-Q4_K_M.gguf',
    size: 396705472, supported: true, family: 'qwen3', caps: ['tools'], blurb: '4-bit: ~40% smaller download and ~1.4× faster replies, slightly less accurate.',
    cfg: { ...QWEN3_BASE, nLayers: 28, dim: 1024, hiddenDim: 3072, fileType: 'Q4_K_M' },
  },
  {
    id: 'qwen3-1.7b-q4_k_m', name: 'Qwen3-1.7B', quant: 'Q4_K_M', repo: 'unsloth/Qwen3-1.7B-GGUF', file: 'Qwen3-1.7B-Q4_K_M.gguf',
    size: 1107409472, supported: true, family: 'qwen3', caps: ['tools'], blurb: 'The smarter model at 4-bit: 1.1 GB instead of 1.8 GB, faster than its Q8_0.',
    cfg: { ...QWEN3_BASE, nLayers: 28, dim: 2048, hiddenDim: 6144, fileType: 'Q4_K_M' },
  },
  {
    id: 'qwen3.5-0.8b-q8_0', name: 'Qwen3.5-0.8B', quant: 'Q8_0', repo: 'unsloth/Qwen3.5-0.8B-GGUF', file: 'Qwen3.5-0.8B-Q8_0.gguf',
    size: 811843840, supported: true, family: 'qwen35', caps: ['images', 'tools'], default: true,
    blurb: 'Understands images, picks the right tool most reliably, and long chats need little memory.',
    cfg: { ...QWEN35_08B, fileType: 'Q8_0' }, mmproj: QWEN35_08B_MMPROJ,
  },
  {
    id: 'qwen3.5-0.8b-q4_k_m', name: 'Qwen3.5-0.8B', quant: 'Q4_K_M', repo: 'unsloth/Qwen3.5-0.8B-GGUF', file: 'Qwen3.5-0.8B-Q4_K_M.gguf',
    size: 532517120, supported: true, family: 'qwen35', caps: ['images', 'tools'], blurb: 'Qwen3.5 at 4-bit: smaller download, faster replies. Understands images.',
    cfg: { ...QWEN35_08B, fileType: 'Q4_K_M' }, mmproj: QWEN35_08B_MMPROJ,
  },
  {
    id: 'qwen4-35b-a3b-ud-q4_k_m', name: 'Qwen4-35B-A3B', quant: 'UD-Q4_K_M', repo: 'unsloth/Qwen4-35B-A3B-GGUF',
    file: 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', path: 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', parts: 2,
    size: 23664328800 + 11520258240, supported: true, family: 'qwen4', caps: ['images', 'tools'], gpu: true,
    blurb: 'Much smarter MoE model (35B, 3B active per token): best on the GPU; needs ~24 GB of GPU, unified or free RAM; a 35 GB download. Understands images.',
    cfg: { ...QWEN4_35B, fileType: 'Q4_K_M' }, mmproj: QWEN4_MMPROJ,
  },
];
/** The model new visitors start with (see CATALOG). */
export const DEFAULT_ID = 'qwen3.5-0.8b-q8_0';
export const DEFAULT_ENTRY = CATALOG.find((e) => e.id === DEFAULT_ID);
/** Picker groups, in display order. */
export const FAMILIES = [
  { id: 'qwen35', title: 'Qwen3.5 (text + images)' },
  { id: 'qwen4', title: 'Qwen4 (large MoE, text + images, GPU)' },
  { id: 'qwen3', title: 'Qwen3 (text)' },
];
/** The catalog entry of a model file name (+ size when known), or undefined. */
export const catalogEntry = (name, size) => CATALOG.find((e) => e.file === fileName(name || '') && (!size || e.size === size));

/**
 * How well a model fits here, at the context it would get (`ctx` = the saved value, undefined = Auto):
 * { kind: 'ok' | 'tight' | 'bad', bytes, ctx, capped, reason }. tight = over the ~2 GB target, Auto had to
 * shorten the context to fit, or it needs more than half the RAM the device reports; bad = over the 4 GiB limit.
 */
export function fitState(cfg, ctx, { deviceMemory = globalThis.navigator?.deviceMemory, webgpu = !!globalThis.navigator?.gpu, gpu = gpuMemory, tab = tabLimit } = {}) {
  if (GPU_ARCHS.includes(cfg.arch)) {
    // GPU-first models: WebGPU can't report the GPU's memory, so this is at best a "tight" fit; a GPU known (Settings,
    // adapter heaps) or assumed (discrete GPUs) to be smaller runs it with expert offload; without WebGPU (or when the
    // GPU is too small even for that) the CPU engine runs it with the weights split across WebAssembly memories
    const q = qwen4Size(cfg), c = q4ctx(ctx, cfg), bytes = q.gpu + q4grow(c), wasmBytes = q.wasm + q4grow(c);
    // Safari: GPU buffers and the expert offload's RAM copies all count against the tab's memory limit
    const tf = tabFit(Math.min(bytes, wasmBytes), tab);
    if (tf) return { ...tf, ctx: c, capped: false, memories: 0, gpu: webgpu };
    const cpu = `the CPU (WebAssembly) engine with the weights split across ${q.memories} memories (multi-memory) and ~${fmtSize(wasmBytes)} of free RAM`;
    const small = webgpu && gpu?.bytes > 0 && gpu.bytes < bytes;
    // expert offload: the fixed part and the experts grow with the file's weights
    const fixed = QWEN4_FIXED_BYTES * q.scale, experts = QWEN4_EXPERT_BYTES * q.scale;
    if (small && gpu.bytes >= QWEN4_OFFLOAD_MIN * q.scale + q4grow(c)) {
      const ram = QWEN4_HOST_BYTES * q.scale, gpuText = `${fmtSize(gpu.bytes)} of GPU memory${gpu.note ? ` (${gpu.note})` : ''}`;
      // navigator.deviceMemory is a power of two capped at 8: only "less than 8 GB" is conclusive
      if (deviceMemory > 0 && deviceMemory < 8 && ram > deviceMemory * 2 ** 30 * 2) {
        return { kind: 'bad', bytes, ctx: c, capped: false, memories: 0, gpu: true, offload: true,
          reason: `Not enough memory: ${gpuText} holds only part of this MoE model and the rest needs ~${fmtSize(ram)} of free RAM; this device reports ${deviceMemory} GB.` };
      }
      const pct = Math.max(1, Math.min(99, Math.round((100 * (gpu.bytes - fixed - q4grow(c))) / experts)));
      return { kind: 'tight', bytes: gpu.bytes, ram, ctx: c, capped: false, memories: 0, gpu: true, offload: true,
        reason: `GPU + offload: hottest experts on GPU, rest in RAM. ${gpuText} hold the attention and shared weights and ~${pct}% of the experts; needs ~${fmtSize(ram)} of free RAM for the expert copies (slower than all on the GPU; set the real size in Settings → GPU memory).` };
    }
    if (webgpu && !small) {
      return { kind: 'tight', bytes, ctx: c, capped: false, memories: 0, gpu: true,
        reason: `Runs on the GPU: needs ~${fmtSize(bytes)} of GPU memory (a ${Math.round(24 * q.scale)} GB+ GPU, or an integrated GPU / Apple Silicon with ${Math.round(32 * q.scale)} GB+ of RAM; smaller GPUs keep part of the experts in RAM)${multiMemory ? `; otherwise ${cpu} (slower prompt processing)` : ''}.` };
    }
    if (!multiMemory) return { kind: 'bad', bytes, ctx: c, capped: false, memories: 0, reason: `Needs WebGPU (~${fmtSize(bytes)} of GPU memory, or ${fmtSize(QWEN4_OFFLOAD_MIN * q.scale)}+ with expert offload) or WebAssembly multi-memory; ${webgpu ? 'the GPU is too small and this browser lacks multi-memory' : 'this browser has neither'}.` };
    return { kind: 'tight', bytes: wasmBytes, ctx: c, capped: false, memories: q.memories, reason: `${webgpu ? `The GPU (${fmtSize(gpu.bytes)}) is too small even for expert offload` : 'No WebGPU here'}: runs on ${cpu}.` };
  }
  const est = estimateMemory(cfg, ctx);
  const target = Math.min(4096, cfg.ctxLen || 4096);
  const capped = !ctx && est.ctx < target;
  if (est.bytes > HARD_LIMIT && est.memories < 2) {
    if (!webgpu) return { kind: 'bad', ...est, capped, reason: `Needs ~${fmtSize(est.bytes)} of memory; ${GB4} and this browser lacks multi-memory. Try the WebGPU backend or a smaller quant.` };
    // WebGPU keeps the weights in GPU buffers, so only the CPU engine is held to one 4 GB memory (Safari: GPU-only,
    // through the per-tab budget like any other model)
    const g = gpuDense(cfg, ctx);
    const gtf = tabFit(g.bytes, tab);
    if (gtf?.kind === 'bad') return { ...g, ...gtf, gpu: true };
    return { kind: 'tight', ...g, gpu: true, reason: `${gtf ? `${gtf.reason} ` : ''}Runs on the GPU only (WebGPU, ~${fmtSize(g.bytes)}): ${GB4} and this browser lacks multi-memory, so the CPU engine can't load it.` };
  }
  const tf = tabFit(est.bytes, tab);
  if (tf?.kind === 'bad') return { ...est, capped, ...tf };
  const tightRam = deviceMemory > 0 && est.bytes > deviceMemory * 2 ** 30 / 2;
  const reason = est.memories > 1 ? `Needs ~${fmtSize(est.bytes)}, more than the 4 GB of one WebAssembly memory: the weights are split across ${est.memories} memories (multi-memory). Needs that much free RAM.`
    : est.clamped ? `The saved context doesn't fit; it would be reduced to ${est.ctx.toLocaleString('en-US')} tokens.`
    : capped ? `Context capped at ${est.ctx.toLocaleString('en-US')} tokens to fit browser memory.`
      : tf ? tf.reason
        : est.bytes > SOFT_LIMIT ? `Needs ~${fmtSize(est.bytes)}, more than the ~2 GB that works on most devices; it may fail to load.`
          : tightRam ? `Needs ~${fmtSize(est.bytes)}; this device reports ${deviceMemory} GB of RAM.` : '';
  return { kind: reason ? 'tight' : 'ok', ...est, capped, reason };
}

// A dense model on WebGPU only (no multi-memory): its weights + 256 MiB, the footprint the engine checks against the
// per-tab budget before it loads (tab-memory.js checkTabMemory), without the one-memory cap of the CPU engine
function gpuDense(cfg, ctx) {
  const c = Math.min(ctx || 4096, cfg.ctxLen || Infinity);
  return { bytes: planMemory(cfg, { ctx: c, tmax: 128, threads: 4 }).weights + 2 ** 28, ctx: c, capped: false, clamped: false, memories: 0 };
}

/**
 * Fit against a per-tab memory limit (Safari): null (no limit / well under it), { kind: 'tight', reason } near it, or
 * { kind: 'bad', tab: true, overridable: true, reason } over the budget (the picker offers "Try anyway").
 */
export function tabFit(bytes, tab = tabLimit) {
  if (!tab?.bytes) return null;
  const budget = `the ~${fmtSize(tab.bytes)} ${tab.browser} budget${tab.source === 'measured' || tab.source === 'ram' ? ` (${tab.note})` : ''}`;
  if (bytes > tab.bytes) return { kind: 'bad', tab: true, overridable: true, reason: `${tabLimitText(tab)}. Needs ~${fmtSize(bytes)} in this tab, over ${budget}.` };
  if (bytes > TAB_TIGHT * tab.bytes) return { kind: 'tight', tab: true, reason: `Close to ${tab.browser}'s per-tab memory limit (${tab.limit}): needs ~${fmtSize(bytes)} of ${budget}; ${tab.browser} may close the tab. Chrome or Firefox have more room.` };
  return null;
}

export const hfFileUrl = (repo, file) => `${HF}/${repo}/resolve/main/${file.split('/').map(encodeURIComponent).join('/')}`;
export const isRepoId = (s) => /^[\w.-]+\/[\w.-]+$/.test(s);
export const fileName = (url) => decodeURIComponent(String(url).split(/[?#]/)[0].split('/').pop() || '');

/** "Qwen/Qwen3-0.6B-GGUF" for HF URLs, "this server" for same-origin ones, else the host. */
export function sourceLabel(url, origin = globalThis.location?.origin) {
  try {
    const u = new URL(url, origin);
    if (u.origin === origin) return 'this server';
    const m = /^\/([\w.-]+\/[\w.-]+)\/resolve\//.exec(u.pathname);
    if (u.hostname === 'huggingface.co' && m) return m[1];
    return u.hostname;
  } catch { return ''; }
}

/** Quantization tag from a GGUF file name ("Q4_K_M", "Q8_0", "F16", "IQ4_XS"), or null. */
export function quantFromName(name) {
  const m = /(?:^|[-_.])((?:I?Q\d+(?:_[A-Z0-9]+)*)|BF16|F16|F32)(?=[-_.])/i.exec(name.replace(/\.gguf$/i, '.'));
  return m ? m[1].toUpperCase() : null;
}

/**
 * Cheap verdict from the file name alone (no download): { ok: false, reason } for files that are
 * certainly unusable, or { ok: null } when the header has to be checked.
 */
export function quickVerdict(name) {
  if (/mmproj/i.test(name)) return { ok: false, vision: true, reason: 'Vision projector (image input): load its Qwen3.5 / Qwen4 model; the projector loads when you attach an image.' };
  if (/imatrix/i.test(name)) return { ok: false, reason: 'Importance-matrix data, not a model.' };
  if (/-\d{5}-of-\d{5}\.gguf$/i.test(name) && !/-00001-of-\d{5}\.gguf$/i.test(name)) return { ok: false, reason: 'A later part of a split GGUF: choose its first part (…-00001-of-…), the other parts load with it.' };
  const q = quantFromName(name);
  // unsloth dynamic ("UD-…_XL") files mix types per tensor: the header decides (UD-Q4_K_XL: K-quants + IQ4_XS run,
  // UD-Q2_K_XL / UD-Q3_K_XL contain IQ2 / IQ3 codebook tensors)
  if (q && /_XL$/.test(q)) return { ok: null, quant: q };
  if (q && CODEBOOK_TYPES.test(q)) return { ok: false, reason: `${q}: ${CODEBOOK_REASON} (${RUNS}).`, quant: q };
  if (q && !SUPPORTED_QUANTS.includes(q)) return { ok: false, reason: `${q} isn't supported yet (${RUNS}).`, quant: q };
  return { ok: null, quant: q };
}

// ---------------------------------------------------------------- vision projectors (mmproj)
/** Lower-case model name without quant tag / mmproj marker: "Qwen3.5-0.8B-Q8_0.gguf", "mmproj-Qwen3.5-0.8B-Q8_0.gguf"
 *  and "Qwen3.5-0.8B-mmproj-F16.gguf" all give "qwen3.5-0.8b"; repo-style "mmproj-F16.gguf" gives "". */
export function baseName(name) {
  return fileName(name).replace(/\.gguf$/i, '').replace(/mmproj/i, '')
    .replace(/(?:^|[-_.])(?:I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32)(?=$|[-_.])/gi, '').replace(/^[-_.]+|[-_.]+$/g, '').replace(/[-_.]{2,}/g, '-').toLowerCase();
}
/** The preferred projector among files [{name, url, size}] (smallest: Q8_0, then F16, BF16, F32). */
export function pickProjector(files) {
  const rank = (n) => (/q8_0/i.test(n) ? 0 : /bf16/i.test(n) ? 2 : /f16/i.test(n) ? 1 : /f32/i.test(n) ? 3 : 4);
  return files.filter((f) => /mmproj/i.test(f.name)).sort((a, b) => rank(a.name) - rank(b.name) || a.size - b.size)[0] ?? null;
}
/**
 * Vision projector for a model source: src.mmproj, the catalog's, or an mmproj next to it in `files` (the dev
 * server's models/ folder or a Hugging Face repo listing) with the same base name (or a repo-style "mmproj-F16.gguf"
 * when it is the only model there). -> {url, name, size} | null
 */
export function projectorFor(src, files = []) {
  if (src?.mmproj) return src.mmproj;
  if (src?.kind !== 'url') return null;
  const name = fileName(src.url), base = baseName(name), projs = (files || []).filter((x) => /mmproj/i.test(x.name));
  const same = projs.filter((x) => baseName(x.name) === base);
  const models = (files || []).filter((x) => !/mmproj/i.test(x.name) && /\.gguf$/i.test(x.name));
  // a model in its own folder (e.g. models/Qwen4-35B-A3B/ with split parts): that folder's repo-style projector
  const dir = (u) => String(u).split(/[?#]/)[0].replace(/[^/]*$/, ''), own = !/\/models\/$/.test(dir(src.url)) ? projs.filter((x) => dir(x.url) === dir(src.url) && !baseName(x.name)) : [];
  const p = pickProjector(same.length ? same : models.length && models.every((x) => baseName(x.name) === base) ? projs.filter((x) => !baseName(x.name)) : own);
  if (p) return { url: p.url, name: p.name, size: p.size };
  const cat = CATALOG.find((e) => e.mmproj && e.file === name);
  return cat ? { url: hfFileUrl(cat.mmproj.repo, cat.mmproj.file), name: cat.mmproj.file, size: cat.mmproj.size } : null;
}

const NORM = /(^|\.)(attn_norm|ffn_norm|post_attention_norm|attn_q_norm|attn_k_norm|output_norm|ssm_norm|ssm_conv1d)\.weight$|\.(ssm_a|ssm_dt\.bias)$/;

/**
 * Can this engine run the model? Mirrors the checks in src/js/model.js loadModel():
 * architecture qwen3 or qwen35 (text), Q8_0 / Q4_0 / Q4_1 / Q2_K..Q6_K / IQ4_XS / IQ4_NL weight matrices (F32 / F16 / BF16 ones\n * re-quantized), F32 norms
 * (and Gated DeltaNet vectors), all tensors present, fits in wasm32 memory.
 * Returns { ok, reason?, cfg?, name?, quant? }.
 */
export function checkCompat(header, { webgpu = !!globalThis.navigator?.gpu } = {}) {
  const md = header.metadata;
  const arch = md.get('general.architecture');
  const name = md.get('general.name') || undefined;
  if (!ARCHS.includes(arch) && !GPU_ARCHS.includes(arch)) return { ok: false, name, reason: archReason(arch) };
  const cfg = modelConfig(md, header.tensors);
  if (GPU_ARCHS.includes(arch)) {
    // Qwen4 MoE (GPU first, CPU via multi-memory): K-quant / IQ4_XS / Q8_0 matrices, F32 / F16 / BF16 small ones, the IQ4_NL n-gram
    // table (read row by row); a split file's first part lists only its own tensors
    const ok = new Set([...SUPPORTED_TYPES, 'F32', 'F16', 'BF16']), bad = new Set();
    for (const t of header.tensors) if (t.dims.length >= 2 && !ok.has(t.typeName) && !(t.name === 'per_layer_token_embd.weight' && t.typeName === 'IQ4_NL')) bad.add(t.typeName);
    if (bad.size) return { ok: false, name, cfg, reason: `${[...bad].join(', ')} weights aren't supported yet.` };
    for (const n of ['token_embd.weight', 'output.weight', 'output_hc_norm.weight', 'blk.0.ffn_gate_exps.weight']) {
      if (!header.tensorMap.has(n)) return { ok: false, name, cfg, reason: `Missing tensor ${n} (not a standard Qwen4 GGUF).` };
    }
    // sizes from this file's weights (a split file's first part holds every tensor but the n-gram table)
    const w = qwen4Weights(header.tensors);
    const sizes = { gpuBytes: QWEN4_GPU_BYTES + w.gpu - QWEN4_Q4_GPU_WEIGHTS, wasmBytes: QWEN4_WASM_BYTES + w.wasm - QWEN4_Q4_WASM_WEIGHTS };
    return { ok: true, name, cfg: { ...cfg, ...sizes }, quant: cfg.fileType, gpu: true };
  }
  // F32 / F16 / BF16 matrices (e.g. the small ssm_alpha / ssm_beta of unsloth's Qwen3.5 UD files) are re-quantized
  // to Q8_0 by the wasm loader and kept as f32 rows on the GPU
  const FLOAT = new Set(['F32', 'F16', 'BF16']);
  const bad = new Map();
  for (const t of header.tensors) {
    const ok = NORM.test(t.name) ? t.typeName === 'F32' : t.dims.length >= 2 ? SUPPORTED_TYPES.includes(t.typeName) || FLOAT.has(t.typeName) : true;
    if (!ok) bad.set(t.typeName, (bad.get(t.typeName) || 0) + 1);
  }
  if (bad.size) {
    const types = [...bad.keys()].join(', ');
    const cb = [...bad.keys()].some((n) => CODEBOOK_TYPES.test(n)) ? ` ${CODEBOOK_REASON}.` : '';
    return { ok: false, name, cfg, reason: `${types} weights aren't supported yet (this engine runs ${SUPPORTED_TYPES.join(' / ')} matrices with F32 norms).${cb}` };
  }
  const need = ['token_embd.weight', 'output_norm.weight'];
  for (let l = 0; l < cfg.nLayers; l++) {
    const attn = ['attn_q', 'attn_k', 'attn_v', 'attn_q_norm', 'attn_k_norm', 'attn_output'];
    const dn = ['ssm_out', 'ssm_conv1d', 'ssm_norm'];
    const parts = cfg.arch === 'qwen35' ? [...(cfg.layerTypes[l] === 'attn' ? attn : dn), 'post_attention_norm'] : [...attn, 'ffn_norm'];
    for (const s of ['attn_norm', ...parts, 'ffn_gate', 'ffn_up', 'ffn_down']) need.push(`blk.${l}.${s}.weight`);
    if (cfg.layerTypes?.[l] === 'deltanet') need.push(`blk.${l}.ssm_a`, `blk.${l}.ssm_dt.bias`, ...inprojParts(cfg, l).map(([n]) => n));
  }
  const missing = need.find((n) => !header.tensorMap.has(n));
  if (missing) return { ok: false, name, cfg, reason: `Missing tensor ${missing} (not a standard ${cfg.arch === 'qwen35' ? 'Qwen3.5' : 'Qwen3'} GGUF).` };
  if ([cfg.dim, cfg.hiddenDim, cfg.nHeads * cfg.headDim].some((d) => !d || d % 32)) return { ok: false, name, cfg, reason: 'Unsupported model dimensions.' };
  const min = planMemory(cfg, { ctx: 256, threads: 4 }).total;
  if (min > HARD_LIMIT) {
    // without multi-memory only WebGPU can run it (fitState: GPU only, and the per-tab budget in Safari)
    if (!multiMemory) {
      return webgpu ? { ok: true, name, cfg, quant: cfg.fileType, gpuOnly: true }
        : { ok: false, name, cfg, reason: `Needs multi-memory: ${(min / 2 ** 30).toFixed(1)} GiB of WebAssembly memory, and ${GB4}; this browser lacks multi-memory. Try the WebGPU backend or a smaller quant.` };
    }
    try { planMemory(cfg, { ctx: 256, threads: 4, memories: 'auto' }); } catch (e) { return { ok: false, name, cfg, reason: `Too large for the browser: ${e.message}.` }; }
  }
  return { ok: true, name, cfg, quant: cfg.fileType };
}

export { planMemory, SOFT_LIMIT, HARD_LIMIT };

/**
 * Wasm memory needed to run cfg: { bytes, ctx, clamped, memories }. Like the engine: no ctx = its automatic
 * choice; a requested ctx that can't fit is reduced to the largest multiple of 256 that does. memories > 1:
 * the weights are split across several WebAssembly memories (models over 4 GB, multi-memory).
 */
export function estimateMemory(cfg, ctx, threads = 4) {
  if (GPU_ARCHS.includes(cfg.arch)) { const c = q4ctx(ctx, cfg); return { bytes: qwen4Size(cfg).gpu + q4grow(c), ctx: c, clamped: false, memories: 0, gpu: true }; }
  let c;
  try { c = chooseCtx(cfg, { ctx, tmax: 128, threads, memories: memOpt() }); } catch { c = 256; }
  let p;
  try { p = planMemory(cfg, { ctx: c, tmax: 128, threads, memories: memOpt() }); } catch { p = planMemory(cfg, { ctx: c, tmax: 128, threads }); }
  return { bytes: p.total, ctx: c, clamped: !!ctx && c < Math.min(ctx, cfg.ctxLen || Infinity), memories: p.sizes.length };
}

/** Context-length choices for a model: [{ ctx, bytes, high (over the ~2 GiB target), fits (in wasm memory), overMax }]. */
export function ctxOptions(cfg, values = [1024, 2048, 4096, 8192, 16384, 32768], threads = 4, { webgpu = !!globalThis.navigator?.gpu } = {}) {
  // GPU-first models: weights dominate; ~24 KB per token of context
  if (GPU_ARCHS.includes(cfg.arch)) return values.map((c) => ({ ctx: c, bytes: qwen4Size(cfg).gpu + q4grow(c), high: true, fits: true, overMax: !!cfg.ctxLen && c > cfg.ctxLen }));
  // as the engine: several memories only for a model that doesn't fit one at all
  const big = planMemory(cfg, { ctx: 256, tmax: 128, threads }).total > HARD_LIMIT, multi = multiMemory && big;
  // without multi-memory such a model runs on WebGPU only (fitState), where the 4 GB limit of one wasm memory doesn't apply
  const gpuOnly = big && !multiMemory && webgpu;
  return values.map((c) => {
    let bytes = planMemory(cfg, { ctx: c, tmax: 128, threads }).total, fits = bytes <= HARD_LIMIT || gpuOnly;
    if (multi) {
      try { const p = planMemory(cfg, { ctx: c, tmax: 128, threads, memories: 'auto' }); bytes = p.total; fits = p.sizes.every((s) => s <= HARD_LIMIT); } catch { fits = false; }
    }
    return { ctx: c, bytes, high: bytes > SOFT_LIMIT, fits, overMax: !!cfg.ctxLen && c > cfg.ctxLen };
  });
}

/** Compact, JSON-safe copy of a config (for caching compatibility results). */
export const slimCfg = (c) => c && {
  arch: c.arch, nLayers: c.nLayers, dim: c.dim, nHeads: c.nHeads, nKvHeads: c.nKvHeads, headDim: c.headDim,
  valueDim: c.valueDim, hiddenDim: c.hiddenDim, vocabSize: c.vocabSize, ctxLen: c.ctxLen, tiedEmbeddings: c.tiedEmbeddings, fileType: c.fileType,
  ...(c.arch === 'qwen35' ? { layerTypes: c.layerTypes, ssm: c.ssm, ropeDims: c.ropeDims, attnGate: c.attnGate } : {}),
  ...(c.gpuBytes ? { gpuBytes: c.gpuBytes } : {}),
  ...(c.wasmBytes ? { wasmBytes: c.wasmBytes } : {}),
};
/** Why an architecture is rejected. */
const archReason = (arch) => `The ${arch || 'unknown'} architecture isn't supported (this engine runs Qwen3, Qwen3.5 and Qwen4 MoE text models).`;

// ---------------------------------------------------------------- header readers
/** readRange(start, end) -> Uint8Array for a URL, via HTTP Range (falls back to a truncated plain GET). */
export function urlRangeReader(url, { signal, fetch = globalThis.fetch } = {}) {
  return async (start, end) => {
    const res = await fetch(url, { headers: { Range: `bytes=${start}-${end - 1}` }, signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    if (res.status === 206) return new Uint8Array(await res.arrayBuffer());
    // 200: the server ignored Range; read the prefix we need and cancel the rest
    const reader = res.body.getReader();
    const out = new Uint8Array(end - start);
    let pos = 0, fill = 0;
    while (fill < out.length) {
      const { done, value } = await reader.read();
      if (done) break;
      const from = Math.max(0, start - pos), to = Math.min(value.length, end - pos);
      if (to > from) { out.set(value.subarray(from, to), fill); fill += to - from; }
      pos += value.length;
    }
    reader.cancel().catch(() => {});
    return out.subarray(0, fill);
  };
}

export const blobRangeReader = (blob) => async (start, end) => new Uint8Array(await blob.slice(start, end).arrayBuffer());

/**
 * Parse the GGUF header reading as little as possible: 4 MB first (Qwen tokenizers make the
 * header ~6 MB), then more as parseGGUFHeader asks for it. Returns { header, bytesRead }.
 */
export async function readGGUFHeader(readRange, { size = Infinity, first = 4 * 2 ** 20, max = 64 * 2 ** 20, initial } = {}) {
  let buf = initial || new Uint8Array(0);
  let want = Math.min(first, size);
  for (;;) {
    if (want > buf.length) {
      const more = await readRange(buf.length, want);
      const next = new Uint8Array(buf.length + more.length);
      next.set(buf);
      next.set(more, buf.length);
      const eof = more.length < want - buf.length;
      buf = next;
      if (eof) size = buf.length;
    }
    try {
      return { header: parseGGUFHeader(buf), bytesRead: buf.length };
    } catch (e) {
      if (!(e instanceof NeedMoreDataError)) throw e;
      if (buf.length >= size) throw new Error('File ends inside the GGUF header (truncated download?)');
      if (buf.length >= max) throw new Error('GGUF header is unusually large');
      want = Math.min(size, max, Math.max(e.needed + 256 * 1024, buf.length * 2));
    }
  }
}

/**
 * general.architecture from the first bytes of a GGUF (it is normally the first metadata key),
 * so other architectures can be rejected without reading the whole ~6 MB header. null if not found.
 */
export function peekArchitecture(u8) {
  const key = new TextEncoder().encode('general.architecture');
  outer: for (let i = 24; i + key.length + 12 <= u8.length; i++) {
    for (let k = 0; k < key.length; k++) if (u8[i + k] !== key[k]) continue outer;
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    let p = i + key.length;
    if (dv.getUint32(p, true) !== 8) return null; // value type must be string
    const n = Number(dv.getBigUint64(p + 4, true));
    p += 12;
    return n < 256 && p + n <= u8.length ? new TextDecoder().decode(u8.subarray(p, p + n)) : null;
  }
  return null;
}

/** Check a URL or Blob/File: { ok, reason, cfg, name, bytesRead }. Network errors become ok:false with a reason. */
export async function checkModel(source, { signal, fetch = globalThis.fetch, size, webgpu } = {}) {
  const isBlob = typeof Blob !== 'undefined' && source instanceof Blob;
  const v = quickVerdict(isBlob ? source.name || '' : fileName(source));
  if (v.ok === false) return { ...v, quick: true };
  try {
    const reader = isBlob ? blobRangeReader(source) : urlRangeReader(source, { signal, fetch });
    const total = isBlob ? source.size : size;
    const head = await reader(0, Math.min(64 * 1024, total ?? Infinity));
    if (head.length >= 4 && new DataView(head.buffer, head.byteOffset).getUint32(0, true) !== 0x46554747) return { ok: false, reason: 'Not a GGUF file.' };
    const arch = peekArchitecture(head);
    if (arch && !ARCHS.includes(arch) && !GPU_ARCHS.includes(arch)) return { ok: false, reason: archReason(arch), bytesRead: head.length };
    const { header, bytesRead } = await readGGUFHeader(reader, { size: total, initial: head });
    return { ...checkCompat(header, webgpu === undefined ? undefined : { webgpu }), bytesRead };
  } catch (e) {
    if (e?.name === 'AbortError') throw e;
    const msg = String(e?.message || e);
    const net = /fetch|network|cors|load failed|HTTP/i.test(msg) && !/GGUF/i.test(msg);
    return { ok: false, error: true, reason: net ? `Couldn't read the file (${msg}).` : /magic/i.test(msg) ? 'Not a GGUF file.' : msg };
  }
}

// ---------------------------------------------------------------- sources
/** .gguf files served by scripts/serve.mjs (GET /api/models), or null when the endpoint is missing. */
export async function fetchLocalModels({ fetch = globalThis.fetch, signal } = {}) {
  try {
    const res = await fetch('/api/models', { signal, headers: { Accept: 'application/json' } });
    if (!res.ok || !/json/.test(res.headers.get('content-type') || '')) return null;
    const j = await res.json();
    return Array.isArray(j?.models) ? j.models.filter((m) => m && typeof m.url === 'string' && typeof m.name === 'string') : null;
  } catch { return null; }
}

/** Hugging Face model search (GGUF repos, most downloaded first). */
/** Architectures this engine runs (GGUF general.architecture). */
export const SUPPORTED_ARCHS = new Set(ARCHS);

const toRepo = (m) => ({
  id: m.id, downloads: m.downloads ?? 0, likes: m.likes ?? 0, tags: m.tags || [], pipeline: m.pipeline_tag || null,
  arch: m.gguf?.architecture ?? null, params: m.gguf?.total ?? null,
});

/**
 * One page of a Hugging Face GGUF model search, most downloaded first: { repos, next }.
 * next = the URL of the following page (from the Link: <…>; rel="next" header) or null.
 * expand[]=gguf adds each repo's GGUF architecture and parameter count.
 */
export async function searchHFPage({ query, next, limit = 100, fetch = globalThis.fetch, signal } = {}) {
  const expand = ['gguf', 'downloads', 'likes', 'tags', 'pipeline_tag'].map((e) => `&expand[]=${e}`).join('');
  const url = next || `${HF}/api/models?search=${encodeURIComponent(query)}&filter=gguf&sort=downloads&direction=-1&limit=${limit}${expand}`;
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const list = await res.json();
  const link = /<([^>]+)>;\s*rel="?next"?/.exec(res.headers.get('link') || '');
  return { repos: list.filter((m) => isRepoId(m.id)).map(toRepo), next: link && link[1].startsWith(HF + '/') ? link[1] : null };
}

/** First page only, trusted publishers first. */
export async function searchHF(query, opts = {}) {
  return rankRepos((await searchHFPage({ query, limit: 30, ...opts })).repos);
}

/** Publishers whose GGUFs are official or widely trusted; shown first. */
export const TRUSTED = { Qwen: 'Official', 'ggml-org': 'ggml-org', unsloth: 'unsloth' };
export const trustOf = (id) => TRUSTED[id.split('/')[0]] || null;
/** 2 = official (Qwen/*), 1 = other trusted publishers, 0 = everyone else. */
export const trustScore = (id) => { const t = trustOf(id); return t === 'Official' ? 2 : t ? 1 : 0; };
export const rankRepos = (repos) => repos.map((r, i) => ({ r, i }))
  .sort((a, b) => trustScore(b.r.id) - trustScore(a.r.id) || a.i - b.i).map(({ r }) => r);

/** "Fits in memory" for now: the engine's memory plan stays under its 2 GiB soft limit. */
export const MEMORY_BUDGET = SOFT_LIMIT;
export const fitsBudget = (cfg) => estimateMemory(cfg).bytes <= MEMORY_BUDGET;

/**
 * Repo-level verdict from search metadata (no downloads): { ok: false, reason } when the GGUF
 * architecture isn't qwen3 or it can't fit in wasm memory, else { ok: null, large } (large =
 * probably over the memory budget even at 4-bit).
 */
export function repoVerdict(r) {
  if (r.arch && !SUPPORTED_ARCHS.has(r.arch)) return { ok: false, kind: 'arch', reason: `${r.arch} architecture isn't supported (this engine runs qwen3 and qwen35).` };
  if (isNotChat(r)) return { ok: false, kind: 'notchat', reason: `${/tts|speech|voice|asr|audio/i.test([r.id, r.pipeline].join(' ')) ? 'Speech' : 'Embedding / reranker'} model — not a chat model.` };
  const q4 = r.params ? r.params * 0.6 : 0; // Q4_K_M: ~4.8 bits per weight incl. its Q6_K embedding
  if (q4 > HARD_LIMIT) {
    return { ok: false, kind: 'toolarge', near: !!r.arch, reason: `Too large: ${fmtParams(r.params)} parameters need ~${fmtSize(q4)} even at 4-bit (browser limit 4 GiB).` };
  }
  return { ok: null, large: q4 > MEMORY_BUDGET };
}

/** Qwen3 embedding / reranker / speech repos share the architecture but aren't chat models. */
export function isNotChat(r) {
  const text = [r.id, ...(r.tags || [])].join(' ');
  return /embed|rerank|[-_ ]tts\b|[-_ ]asr\b/i.test(text)
    || ['feature-extraction', 'sentence-similarity', 'text-ranking', 'text-to-speech', 'text-to-audio', 'automatic-speech-recognition'].includes(r.pipeline);
}

/** File-level verdict from name and size: unusable files, or a candidate to confirm via its header. */
export function fileVerdict(f) {
  const v = quickVerdict(f.name);
  if (v.ok === false) return v;
  return { ok: null, quant: v.quant, large: f.size > MEMORY_BUDGET };
}

export const fmtParams = (n) => (n >= 1e9 ? (n / 1e9).toFixed(1) + 'B' : Math.round(n / 1e6) + 'M');

/** .gguf files of a Hugging Face repo: [{ name, size, url }]. */
export async function listHFFiles(repo, { fetch = globalThis.fetch, signal } = {}) {
  if (!isRepoId(repo)) throw new Error('bad repo id');
  const res = await fetch(`${HF}/api/models/${repo}/tree/main?recursive=true`, { signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const list = await res.json();
  return list
    .filter((f) => f.type === 'file' && /\.gguf$/i.test(f.path))
    .map((f) => ({ name: f.path, size: f.lfs?.size ?? f.size ?? 0, url: hfFileUrl(repo, f.path) }))
    .sort((a, b) => a.size - b.size);
}

export const fmtSize = (n) => (n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : Math.round(n / MB) + ' MB');
