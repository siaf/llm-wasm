// GPU memory estimate for the expert-offload budget (MoE models) and the model picker. WebGPU reports no memory size,
// so this is a heuristic: Chrome's adapter.info.memoryHeaps when exposed (chrome://flags "WebGPU Developer Features"),
// else the adapter's vendor / architecture: Apple, Qualcomm, ARM, Imagination and Intel's integrated GPUs share system
// RAM (no GPU cap: the model fits if RAM does); NVIDIA and Intel Arc are discrete GPUs of unknown size -> assume 8 GiB
// (set the real value in Settings / gpu.budgetBytes); AMD covers both integrated (Radeon 7x0M / 8x0M) and discrete
// GPUs under the same architecture names -> unknown (no cap; set it for a discrete card).
const GiB = 2 ** 30;
export const ASSUMED_DISCRETE = 8 * GiB;

/**
 * info: { vendor, architecture, memoryHeaps? } (GPUAdapterInfo or webgpu.js adapterInfo()); tab: tab-memory.js tabMemoryLimit()
 * (Safari: GPU buffers count against the tab's memory limit, so Auto is capped at its budget).
 * Returns { bytes: cap in bytes or null (no cap), unified, source: 'heaps' | 'unified' | 'assumed' | 'unknown' | 'tab-limit', note }.
 */
export function estimateGpuMemory(info = {}, { tab } = {}) {
  const est = adapterEstimate(info);
  if (tab?.bytes && !(est.bytes > 0 && est.bytes < tab.bytes)) return { bytes: tab.bytes, unified: est.unified, source: 'tab-limit', note: `${tab.browser} per-tab memory limit`, tab };
  return est;
}

function adapterEstimate(info) {
  const heaps = info.memoryHeaps;
  if (heaps?.length) {
    // GPUHeapProperty: DEVICE_LOCAL 1, HOST_VISIBLE 2
    const dev = heaps.filter((h) => h.properties & 1), local = dev.filter((h) => !(h.properties & 2));
    if (local.length) return { bytes: Math.max(...local.map((h) => Number(h.size))), unified: false, source: 'heaps', note: 'from adapter.info.memoryHeaps' };
    if (dev.length) return { bytes: null, unified: true, source: 'heaps', note: 'unified memory (adapter.info.memoryHeaps)' };
  }
  const v = String(info.vendor || '').toLowerCase(), a = String(info.architecture || '').toLowerCase();
  if (['apple', 'qualcomm', 'arm', 'imagination', 'img-tec', 'samsung', 'mesa'].includes(v) || (v === 'intel' && !/hpg|hpc|alchemist|battlemage|arc/.test(a))) {
    return { bytes: null, unified: true, source: 'unified', note: 'integrated GPU / unified memory: shares system RAM' };
  }
  if (v === 'nvidia' || v === 'intel') return { bytes: ASSUMED_DISCRETE, unified: false, source: 'assumed', note: `discrete GPU of unknown size: assumed ${ASSUMED_DISCRETE / GiB} GB` };
  return { bytes: null, unified: false, source: 'unknown', note: 'GPU memory size unknown (no cap)' };
}
