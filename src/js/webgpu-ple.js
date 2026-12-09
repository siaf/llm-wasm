// Qwen4 PLE table on the GPU (gpu.pleTable; lazy: imported by the WebGPU backend only when requested). The IQ4_NL n-gram
// table (11.5 GB) lives in GPU buffers under the binding limit (3 on Metal / Vulkan, 6 on D3D12) and pleGather hashes + gathers each token's 16 rows, so the CPU doesn't read
// them between decode steps (src/js/ple.js) and the speculative next step stays on.
import { ST } from './webgpu-kernels.js';

/**
 * PLE rows on the GPU (gpu.pleTable: Qwen4's IQ4_NL n-gram table resident in `nChunks` buffers of `rpc` rows), one
 * workgroup per token t at position pos0 + t: the n-gram context (TOK for this step's tokens, HIST - every
 * position's token, recorded here - for earlier ones; image tokens hash as P.image), the hashed row of each head as
 * gguf.js pleRows (64-bit multiply-xor, mod the head's vocab: u32 pairs), its 128 dequantized values ->
 * PE[t][head][i]. Lets the CPU skip the row reads between decode steps (the speculative next step stays on).
 */
export const pleGather = (P, rpc, nChunks) => {
  const lo = (b) => Number(b & 0xffffffffn), hi = (b) => Number(b >> 32n), NG = P.nGram, NH = P.heads;
  const arr = (ty, n, v) => `array<${ty}, ${n}>(${v.map((x) => `${x}u`).join(', ')})`;
  const tables = Array.from({ length: nChunks }, (_, c) => `@group(0) @binding(${5 + c}) var<storage, read> T${c}: array<u32>;`).join('\n');
  const word = Array.from({ length: nChunks }, (_, c) => (c === nChunks - 1 ? `return T${c}[i];` : `if (c == ${c}u) { return T${c}[i]; }`)).join(' ');
  return /* wgsl */ `
${ST}
@group(0) @binding(1) var<storage, read> TOK: array<u32>;
@group(0) @binding(2) var<storage, read_write> HIST: array<u32>;
@group(0) @binding(3) var<storage, read_write> PE: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
${tables}
var<private> ML: array<u32, ${NG}> = ${arr('u32', NG, P.mult.map(lo))};
var<private> MH: array<u32, ${NG}> = ${arr('u32', NG, P.mult.map(hi))};
var<private> VOC: array<u32, ${NH}> = ${arr('u32', NH, P.vocabs.map(Number))};
var<private> OFF: array<u32, ${NH}> = ${arr('u32', NH, P.offsets.map(Number))};
var<private> IQ4: array<f32, 16> = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
var<workgroup> ctxw: array<u32, ${NG}>;
var<workgroup> rows: array<u32, ${NH}>;
fn tw(c: u32, i: u32) -> u32 { ${word} }
fn byteAt(c: u32, o: u32) -> u32 { return (tw(c, o >> 2u) >> ((o & 3u) * 8u)) & 255u; }
fn tokId(x: u32) -> u32 { return select(x, ${P.image}u, i32(x) < 0); }
// a * (h:l) mod 2^64 (a < 2^32)
fn mul64(a: u32, l: u32, h: u32) -> vec2<u32> {
  let a0 = a & 0xffffu; let a1 = a >> 16u; let b0 = l & 0xffffu; let b1 = l >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  return vec2<u32>((p00 & 0xffffu) | (mid << 16u), p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u) + a * h);
}
// x mod v (v <= 2^31), bit by bit
fn mod64(x: vec2<u32>, v: u32) -> u32 {
  var r = 0u;
  for (var b = 63; b >= 0; b--) {
    r = (r << 1u) | ((select(x.x, x.y, b >= 32) >> u32(b & 31)) & 1u);
    if (r >= v) { r -= v; }
  }
  return r;
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let t = wid.y;
  if (t >= st.ntok) { return; }
  let p = st.pos0 + t;
  if (li == 0u) {
    let id = tokId(TOK[t]);
    HIST[p] = id;
    ctxw[0] = id;
    var cut = false;
    for (var s = 1u; s < ${NG}u; s++) {
      var v = -1;
      if (p >= s) {
        let q = p - s;
        if (q >= st.pos0) { v = i32(tokId(TOK[q - st.pos0])); } else { v = i32(HIST[q]); }
      }
      cut = cut || v < 0 || u32(v) == ${P.eos}u;
      ctxw[s] = select(u32(v), ${P.eos}u, cut);
    }
  }
  workgroupBarrier();
  if (li < ${NH}u) {
    let n = li / ${P.perGram}u + 2u;
    var m = mul64(ctxw[0], ML[0], MH[0]);
    for (var j = 1u; j < n; j++) { m ^= mul64(ctxw[j], ML[j], MH[j]); }
    rows[li] = mod64(m, VOC[li]) + OFF[li];
  }
  workgroupBarrier();
  for (var k = li; k < ${NH * P.headDim}u; k += 256u) {
    let h = k / ${P.headDim}u; let i = k % ${P.headDim}u;
    let r = rows[h]; let c = r / ${rpc}u;
    let o = (r - c * ${rpc}u) * ${(P.headDim / 32) * 18}u + (i >> 5u) * 18u;
    let d = unpack2x16float(byteAt(c, o) | (byteAt(c, o + 1u) << 8u)).x;
    let q = byteAt(c, o + 2u + (i & 15u));
    PE[t * ${NH * P.headDim}u + k] = d * IQ4[select(q & 15u, q >> 4u, (i & 31u) >= 16u)];
  }
}`;
};

/**
 * gpu.pleTable: true | false | 'auto' (default). 'auto' turns the table on only when the whole GPU footprint (resident
 * weights, KV, scratch, checkpoints + the table: fixedBytes + bytes) fits the GPU memory budget with 10 % headroom, the
 * budget being known: an explicit gpu.budgetBytes (Infinity = "no limit") or an adapter estimate of a size
 * (src/js/gpu-memory.js: memory heaps, assumed discrete size). Unified / unknown estimates (no size) keep the CPU path
 * (set the budget to opt in). Never under expert offload (VRAM is the constraint there; its program has no table record)
 * or in WebKit (Safari's per-tab memory limit counts GPU buffers). true: on unless offloading. Returns { on, reason }.
 */
export function pleTableDecision({ mode = 'auto', bytes, fixedBytes, budgetBytes, budgetKnown, offload, webkit }) {
  if (mode === false) return { on: false, reason: 'gpu.pleTable: false' };
  if (offload) return { on: false, reason: 'expert offload' };
  if (mode === true) return { on: true, reason: 'gpu.pleTable: true' };
  if (webkit) return { on: false, reason: "WebKit: the tab's memory limit" };
  if (!budgetKnown) return { on: false, reason: 'GPU memory size unknown (set gpu.budgetBytes)' };
  if (fixedBytes + bytes > 0.9 * budgetBytes) return { on: false, reason: 'over the GPU memory budget (with 10 % headroom)' };
  return { on: true, reason: Number.isFinite(budgetBytes) ? 'fits the GPU memory budget' : 'no GPU memory limit set' };
}

/**
 * Plan + allocate the table: chunks of whole rows (a multiple of 32 rows: 256-byte aligned) under the binding limit, at
 * most maxBuffers of them (the stage's storage-buffer limit minus pleGather's TOK, HIST and PE);
 * GGML type 20 = IQ4_NL. Returns { info } when off, else the active table: { chunks (byte sizes), info, code
 * (pleGather), entries (its bind group), upload() }; HIST holds the token of every position. info: { mode, on, bytes,
 * chunks?, reason } (engine.info.gpu.pleTable).
 */
export async function setupPleTable({ header, P, maxChunk, maxBuffers = 4, ctx, buf, mode, ...budget }) {
  if (mode === false) return { info: { mode, on: false, bytes: 0, reason: 'gpu.pleTable: false' } };
  const t = header.tensorMap.get('per_layer_token_embd.weight'), H = P.heads;
  const nRows = Number(P.offsets[H - 1] + P.vocabs[H - 1]), rb = (P.headDim / 32) * 18, bytes = nRows * rb;
  const rpc = Math.floor(maxChunk / rb / 32) * 32, n = Math.ceil(nRows / rpc);
  const bad = t?.type !== 20 || P.headDim % 32 ? 'not an IQ4_NL table'
    : P.vocabs.some((v) => v > 2n ** 31n) || nRows >= 2 ** 32 ? 'table too large' : n > maxBuffers ? `${n} buffers (max ${maxBuffers})` : null;
  const webkit = mode === 'auto' && (await import('./tab-memory.js')).isWebKit();
  const d = bad ? { on: false, reason: bad } : pleTableDecision({ mode, bytes, webkit, ...budget });
  if (!d.on) return { info: { mode, on: false, bytes: 0, reason: d.reason } };
  const U = GPUBufferUsage, chunks = Array.from({ length: n }, (_, c) => (Math.min(nRows, (c + 1) * rpc) - c * rpc) * rb);
  const bufs = chunks.map((size) => buf(size, U.STORAGE | U.COPY_DST, 'ple-table')), HIST = buf(ctx * 4, U.STORAGE | U.COPY_SRC | U.COPY_DST, 'ple-hist');
  return {
    chunks, info: { mode, on: true, bytes, chunks: n, reason: d.reason }, code: () => pleGather(P, rpc, n), HIST,
    // pleGather's bindings: TOK, HIST, PE, the step uniform, the table chunks
    entries: (TOK, PE, STEP) => ({ 1: TOK, 2: HIST, 3: PE, 4: STEP, ...Object.fromEntries(bufs.map((b, c) => [5 + c, b])) }),
    // read the table from the model source in 64 MB pieces (4 in flight) into the chunk buffers
    async upload({ src, queue, signal, onProgress }) {
      const piece = 64 << 20, jobs = [];
      for (const [c, size] of chunks.entries()) for (let o = 0; o < size; o += piece) jobs.push({ c, o, n: Math.min(piece, size - o) });
      let next = 0, done = 0;
      const worker = async () => {
        while (next < jobs.length) {
          signal?.throwIfAborted();
          const j = jobs[next++], u8 = new Uint8Array(j.n);
          await src.readInto(t.offset + j.c * rpc * rb + j.o, u8);
          queue.writeBuffer(bufs[j.c], j.o, u8);
          onProgress({ phase: 'ple-table', loaded: (done += j.n), total: bytes });
        }
      };
      await Promise.all(Array.from({ length: 4 }, worker));
      await queue.onSubmittedWorkDone();
    },
  };
}
