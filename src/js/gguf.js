// GGUF v2/v3 parser, Qwen3 config extraction and Q8_0 repacking.
// Works in browsers and Node (only uses DataView/TextDecoder).

export const GGML_TYPES = {
  0: { name: 'F32', blockSize: 1, typeSize: 4 },
  1: { name: 'F16', blockSize: 1, typeSize: 2 },
  2: { name: 'Q4_0', blockSize: 32, typeSize: 18 },
  3: { name: 'Q4_1', blockSize: 32, typeSize: 20 },
  6: { name: 'Q5_0', blockSize: 32, typeSize: 22 },
  7: { name: 'Q5_1', blockSize: 32, typeSize: 24 },
  8: { name: 'Q8_0', blockSize: 32, typeSize: 34 },
  9: { name: 'Q8_1', blockSize: 32, typeSize: 36 },
  10: { name: 'Q2_K', blockSize: 256, typeSize: 84 },
  11: { name: 'Q3_K', blockSize: 256, typeSize: 110 },
  12: { name: 'Q4_K', blockSize: 256, typeSize: 144 },
  13: { name: 'Q5_K', blockSize: 256, typeSize: 176 },
  14: { name: 'Q6_K', blockSize: 256, typeSize: 210 },
  15: { name: 'Q8_K', blockSize: 256, typeSize: 292 },
  // codebook quants (not supported; named so headers and error messages can say what a file contains)
  16: { name: 'IQ2_XXS', blockSize: 256, typeSize: 66 },
  17: { name: 'IQ2_XS', blockSize: 256, typeSize: 74 },
  18: { name: 'IQ3_XXS', blockSize: 256, typeSize: 98 },
  19: { name: 'IQ1_S', blockSize: 256, typeSize: 50 },
  20: { name: 'IQ4_NL', blockSize: 32, typeSize: 18 },
  21: { name: 'IQ3_S', blockSize: 256, typeSize: 110 },
  22: { name: 'IQ2_S', blockSize: 256, typeSize: 82 },
  23: { name: 'IQ4_XS', blockSize: 256, typeSize: 136 },
  24: { name: 'I8', blockSize: 1, typeSize: 1 },
  25: { name: 'I16', blockSize: 1, typeSize: 2 },
  26: { name: 'I32', blockSize: 1, typeSize: 4 },
  27: { name: 'I64', blockSize: 1, typeSize: 8 },
  28: { name: 'F64', blockSize: 1, typeSize: 8 },
  29: { name: 'IQ1_M', blockSize: 256, typeSize: 56 },
  30: { name: 'BF16', blockSize: 1, typeSize: 2 },
};

export const GGML_TYPE = { F32: 0, F16: 1, Q4_0: 2, Q8_0: 8, Q4_K: 12, Q6_K: 14, BF16: 30 };

export function ggmlTypeName(type) {
  return GGML_TYPES[type]?.name ?? `unknown(${type})`;
}

// Thrown when the buffer ends before the header does; `needed` is a lower
// bound on the total number of bytes required to make progress.
export class NeedMoreDataError extends Error {
  constructor(needed) {
    super(`GGUF header incomplete: need at least ${needed} bytes`);
    this.name = 'NeedMoreDataError';
    this.needed = needed;
  }
}

const GGUF_MAGIC = 0x46554747; // "GGUF" little-endian
const VT = { U8: 0, I8: 1, U16: 2, I16: 3, U32: 4, I32: 5, F32: 6, BOOL: 7, STR: 8, ARR: 9, U64: 10, I64: 11, F64: 12 };
const SCALAR_SIZE = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

function toU8(bytes) {
  if (bytes instanceof Uint8Array) return bytes;
  if (ArrayBuffer.isView(bytes)) return new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return new Uint8Array(bytes);
}

class Reader {
  constructor(u8) {
    this.u8 = u8;
    this.dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    this.pos = 0;
    this.td = new TextDecoder('utf-8');
  }
  need(n) {
    if (this.pos + n > this.u8.length) throw new NeedMoreDataError(this.pos + n);
  }
  u32() { this.need(4); const v = this.dv.getUint32(this.pos, true); this.pos += 4; return v; }
  u64() {
    this.need(8);
    const v = this.dv.getBigUint64(this.pos, true);
    this.pos += 8;
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`GGUF u64 value too large: ${v}`);
    return Number(v);
  }
  str() {
    const n = this.u64();
    this.need(n);
    const s = this.td.decode(this.u8.subarray(this.pos, this.pos + n));
    this.pos += n;
    return s;
  }
  scalar(t) {
    const dv = this.dv, p = this.pos;
    this.need(SCALAR_SIZE[t]);
    this.pos += SCALAR_SIZE[t];
    switch (t) {
      case VT.U8: return dv.getUint8(p);
      case VT.I8: return dv.getInt8(p);
      case VT.U16: return dv.getUint16(p, true);
      case VT.I16: return dv.getInt16(p, true);
      case VT.U32: return dv.getUint32(p, true);
      case VT.I32: return dv.getInt32(p, true);
      case VT.F32: return dv.getFloat32(p, true);
      case VT.BOOL: return dv.getUint8(p) !== 0;
      case VT.U64: { const v = dv.getBigUint64(p, true); return v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v; }
      case VT.I64: { const v = dv.getBigInt64(p, true); return v <= BigInt(Number.MAX_SAFE_INTEGER) && v >= BigInt(Number.MIN_SAFE_INTEGER) ? Number(v) : v; }
      case VT.F64: return dv.getFloat64(p, true);
    }
    throw new Error(`GGUF: bad scalar type ${t}`);
  }
  value(t) {
    if (t === VT.STR) return this.str();
    if (t === VT.ARR) {
      const et = this.u32();
      const n = this.u64();
      if (et === VT.STR) {
        const out = new Array(n);
        for (let i = 0; i < n; i++) out[i] = this.str();
        return out;
      }
      if (et === VT.ARR) {
        const out = new Array(n);
        for (let i = 0; i < n; i++) out[i] = this.value(VT.ARR);
        return out;
      }
      const size = SCALAR_SIZE[et];
      if (size === undefined) throw new Error(`GGUF: bad array element type ${et}`);
      this.need(n * size);
      const out = typedArrayFor(et, n);
      if (out) {
        for (let i = 0; i < n; i++) out[i] = this.scalar(et);
        return out;
      }
      const arr = new Array(n);
      for (let i = 0; i < n; i++) arr[i] = this.scalar(et);
      return arr;
    }
    return this.scalar(t);
  }
}

function typedArrayFor(t, n) {
  switch (t) {
    case VT.U8: return new Uint8Array(n);
    case VT.I8: return new Int8Array(n);
    case VT.U16: return new Uint16Array(n);
    case VT.I16: return new Int16Array(n);
    case VT.U32: return new Uint32Array(n);
    case VT.I32: return new Int32Array(n);
    case VT.F32: return new Float32Array(n);
    case VT.F64: return new Float64Array(n);
  }
  return null;
}

/**
 * Parse the GGUF header (metadata + tensor infos). Throws NeedMoreDataError if
 * `bytes` is a prefix that ends before the header is complete.
 * Returns { version, metadata: Map, tensors, tensorMap: Map, alignment, dataOffset }.
 * tensors[i] = { name, dims (ne0 first), type, typeName, offset (absolute), nbytes, nelements }.
 */
export function parseGGUFHeader(bytes) {
  const r = new Reader(toU8(bytes));
  if (r.u32() !== GGUF_MAGIC) throw new Error('Not a GGUF file (bad magic)');
  const version = r.u32();
  if (version < 2 || version > 3) throw new Error(`Unsupported GGUF version ${version}`);
  const nTensors = r.u64();
  const nKv = r.u64();

  const metadata = new Map();
  for (let i = 0; i < nKv; i++) {
    const key = r.str();
    const t = r.u32();
    metadata.set(key, r.value(t));
  }

  const alignment = metadata.get('general.alignment') ?? 32;
  const tensors = [];
  for (let i = 0; i < nTensors; i++) {
    const name = r.str();
    const nd = r.u32();
    const dims = [];
    for (let d = 0; d < nd; d++) dims.push(r.u64());
    const type = r.u32();
    const offset = r.u64();
    tensors.push({ name, dims, type, typeName: ggmlTypeName(type), offset, nbytes: 0, nelements: 0 });
  }
  const dataOffset = Math.ceil(r.pos / alignment) * alignment;

  for (const t of tensors) {
    const info = GGML_TYPES[t.type];
    t.nelements = t.dims.reduce((a, b) => a * b, 1);
    t.nbytes = info ? (t.nelements / info.blockSize) * info.typeSize : NaN;
    t.offset += dataOffset;
  }
  return { version, metadata, tensors, tensorMap: new Map(tensors.map((t) => [t.name, t])), alignment, dataOffset };
}

/** Total file size implied by the header (end of the last tensor). */
export function ggufFileSize(header) {
  let end = header.dataOffset;
  for (const t of header.tensors) end = Math.max(end, t.offset + t.nbytes);
  return end;
}

/** `name-00001-of-00003.gguf` -> { index: 0, count: 3, name(i) } (the i-th shard's file name), else null. */
export function splitName(file) {
  const m = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i.exec(file);
  if (!m) return null;
  const count = +m[3];
  return { index: +m[2] - 1, count, name: (i) => `${m[1]}-${String(i + 1).padStart(5, '0')}-of-${m[3]}.gguf` };
}

/**
 * Merge the headers of a split GGUF (llama-gguf-split: shard 0 holds the metadata, every shard its own
 * tensors with offsets relative to its own data section). Tensors get `shard` (index into `headers`).
 */
export function mergeSplitHeaders(headers) {
  if (headers.length === 1) { for (const t of headers[0].tensors) t.shard = 0; return headers[0]; }
  const tensors = [];
  headers.forEach((h, i) => { for (const t of h.tensors) { t.shard = i; tensors.push(t); } });
  const want = headers[0].metadata.get('split.tensors.count');
  if (want != null && want !== tensors.length) throw new Error(`split GGUF: ${tensors.length} tensors in ${headers.length} files, the header says ${want}`);
  return { ...headers[0], tensors, tensorMap: new Map(tensors.map((t) => [t.name, t])), shards: headers };
}

function meta(md, key) {
  return md instanceof Map ? md.get(key) : md[key];
}

/** llama.cpp llama_ftype (general.file_type) -> name. */
export const FILE_TYPES = {
  0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 7: 'Q8_0', 8: 'Q5_0', 9: 'Q5_1', 10: 'Q2_K', 11: 'Q3_K_S', 12: 'Q3_K_M',
  13: 'Q3_K_L', 14: 'Q4_K_S', 15: 'Q4_K_M', 16: 'Q5_K_S', 17: 'Q5_K_M', 18: 'Q6_K', 19: 'IQ2_XXS', 20: 'IQ2_XS',
  21: 'Q2_K_S', 22: 'IQ3_XS', 23: 'IQ3_XXS', 24: 'IQ1_S', 25: 'IQ4_NL', 26: 'IQ3_S', 27: 'IQ3_M', 28: 'IQ2_S',
  29: 'IQ2_M', 30: 'IQ4_XS', 31: 'IQ1_M', 32: 'BF16', 36: 'TQ1_0', 37: 'TQ2_0', 38: 'MXFP4_MOE',
};

/** Architectures the engines run (GGUF general.architecture). */
export const ARCHS = ['qwen3', 'qwen35'];

/**
 * Model hyper-parameters of a Qwen3 / Qwen3.5 GGUF. `tensors` (optional) is used to detect tied
 * embeddings and the per-tensor weight types (cfg.types: name -> GGML type, non-enumerable).
 * Qwen3.5 (arch qwen35, a Gated DeltaNet hybrid) adds:
 *   layerTypes: per layer 'attn' (full attention) | 'deltanet' (linear attention, recurrent state)
 *   ssm: { convKernel, headK (= state size), headV, nK (key heads), nV (value heads), inner (= nV*headV),
 *          convDim (= 2*nK*headK + inner) }   ropeDims: rotary dims of a head (partial RoPE)
 *   ropeSections (M-RoPE t/h/w/e sections, used for images), attnGate: q projection = [q | gate] per head
 */
export function modelConfig(metadata, tensors) {
  const arch = meta(metadata, 'general.architecture') ?? 'qwen3';
  const g = (k) => meta(metadata, `${arch}.${k}`);
  const dim = g('embedding_length');
  const nHeads = g('attention.head_count');
  const tokens = meta(metadata, 'tokenizer.ggml.tokens');
  let tied = undefined, types, merged = false;
  if (tensors) {
    const list = tensors instanceof Map ? [...tensors.values()] : tensors;
    tied = !list.some((t) => t.name === 'output.weight');
    merged = list.some((t) => t.name.endsWith('.attn_qkv_gate.weight'));
    if (list[0]?.type != null) types = Object.fromEntries(list.filter((t) => t.dims?.length >= 2).map((t) => [t.name, t.type]));
  }
  const ft = meta(metadata, 'general.file_type');
  // MTP / NextN draft blocks (newer conversions) are appended after the trunk: not run here
  const nextn = g('nextn_predict_layers') ?? 0;
  const cfg = {
    arch,
    nLayers: g('block_count') - nextn,
    dim,
    nHeads,
    nKvHeads: g('attention.head_count_kv') ?? nHeads,
    headDim: g('attention.key_length') ?? dim / nHeads,
    valueDim: g('attention.value_length') ?? g('attention.key_length') ?? dim / nHeads,
    hiddenDim: g('feed_forward_length'),
    vocabSize: g('vocab_size') ?? tokens?.length,
    ropeTheta: g('rope.freq_base') ?? 10000,
    rmsEps: g('attention.layer_norm_rms_epsilon') ?? 1e-6,
    ctxLen: g('context_length'),
    bosId: meta(metadata, 'tokenizer.ggml.bos_token_id'),
    eosId: meta(metadata, 'tokenizer.ggml.eos_token_id'),
    padId: meta(metadata, 'tokenizer.ggml.padding_token_id'),
    tiedEmbeddings: tied,
    fileType: ft != null ? FILE_TYPES[ft] ?? `ftype ${ft}` : undefined,
  };
  if (arch === 'qwen35' || arch === 'qwen4exp') {
    const n = cfg.nLayers, rec = g('attention.recurrent_layers'), every = g('full_attention_interval') ?? 4;
    cfg.layerTypes = Array.from({ length: n }, (_, i) => ((rec ? !!rec[i] : (i + 1) % every !== 0) ? 'deltanet' : 'attn'));
    const headK = g('ssm.state_size'), nK = g('ssm.group_count'), nV = g('ssm.time_step_rank'), inner = g('ssm.inner_size');
    cfg.ssm = { convKernel: g('ssm.conv_kernel'), headK, headV: inner / nV, nK, nV, inner, convDim: 2 * nK * headK + inner };
    // llama.cpp conversions since mid-2026 merge attn_qkv + attn_gate -> attn_qkv_gate and ssm_beta + ssm_alpha -> ssm_beta_alpha
    if (merged) cfg.ssm.merged = true;
    if (nextn) cfg.nextnLayers = nextn;
    cfg.ropeDims = g('rope.dimension_count') ?? cfg.headDim;
    const sec = g('rope.dimension_sections');
    if (sec) cfg.ropeSections = Array.from(sec);
    cfg.attnGate = true;
  }
  if (arch === 'qwen4exp') {
    // Qwen4 (llama.cpp src/models/qwen4exp.cpp): hyper-connections (hc residual streams mixed by low-rank gates,
    // no layer norms), MoE FFN (softmax router, top-k renormalized, sigmoid-gated shared expert), the Gated
    // DeltaNet output gate is sigmoid (not silu), PLE n-gram hash embeddings in one layer, QSA sparse attention
    // (dense up to indexer.top_k keys), no output_norm (the final hc mixer), untied lm_head
    cfg.hiddenDim = g('expert_feed_forward_length');
    cfg.hc = { n: g('hyper_connection.count'), rank: g('hyper_connection.low_rank') };
    cfg.moe = { nExpert: g('expert_count'), nUsed: g('expert_used_count'), ffExp: g('expert_feed_forward_length'), ffShexp: g('expert_shared_feed_forward_length') };
    const pl = g('ple.layers');
    if (pl?.length) {
      const big = (a) => Array.from(a, (v) => BigInt(v));
      const nGram = g('ple.ngram_size'), per = g('ple.heads_per_ngram');
      cfg.ple = {
        layer: Number(pl[0]), nGram, perGram: per, heads: (nGram - 1) * per, headDim: g('embedding_length_per_layer_input'), conv: g('ple.conv_kernel'),
        eos: g('ple.eos_token_id'), image: g('ple.image_token_id') || g('ple.eos_token_id'),
        mult: big(g('ple.layer_multipliers')), offsets: big(g('ple.head_offsets')), vocabs: big(g('ple.head_vocab_sizes')),
      };
    }
    const ratios = g('attention.compress_ratios');
    cfg.indexer = { heads: g('attention.indexer.head_count'), keyLen: g('attention.indexer.key_length'), topK: g('attention.indexer.top_k'), ratio: ratios ? Math.max(...Array.from(ratios).slice(0, cfg.nLayers)) : 0 };
  }
  if (types) Object.defineProperty(cfg, 'types', { value: types, enumerable: false });
  return cfg;
}
/**
 * In-projection of Qwen3.5 Gated DeltaNet layer l as [tensor name, rows] parts in the fused row order
 * [Wqkv; Wz; Wbeta; Walpha] (merged conversions already store [qkv | z] and [beta | alpha]).
 */
export function inprojParts(cfg, l) {
  const b = `blk.${l}.`, S = cfg.ssm;
  return S.merged
    ? [[b + 'attn_qkv_gate.weight', S.convDim + S.inner], [b + 'ssm_beta_alpha.weight', 2 * S.nV]]
    : [[b + 'attn_qkv.weight', S.convDim], [b + 'attn_gate.weight', S.inner], [b + 'ssm_beta.weight', S.nV], [b + 'ssm_alpha.weight', S.nV]];
}

/** @deprecated name kept for callers written before Qwen3.5; same as modelConfig. */
export const qwen3Config = modelConfig;

// ---- f16 / Q8_0 helpers ----

const F16_TABLE = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x3ff;
    if (e === 0) t[h] = s * m * 2 ** -24;
    else if (e === 31) t[h] = m ? NaN : s * Infinity;
    else t[h] = s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return t;
})();

export function f16ToF32(h) {
  return F16_TABLE[h & 0xffff];
}

/** Convert a Uint16Array (or raw little-endian bytes) of f16 values to Float32Array. */
export function f16ArrayToF32(src, out) {
  const u16 = src instanceof Uint16Array ? src : null;
  const n = u16 ? u16.length : src.length >> 1;
  out ??= new Float32Array(n);
  if (u16) for (let i = 0; i < n; i++) out[i] = F16_TABLE[u16[i]];
  else for (let i = 0; i < n; i++) out[i] = F16_TABLE[src[2 * i] | (src[2 * i + 1] << 8)];
  return out;
}

/**
 * Split GGUF Q8_0 blocks (per block: f16 scale + 32 int8) of a [rows][cols] matrix
 * (GGUF dims [ne0=cols, ne1=rows]) into plain ROW-MAJOR arrays (tests / tools):
 * dstQ: rows*cols int8; dstS: rows*(cols/32) f32 scales. NOT the kernel layout: the WAT
 * kernels use the interleaved Q8_0x8 layout (q8.js repackQ8_0, WAT repack_q8_0).
 */
export function splitQ8_0RowMajor(src, rows, cols, dstQ, dstS) {
  if (cols % 32 !== 0) throw new Error('Q8_0 cols must be a multiple of 32');
  const nb = (rows * cols) / 32;
  if (src.length < nb * 34) throw new Error('Q8_0 source too short');
  dstQ ??= new Int8Array(rows * cols);
  dstS ??= new Float32Array(nb);
  const srcI8 = new Int8Array(src.buffer, src.byteOffset, nb * 34);
  for (let b = 0; b < nb; b++) {
    const o = b * 34;
    dstS[b] = F16_TABLE[src[o] | (src[o + 1] << 8)];
    dstQ.set(srcI8.subarray(o + 2, o + 34), b * 32);
  }
  return { q: dstQ, s: dstS };
}

/** Dequantize one row (cols values) of Q8_0 data starting at byte offset `byteOffset` of `src`. */
export function dequantRowQ8_0(src, byteOffset, cols, out) {
  out ??= new Float32Array(cols);
  const nb = cols / 32;
  for (let b = 0; b < nb; b++) {
    const o = byteOffset + b * 34;
    const d = F16_TABLE[src[o] | (src[o + 1] << 8)];
    for (let j = 0; j < 32; j++) {
      const q = src[o + 2 + j];
      out[b * 32 + j] = d * (q > 127 ? q - 256 : q);
    }
  }
  return out;
}

/** Read a full F32 or F16 tensor as Float32Array (copies; safe for unaligned offsets). */
export function readF32Tensor(fileBytes, tensor) {
  const u8 = toU8(fileBytes);
  const n = tensor.nelements;
  if (tensor.type === GGML_TYPE.F32) {
    const out = new Float32Array(n);
    new Uint8Array(out.buffer).set(u8.subarray(tensor.offset, tensor.offset + n * 4));
    return out;
  }
  if (tensor.type === GGML_TYPE.F16) return f16ArrayToF32(u8.subarray(tensor.offset, tensor.offset + n * 2));
  if (tensor.type === GGML_TYPE.Q8_0) {
    return dequantRowQ8_0(u8, tensor.offset, n);
  }
  if (tensor.type === GGML_TYPE.BF16) {
    const out = new Float32Array(n), w = new Uint32Array(out.buffer);
    for (let i = 0; i < n; i++) w[i] = (u8[tensor.offset + 2 * i] | (u8[tensor.offset + 2 * i + 1] << 8)) << 16;
    return out;
  }
  throw new Error(`readF32Tensor: unsupported type ${tensor.typeName} for ${tensor.name}`);
}

/** Rows of the PLE table for token `tok` with predecessors prev[0] (1 back), prev[1] (2 back)... (llama.cpp set_input). */
export function pleRows(ple, tok, prev) {
  const ctx = [BigInt(tok)];
  let cut = false;
  for (let s = 1; s < ple.nGram; s++) {
    const t = cut ? -1 : (prev[s - 1] ?? -1);
    cut = cut || t < 0 || t === ple.eos;
    ctx.push(BigInt(cut ? ple.eos : t));
  }
  const rows = [];
  for (let n = 2; n <= ple.nGram; n++) {
    let mixed = BigInt.asUintN(64, ctx[0] * ple.mult[0]);
    for (let j = 1; j < n; j++) mixed ^= BigInt.asUintN(64, ctx[j] * ple.mult[j]);
    for (let g = 0; g < ple.perGram; g++) {
      const h = (n - 2) * ple.perGram + g;
      rows.push(Number(mixed % ple.vocabs[h] + ple.offsets[h]));
    }
  }
  return rows;
}
