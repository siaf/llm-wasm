// Weight quantization formats: GGML block types -> WAT matrix kinds, sizes of the repacked "x8"
// layouts the WAT kernels read, and the per-model wasm module names. llama.cpp's dequantization
// and JS versions of the WAT repack_* functions (tests, reference) are in quants-ref.js.
//
// All repacked kinds share the Q8_0x8 geometry (see the header of src/wat/llm.wat): rows in groups
// of 8, 32-column blocks, and inside a group-block the weights of 4 rows x 4 columns form one
// 16-byte vector V[h][k] (h = row half, k = column quad, byte r*4 + j = W[8g + 4h + r][32b + 4k + j]).
//   Q4_0x8 / Q4_1x8 / Q4_Kx8  q: 128 B per group-block: byte i of vector k = V[0][k] (low nibble) |
//                                V[1][k] (high nibble), values 0..15 (unsigned, as in GGUF)
//   Q6_Kx8                    q: 192 B per group-block: 128 B low nibbles as above, then 4 x 16 B high
//                                bits: vector k2 holds the 2 high bits of V[0][2k2] (bits 0-1),
//                                V[1][2k2] (2-3), V[0][2k2+1] (4-5), V[1][2k2+1] (6-7); values 0..63
//   Q5_Kx8                    q: 160 B per group-block: 128 B low nibbles as above, then 2 x 16 B fifth
//                                bits: vector k4 holds bit 4 of V[h][4k4 + i] at bit 2i + h; values 0..31
//   Q2_Kx8                    q: 64 B per group-block: 4 x 16 B 2-bit planes: vector k2 holds V[0][2k2]
//                                (bits 0-1), V[1][2k2] (2-3), V[0][2k2+1] (4-5), V[1][2k2+1] (6-7); values 0..3
//   Q3_Kx8                    q: 96 B per group-block: the 64 B of 2-bit planes as Q2_Kx8, then 2 x 16 B third
//                                bits: vector k4 holds bit 2 of V[h][4k4 + i] at bit 2i + h; values 0..7
//                                (GGUF value + 4: llama.cpp's q - (hmask ? 0 : 4) = (q | hbit << 2) - 4)
//   IQ4_NLx8                  q: as Q4_0x8 (codes 0..15 index kvalues_iq4nl)
//   s (scales, f16 bits as in GGUF, row order inside each 8-row group):
//     Q4_0x8 / IQ4_NLx8 per group-block 16 B: d[8]          w = d * (q - 8)  /  d * kvalues_iq4nl[q]
//     Q4_1x8 per group-block 32 B: d[8] m[8]                w = d * q + m
//     Q4_Kx8 / Q5_Kx8 per group and 256-column super-block 160 B: d[8] dmin[8], then per 32-block
//            sc[8] m[8] (u8, the decoded 6-bit values)  w = d*sc * q - dmin*m
//     Q6_Kx8 / Q3_Kx8 per group-super-block 144 B: d[8], then per 32-block sc0[8] sc1[8] (int8, the
//            scales of its two 16-column halves)          w = d*sc * (q - 32)  /  d*sc * (q - 4)
//     Q2_Kx8 per group-super-block 160 B: d[8] dmin[8], then per 32-block sc[8] m[8], byte r = the two
//            4-bit values of its 16-column halves (low nibble: columns 0-15, as in GGUF)
//                                                          w = d*sc * q - dmin*m
// Every value is kept exactly (no re-quantization); only Q4_K's and Q3_K's 6-bit scales widen to bytes.
import { GGML_TYPES } from './gguf.js';

/** WAT matrix kinds (index into the kernel table: kind*8 + variant, see src/wat/llm.wat). */
export const KIND = { Q8_0: 0, Q4_0: 1, Q4_1: 2, Q4_K: 3, Q6_K: 4, Q5_K: 5, IQ4_XS: 6, Q2_K: 7, Q3_K: 8, IQ4_NL: 9 };
/** Per kind: GGML type, repacked bytes per 8-row x 32-column group-block (qb weights, sb scales),
 *  GGUF block size, and the build flag whose wasm modules contain its kernels. */
export const KINDS = [
  { name: 'Q8_0', ggml: 8, qb: 256, sb: 16, block: 32, flag: 'q8' },
  { name: 'Q4_0', ggml: 2, qb: 128, sb: 16, block: 32, flag: 'q40' },
  { name: 'Q4_1', ggml: 3, qb: 128, sb: 32, block: 32, flag: 'q40' },
  { name: 'Q4_K', ggml: 12, qb: 128, sb: 20, block: 256, flag: 'q4k' },
  { name: 'Q6_K', ggml: 14, qb: 192, sb: 18, block: 256, flag: 'q6k' },
  { name: 'Q5_K', ggml: 13, qb: 160, sb: 20, block: 256, flag: 'q5k' },
  { name: 'IQ4_XS', ggml: 23, qb: 128, sb: 10, block: 256, flag: 'iq4' },
  { name: 'Q2_K', ggml: 10, qb: 64, sb: 20, block: 256, flag: 'q2k' },
  { name: 'Q3_K', ggml: 11, qb: 96, sb: 18, block: 256, flag: 'q3k' },
  { name: 'IQ4_NL', ggml: 20, qb: 128, sb: 16, block: 32, flag: 'iq4nl' },
];
const KIND_BY_GGML = new Map(KINDS.map((k, i) => [k.ggml, i]));

/** WAT kind for a GGML tensor type, or -1 if no kernel exists. */
export const kindOfType = (type) => KIND_BY_GGML.get(type) ?? -1;
export const SUPPORTED_TYPES = KINDS.map((k) => k.name);
export const pad8 = (n) => (n + 7) & ~7;

// ---------------------------------------------------------------- per-model wasm modules
/** Build flags per quant set (scripts/build.mjs emits one module per arch x set x SIMD tier x threads). */
export const QUANT_SETS = {
  all: ['q8', 'q40', 'q4k', 'q5k', 'q6k', 'iq4', 'q2k', 'q3k', 'iq4nl'],
  q8: ['q8'],
  q4km: ['q4k', 'q6k'],
  q40: ['q40', 'q6k'],
  q6k: ['q6k'],
  q2k: ['q2k', 'q3k', 'q6k'], // Qwen3 Q2_K / Q2_K_L (Q2_K + Q3_K, Q6_K embedding), Q3_K_S
  q3km: ['q3k', 'q4k', 'q5k', 'q6k'], // Qwen3 Q3_K_M / Q3_K_L
  iq4: ['q4k', 'q5k', 'q6k', 'iq4'], // Qwen3 IQ4_XS / UD-Q4_K_XL
  iq4nl: ['q6k', 'iq4nl'], // Qwen3 IQ4_NL
  q4km5: ['q8', 'q4k', 'q5k', 'q6k'], // Qwen3.5 Q4_K_M: Q5_K qkv / ssm_out, Q8_0 ssm_alpha / ssm_beta
  q3km5: ['q8', 'q3k', 'q4k', 'q5k', 'q6k'], // Qwen3.5 Q3_K_M / Q3_K_S
  iq45: ['q8', 'q4k', 'q5k', 'q6k', 'iq4'], // Qwen3.5 IQ4_XS / UD-Q4_K_XL
  iq4nl5: ['q8', 'q5k', 'q6k', 'iq4nl'], // Qwen3.5 IQ4_NL
  q4x: ['q8', 'q4k', 'q5k', 'q6k', 'iq4'], // Qwen4 MoE UD-Q4_K_M: + IQ4_XS experts
};
/** Per-model module sets per architecture (llm.wasm, the 'all' set, has every arch and kind). */
export const ARCH_SETS = { qwen3: ['q8', 'q4km', 'q40', 'q6k', 'q2k', 'q3km', 'iq4', 'iq4nl'], qwen35: ['q8', 'q4km5', 'q3km5', 'iq45', 'iq4nl5'], qwen4exp: ['q4x'] };
/** Sets for files with Q2_K / Q3_K / IQ4 weights (3-5 kinds each): their own size budget (scripts/size.mjs). */
export const LOW_BIT_SETS = ['q2k', 'q3km', 'iq4', 'iq4nl', 'q3km5', 'iq45', 'iq4nl5'];
/** Extra build flags per architecture: qwen35 adds the Gated DeltaNet layer program (;;#if qwen35). */
export const ARCH_FLAGS = { qwen3: [], qwen35: ['qwen35'], qwen4exp: ['qwen35', 'qwen4exp'] };
/** Module name (dist/<name>.wasm): llm[-simd|-scalar][-st] for the all-quants set, else llm-<arch>-<set>[...]. */
export function buildFileName({ set = 'all', tier = 'relaxed', st = false, arch = 'qwen3' } = {}) {
  return (set === 'all' ? 'llm' : `llm-${arch ?? 'qwen3'}-${set}`) + (tier === 'relaxed' ? '' : '-' + tier) + (st ? '-st' : '');
}
/** Inverse of buildFileName (also accepts llm-prof): { set, arch, tier, st, prof }. */
export function parseBuildName(name) {
  const m = /^llm(?:-(qwen4exp|qwen35|qwen3)-(\w+?))?(-simd|-scalar)?(-st|-prof)?$/.exec(name);
  if (!m) throw new Error(`unknown wasm build ${name}`);
  return { set: m[2] ?? 'all', arch: m[1] ?? null, tier: m[3]?.slice(1) ?? 'relaxed', st: m[4] === '-st', prof: m[4] === '-prof' };
}
/** Smallest quant set of `arch` whose modules have kernels for every kind in `kinds` (iterable of kind ids). */
export function quantSetFor(kinds, arch = 'qwen3') {
  const need = new Set([...kinds].filter((k) => k >= 0).map((k) => KINDS[k].flag));
  let best = 'all';
  for (const set of ARCH_SETS[arch] ?? []) {
    const flags = QUANT_SETS[set];
    if ([...need].every((f) => flags.includes(f)) && flags.length < QUANT_SETS[best].length) best = set;
  }
  return best;
}
/** Matrix kinds used by a parsed GGUF header (2-D tensors, excluding norms / 1-D and the DeltaNet conv kernels); F32 /
 *  F16 / BF16 matrices count as Q8_0 (the wasm loader re-quantizes them, model.js requantQ8). */
export function headerKinds(header) {
  const kinds = new Set();
  for (const t of header.tensors) {
    if (t.dims.length < 2 || (t.dims[1] ?? 1) <= 1 || t.name.endsWith('ssm_conv1d.weight')) continue;
    if (t.name === 'per_layer_token_embd.weight') continue; // Qwen4's IQ4_NL n-gram table: read row by row (ple.js)
    kinds.add([0, 1, 30].includes(t.type) ? KIND.Q8_0 : kindOfType(t.type));
  }
  return kinds;
}

/**
 * Per-tensor GGML types of a standard llama.cpp Qwen3 file of `fileType` (general.file_type name),
 * for memory plans made without the tensor list (model catalog, cached header checks). Q4_K_M:
 * Q6_K token embedding and attn_v / ffn_down in llama.cpp's "more bits" layers (i < n/8, i >= 7n/8,
 * (i - n/8) % 3 == 2), Q4_K elsewhere; Q4_0: Q4_1 ffn_down in the first n/8 layers; Q4_0 / Q6_K:
 * Q6_K embedding. Unknown file types -> Q8_0. (Exact for the unsloth Qwen3 0.6B / 1.7B files.)
 */
export function guessTypes(cfg, fileType = cfg.fileType) {
  const T = { Q8_0: 8, Q4_0: 2, Q4_1: 3, Q4_K: 12, Q6_K: 14, Q5_K: 13, Q2_K: 10, Q3_K: 11, IQ4_NL: 20, IQ4_XS: 23 }, types = {}, n = cfg.nLayers, n8 = Math.floor(n / 8);
  const more = (i) => i < n8 || i >= Math.floor((7 * n) / 8) || (i - n8) % 3 === 2;
  const main = { Q4_K_M: T.Q4_K, Q4_0: T.Q4_0, Q6_K: T.Q6_K, Q2_K: T.Q2_K, Q3_K_M: T.Q3_K, IQ4_XS: T.IQ4_XS, IQ4_NL: T.IQ4_NL }[fileType] ?? T.Q8_0;
  const iq4 = main === T.IQ4_XS || main === T.IQ4_NL, k3 = fileType === 'Q3_K_M', n16 = Math.floor(n / 16);
  types['token_embd.weight'] = main === T.Q8_0 ? T.Q8_0 : T.Q6_K;
  if (cfg.tiedEmbeddings === false) types['output.weight'] = types['token_embd.weight'];
  if (cfg.arch === 'qwen35') {
    // unsloth Qwen3.5 Q4_K_M: Q5_K attn_qkv / ssm_out, Q8_0 ssm_alpha / ssm_beta, Q6_K attn_v (4 of 6) and
    // ffn_down in the "more bits" layers (the estimate takes Q6_K for every attn_v); Q3_K_M: Q4_K attn_qkv / ssm_out /
    // attn_output / ffn_down (Q5_K in the first n/16 layers), attn_v Q5_K in the first 2 attention layers, else
    // Q4_K; IQ4_XS / IQ4_NL: Q5_K ssm_out / attn_v
    const k4 = fileType === 'Q4_K_M';
    let ia = 0;
    for (let i = 0; i < n; i++) {
      const b = `blk.${i}.`, put = (s, t) => { types[b + s + '.weight'] = t; };
      if (cfg.layerTypes?.[i] === 'attn') {
        for (const s of ['attn_q', 'attn_k']) put(s, main);
        put('attn_output', k3 ? T.Q4_K : main);
        put('attn_v', k4 ? T.Q6_K : k3 ? (ia < 2 ? T.Q5_K : T.Q4_K) : iq4 ? T.Q5_K : main);
        ia++;
      } else {
        put('attn_qkv', k4 ? 13 : k3 ? T.Q4_K : main); put('attn_gate', main); put('ssm_out', k4 || iq4 ? 13 : k3 ? T.Q4_K : main);
        put('ssm_alpha', k4 || k3 || iq4 ? T.Q8_0 : main); put('ssm_beta', k4 || k3 || iq4 ? T.Q8_0 : main);
      }
      put('ffn_gate', main); put('ffn_up', main);
      put('ffn_down', k4 && more(i) ? T.Q6_K : k3 ? (i < n16 ? T.Q5_K : T.Q4_K) : main);
    }
    return types;
  }
  // Q2_K: Q3_K attn_v / attn_output / ffn_down; Q3_K_M: Q4_K attn_output, Q5_K attn_v in layers 0-1 and ffn_down in
  // the first n/16 layers, Q4_K for the other attn_v / ffn_down
  for (let i = 0; i < n; i++) {
    for (const s of ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down']) {
      types[`blk.${i}.${s}.weight`] = fileType === 'Q4_K_M' && (s === 'attn_v' || s === 'ffn_down') && more(i) ? T.Q6_K
        : fileType === 'Q4_0' && s === 'ffn_down' && i < n8 ? T.Q4_1
          : fileType === 'Q2_K' && (s === 'attn_v' || s === 'attn_output' || s === 'ffn_down') ? T.Q3_K
            : k3 && s === 'attn_output' ? T.Q4_K
              : k3 && s === 'attn_v' ? (i < 2 ? T.Q5_K : T.Q4_K)
                : k3 && s === 'ffn_down' ? (i < n16 ? T.Q5_K : T.Q4_K) : main;
    }
  }
  return types;
}

/** Bytes of the repacked q and s arrays of a rows x cols matrix (rows padded to 8). */
export function matBytes(kind, rows, cols) {
  const K = KINDS[kind], gb = (pad8(rows) / 8) * (cols / 32);
  if (cols % K.block) throw new Error(`${K.name}: cols ${cols} is not a multiple of ${K.block}`);
  return { q: gb * K.qb, s: gb * K.sb };
}
/** Byte offsets of row r (a multiple of 8) inside the repacked q / s arrays. */
export const rowOffsets = (kind, r, cols) => {
  const gb = (r / 8) * (cols / 32);
  return { q: gb * KINDS[kind].qb, s: gb * KINDS[kind].sb };
};

/** Bytes per row of a GGUF tensor of `type` with `cols` columns. */
export const ggufRowBytes = (type, cols) => (cols / GGML_TYPES[type].blockSize) * GGML_TYPES[type].typeSize;
