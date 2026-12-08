// llama.cpp's dequantize_row_* for the supported weight types (JS reference forward pass, tests)
// and JS versions of the WAT repack_* functions (the layout specification; see quants.js).
import { f16ToF32, GGML_TYPES } from './gguf.js';
import { KIND, KINDS, kindOfType, matBytes, ggufRowBytes } from './quants.js';

// ---------------------------------------------------------------- GGUF dequantization (llama.cpp)
const f = Math.fround;
const h16 = (u8, o) => f16ToF32(u8[o] | (u8[o + 1] << 8));
const i8 = (v) => (v << 24) >> 24;
/** llama.cpp kvalues_iq4nl: the 16 non-linear levels of IQ4_NL / IQ4_XS codes. */
export const IQ4NL = Int8Array.of(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

/** llama.cpp get_scale_min_k4: 6-bit scale and min of sub-block j from the 12 scale bytes at o. */
export function scaleMinK4(u8, o, j) {
  if (j < 4) return [u8[o + j] & 63, u8[o + j + 4] & 63];
  return [(u8[o + j + 4] & 0xf) | ((u8[o + j - 4] >> 6) << 4), (u8[o + j + 4] >> 4) | ((u8[o + j] >> 6) << 4)];
}

/** Q3_K's 6-bit scale j (0..15, unsigned, + 32 bias) from the 12 scale bytes at o (llama.cpp's kmask1 / kmask2 unpacking). */
export const q3Scale = (u8, o, j) => ((u8[o + (j & 7)] >> (4 * (j >> 3))) & 15) | (((u8[o + 8 + (j & 3)] >> (2 * (j >> 2))) & 3) << 4);

/** GGML types dequantRow reads (F32, F16, Q4_0, Q4_1, Q5_1, Q8_0, Q2_K .. Q6_K, IQ4_NL, IQ4_XS, BF16). */
export const DEQUANT_ROW_TYPES = new Set([0, 1, 2, 3, 7, 8, 10, 11, 12, 13, 14, 20, 23, 30]);

/** Dequantize n values of a GGUF tensor of `type` starting at byte offset `off` (n a multiple of the block size). */
export function dequantRow(type, u8, off, n, out = new Float32Array(n)) {
  switch (type) {
    case 0: { const dv = new DataView(u8.buffer, u8.byteOffset + off, 4 * n); for (let i = 0; i < n; i++) out[i] = dv.getFloat32(4 * i, true); return out; }
    case 1: for (let i = 0; i < n; i++) out[i] = h16(u8, off + 2 * i); return out;
    case 8: // Q8_0
      for (let b = 0; b < n / 32; b++) {
        const o = off + b * 34, d = h16(u8, o);
        for (let j = 0; j < 32; j++) out[b * 32 + j] = f(d * i8(u8[o + 2 + j]));
      }
      return out;
    case 2: // Q4_0: y = (q - 8) * d
      for (let b = 0; b < n / 32; b++) {
        const o = off + b * 18, d = h16(u8, o);
        for (let j = 0; j < 16; j++) {
          out[b * 32 + j] = f(((u8[o + 2 + j] & 0xf) - 8) * d);
          out[b * 32 + j + 16] = f(((u8[o + 2 + j] >> 4) - 8) * d);
        }
      }
      return out;
    case 3: // Q4_1: y = q * d + m
      for (let b = 0; b < n / 32; b++) {
        const o = off + b * 20, d = h16(u8, o), m = h16(u8, o + 2);
        for (let j = 0; j < 16; j++) {
          out[b * 32 + j] = f(f((u8[o + 4 + j] & 0xf) * d) + m);
          out[b * 32 + j + 16] = f(f((u8[o + 4 + j] >> 4) * d) + m);
        }
      }
      return out;
    case 7: // Q5_1: y = q * d + m, q = 4 low bits from qs plus a fifth bit from the 32-bit qh (bit j / j + 16)
      for (let b = 0; b < n / 32; b++) {
        const o = off + b * 24, d = h16(u8, o), m = h16(u8, o + 2);
        const qh = (u8[o + 4] | (u8[o + 5] << 8) | (u8[o + 6] << 16) | (u8[o + 7] << 24)) >>> 0;
        for (let j = 0; j < 16; j++) {
          out[b * 32 + j] = f(f(((u8[o + 8 + j] & 0xf) | (((qh >>> j) & 1) << 4)) * d) + m);
          out[b * 32 + j + 16] = f(f(((u8[o + 8 + j] >> 4) | (((qh >>> (j + 16)) & 1) << 4)) * d) + m);
        }
      }
      return out;
    case 10: // Q2_K: 16 sub-blocks of 16 with 4-bit scale / min: y = d*sc * q - dmin*m, q = 2 bits of qs[32n + l] at 2j
      for (let i = 0; i < n / 256; i++) {
        const o = off + i * 84, d = h16(u8, o + 80), dmin = h16(u8, o + 82);
        for (let c = 0; c < 256; c++) {
          const sc = u8[o + (c >> 4)], dl = f(d * (sc & 0xf)), ml = f(dmin * (sc >> 4));
          out[i * 256 + c] = f(f(dl * ((u8[o + 16 + 32 * (c >> 7) + (c & 31)] >> (2 * ((c >> 5) & 3))) & 3)) - ml);
        }
      }
      return out;
    case 11: // Q3_K: y = d * (sc - 32) * ((q | hbit << 2) - 4), 6-bit scales packed in 12 bytes
      for (let i = 0; i < n / 256; i++) {
        const o = off + i * 110, d = h16(u8, o + 108);
        for (let c = 0; c < 256; c++) {
          const dl = f(d * (q3Scale(u8, o + 96, c >> 4) - 32));
          const q = ((u8[o + 32 + 32 * (c >> 7) + (c & 31)] >> (2 * ((c >> 5) & 3))) & 3) | (((u8[o + (c & 31)] >> (c >> 5)) & 1) << 2);
          out[i * 256 + c] = f(dl * (q - 4));
        }
      }
      return out;
    case 12: // Q4_K: per 64 values two sub-blocks: y = d*sc * q - dmin*m
      for (let i = 0; i < n / 256; i++) {
        const o = off + i * 144, d = h16(u8, o), dmin = h16(u8, o + 2);
        for (let j = 0; j < 4; j++) {
          const [s1, m1] = scaleMinK4(u8, o + 4, 2 * j), [s2, m2] = scaleMinK4(u8, o + 4, 2 * j + 1);
          const d1 = f(d * s1), mm1 = f(dmin * m1), d2 = f(d * s2), mm2 = f(dmin * m2);
          for (let l = 0; l < 32; l++) {
            const q = u8[o + 16 + 32 * j + l];
            out[i * 256 + 64 * j + l] = f(f(d1 * (q & 0xf)) - mm1);
            out[i * 256 + 64 * j + 32 + l] = f(f(d2 * (q >> 4)) - mm2);
          }
        }
      }
      return out;
    case 13: // Q5_K: as Q4_K with a fifth bit per weight from qh (bit 2j / 2j+1 for the two sub-blocks of 64-chunk j)
      for (let i = 0; i < n / 256; i++) {
        const o = off + i * 176, d = h16(u8, o), dmin = h16(u8, o + 2);
        for (let j = 0; j < 4; j++) {
          const [s1, m1] = scaleMinK4(u8, o + 4, 2 * j), [s2, m2] = scaleMinK4(u8, o + 4, 2 * j + 1);
          const d1 = f(d * s1), mm1 = f(dmin * m1), d2 = f(d * s2), mm2 = f(dmin * m2);
          for (let l = 0; l < 32; l++) {
            const q = u8[o + 48 + 32 * j + l], H = u8[o + 16 + l];
            out[i * 256 + 64 * j + l] = f(f(d1 * ((q & 0xf) + ((H >> (2 * j)) & 1) * 16)) - mm1);
            out[i * 256 + 64 * j + 32 + l] = f(f(d2 * ((q >> 4) + ((H >> (2 * j + 1)) & 1) * 16)) - mm2);
          }
        }
      }
      return out;
    case 14: // Q6_K: y = d * sc * (q - 32), 16 sub-blocks of 16
      for (let i = 0; i < n / 256; i++) {
        const o = off + i * 210, d = h16(u8, o + 208);
        for (let h = 0; h < 2; h++) {
          const ql = o + 64 * h, qh = o + 128 + 32 * h, sc = o + 192 + 8 * h, y = i * 256 + 128 * h;
          for (let l = 0; l < 32; l++) {
            const is = l >> 4, H = u8[qh + l];
            const q1 = ((u8[ql + l] & 0xf) | ((H & 3) << 4)) - 32;
            const q2 = ((u8[ql + l + 32] & 0xf) | (((H >> 2) & 3) << 4)) - 32;
            const q3 = ((u8[ql + l] >> 4) | (((H >> 4) & 3) << 4)) - 32;
            const q4 = ((u8[ql + l + 32] >> 4) | (((H >> 6) & 3) << 4)) - 32;
            out[y + l] = f(f(d * i8(u8[sc + is])) * q1);
            out[y + l + 32] = f(f(d * i8(u8[sc + is + 2])) * q2);
            out[y + l + 64] = f(f(d * i8(u8[sc + is + 4])) * q3);
            out[y + l + 96] = f(f(d * i8(u8[sc + is + 6])) * q4);
          }
        }
      }
      return out;
    case 20: // IQ4_NL: y = d * kvalues_iq4nl[q]
      for (let b = 0; b < n / 32; b++) {
        const o = off + b * 18, d = h16(u8, o);
        for (let j = 0; j < 16; j++) {
          out[b * 32 + j] = f(d * IQ4NL[u8[o + 2 + j] & 0xf]);
          out[b * 32 + j + 16] = f(d * IQ4NL[u8[o + 2 + j] >> 4]);
        }
      }
      return out;
    case 23: // IQ4_XS: 256-value super-block, 6-bit scale ls per 32: y = d * (ls - 32) * kvalues_iq4nl[q]
      for (let i = 0; i < n / 256; i++) {
        const o = off + i * 136, d = h16(u8, o), sh = u8[o + 2] | (u8[o + 3] << 8);
        for (let ib = 0; ib < 8; ib++) {
          const ls = ((u8[o + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
          const dl = f(d * (ls - 32)), q = o + 8 + 16 * ib, y = i * 256 + 32 * ib;
          for (let j = 0; j < 16; j++) {
            out[y + j] = f(dl * IQ4NL[u8[q + j] & 0xf]);
            out[y + j + 16] = f(dl * IQ4NL[u8[q + j] >> 4]);
          }
        }
      }
      return out;
    case 30: { // BF16
      const w = new Uint32Array(1), fl = new Float32Array(w.buffer);
      for (let i = 0; i < n; i++) { w[0] = (u8[off + 2 * i] | (u8[off + 2 * i + 1] << 8)) << 16; out[i] = fl[0]; }
      return out;
    }
  }
  throw new Error(`dequantRow: unsupported type ${GGML_TYPES[type]?.name ?? type}`);
}
export { ggufRowBytes };

// ---------------------------------------------------------------- repack (JS spec of the WAT repack_*)
// Per GGUF row: decoded codes q[cols] (0..15 / 0..63, or int8 for Q8_0) plus the scale fields.
function decodeRow(type, u8, o, cols) {
  const q = new Int32Array(cols), dv = (p) => u8[p] | (u8[p + 1] << 8);
  if (type === 2 || type === 3 || type === 20) {
    const bs = type === 3 ? 20 : 18, nb = cols / 32, d = new Uint16Array(nb), m = new Uint16Array(nb);
    for (let b = 0; b < nb; b++) {
      const p = o + b * bs;
      d[b] = dv(p);
      if (type === 3) m[b] = dv(p + 2);
      for (let j = 0; j < 16; j++) {
        const x = u8[p + bs - 16 + j];
        q[b * 32 + j] = x & 0xf;
        q[b * 32 + j + 16] = x >> 4;
      }
    }
    return { q, d, m };
  }
  if (type === 12 || type === 13) {
    const q5 = type === 13, bs = q5 ? 176 : 144, qo = q5 ? 48 : 16;
    const ns = cols / 256, d = new Uint16Array(ns), dm = new Uint16Array(ns), sc = new Uint8Array(ns * 8), m = new Uint8Array(ns * 8);
    for (let i = 0; i < ns; i++) {
      const p = o + i * bs;
      d[i] = dv(p); dm[i] = dv(p + 2);
      for (let j = 0; j < 8; j++) [sc[i * 8 + j], m[i * 8 + j]] = scaleMinK4(u8, p + 4, j);
      for (let j = 0; j < 4; j++) {
        for (let l = 0; l < 32; l++) {
          const x = u8[p + qo + 32 * j + l], H = q5 ? u8[p + 16 + l] : 0;
          q[i * 256 + 64 * j + l] = (x & 0xf) | (((H >> (2 * j)) & 1) << 4);
          q[i * 256 + 64 * j + 32 + l] = (x >> 4) | (((H >> (2 * j + 1)) & 1) << 4);
        }
      }
    }
    return { q, d, dm, sc, m };
  }
  if (type === 14) {
    const ns = cols / 256, d = new Uint16Array(ns), sc = new Int8Array(ns * 16);
    for (let i = 0; i < ns; i++) {
      const p = o + i * 210;
      d[i] = dv(p + 208);
      for (let j = 0; j < 16; j++) sc[i * 16 + j] = i8(u8[p + 192 + j]);
      for (let h = 0; h < 2; h++) {
        for (let l = 0; l < 32; l++) {
          const H = u8[p + 128 + 32 * h + l], a = u8[p + 64 * h + l], b = u8[p + 64 * h + 32 + l], y = i * 256 + 128 * h;
          q[y + l] = (a & 0xf) | ((H & 3) << 4);
          q[y + l + 32] = (b & 0xf) | (((H >> 2) & 3) << 4);
          q[y + l + 64] = (a >> 4) | (((H >> 4) & 3) << 4);
          q[y + l + 96] = (b >> 4) | (((H >> 6) & 3) << 4);
        }
      }
    }
    return { q, d, sc };
  }
  if (type === 10) { // Q2_K: codes 0..3, 4-bit scale / min per 16 columns
    const ns = cols / 256, d = new Uint16Array(ns), dm = new Uint16Array(ns), sc = new Uint8Array(ns * 16), m = new Uint8Array(ns * 16);
    for (let i = 0; i < ns; i++) {
      const p = o + i * 84;
      d[i] = dv(p + 80); dm[i] = dv(p + 82);
      for (let j = 0; j < 16; j++) { sc[i * 16 + j] = u8[p + j] & 15; m[i * 16 + j] = u8[p + j] >> 4; }
      for (let c = 0; c < 256; c++) q[i * 256 + c] = (u8[p + 16 + 32 * (c >> 7) + (c & 31)] >> (2 * ((c >> 5) & 3))) & 3;
    }
    return { q, d, dm, sc, m };
  }
  if (type === 11) { // Q3_K: codes 0..7 (GGUF value + 4), int8 scales sc - 32 per 16 columns
    const ns = cols / 256, d = new Uint16Array(ns), sc = new Int8Array(ns * 16);
    for (let i = 0; i < ns; i++) {
      const p = o + i * 110;
      d[i] = dv(p + 108);
      for (let j = 0; j < 16; j++) sc[i * 16 + j] = q3Scale(u8, p + 96, j) - 32;
      for (let c = 0; c < 256; c++) {
        q[i * 256 + c] = ((u8[p + 32 + 32 * (c >> 7) + (c & 31)] >> (2 * ((c >> 5) & 3))) & 3) | (((u8[p + (c & 31)] >> (c >> 5)) & 1) << 2);
      }
    }
    return { q, d, sc };
  }
  if (type === 23) { // IQ4_XS: codes 0..15 (the LUT index), int8 scales ls - 32 per 32-block
    const ns = cols / 256, d = new Uint16Array(ns), sc = new Int8Array(ns * 8);
    for (let i = 0; i < ns; i++) {
      const p = o + i * 136, sh = dv(p + 2);
      d[i] = dv(p);
      for (let j = 0; j < 8; j++) {
        sc[i * 8 + j] = (((u8[p + 4 + (j >> 1)] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4)) - 32;
        for (let l = 0; l < 16; l++) {
          const x = u8[p + 8 + 16 * j + l];
          q[i * 256 + 32 * j + l] = x & 0xf;
          q[i * 256 + 32 * j + 16 + l] = x >> 4;
        }
      }
    }
    return { q, d, sc };
  }
  throw new Error(`decodeRow: unsupported type ${type}`);
}

/**
 * Repack GGUF rows [0, rows) of a matrix of GGML `type` (bytes `src`, row-major GGUF blocks) into
 * the kind's x8 layout. Returns { kind, q: Uint8Array, s: Uint8Array } (padding rows zero).
 */
export function repackRows(type, src, rows, cols) {
  const kind = kindOfType(type);
  if (kind <= 0) throw new Error(`repackRows: type ${type} (Q8_0 uses q8.js repackQ8_0)`);
  const K = KINDS[kind], nb = cols / 32, rb = ggufRowBytes(type, cols);
  const { q: qn, s: sn } = matBytes(kind, rows, cols);
  const q = new Uint8Array(qn), s = new Uint8Array(sn), s16 = (p, v) => { s[p] = v & 0xff; s[p + 1] = v >> 8; };
  for (let r = 0; r < rows; r++) {
    const R = decodeRow(type, src, r * rb, cols), g = r >> 3, r8 = r & 7, h = r8 >> 2, rr = r8 & 3;
    for (let c = 0; c < cols; c++) {
      const b = c >> 5, cc = c & 31, k = cc >> 2, j = cc & 3, gb = (g * nb + b) * K.qb, v = R.q[c];
      if (kind === KIND.Q2_K || kind === KIND.Q3_K) {
        q[gb + (k >> 1) * 16 + rr * 4 + j] |= (v & 3) << ((k & 1) * 4 + h * 2);
        if (kind === KIND.Q3_K) q[gb + 64 + (k >> 2) * 16 + rr * 4 + j] |= (v >> 2) << ((k & 3) * 2 + h);
        continue;
      }
      q[gb + k * 16 + rr * 4 + j] |= (v & 0xf) << (4 * h);
      if (kind === KIND.Q6_K) q[gb + 128 + (k >> 1) * 16 + rr * 4 + j] |= (v >> 4) << ((k & 1) * 4 + h * 2);
      if (kind === KIND.Q5_K) q[gb + 128 + (k >> 2) * 16 + rr * 4 + j] |= (v >> 4) << ((k & 3) * 2 + h);
    }
    if (kind === KIND.Q4_0 || kind === KIND.Q4_1 || kind === KIND.IQ4_NL) {
      for (let b = 0; b < nb; b++) {
        const p = (g * nb + b) * K.sb;
        s16(p + r8 * 2, R.d[b]);
        if (kind === KIND.Q4_1) s16(p + 16 + r8 * 2, R.m[b]);
      }
    } else {
      for (let i = 0; i < cols / 256; i++) {
        const p = (g * (cols / 256) + i) * K.sb * 8;
        s16(p + r8 * 2, R.d[i]);
        if (kind === KIND.Q4_K || kind === KIND.Q5_K) {
          s16(p + 16 + r8 * 2, R.dm[i]);
          for (let jb = 0; jb < 8; jb++) { s[p + 32 + jb * 16 + r8] = R.sc[i * 8 + jb]; s[p + 40 + jb * 16 + r8] = R.m[i * 8 + jb]; }
        } else if (kind === KIND.Q2_K) {
          s16(p + 16 + r8 * 2, R.dm[i]);
          for (let jb = 0; jb < 8; jb++) {
            s[p + 32 + jb * 16 + r8] = R.sc[i * 16 + 2 * jb] | (R.sc[i * 16 + 2 * jb + 1] << 4);
            s[p + 40 + jb * 16 + r8] = R.m[i * 16 + 2 * jb] | (R.m[i * 16 + 2 * jb + 1] << 4);
          }
        } else if (kind === KIND.IQ4_XS) {
          for (let jb = 0; jb < 8; jb++) s[p + 16 + jb * 8 + r8] = R.sc[i * 8 + jb] & 0xff;
        } else {
          for (let jb = 0; jb < 8; jb++) { s[p + 16 + jb * 16 + r8] = R.sc[i * 16 + 2 * jb] & 0xff; s[p + 24 + jb * 16 + r8] = R.sc[i * 16 + 2 * jb + 1] & 0xff; }
        }
      }
    }
  }
  return { kind, q, s };
}

/**
 * Random GGUF-format rows of `type` (tests): random code / scale bytes, with the f16 super-scales
 * from `f16(signed)` (f16 bits; default: magnitudes ~2^-7..2^-6, negative ~30% of the time where
 * the format allows it).
 */
export function randomRows(type, rows, cols, rnd, { f16 } = {}) {
  f16 ??= (signed) => (signed && rnd() < 0.3 ? 0x8000 : 0) | (0x2000 + Math.floor(rnd() * 0x400));
  const u8 = new Uint8Array(rows * ggufRowBytes(type, cols)), bs = GGML_TYPES[type].typeSize;
  for (let i = 0; i < u8.length; i++) u8[i] = Math.floor(rnd() * 256);
  const put = (p, h) => { u8[p] = h & 0xff; u8[p + 1] = (h >> 8) & 0xff; };
  for (let o = 0; o < u8.length; o += bs) {
    if (type === 2 || type === 3 || type === 8) put(o, f16(true));
    if (type === 3) put(o + 2, f16(true));
    if (type === 12 || type === 13) { put(o, f16(false)); put(o + 2, f16(false)); }
    if (type === 14) put(o + 208, f16(true));
    if (type === 10) { put(o + 80, f16(false)); put(o + 82, f16(false)); }
    if (type === 11) put(o + 108, f16(true));
    if (type === 20 || type === 23) put(o, f16(true));
  }
  return u8;
}
