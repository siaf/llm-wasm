// Q8_0 helpers in plain JS: GGUF repack into the kernels' Q8_0x8 layout, reference
// quantize/matvec on plain row-major arrays (correctness oracle), and a "reasonably fast"
// row-major JS matvec used as the bench baseline.

// IEEE half -> float
export function f16ToF32(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

// float -> IEEE half bits, round to nearest even (incl. subnormals; |v| beyond f16 -> inf)
export function f32ToF16(v) {
  const f = new Float32Array([v]), u = new Uint32Array(f.buffer)[0];
  const sign = (u >>> 16) & 0x8000, e = (u >>> 23) & 0xff, m = u & 0x7fffff;
  if (e === 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
  const a = Math.abs(f[0]);
  if (a < 2 ** -24 * 0.5) return sign; // rounds to zero (ties-to-even at exactly half -> 0)
  if (a < 2 ** -14) { // subnormal half: value = m * 2^-24
    return sign | roundEven(a * 2 ** 24);
  }
  let he = e - 127 + 15, hm = m >>> 13;
  const rest = m & 0x1fff;
  if (rest > 0x1000 || (rest === 0x1000 && (hm & 1))) { hm++; if (hm === 0x400) { hm = 0; he++; } }
  if (he >= 31) return sign | 0x7c00;
  return sign | (he << 10) | hm;
}
/** Nearest f16-representable float (what the kernels see for a given f32 scale). */
export const f16Round = (v) => f16ToF32(f32ToF16(v));

// Q8_0x8 layout (see the header of src/wat/llm.wat): rows padded to a multiple of 8 and
// interleaved in groups of 8; inside a group's 256-byte block of 32 columns, 4-byte column quads
// of 4 rows: W[8g + 4h + r][32b + 4k + j] at g*8*cols + b*256 + h*128 + k*16 + r*4 + j.
// Scales: f16 bits (Uint16Array), 8 per group-block in row order.
export const q8x8QOffset = (r, c, cols) => (r >> 3) * 8 * cols + (c >> 5) * 256 + ((r >> 2) & 1) * 128 + ((c >> 2) & 7) * 16 + (r & 3) * 4 + (c & 3);
export const q8x8SIndex = (r, b, nb) => ((r >> 3) * nb + b) * 8 + (r & 7);
export const paddedRows = (rows) => (rows + 7) & ~7;

// Store one 32-value block (scale bits h, int8 values v[0..32)) of row r. Blocks with a negative
// scale are stored negated (scale and values) so every stored scale is >= 0; -128 -> -127 so
// |w| fits the sign trick.
function putBlock(q, s, r, b, cols, h, v) {
  const neg = h & 0x8000;
  s[q8x8SIndex(r, b, cols / 32)] = h & 0x7fff;
  for (let k = 0; k < 32; k++) {
    const x = v(k) === -128 ? -127 : v(k);
    q[q8x8QOffset(r, b * 32 + k, cols)] = neg ? -x : x;
  }
}

// GGUF Q8_0 (34-byte blocks: f16 scale + 32 int8) -> Q8_0x8:
//   q: Int8Array paddedRows*cols, s: Uint16Array paddedRows*cols/32 (padding rows zeroed).
export function repackQ8_0(src, rows, cols, q, s) {
  if (cols % 32) throw new Error('cols must be a multiple of 32');
  const nb = cols / 32;
  const dv = new DataView(src.buffer, src.byteOffset, src.byteLength);
  q.fill(0, 0, paddedRows(rows) * cols);
  s.fill(0, 0, paddedRows(rows) * nb);
  for (let r = 0; r < rows; r++) {
    for (let b = 0; b < nb; b++) {
      const o = (r * nb + b) * 34;
      putBlock(q, s, r, b, cols, dv.getUint16(o, true), (k) => (src[o + 2 + k] << 24) >> 24);
    }
  }
}

// Row-major q[rows*cols] / f32 s[rows*cols/32] -> Q8_0x8 (qDst Int8Array, sDst Uint16Array sized
// for paddedRows). Scales are rounded to f16: use f16Round on s for reference computations.
export function packQ8x8(q, s, rows, cols, qDst, sDst) {
  const nb = cols / 32;
  qDst.fill(0, 0, paddedRows(rows) * cols);
  sDst.fill(0, 0, paddedRows(rows) * nb);
  for (let r = 0; r < rows; r++) {
    for (let b = 0; b < nb; b++) putBlock(qDst, sDst, r, b, cols, f32ToF16(s[r * nb + b]), (k) => q[r * cols + b * 32 + k]);
  }
}
// Round half to even (matches f32x4.nearest / f32.nearest).
export function roundEven(v) {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// Bit-exact model of the WAT quantize_q8: per 32-block d = amax/127, q = nearest(x * (1/d)).
export function quantizeQ8Ref(x, xq = new Int8Array(x.length), xs = new Float32Array(x.length / 32)) {
  const f = Math.fround;
  for (let b = 0; b < x.length / 32; b++) {
    let amax = 0;
    for (let k = 0; k < 32; k++) amax = Math.max(amax, Math.abs(x[b * 32 + k]));
    const d = f(amax / 127), id = d !== 0 ? f(1 / d) : 0;
    for (let k = 0; k < 32; k++) xq[b * 32 + k] = Math.max(-128, Math.min(127, roundEven(f(x[b * 32 + k] * id))));
    xs[b] = d;
  }
  return { xq, xs };
}

// Reference matvec (f64 accumulation). Returns Float64Array y[rows].
export function matvecRef(q, s, xq, xs, rows, cols) {
  const nb = cols / 32, y = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    for (let b = 0; b < nb; b++) {
      let d = 0;
      const o = r * cols + b * 32;
      for (let k = 0; k < 32; k++) d += q[o + k] * xq[b * 32 + k];
      acc += s[r * nb + b] * xs[b] * d;
    }
    y[r] = acc;
  }
  return y;
}

// Exact integer row dots sum_c q[r][c]*xq[c] (all scales == 1).
export function matvecIntRef(q, xq, rows, cols) {
  const y = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    let d = 0;
    for (let c = 0; c < cols; c++) d += q[r * cols + c] * xq[c];
    y[r] = d;
  }
  return y;
}

// JS baseline: same quantized math as the kernels, written for speed (int32 block dots,
// 4-way unrolled). Writes into y (Float32Array) for rows [rb, re).
export function matvecJs(q, s, xq, xs, y, cols, rb = 0, re = y.length) {
  const nb = cols >> 5;
  for (let r = rb; r < re; r++) {
    let acc = 0, o = r * cols, so = r * nb;
    for (let b = 0, xo = 0; b < nb; b++, o += 32, xo += 32) {
      let d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      for (let k = 0; k < 32; k += 4) {
        d0 = (d0 + q[o + k] * xq[xo + k]) | 0;
        d1 = (d1 + q[o + k + 1] * xq[xo + k + 1]) | 0;
        d2 = (d2 + q[o + k + 2] * xq[xo + k + 2]) | 0;
        d3 = (d3 + q[o + k + 3] * xq[xo + k + 3]) | 0;
      }
      acc += s[so + b] * xs[b] * (d0 + d1 + d2 + d3);
    }
    y[r] = acc;
  }
  return y;
}
