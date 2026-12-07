// WGSL sources of the WebGPU backend (src/js/webgpu.js). Every kernel is core WGSL: no
// subgroups, no f16 types, no packed dot products, so the same text runs on Chrome / Edge / Safari /
// Firefox over D3D12, Vulkan and Metal. Optional features only switch between generated variants.
//
// Weight layouts on the GPU (per matrix chunk = one GPUBuffer, rows contiguous; u32 words):
//   Q8_0  q: int8 x4 per word, row-major (cols/4 words per row) | s: f16 d per 32-block, packed in pairs
//   Q4_0  q: per 32-block the 16 GGUF code bytes (4 words: low nibbles = weights 0..15, high = 16..31) | s: f16 d
//   Q4_1  q: as Q4_0 | s: one word per block (f16 d | f16 m << 16)
//   Q4_K  the GGUF super-blocks as they are (144 B = 9 vec4: d|dmin, 12 scale bytes, 128 code bytes)
//   Q6_K  q: per super-block 208 B = 13 vec4: ql[128] qh[64] scales[16] (GGUF order) | s: f16 d per super-block
//   Q5_K  the GGUF super-blocks as they are (176 B = 11 vec4: d|dmin, 12 scale bytes, qh[32], 128 code bytes)
// Q8_0 / Q4_0 / Q4_1 / Q6_K are repacked from the raw GGUF bytes by the repack_* kernels at load
// (GGUF blocks of 34 / 18 / 20 / 210 B are not word aligned); Q4_K and Q5_K are uploaded unchanged.
//
// The weight-access primitive of every kind is deq16(row, c16) -> mat4x4<f32>: the 16 weights of
// columns 16*c16 .. 16*c16+15 (column j of the matrix = 4 consecutive weights), and dot16(row, c16, x)
// = the same 16 weights dotted with x (scale factored out). Decode matvecs, prefill matmuls and the
// embedding lookup are all built on them.

export const KIND_NAMES = ['q8_0', 'q4_0', 'q4_1', 'q4_k', 'q6_k', 'q5_k'];

const PM = 'struct PM { rows: u32, cols: u32, soff: u32, yoff: u32, ldy: u32, row0: u32, p6: u32, p7: u32 }';
// step uniform; nsnap / sn* / ss*: recurrent-state checkpoints to take after sn tokens of the step into slot ss (Qwen3.5)
const ST = 'struct St { pos0: u32, ntok: u32, nsplit: u32, chunk: u32, nsnap: u32, sn0: u32, sn1: u32, sn2: u32, ss0: u32, ss1: u32, ss2: u32, p11: u32 }';
const SNAP = /* wgsl */ `
fn snap_slot(n: u32) -> i32 {
  if (st.nsnap > 0u && st.sn0 == n) { return i32(st.ss0); }
  if (st.nsnap > 1u && st.sn1 == n) { return i32(st.ss1); }
  if (st.nsnap > 2u && st.sn2 == n) { return i32(st.ss2); }
  return -1;
}`;

const COMMON = /* wgsl */ `
fn i8x4(w: u32) -> vec4<f32> {
  return vec4<f32>(vec4<i32>(bitcast<i32>(w << 24u), bitcast<i32>(w << 16u), bitcast<i32>(w << 8u), bitcast<i32>(w)) >> vec4<u32>(24u));
}
fn nib4(w: u32) -> vec4<f32> { return vec4<f32>((vec4<u32>(w) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(15u)); }
fn hsum(v: vec4<f32>) -> f32 { return v.x + v.y + v.z + v.w; }
fn h2f(w: u32, i: u32) -> f32 { let v = unpack2x16float(w); return select(v.x, v.y, (i & 1u) == 1u); }
fn kb(h: vec4<u32>, i: u32) -> u32 { return (h[1u + (i >> 2u)] >> ((i & 3u) << 3u)) & 255u; }
fn kscm(h: vec4<u32>, j: u32) -> vec2<f32> {
  if (j < 4u) { return vec2<f32>(f32(kb(h, j) & 63u), f32(kb(h, j + 4u) & 63u)); }
  return vec2<f32>(f32((kb(h, j + 4u) & 15u) | ((kb(h, j - 4u) >> 6u) << 4u)), f32((kb(h, j + 4u) >> 4u) | ((kb(h, j) >> 6u) << 4u)));
}
fn q6v(l: u32, h: u32, ls: u32, hs: u32) -> vec4<f32> {
  let sh = vec4<u32>(0u, 8u, 16u, 24u);
  let lo = ((vec4<u32>(l) >> sh) >> vec4<u32>(ls)) & vec4<u32>(15u);
  let hi = ((vec4<u32>(h) >> sh) >> vec4<u32>(hs)) & vec4<u32>(3u);
  return vec4<f32>(lo | (hi << vec4<u32>(4u))) - vec4<f32>(32.0);
}
fn hb4(w: u32, b: u32) -> vec4<f32> { return vec4<f32>(((vec4<u32>(w) >> vec4<u32>(0u, 8u, 16u, 24u)) >> vec4<u32>(b)) & vec4<u32>(1u)) * 16.0; }
`;

/** deq16 / dot16 of one kind over weight buffer `B` (array<vec4<u32>>), function suffix `S`. Reads p.cols, p.soff. */
export function kindFns(kind, B = 'W', S = '') {
  const wd = `fn wd${S}(i: u32) -> u32 { return ${B}[i >> 2u][i & 3u]; }\n`;
  const fns = (load, deq, dot) => `${wd}
fn deq16${S}(r: u32, c: u32) -> mat4x4<f32> {${load}
  return ${deq};
}
fn dot16${S}(r: u32, c: u32, x: mat4x4<f32>) -> f32 {${load}
  return ${dot};
}`;
  const cols4 = (f) => `mat4x4<f32>(${['x', 'y', 'z', 'w'].map(f).join(', ')})`;
  const sum4 = (f) => ['x', 'y', 'z', 'w'].map((c, i) => f(c, i)).join(' + ');
  switch (kind) {
    case 0: return fns(`
  let q = ${B}[r * (p.cols >> 4u) + c];
  let hi = r * (p.cols >> 5u) + (c >> 1u);
  let d = h2f(wd${S}(p.soff + (hi >> 1u)), hi);`,
    `${cols4((k) => `i8x4(q.${k})`)} * d`,
    `d * (${sum4((k, i) => `dot(i8x4(q.${k}), x[${i}])`)})`);
    case 1: return fns(`
  let b = r * (p.cols >> 5u) + (c >> 1u);
  let q = ${B}[b];
  let sh = (c & 1u) << 2u;
  let d = h2f(wd${S}(p.soff + (b >> 1u)), b);`,
    `${cols4((k) => `nib4(q.${k} >> sh) - vec4<f32>(8.0)`)} * d`,
    `d * (${sum4((k, i) => `dot(nib4(q.${k} >> sh) - vec4<f32>(8.0), x[${i}])`)})`);
    case 2: return fns(`
  let b = r * (p.cols >> 5u) + (c >> 1u);
  let q = ${B}[b];
  let sh = (c & 1u) << 2u;
  let dm = unpack2x16float(wd${S}(p.soff + b));`,
    `${cols4((k) => `nib4(q.${k} >> sh) * dm.x + vec4<f32>(dm.y)`)}`,
    `dm.x * (${sum4((k, i) => `dot(nib4(q.${k} >> sh), x[${i}])`)}) + dm.y * (${sum4((k, i) => `hsum(x[${i}])`)})`);
    case 3: return fns(`
  let sb = (r * (p.cols >> 8u) + (c >> 4u)) * 9u;
  let g = c & 15u;
  let h = ${B}[sb];
  let q = ${B}[sb + 1u + ((g >> 2u) << 1u) + (g & 1u)];
  let sh = ((g >> 1u) & 1u) << 2u;
  let dd = unpack2x16float(h.x);
  let sm = kscm(h, ((g >> 2u) << 1u) + ((g >> 1u) & 1u));
  let a = dd.x * sm.x;
  let m = dd.y * sm.y;`,
    `${cols4((k) => `nib4(q.${k} >> sh) * a - vec4<f32>(m)`)}`,
    `a * (${sum4((k, i) => `dot(nib4(q.${k} >> sh), x[${i}])`)}) - m * (${sum4((k, i) => `hsum(x[${i}])`)})`);
    case 4: return fns(`
  let s = r * (p.cols >> 8u) + (c >> 4u);
  let g = c & 15u;
  let hh = g >> 3u;
  let k = (g >> 1u) & 3u;
  let o = g & 1u;
  let ql = ${B}[s * 13u + (hh << 2u) + ((k & 1u) << 1u) + o];
  let qh = ${B}[s * 13u + 8u + (hh << 1u) + o];
  let scw = ${B}[s * 13u + 12u];
  let si = (hh << 3u) + o + (k << 1u);
  let sc = f32(bitcast<i32>(scw[si >> 2u] << (24u - ((si & 3u) << 3u))) >> 24u);
  let d = h2f(wd${S}(p.soff + (s >> 1u)), s) * sc;
  let ls = (k >> 1u) << 2u;
  let hs = k << 1u;`,
    `${cols4((k) => `q6v(ql.${k}, qh.${k}, ls, hs)`)} * d`,
    `d * (${sum4((k, i) => `dot(q6v(ql.${k}, qh.${k}, ls, hs), x[${i}])`)})`);
    case 5: return fns(`
  let sb = (r * (p.cols >> 8u) + (c >> 4u)) * 11u;
  let g = c & 15u;
  let h = ${B}[sb];
  let q = ${B}[sb + 3u + ((g >> 2u) << 1u) + (g & 1u)];
  let qh = ${B}[sb + 1u + (g & 1u)];
  let sh = ((g >> 1u) & 1u) << 2u;
  let j = ((g >> 2u) << 1u) + ((g >> 1u) & 1u);
  let dd = unpack2x16float(h.x);
  let sm = kscm(h, j);
  let a = dd.x * sm.x;
  let m = dd.y * sm.y;`,
    `${cols4((k) => `(nib4(q.${k} >> sh) + hb4(qh.${k}, j)) * a - vec4<f32>(m)`)}`,
    `a * (${sum4((k, i) => `dot(nib4(q.${k} >> sh) + hb4(qh.${k}, j), x[${i}])`)}) - m * (${sum4((k, i) => `hsum(x[${i}])`)})`);
  }
  throw new Error(`no WebGPU kernels for kind ${kind}`);
}

const RED = (name, n, op) => /* wgsl */ `
var<workgroup> ${name}: array<f32, ${n}>;
fn ${name}_all(v: f32, li: u32) -> f32 {
  ${name}[li] = v;
  for (var s = ${n >> 1}u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (li < s) { ${name}[li] = ${op(`${name}[li]`, `${name}[li + s]`)}; }
  }
  workgroupBarrier();
  let r = ${name}[0];
  workgroupBarrier();
  return r;
}`;

/**
 * Decode matvec: y[yoff + r] (=, +=) W[r] . x for r < rows; mode 'swiglu': y[r] = silu(W[r].x) * (W2[r].x).
 * `wg` threads, `tpr` threads per row (power of two), rows per workgroup = wg / tpr.
 * (Fusing the RMSNorm into this kernel - every workgroup reducing x itself - was measured slower than
 * the separate one-workgroup rmsnorm dispatch: +0.9 ms per token for Qwen3-0.6B on an RDNA3 iGPU.)
 */
export function matvec(kind, { wg = 256, tpr = 64, mode = 'set' } = {}) {
  const rpw = wg / tpr, sw = mode === 'swiglu';
  const out = mode === 'add' ? 'Y[p.yoff + r] += red[li];'
    : sw ? 'let g = red[li]; Y[p.yoff + r] = g / (1.0 + exp(-g)) * red2[li];' : 'Y[p.yoff + r] = red[li];';
  return /* wgsl */ `${PM}
@group(0) @binding(0) var<uniform> p: PM;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
${sw ? '@group(0) @binding(5) var<storage, read> W2: array<vec4<u32>>;' : ''}
${COMMON}
${kindFns(kind, 'W', '')}
${sw ? kindFns(kind, 'W2', 'b') : ''}
var<workgroup> red: array<f32, ${wg}>;
${sw ? `var<workgroup> red2: array<f32, ${wg}>;` : ''}
@compute @workgroup_size(${wg})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let lane = li % ${tpr}u;
  let r = (wid.y * nw.x + wid.x) * ${rpw}u + li / ${tpr}u;
  let n16 = p.cols >> 4u;
  var acc = 0.0;
  ${sw ? 'var acc2 = 0.0;' : ''}
  if (r < p.rows) {
    for (var c = lane; c < n16; c += ${tpr}u) {
      let xb = c << 2u;
      let x = mat4x4<f32>(X[xb], X[xb + 1u], X[xb + 2u], X[xb + 3u]);
      acc += dot16(r, c, x);
      ${sw ? 'acc2 += dot16b(r, c, x);' : ''}
    }
  }
  red[li] = acc;
  ${sw ? 'red2[li] = acc2;' : ''}
  for (var s = ${tpr >> 1}u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (lane < s) {
      red[li] += red[li + s];
      ${sw ? 'red2[li] += red2[li + s];' : ''}
    }
  }
  if (lane == 0u && r < p.rows) { ${out} }
}`;
}

/**
 * Prefill matmul: Y[t * ldy + yoff + r] (=, +=) W[r] . X[t] for r < rows, t < ntok. 256 threads
 * (16 x 16), tiles of BM rows x BN tokens x BK columns in workgroup memory (dequantized weights and
 * activations as f32, one padding vec4 per row against bank conflicts), BM/16 x BN/16 outputs per
 * thread. Default 64 x 64 x 32 (18 KiB of workgroup memory); `small` 64 x 32 x 32 (13.5 KiB) for
 * devices at the 16 KiB minimum. `f16` (feature shader-f16): tiles stored as f16, f16 dot4 products
 * added to f32 accumulators (half the workgroup-memory traffic).
 */
export function matmul(kind, { mode = 'set', small = false, bm = 64, bn = small ? 32 : 64, bk = 32, f16 = false } = {}) {
  const BM = bm, BN = bn, BK = bk, TM = BM / 16, TN = BN / 16, SW = BK / 4 + 1, C16 = BK / 16;
  // accumulators: per token j and group g of up to 4 rows, a{j}_{g} (rows tr + 16 * (4g + i))
  const G = Math.ceil(TM / 4), gw = (g) => Math.min(4, TM - 4 * g);
  const vec = (n) => (n === 1 ? 'f32' : `vec${n}<f32>`);
  const T = f16 ? 'f16' : 'f32', dt = (e) => (f16 ? `f32(${e})` : e), st = (e) => (f16 ? `vec4<f16>(${e})` : e);
  const accs = Array.from({ length: TN }, (_, j) => Array.from({ length: G }, (_, g) => `var a${j}_${g} = ${vec(gw(g))}(0.0);`).join(' ')).join(' ');
  const xl = Array.from({ length: TN }, (_, j) => `let x${j} = Xs[(tc + ${16 * j}u) * ${SW}u + k4];`).join(' ');
  const wl = Array.from({ length: TM }, (_, i) => `let w${i} = Ws[(tr + ${16 * i}u) * ${SW}u + k4];`).join(' ');
  const upd = Array.from({ length: TN }, (_, j) => Array.from({ length: G }, (_, g) =>
    `a${j}_${g} += ${vec(gw(g))}(${Array.from({ length: gw(g) }, (_, i) => dt(`dot(w${4 * g + i}, x${j})`)).join(', ')});`).join(' ')).join('\n      ');
  const op = mode === 'add' ? '+=' : '=';
  const wr = [];
  for (let j = 0; j < TN; j++) for (let i = 0; i < TM; i++) {
    const g = i >> 2, a = `a${j}_${g}${gw(g) > 1 ? `[${i & 3}]` : ''}`;
    wr.push(`if (r0 + tr + ${16 * i}u < p.rows && t0 + tc + ${16 * j}u < st.ntok) { Y[(t0 + tc + ${16 * j}u) * p.ldy + p.yoff + r0 + tr + ${16 * i}u] ${op} ${a}; }`);
  }
  const wjobs = BM * C16; // one deq16 per (row, 16-column group) of the tile
  const xjobs = BN * (BK / 4); // one vec4 per (token, column quad)
  return /* wgsl */ `${f16 ? 'enable f16;\n' : ''}${PM}
${ST}
@group(0) @binding(0) var<uniform> p: PM;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
${COMMON}
${kindFns(kind)}
var<workgroup> Ws: array<vec4<${T}>, ${BM * SW}>;
var<workgroup> Xs: array<vec4<${T}>, ${BN * SW}>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let r0 = wid.x * ${BM}u;
  let t0 = wid.y * ${BN}u;
  let tr = li & 15u;
  let tc = li >> 4u;
  let n4 = p.cols >> 2u;
  ${accs}
  for (var k0 = 0u; k0 < p.cols; k0 += ${BK}u) {
    for (var e = li; e < ${wjobs}u; e += 256u) {
      let lr = e / ${C16}u;
      let ls = e % ${C16}u;
      var m = mat4x4<f32>();
      if (r0 + lr < p.rows) { m = deq16(r0 + lr, (k0 >> 4u) + ls); }
      let wb = lr * ${SW}u + (ls << 2u);
      Ws[wb] = ${st('m[0]')}; Ws[wb + 1u] = ${st('m[1]')}; Ws[wb + 2u] = ${st('m[2]')}; Ws[wb + 3u] = ${st('m[3]')};
    }
    for (var e = li; e < ${xjobs}u; e += 256u) {
      let tt = e / ${BK / 4}u;
      let k4 = e % ${BK / 4}u;
      var xv = vec4<f32>(0.0);
      if (t0 + tt < st.ntok) { xv = X[(t0 + tt) * n4 + (k0 >> 2u) + k4]; }
      Xs[tt * ${SW}u + k4] = ${st('xv')};
    }
    workgroupBarrier();
    for (var k4 = 0u; k4 < ${BK / 4}u; k4++) {
      ${xl}
      ${wl}
      ${upd}
    }
    workgroupBarrier();
  }
  ${wr.join('\n  ')}
}`;
}

/**
 * int8 weight codes of one 32-column block b of row r (for the dot4I8Packed prefill matmul): q0 / q1 =
 * the 32 codes as int8 x4 words (columns 0-15 / 16-31, in order), s = (s0, s1, m0, m1): the block's
 * weights are s0 * q - m0 (columns 0-15) and s1 * q - m1 (16-31). Reads p.cols, p.soff.
 */
export function kindI8(kind) {
  const M = 'vec4<u32>(0x0F0F0F0Fu)';
  switch (kind) {
    case 0: return `fn deqi8(r: u32, b: u32) -> WI8 {
  let i = r * (p.cols >> 4u) + 2u * b;
  let hi = r * (p.cols >> 5u) + b;
  let d = h2f(wd(p.soff + (hi >> 1u)), hi);
  return WI8(W[i], W[i + 1u], vec4<f32>(d, d, 0.0, 0.0));
}`;
    case 1: case 2: return `fn deqi8(r: u32, b: u32) -> WI8 {
  let blk = r * (p.cols >> 5u) + b;
  let q = W[blk];
  ${kind === 1 ? 'let d = h2f(wd(p.soff + (blk >> 1u)), blk);\n  let s = vec4<f32>(d, d, 8.0 * d, 8.0 * d);' : 'let dm = unpack2x16float(wd(p.soff + blk));\n  let s = vec4<f32>(dm.x, dm.x, -dm.y, -dm.y);'}
  return WI8(q & ${M}, (q >> vec4<u32>(4u)) & ${M}, s);
}`;
    case 3: return `fn deqi8(r: u32, b: u32) -> WI8 {
  let sb = (r * (p.cols >> 8u) + (b >> 3u)) * 9u;
  let bb = b & 7u;
  let ch = bb >> 1u;
  let sh = vec4<u32>((bb & 1u) << 2u);
  let h = W[sb];
  let dd = unpack2x16float(h.x);
  let sm = kscm(h, bb);
  let a = dd.x * sm.x;
  let m = dd.y * sm.y;
  return WI8((W[sb + 1u + 2u * ch] >> sh) & ${M}, (W[sb + 2u + 2u * ch] >> sh) & ${M}, vec4<f32>(a, a, m, m));
}`;
    case 4: return `fn deqi8(r: u32, b: u32) -> WI8 {
  let s = r * (p.cols >> 8u) + (b >> 3u);
  let bb = b & 7u;
  let hh = bb >> 2u;
  let k = bb & 3u;
  let qi = s * 13u + (hh << 2u) + ((k & 1u) << 1u);
  let hi = s * 13u + 8u + (hh << 1u);
  let ls = vec4<u32>((k >> 1u) << 2u);
  let hs = vec4<u32>(k << 1u);
  let scw = W[s * 13u + 12u];
  let s0 = (hh << 3u) + (k << 1u);
  let d = h2f(wd(p.soff + (s >> 1u)), s);
  let c0 = d * f32(bitcast<i32>(scw[s0 >> 2u] << (24u - ((s0 & 3u) << 3u))) >> 24u);
  let c1 = d * f32(bitcast<i32>(scw[(s0 + 1u) >> 2u] << (24u - (((s0 + 1u) & 3u) << 3u))) >> 24u);
  let q0 = ((W[qi] >> ls) & ${M}) | (((W[hi] >> hs) & vec4<u32>(0x03030303u)) << vec4<u32>(4u));
  let q1 = ((W[qi + 1u] >> ls) & ${M}) | (((W[hi + 1u] >> hs) & vec4<u32>(0x03030303u)) << vec4<u32>(4u));
  return WI8(q0, q1, vec4<f32>(c0, c1, 32.0 * c0, 32.0 * c1));
}`;
    case 5: return `fn deqi8(r: u32, b: u32) -> WI8 {
  let sb = (r * (p.cols >> 8u) + (b >> 3u)) * 11u;
  let bb = b & 7u;
  let ch = bb >> 1u;
  let sh = vec4<u32>((bb & 1u) << 2u);
  let h = W[sb];
  let dd = unpack2x16float(h.x);
  let sm = kscm(h, bb);
  let a = dd.x * sm.x;
  let m = dd.y * sm.y;
  let hb = vec4<u32>(bb);
  let q0 = ((W[sb + 3u + 2u * ch] >> sh) & ${M}) | (((W[sb + 1u] >> hb) & vec4<u32>(0x01010101u)) << vec4<u32>(4u));
  let q1 = ((W[sb + 4u + 2u * ch] >> sh) & ${M}) | (((W[sb + 2u] >> hb) & vec4<u32>(0x01010101u)) << vec4<u32>(4u));
  return WI8(q0, q1, vec4<f32>(a, a, m, m));
}`;
  }
  throw new Error(`no int8 kernels for kind ${kind}`);
}

/**
 * Activations -> int8 per 32 values (for the dot4I8Packed matmul): XQ[t] = round(x / d) as int8 x4
 * words, XS[t][block] = (d, d * sum(q[0..15]), d * sum(q[16..31]), 0) with d = max|x| / 127.
 */
export const quantx = () => /* wgsl */ `
${ST}
struct PQ { cols: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PQ;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> XQ: array<u32>;
@group(0) @binding(3) var<storage, read_write> XS: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> st: St;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  let t = gid.y;
  let nb = p.cols >> 5u;
  if (b >= nb || t >= st.ntok) { return; }
  let base = t * (p.cols >> 2u) + 8u * b;
  var amax = 0.0;
  for (var w = 0u; w < 8u; w++) { let v = abs(X[base + w]); amax = max(amax, max(max(v.x, v.y), max(v.z, v.w))); }
  let d = amax / 127.0;
  let id = select(0.0, 1.0 / d, d > 0.0);
  var s0 = 0;
  var s1 = 0;
  for (var w = 0u; w < 8u; w++) {
    let q = clamp(vec4<i32>(round(X[base + w] * id)), vec4<i32>(-127), vec4<i32>(127));
    XQ[base + w] = (bitcast<u32>(q.x) & 255u) | ((bitcast<u32>(q.y) & 255u) << 8u) | ((bitcast<u32>(q.z) & 255u) << 16u) | (bitcast<u32>(q.w) << 24u);
    let s = q.x + q.y + q.z + q.w;
    if (w < 4u) { s0 += s; } else { s1 += s; }
  }
  XS[t * nb + b] = vec4<f32>(d, d * f32(s0), d * f32(s1), 0.0);
}`;

/**
 * Prefill matmul on int8 codes with dot4I8Packed (WGSL language feature packed_4x8_integer_dot_product):
 * tiles of BM rows x BN tokens x one 32-column block, 256 threads, BM/16 x BN/16 outputs per thread;
 * per (row, token, block): y += dx * (s0 * i0 + s1 * i1) - (m0 * dx*sum0 + m1 * dx*sum1) where i0 / i1 =
 * the int8 dot products of columns 0-15 / 16-31 (exact in i32).
 */
export function matmulI8(kind, { mode = 'set', bm = 64, bn = 64 } = {}) {
  const BM = bm, BN = bn, TM = BM / 16, TN = BN / 16;
  const dot4 = (w, x) => ['x', 'y', 'z', 'w'].map((c) => `dot4I8Packed(${w}.${c}, ${x}.${c})`).join(' + ');
  const body = [];
  for (let i = 0; i < TM; i++) body.push(`let wa${i} = Wq[2u * (tr + ${16 * i}u)]; let wb${i} = Wq[2u * (tr + ${16 * i}u) + 1u]; let ws${i} = Wsc[tr + ${16 * i}u];`);
  for (let j = 0; j < TN; j++) body.push(`let xa${j} = Xq[2u * (tc + ${16 * j}u)]; let xb${j} = Xq[2u * (tc + ${16 * j}u) + 1u]; let xs${j} = Xsc[tc + ${16 * j}u];`);
  for (let i = 0; i < TM; i++) for (let j = 0; j < TN; j++) {
    body.push(`a${i}_${j} += xs${j}.x * (ws${i}.x * f32(${dot4(`wa${i}`, `xa${j}`)}) + ws${i}.y * f32(${dot4(`wb${i}`, `xb${j}`)})) - (ws${i}.z * xs${j}.y + ws${i}.w * xs${j}.z);`);
  }
  const op = mode === 'add' ? '+=' : '=';
  const wr = [];
  for (let j = 0; j < TN; j++) for (let i = 0; i < TM; i++) {
    wr.push(`if (r0 + tr + ${16 * i}u < p.rows && t0 + tc + ${16 * j}u < st.ntok) { Y[(t0 + tc + ${16 * j}u) * p.ldy + p.yoff + r0 + tr + ${16 * i}u] ${op} a${i}_${j}; }`);
  }
  return /* wgsl */ `requires packed_4x8_integer_dot_product;
${PM}
${ST}
struct WI8 { q0: vec4<u32>, q1: vec4<u32>, s: vec4<f32> }
@group(0) @binding(0) var<uniform> p: PM;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> XQv: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@group(0) @binding(5) var<storage, read> XS: array<vec4<f32>>;
${COMMON}
fn wd(i: u32) -> u32 { return W[i >> 2u][i & 3u]; }
${kindI8(kind)}
var<workgroup> Wq: array<vec4<u32>, ${2 * BM}>;
var<workgroup> Wsc: array<vec4<f32>, ${BM}>;
var<workgroup> Xq: array<vec4<u32>, ${2 * BN}>;
var<workgroup> Xsc: array<vec4<f32>, ${BN}>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let r0 = wid.x * ${BM}u;
  let t0 = wid.y * ${BN}u;
  let tr = li & 15u;
  let tc = li >> 4u;
  let nb = p.cols >> 5u;
  ${Array.from({ length: TM * TN }, (_, k) => `var a${k % TM}_${Math.floor(k / TM)} = 0.0;`).join(' ')}
  for (var b = 0u; b < nb; b++) {
    for (var e = li; e < ${BM + BN}u; e += 256u) {
      if (e < ${BM}u) {
        var w = WI8(vec4<u32>(0u), vec4<u32>(0u), vec4<f32>(0.0));
        if (r0 + e < p.rows) { w = deqi8(r0 + e, b); }
        Wq[2u * e] = w.q0; Wq[2u * e + 1u] = w.q1; Wsc[e] = w.s;
      } else {
        let j = e - ${BM}u;
        var qa = vec4<u32>(0u);
        var qb = vec4<u32>(0u);
        var xs = vec4<f32>(0.0);
        if (t0 + j < st.ntok) {
          let xi = (t0 + j) * (p.cols >> 4u) + 2u * b;
          qa = XQv[xi]; qb = XQv[xi + 1u]; xs = XS[(t0 + j) * nb + b];
        }
        Xq[2u * j] = qa; Xq[2u * j + 1u] = qb; Xsc[j] = xs;
      }
    }
    workgroupBarrier();
    ${body.join('\n    ')}
    workgroupBarrier();
  }
  ${wr.join('\n  ')}
}`;
}

/** Embedding rows: X[t] = dequantized W[TOK[t] - row0] for the tokens inside this chunk's rows. */
export function embed(kind) {
  return /* wgsl */ `${PM}
${ST}
@group(0) @binding(0) var<uniform> p: PM;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> st: St;
@group(0) @binding(6) var<storage, read> TOK: array<u32>;
${COMMON}
${kindFns(kind)}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let c = wid.x * 64u + li;
  let t = wid.y;
  if (t >= st.ntok || c >= (p.cols >> 4u)) { return; }
  let tok = TOK[t];
  if (tok < p.row0 || tok >= p.row0 + p.rows) { return; }
  let m = deq16(tok - p.row0, c);
  let o = t * (p.cols >> 2u) + (c << 2u);
  Y[o] = m[0]; Y[o + 1u] = m[1]; Y[o + 2u] = m[2]; Y[o + 3u] = m[3];
}`;
}

// Repack raw GGUF blocks (staging buffer S at byte offset p.src) into the GPU layout of D: one thread
// per output word (coalesced stores): i < nq -> q word dq + i, nq <= i < nq + ns -> scale word ds + i - nq.
const REPACK_HEAD = /* wgsl */ `
struct PP { nq: u32, ns: u32, src: u32, dq: u32, ds: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> p: PP;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read_write> D: array<u32>;
fn sb(o: u32) -> u32 { return (S[o >> 2u] >> ((o & 3u) << 3u)) & 255u; }
fn sw(o: u32) -> u32 {
  let s = (o & 3u) << 3u;
  let i = o >> 2u;
  if (s == 0u) { return S[i]; }
  return (S[i] >> s) | (S[i + 1u] << (32u - s));
}
fn sh16(o: u32) -> u32 { return sb(o) | (sb(o + 1u) << 8u); }
`;
// q(w): source byte offset of q word w; s(j): scale word j
const REPACK_MAIN = (q, s) => /* wgsl */ `
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = gid.y * nw.x * 256u + gid.x;
  if (i < p.nq) {
    let w = i;
    D[p.dq + w] = ${q};
  } else if (i < p.nq + p.ns) {
    let j = i - p.nq;
    D[p.ds + j] = ${s};
  }
}`;
export function repack(kind) {
  switch (kind) {
    case 0: return REPACK_HEAD + REPACK_MAIN('sw(p.src + 34u * (w >> 3u) + 2u + 4u * (w & 7u))', 'sh16(p.src + 68u * j) | (sh16(p.src + 68u * j + 34u) << 16u)');
    case 1: return REPACK_HEAD + REPACK_MAIN('sw(p.src + 18u * (w >> 2u) + 2u + 4u * (w & 3u))', 'sh16(p.src + 36u * j) | (sh16(p.src + 36u * j + 18u) << 16u)');
    case 2: return REPACK_HEAD + REPACK_MAIN('sw(p.src + 20u * (w >> 2u) + 4u + 4u * (w & 3u))', 'sw(p.src + 20u * j)');
    case 4: return REPACK_HEAD + REPACK_MAIN('sw(p.src + 210u * (w / 52u) + 4u * (w % 52u))', 'sh16(p.src + 420u * j + 208u) | (sh16(p.src + 420u * j + 418u) << 16u)');
  }
  throw new Error(`no repack kernel for kind ${kind}`);
}
/** Output words of a repack: { nq, ns } for `blocks` GGUF blocks (32 values; Q6_K: 256-value super-blocks). */
export function repackWords(kind, blocks) {
  switch (kind) {
    case 0: return { nq: blocks * 8, ns: blocks / 2 };
    case 1: return { nq: blocks * 4, ns: blocks / 2 };
    case 2: return { nq: blocks * 4, ns: blocks };
    case 4: return { nq: blocks * 52, ns: blocks / 2 };
  }
  throw new Error(`no repack kernel for kind ${kind}`);
}

/** RMSNorm of each token row (p.last: only the last token, written to row 0). */
export const rmsnorm = () => /* wgsl */ `
${ST}
struct PN { n: u32, last: u32, eps: f32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PN;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Wn: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
${RED('red', 256, (a, b) => `${a} + ${b}`)}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let t = wid.x;
  let src = select(t, st.ntok - 1u, p.last == 1u) * p.n;
  var ss = 0.0;
  for (var i = li; i < p.n; i += 256u) { let v = X[src + i]; ss += v * v; }
  let inv = 1.0 / sqrt(red_all(ss, li) / f32(p.n) + p.eps);
  for (var i = li; i < p.n; i += 256u) { Y[t * p.n + i] = X[src + i] * inv * Wn[i]; }
}`;

/**
 * Per (head, token): q / k head RMSNorm + NeoX RoPE (table [pos][cos | sin]); q -> Q (f32),
 * k / v -> the layer's KV cache (packed f16 pairs, [kv head][pos][hd / 2] words).
 * qs: floats between q heads in a qkv row (2*hd when each q head is followed by its output gate, Qwen3.5);
 * rd < hd: partial RoPE on the first rd dims (pairs (i, i + rd/2); rd <= hd/2).
 */
export const rope = (hd, rd = hd, qs = hd) => {
  const partial = rd < hd;
  if (partial && rd > hd / 2) throw new Error('WebGPU rope: partial rotary dims must be <= head_dim / 2');
  const rot = partial ? /* wgsl */ `
  tmp[li] = y0;
  tmp[li + H2] = y1;
  workgroupBarrier();
  var r0 = y0;
  let r1 = y1;
  if (li < R2) { r0 = y0 * rope[pos * RD + li] - tmp[li + R2] * rope[pos * RD + R2 + li]; }
  else if (li < RD) { let i = li - R2; r0 = tmp[i] * rope[pos * RD + R2 + i] + y0 * rope[pos * RD + i]; }
  workgroupBarrier();` : /* wgsl */ `
  let c = rope[pos * HD + li];
  let s = rope[pos * HD + H2 + li];
  let r0 = y0 * c - y1 * s;
  let r1 = y0 * s + y1 * c;`;
  return /* wgsl */ `
${ST}
struct PR { nh: u32, nkv: u32, stride: u32, ctx: u32, eps: f32, p5: u32, p6: u32, p7: u32 }
const HD = ${hd}u;
const H2 = ${hd / 2}u;
const QS = ${qs}u;
${partial ? `const RD = ${rd}u;\nconst R2 = ${rd / 2}u;` : ''}
@group(0) @binding(0) var<uniform> p: PR;
@group(0) @binding(1) var<storage, read> QKV: array<f32>;
@group(0) @binding(2) var<storage, read> qn: array<f32>;
@group(0) @binding(3) var<storage, read> kn: array<f32>;
@group(0) @binding(4) var<storage, read> rope: array<f32>;
@group(0) @binding(5) var<storage, read_write> Q: array<f32>;
@group(0) @binding(6) var<storage, read_write> Kc: array<u32>;
@group(0) @binding(7) var<storage, read_write> Vc: array<u32>;
@group(0) @binding(8) var<uniform> st: St;
${RED('red', hd / 2, (a, b) => `${a} + ${b}`)}
var<workgroup> tmp: array<f32, ${hd}>;
@compute @workgroup_size(${hd / 2})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let head = wid.x;
  let t = wid.y;
  let pos = st.pos0 + t;
  let qd = p.nh * QS;
  let row = t * p.stride;
  if (head >= p.nh + p.nkv) {
    let vh = head - p.nh - p.nkv;
    let b = row + qd + p.nkv * HD + vh * HD + 2u * li;
    Vc[(vh * p.ctx + pos) * H2 + li] = pack2x16float(vec2<f32>(QKV[b], QKV[b + 1u]));
    return;
  }
  let isq = head < p.nh;
  let b = select(row + qd + (head - p.nh) * HD, row + head * QS, isq);
  let x0 = QKV[b + li];
  let x1 = QKV[b + li + H2];
  let inv = 1.0 / sqrt(red_all(x0 * x0 + x1 * x1, li) / f32(HD) + p.eps);
  var w0 = 0.0;
  var w1 = 0.0;
  if (isq) { w0 = qn[li]; w1 = qn[li + H2]; } else { w0 = kn[li]; w1 = kn[li + H2]; }
  let y0 = x0 * inv * w0;
  let y1 = x1 * inv * w1;${rot}
  if (isq) {
    Q[(t * p.nh + head) * HD + li] = r0;
    Q[(t * p.nh + head) * HD + li + H2] = r1;
    return;
  }
  tmp[li] = r0;
  tmp[li + H2] = r1;
  workgroupBarrier();
  Kc[((head - p.nh) * p.ctx + pos) * H2 + li] = pack2x16float(vec2<f32>(tmp[2u * li], tmp[2u * li + 1u]));
}`;
};

/** Attention output gate (Qwen3.5): ATT[t][h*hd + i] *= sigmoid(gate), the gate following q head h in the qkv row. */
export const attnGate = (hd, qs) => /* wgsl */ `
${ST}
struct PG { nh: u32, stride: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PG;
@group(0) @binding(1) var<storage, read> QKV: array<f32>;
@group(0) @binding(3) var<storage, read_write> ATT: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let t = gid.y;
  if (i >= p.nh * ${hd}u || t >= st.ntok) { return; }
  let h = i / ${hd}u;
  let g = QKV[t * p.stride + h * ${qs}u + ${hd}u + i % ${hd}u];
  ATT[t * p.nh * ${hd}u + i] *= 1.0 / (1.0 + exp(-g));
}`;

// ------------------------------------------------------------------ Gated DeltaNet (Qwen3.5)
// In-proj rows X[t] (ldx floats each) = [conv channels: q (nK*dk) | k (nK*dk) | v (nV*dv) | z (nV*dv) | beta (nV) | alpha (nV)].
// States in one buffer S, two slots (state after an even / odd number of tokens): a forward of T tokens at
// pos0 reads slot pos0 & 1 (zeros at pos0 = 0) and writes slot (pos0 + T) & 1, so a discarded speculative
// decode step (webgpu.js) never overwrites the state it started from.

/** Causal depthwise conv (kernel 4) + SiLU, one thread per channel over all tokens, in place in X. */
export const dnConv = () => /* wgsl */ `
${ST}
struct PC { cd: u32, ldx: u32, cw: u32, st0: u32, st1: u32, lw: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> p: PC;
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
@group(0) @binding(2) var<storage, read> SP: array<f32>;
@group(0) @binding(3) var<storage, read_write> S: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@group(0) @binding(5) var<storage, read_write> CK: array<f32>;
${SNAP}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= p.cd) { return; }
  let rs = select(p.st0, p.st1, (st.pos0 & 1u) == 1u);
  let ws = select(p.st0, p.st1, ((st.pos0 + st.ntok) & 1u) == 1u);
  var s0 = 0.0;
  var s1 = 0.0;
  var s2 = 0.0;
  if (st.pos0 > 0u) { s0 = S[rs + c]; s1 = S[rs + p.cd + c]; s2 = S[rs + 2u * p.cd + c]; }
  let w = vec4<f32>(SP[p.cw + 4u * c], SP[p.cw + 4u * c + 1u], SP[p.cw + 4u * c + 2u], SP[p.cw + 4u * c + 3u]);
  for (var t = 0u; t < st.ntok; t++) {
    let i = t * p.ldx + c;
    let x = X[i];
    let y = s0 * w.x + s1 * w.y + s2 * w.z + x * w.w;
    X[i] = y / (1.0 + exp(-y));
    s0 = s1;
    s1 = s2;
    s2 = x;
    let k = snap_slot(t + 1u);
    if (k >= 0) { let o = u32(k) * p.lw; CK[o + c] = s0; CK[o + p.cd + c] = s1; CK[o + 2u * p.cd + c] = s2; }
  }
  S[ws + c] = s0;
  S[ws + p.cd + c] = s1;
  S[ws + 2u * p.cd + c] = s2;
}`;

/** L2-normalize the q and k heads (2*nK heads of dk floats) of every token in place: x / sqrt(sum x^2 + eps). */
export const dnNorm = (dk) => /* wgsl */ `
${ST}
struct PN { ldx: u32, p1: u32, eps: f32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PN;
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
${RED('red', dk, (a, b) => `${a} + ${b}`)}
@compute @workgroup_size(${dk})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let o = wid.y * p.ldx + wid.x * ${dk}u + li;
  let v = X[o];
  let ss = red_all(v * v, li);
  X[o] = v / sqrt(ss + p.eps);
}`;

/**
 * Delta rule, tokens in order: one workgroup per (value head h, block of RB state rows); each row j of the
 * head's [dv][dk] state is held by TPR threads (32 floats each, in registers) for the whole batch:
 * per token S_j *= decay; delta = (v_j - S_j.k) * beta; S_j += delta * k; O[t][h*dv + j] = scale * S_j.q,
 * with decay = exp(ssm_a * softplus(alpha + dt_bias)), beta = sigmoid(beta); value head h uses key head h % nK.
 */
export const dnRecur = (dk) => {
  const TPR = dk / 32, RB = 128 / TPR;
  return /* wgsl */ `
${ST}
struct PD { nk: u32, nv: u32, dv: u32, ldx: u32, cd: u32, inner: u32, ao: u32, dto: u32, s0: u32, s1: u32, scale: f32, lw4: u32, ck4: u32, p13: u32, p14: u32, p15: u32 }
const DK = ${dk}u;
const TPR = ${TPR}u;
const RB = ${RB}u;
@group(0) @binding(0) var<uniform> p: PD;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> SP: array<f32>;
@group(0) @binding(3) var<storage, read_write> S: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> st: St;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
@group(0) @binding(6) var<storage, read_write> CK: array<vec4<f32>>;
${SNAP}
var<workgroup> qs: array<vec4<f32>, ${dk / 4}>;
var<workgroup> ks: array<vec4<f32>, ${dk / 4}>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let h = wid.x;
  let kh = h % p.nk;
  let r = li / TPR;
  let part = li % TPR;
  let j = wid.y * RB + r;
  let rs = select(p.s0, p.s1, (st.pos0 & 1u) == 1u);
  let ws = select(p.s0, p.s1, ((st.pos0 + st.ntok) & 1u) == 1u);
  let base = ((h * p.dv + j) * DK + part * 32u) >> 2u;
  var s: array<vec4<f32>, 8>;
  for (var e = 0u; e < 8u; e++) { s[e] = select(vec4<f32>(0.0), S[rs + base + e], st.pos0 > 0u); }
  let a = SP[p.ao + h];
  let dtb = SP[p.dto + h];
  for (var t = 0u; t < st.ntok; t++) {
    let row = t * p.ldx;
    if (li < ${dk / 4}u) {
      let qo = row + kh * DK + 4u * li;
      qs[li] = vec4<f32>(X[qo], X[qo + 1u], X[qo + 2u], X[qo + 3u]);
    } else if (li < ${dk / 2}u) {
      let ko = row + (p.nk + kh) * DK + 4u * (li - ${dk / 4}u);
      ks[li - ${dk / 4}u] = vec4<f32>(X[ko], X[ko + 1u], X[ko + 2u], X[ko + 3u]);
    }
    workgroupBarrier();
    let beta = 1.0 / (1.0 + exp(-X[row + p.cd + p.inner + h]));
    let u = X[row + p.cd + p.inner + p.nv + h] + dtb;
    let decay = exp(a * select(log(1.0 + exp(u)), u, u > 20.0));
    var acc = 0.0;
    for (var e = 0u; e < 8u; e++) { acc += dot(s[e], ks[part * 8u + e]); }
    red[li] = acc;
    workgroupBarrier();
    var kv = 0.0;
    for (var q = 0u; q < TPR; q++) { kv += red[r * TPR + q]; }
    let dl = (X[row + 2u * p.nk * DK + h * p.dv + j] - kv * decay) * beta;
    var o = 0.0;
    for (var e = 0u; e < 8u; e++) {
      s[e] = s[e] * decay + ks[part * 8u + e] * dl;
      o += dot(s[e], qs[part * 8u + e]);
    }
    workgroupBarrier();
    red[li] = o;
    workgroupBarrier();
    if (part == 0u) {
      var ov = 0.0;
      for (var q = 0u; q < TPR; q++) { ov += red[r * TPR + q]; }
      O[t * p.inner + h * p.dv + j] = ov * p.scale;
    }
    let k = snap_slot(t + 1u);
    if (k >= 0) { for (var e = 0u; e < 8u; e++) { CK[u32(k) * p.lw4 + p.ck4 + base + e] = s[e]; } }
    workgroupBarrier();
  }
  for (var e = 0u; e < 8u; e++) { S[ws + base + e] = s[e]; }
}`;
};

/** Gated RMSNorm per (value head, token), in place in O: norm(o) * ssm_norm * silu(z). */
export const dnGated = (dv) => /* wgsl */ `
${ST}
struct PG { ldx: u32, zo: u32, inner: u32, no: u32, eps: f32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> p: PG;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> SP: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
${RED('red', dv, (a, b) => `${a} + ${b}`)}
@compute @workgroup_size(${dv})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let h = wid.x;
  let t = wid.y;
  let i = t * p.inner + h * ${dv}u + li;
  let o = O[i];
  let inv = 1.0 / sqrt(red_all(o * o, li) / ${dv}.0 + p.eps);
  let z = X[t * p.ldx + p.zo + h * ${dv}u + li];
  O[i] = o * inv * SP[p.no + li] * (z / (1.0 + exp(-z)));
}`;

/**
 * Decode attention (one token): one workgroup per (group of G q heads sharing a kv head, key split);
 * hd/2 threads. Scores of the split's keys (<= CH) for the G heads go to workgroup memory, then one
 * max and one sum reduction, then thread j accumulates dims 2j, 2j+1 over the keys. st.nsplit == 1:
 * O[h] = result; else per-head partials (m, l, acc[hd]) for attn_combine (flash-decoding).
 */
export const attnDecode = (hd, G, CH) => /* wgsl */ `
${ST}
struct PA { nh: u32, nkv: u32, ctx: u32, maxsplit: u32, scale: f32, p5: u32, p6: u32, p7: u32 }
const HD = ${hd}u;
const H2 = ${hd / 2}u;
const Q4 = ${hd / 4}u;
const G = ${G}u;
const CH = ${CH}u;
@group(0) @binding(0) var<uniform> p: PA;
@group(0) @binding(1) var<uniform> st: St;
@group(0) @binding(2) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> K: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> V: array<u32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
@group(0) @binding(6) var<storage, read_write> Part: array<f32>;
var<workgroup> qs: array<vec4<f32>, ${(G * hd) / 4}>;
var<workgroup> sc: array<f32, ${G * CH}>;
var<workgroup> red: array<vec4<f32>, ${hd / 2}>;
fn rmax(v: vec4<f32>, li: u32) -> vec4<f32> {
  red[li] = v;
  for (var s = H2 >> 1u; s > 0u; s >>= 1u) { workgroupBarrier(); if (li < s) { red[li] = max(red[li], red[li + s]); } }
  workgroupBarrier();
  let r = red[0];
  workgroupBarrier();
  return r;
}
fn rsum(v: vec4<f32>, li: u32) -> vec4<f32> {
  red[li] = v;
  for (var s = H2 >> 1u; s > 0u; s >>= 1u) { workgroupBarrier(); if (li < s) { red[li] = red[li] + red[li + s]; } }
  workgroupBarrier();
  let r = red[0];
  workgroupBarrier();
  return r;
}
@compute @workgroup_size(${hd / 2})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let h0 = wid.x * G;
  let sp = wid.y;
  let kvh = h0 / (p.nh / p.nkv);
  let nk = st.pos0 + 1u;
  let k0 = sp * st.chunk;
  let k1 = min(nk, k0 + st.chunk);
  for (var e = li; e < G * Q4; e += H2) { qs[e] = Q[h0 * Q4 + e]; }
  workgroupBarrier();
  let kb = kvh * p.ctx;
  var mx = vec4<f32>(-1e30);
  for (var k = k0 + li; k < k1; k += H2) {
    let kr = (kb + k) * (HD / 8u);
    var d = vec4<f32>(0.0);
    for (var i = 0u; i < HD / 8u; i++) {
      let kw = K[kr + i];
      let ka = vec4<f32>(unpack2x16float(kw.x), unpack2x16float(kw.y));
      let kc = vec4<f32>(unpack2x16float(kw.z), unpack2x16float(kw.w));
${Array.from({ length: G }, (_, g) => `      d[${g}] += dot(qs[${g}u * Q4 + 2u * i], ka) + dot(qs[${g}u * Q4 + 2u * i + 1u], kc);`).join('\n')}
    }
    d *= p.scale;
${Array.from({ length: G }, (_, g) => `    sc[${g}u * CH + k - k0] = d[${g}];`).join('\n')}
    mx = max(mx, d);
  }
  mx = rmax(mx, li);
  var sm = vec4<f32>(0.0);
  for (var k = k0 + li; k < k1; k += H2) {
${Array.from({ length: G }, (_, g) => `    { let e = exp(sc[${g}u * CH + k - k0] - mx[${g}]); sc[${g}u * CH + k - k0] = e; sm[${g}] += e; }`).join('\n')}
  }
  sm = rsum(sm, li);
${Array.from({ length: G }, (_, g) => `  var a${g} = vec2<f32>(0.0);`).join('\n')}
  for (var k = k0; k < k1; k++) {
    let v = unpack2x16float(V[(kb + k) * H2 + li]);
${Array.from({ length: G }, (_, g) => `    a${g} += sc[${g}u * CH + k - k0] * v;`).join('\n')}
  }
${Array.from({ length: G }, (_, g) => `  {
    let h = h0 + ${g}u;
    if (st.nsplit == 1u) {
      O[h * HD + 2u * li] = a${g}.x / sm[${g}];
      O[h * HD + 2u * li + 1u] = a${g}.y / sm[${g}];
    } else {
      let pb = (h * p.maxsplit + sp) * (HD + 2u);
      if (li == 0u) { Part[pb] = mx[${g}]; Part[pb + 1u] = sm[${g}]; }
      Part[pb + 2u + 2u * li] = a${g}.x;
      Part[pb + 3u + 2u * li] = a${g}.y;
    }
  }`).join('\n')}
}`;

/**
 * Prefill attention (causal): one workgroup per (q head, block of QB = 16 queries), hd/2 threads.
 * Keys in tiles of hd/2: thread j scores key j against the 16 queries (K read once per block), online
 * softmax per query row (4 threads per row), then thread j accumulates dims 2j, 2j+1 of all 16 rows.
 */
export const attnPrefill = (hd) => {
  const QB = 16, H2 = hd / 2, RT = H2 / QB; // threads per query row in the row reductions
  return /* wgsl */ `
${ST}
struct PA { nh: u32, nkv: u32, ctx: u32, maxsplit: u32, scale: f32, p5: u32, p6: u32, p7: u32 }
const HD = ${hd}u;
const H2 = ${H2}u;
const Q4 = ${hd / 4}u;
const QB = ${QB}u;
const RT = ${RT}u;
@group(0) @binding(0) var<uniform> p: PA;
@group(0) @binding(1) var<uniform> st: St;
@group(0) @binding(2) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> K: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> V: array<u32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
var<workgroup> qs: array<vec4<f32>, ${QB * (hd / 4)}>;
var<workgroup> S: array<f32, ${QB * H2}>;
var<workgroup> part: array<f32, ${H2}>;
var<workgroup> rm: array<f32, ${QB}>;
var<workgroup> rl: array<f32, ${QB}>;
var<workgroup> ra: array<f32, ${QB}>;
@compute @workgroup_size(${H2})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let h = wid.x;
  let t0 = wid.y * QB;
  let nq = min(QB, st.ntok - t0);
  let kvh = h / (p.nh / p.nkv);
  let kb = kvh * p.ctx;
  for (var e = li; e < QB * Q4; e += H2) {
    let q = e / Q4;
    var v = vec4<f32>(0.0);
    if (q < nq) { v = Q[((t0 + q) * p.nh + h) * Q4 + e % Q4]; }
    qs[e] = v;
  }
  if (li < QB) { rm[li] = -1e30; rl[li] = 0.0; }
${Array.from({ length: QB }, (_, q) => `  var a${q} = vec2<f32>(0.0);`).join('\n')}
  let kend = st.pos0 + t0 + nq; // keys [0, kend) are visible to some query of the block
  let row = li / RT;
  let rp = li % RT;
  workgroupBarrier();
  for (var kt = 0u; kt < kend; kt += H2) {
    // scores of key kt + li for the QB queries
    let k = kt + li;
${Array.from({ length: QB }, (_, q) => `    var s${q} = -1e30;`).join('\n')}
    if (k < kend) {
      let kr = (kb + k) * (HD / 8u);
${Array.from({ length: QB }, (_, q) => `      var d${q} = 0.0;`).join('\n')}
      for (var i = 0u; i < HD / 8u; i++) {
        let kw = K[kr + i];
        let ka = vec4<f32>(unpack2x16float(kw.x), unpack2x16float(kw.y));
        let kc = vec4<f32>(unpack2x16float(kw.z), unpack2x16float(kw.w));
${Array.from({ length: QB }, (_, q) => `        d${q} += dot(qs[${q}u * Q4 + 2u * i], ka) + dot(qs[${q}u * Q4 + 2u * i + 1u], kc);`).join('\n')}
      }
${Array.from({ length: QB }, (_, q) => `      if (k <= st.pos0 + t0 + ${q}u) { s${q} = d${q} * p.scale; }`).join('\n')}
    }
${Array.from({ length: QB }, (_, q) => `    S[${q}u * H2 + li] = s${q};`).join('\n')}
    workgroupBarrier();
    // row max: RT threads per query row
    var m = -1e30;
    for (var j = rp; j < H2; j += RT) { m = max(m, S[row * H2 + j]); }
    part[li] = m;
    workgroupBarrier();
    if (rp == 0u) {
      var mm = rm[row];
      for (var j = 0u; j < RT; j++) { mm = max(mm, part[row * RT + j]); }
      ra[row] = exp(rm[row] - mm);
      rm[row] = mm;
    }
    workgroupBarrier();
    let mr = rm[row];
    var sm = 0.0;
    for (var j = rp; j < H2; j += RT) { let e = exp(S[row * H2 + j] - mr); S[row * H2 + j] = e; sm += e; }
    part[li] = sm;
    workgroupBarrier();
    if (rp == 0u) {
      var ss = 0.0;
      for (var j = 0u; j < RT; j++) { ss += part[row * RT + j]; }
      rl[row] = rl[row] * ra[row] + ss;
    }
${Array.from({ length: QB }, (_, q) => `    a${q} *= ra[${q}];`).join('\n')}
    let n = min(H2, kend - kt);
    for (var j = 0u; j < n; j++) {
      let v = unpack2x16float(V[(kb + kt + j) * H2 + li]);
${Array.from({ length: QB }, (_, q) => `      a${q} += S[${q}u * H2 + j] * v;`).join('\n')}
    }
    workgroupBarrier();
  }
${Array.from({ length: QB }, (_, q) => `  if (${q}u < nq) { let o = ((t0 + ${q}u) * p.nh + h) * HD + 2u * li; O[o] = a${q}.x / rl[${q}]; O[o + 1u] = a${q}.y / rl[${q}]; }`).join('\n')}
}`;
};

/** Merge the per-split attention partials of each head (decode, st.nsplit > 1). */
export const attnCombine = (hd) => /* wgsl */ `
${ST}
struct PA { nh: u32, nkv: u32, ctx: u32, maxsplit: u32, scale: f32, p5: u32, p6: u32, p7: u32 }
const HD = ${hd}u;
@group(0) @binding(0) var<uniform> p: PA;
@group(0) @binding(1) var<uniform> st: St;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
@group(0) @binding(6) var<storage, read_write> Part: array<f32>;
@compute @workgroup_size(${hd / 2})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let h = wid.x;
  var mx = -1e30;
  for (var s = 0u; s < st.nsplit; s++) { mx = max(mx, Part[(h * p.maxsplit + s) * (HD + 2u)]); }
  var l = 0.0;
  var acc = vec2<f32>(0.0);
  for (var s = 0u; s < st.nsplit; s++) {
    let pb = (h * p.maxsplit + s) * (HD + 2u);
    let w = exp(Part[pb] - mx);
    l += w * Part[pb + 1u];
    acc += w * vec2<f32>(Part[pb + 2u + 2u * li], Part[pb + 3u + 2u * li]);
  }
  O[h * HD + 2u * li] = acc.x / l;
  O[h * HD + 2u * li + 1u] = acc.y / l;
}`;

/** Prefill SwiGLU: H[t][i] = silu(GU[t][i]) * GU[t][h + i]. */
export const swiglu = () => /* wgsl */ `
${ST}
struct PS { h: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PS;
@group(0) @binding(1) var<storage, read> GU: array<f32>;
@group(0) @binding(3) var<storage, read_write> H: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let t = gid.y;
  if (i >= p.h || t >= st.ntok) { return; }
  let g = GU[t * 2u * p.h + i];
  H[t * p.h + i] = g / (1.0 + exp(-g)) * GU[t * 2u * p.h + p.h + i];
}`;

/**
 * Greedy pick on the GPU in two stages (lowest index on ties, like sampler.argmax):
 * argmax1: per 1024 logits -> (value bits, index) in AM; argmax2: R[0] = TOK[0] = argmax over the blocks
 * (TOK[0] is the next decode step's input token, so greedy decoding can chain without a CPU round trip).
 */
const ARGRED = /* wgsl */ `
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
fn argred(li: u32, v: f32, k: u32) {
  bv[li] = v;
  bi[li] = k;
  for (var s = 128u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (li < s) {
      let v2 = bv[li + s];
      let k2 = bi[li + s];
      if (v2 > bv[li] || (v2 == bv[li] && k2 < bi[li])) { bv[li] = v2; bi[li] = k2; }
    }
  }
  workgroupBarrier();
}`;
export const argmax1 = () => /* wgsl */ `
struct PS { n: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PS;
@group(0) @binding(1) var<storage, read> L: array<f32>;
@group(0) @binding(2) var<storage, read_write> AM: array<u32>;
${ARGRED}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  var v = -3.0e38;
  var k = 0xffffffffu;
  for (var j = 0u; j < 4u; j++) {
    let i = wid.x * 1024u + j * 256u + li;
    if (i < p.n) { let x = L[i]; if (x > v) { v = x; k = i; } }
  }
  argred(li, v, k);
  if (li == 0u) { AM[2u * wid.x] = bitcast<u32>(bv[0]); AM[2u * wid.x + 1u] = bi[0]; }
}`;
export const argmax2 = () => /* wgsl */ `
struct PS { n: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PS;
@group(0) @binding(2) var<storage, read_write> AM: array<u32>;
@group(0) @binding(3) var<storage, read_write> R: array<u32>;
@group(0) @binding(4) var<storage, read_write> TOK: array<u32>;
${ARGRED}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var v = -3.0e38;
  var k = 0xffffffffu;
  let nb = (p.n + 1023u) / 1024u;
  for (var i = li; i < nb; i += 256u) {
    let x = bitcast<f32>(AM[2u * i]);
    let j = AM[2u * i + 1u];
    if (x > v || (x == v && j < k)) { v = x; k = j; }
  }
  argred(li, v, k);
  if (li == 0u) { R[0] = bi[0]; TOK[0] = bi[0]; }
}`;
