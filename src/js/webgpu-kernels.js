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
//   IQ4_XS super-blocks padded 136 -> 144 B (9 vec4: d | scales_h << 16, scales_l, 0, 0, then the 128 code bytes)
//   Q2_K  q: per super-block 80 B = 5 vec4: qs[64] scales[16] (GGUF order) | s: one word d | dmin << 16 per super-block
//   Q3_K  q: per super-block 112 B = 7 vec4: hmask[32] qs[64] scales[12] + 4 B padding | s: f16 d per super-block
//   IQ4_NL as Q4_0 (codes through the kvalues_iq4nl table)
// Q8_0 / Q4_0 / Q4_1 / Q6_K / IQ4_XS / Q2_K / Q3_K / IQ4_NL are repacked from the raw GGUF bytes by the repack_*
// kernels at load (GGUF blocks of 34 / 18 / 20 / 210 / 136 / 84 / 110 B are not 16-byte aligned); Q4_K and Q5_K are
// uploaded unchanged.
//
// The weight-access primitive of every kind is deq16(row, c16) -> mat4x4<f32>: the 16 weights of
// columns 16*c16 .. 16*c16+15 (column j of the matrix = 4 consecutive weights), and dot16(row, c16, x)
// = the same 16 weights dotted with x (scale factored out). Decode matvecs, prefill matmuls and the
// embedding lookup are all built on them.

export const KIND_NAMES = ['q8_0', 'q4_0', 'q4_1', 'q4_k', 'q6_k', 'q5_k', 'iq4_xs', 'q2_k', 'q3_k', 'iq4_nl', 'f32'];
/** GPU-only weight kind: f32 rows (F32 tensors copied, F16 / BF16 converted at load; small matrices such as MoE routers). */
export const KIND_F32 = 10;

const PM = 'struct PM { rows: u32, cols: u32, soff: u32, yoff: u32, ldy: u32, row0: u32, p6: u32, p7: u32 }';
// step uniform; nsnap / sn* / ss*: recurrent-state checkpoints to take after sn tokens of the step into slot ss (Qwen3.5)
export const ST = 'struct St { pos0: u32, ntok: u32, nsplit: u32, chunk: u32, nsnap: u32, sn0: u32, sn1: u32, sn2: u32, ss0: u32, ss1: u32, ss2: u32, p11: u32 }';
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
var<private> IQ4: array<f32, 16> = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
fn iq4v(w: u32) -> vec4<f32> { return vec4<f32>(IQ4[w & 15u], IQ4[(w >> 8u) & 15u], IQ4[(w >> 16u) & 15u], IQ4[(w >> 24u) & 15u]); }
fn bytev(v: vec4<u32>, i: u32) -> u32 { return (v[i >> 2u] >> ((i & 3u) << 3u)) & 255u; }
fn q2v(w: u32, s: u32) -> vec4<f32> { return vec4<f32>((vec4<u32>(w) >> (vec4<u32>(0u, 8u, 16u, 24u) + vec4<u32>(s))) & vec4<u32>(3u)); }
fn q3v(w: u32, h: u32, s: u32, b: u32) -> vec4<f32> {
  let sh = vec4<u32>(0u, 8u, 16u, 24u);
  return vec4<f32>(((vec4<u32>(w) >> (sh + vec4<u32>(s))) & vec4<u32>(3u)) | (((vec4<u32>(h) >> (sh + vec4<u32>(b))) & vec4<u32>(1u)) << vec4<u32>(2u))) - vec4<f32>(4.0);
}
// Q3_K 6-bit scale g (+32 bias) from the 12 packed scale bytes (llama.cpp's kmask1 / kmask2 unpacking)
fn q3s(v: vec4<u32>, g: u32) -> u32 { return ((bytev(v, g & 7u) >> ((g >> 3u) << 2u)) & 15u) | (((bytev(v, 8u + (g & 3u)) >> ((g >> 2u) << 1u)) & 3u) << 4u); }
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
    // IQ4_XS: super-blocks padded to 144 B (9 vec4: d | scales_h << 16, scales_l, 0, 0, then the 128 code bytes)
    case 6: return fns(`
  let sb = (r * (p.cols >> 8u) + (c >> 4u)) * 9u;
  let g = c & 15u;
  let ib = g >> 1u;
  let h = ${B}[sb];
  let q = ${B}[sb + 1u + ib] >> vec4<u32>((g & 1u) << 2u);
  let ls = ((h.y >> (ib << 2u)) & 15u) | (((h.x >> (16u + 2u * ib)) & 3u) << 4u);
  let a = unpack2x16float(h.x).x * f32(i32(ls) - 32);`,
    `${cols4((k) => `iq4v(q.${k})`)} * a`,
    `a * (${sum4((k, i) => `dot(iq4v(q.${k}), x[${i}])`)})`);
    // Q2_K: per super-block 80 B = 5 vec4: qs[64], scales[16] (GGUF order) | s: one word d | dmin << 16 per super-block
    case 7: return fns(`
  let s = r * (p.cols >> 8u) + (c >> 4u);
  let g = c & 15u;
  let q = ${B}[s * 5u + ((g >> 3u) << 1u) + (g & 1u)];
  let sc = bytev(${B}[s * 5u + 4u], g);
  let dm = unpack2x16float(wd${S}(p.soff + s));
  let a = dm.x * f32(sc & 15u);
  let m = dm.y * f32(sc >> 4u);
  let sh = ((g >> 1u) & 3u) << 1u;`,
    `${cols4((k) => `q2v(q.${k}, sh) * a - vec4<f32>(m)`)}`,
    `a * (${sum4((k, i) => `dot(q2v(q.${k}, sh), x[${i}])`)}) - m * (${sum4((k, i) => `hsum(x[${i}])`)})`);
    // Q3_K: per super-block 112 B = 7 vec4: hmask[32], qs[64], scales[12] + 4 B padding | s: f16 d per super-block
    case 8: return fns(`
  let s = r * (p.cols >> 8u) + (c >> 4u);
  let g = c & 15u;
  let q = ${B}[s * 7u + 2u + ((g >> 3u) << 1u) + (g & 1u)];
  let hm = ${B}[s * 7u + (g & 1u)];
  let a = h2f(wd${S}(p.soff + (s >> 1u)), s) * f32(i32(q3s(${B}[s * 7u + 6u], g)) - 32);
  let sh = ((g >> 1u) & 3u) << 1u;
  let hb = g >> 1u;`,
    `${cols4((k) => `q3v(q.${k}, hm.${k}, sh, hb)`)} * a`,
    `a * (${sum4((k, i) => `dot(q3v(q.${k}, hm.${k}, sh, hb), x[${i}])`)})`);
    // IQ4_NL: Q4_0's layout, codes through the IQ4 table
    case 9: return fns(`
  let b = r * (p.cols >> 5u) + (c >> 1u);
  let q = ${B}[b] >> vec4<u32>((c & 1u) << 2u);
  let d = h2f(wd${S}(p.soff + (b >> 1u)), b);`,
    `${cols4((k) => `iq4v(q.${k})`)} * d`,
    `d * (${sum4((k, i) => `dot(iq4v(q.${k}), x[${i}])`)})`);
    case 10: return fns(`
  let b = r * (p.cols >> 2u) + (c << 2u);`,
    `${cols4((k, i) => `bitcast<vec4<f32>>(${B}[b + ${'xyzw'.indexOf(k)}u])`)}`,
    `${sum4((k, i) => `dot(bitcast<vec4<f32>>(${B}[b + ${i}u]), x[${i}])`)}`);
  }
  throw new Error(`no WebGPU kernels for kind ${kind}`);
}

export const RED = (name, n, op) => /* wgsl */ `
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
 * `sg` (feature subgroups): 'add' (tpr >= the adapter's largest subgroup) - each subgroup of consecutive lanes sums its
 * partials with subgroupAdd, then lane 0 of the row adds the row's tpr / subgroup-size sums in order; 'xor' (tpr <=
 * the smallest subgroup) - a subgroupShuffleXor butterfly inside each row, no barriers. Otherwise a workgroup-memory tree. It is a load-time autotune candidate; the autotune's output check also guards the assumption
 * that subgroups are consecutive, row-aligned lanes.
 * (Fusing the RMSNorm into this kernel - every workgroup reducing x itself - was measured slower than
 * the separate one-workgroup rmsnorm dispatch: +0.9 ms per token for Qwen3-0.6B on an RDNA3 iGPU.)
 */
export function matvec(kind, { wg = 256, tpr = 64, mode = 'set', mt = false, sg = false } = {}) {
  const rpw = wg / tpr, sw = mode === 'swiglu', yo = mt ? 't * p.ldy + p.yoff + r' : 'p.yoff + r';
  const out = (g, g2) => (mode === 'add' ? `Y[${yo}] += ${g};` : sw ? `Y[${yo}] = ${g} / (1.0 + exp(-${g})) * ${g2};` : `Y[${yo}] = ${g};`);
  // the row sums of A (and A2): subgroupAdd + the row's subgroup sums in order, or the workgroup-memory tree
  const reduce = (A, A2) => (sg === 'xor' ? `
  var v = ${A};
  ${sw ? `var v2 = ${A2};` : ''}
  for (var o = ${tpr >> 1}u; o > 0u; o >>= 1u) { v += subgroupShuffleXor(v, o); ${sw ? 'v2 += subgroupShuffleXor(v2, o);' : ''} }
  if (lane == 0u && r < p.rows) { ${out('v', 'v2')} }` : sg ? `
  let s1 = subgroupAdd(${A});
  ${sw ? `let s2 = subgroupAdd(${A2});` : ''}
  ${mt ? 'workgroupBarrier();' : ''}
  if (sid == 0u) { red[li / ssz] = s1; ${sw ? 'red2[li / ssz] = s2;' : ''} }
  workgroupBarrier();
  if (lane == 0u && r < p.rows) {
    var g = 0.0;
    ${sw ? 'var g2 = 0.0;' : ''}
    for (var k = li / ssz; k < (li + ${tpr}u) / ssz; k++) { g += red[k]; ${sw ? 'g2 += red2[k];' : ''} }
    ${out('g', 'g2')}
  }` : `
  ${mt ? 'workgroupBarrier();' : ''}
  red[li] = ${A};
  ${sw ? `red2[li] = ${A2};` : ''}
  for (var s = ${tpr >> 1}u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (lane < s) {
      red[li] += red[li + s];
      ${sw ? 'red2[li] += red2[li + s];' : ''}
    }
  }
  if (lane == 0u && r < p.rows) { ${out('red[li]', 'red2[li]')} }`);
  // mt (multi-token, speculative verification, up to 4 tokens): every token of the step through the same per-row code
  // as a decode step (same partial sums and reduction: bit-identical rows); the tokens share each weight load
  // (the repeated dot16 reads of a group hit the cache)
  return /* wgsl */ `${sg ? 'enable subgroups;\n' : ''}${PM}
${mt ? `${ST}\n@group(0) @binding(4) var<uniform> st: St;` : ''}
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
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>${sg ? ', @builtin(subgroup_invocation_id) sid: u32, @builtin(subgroup_size) ssz: u32' : ''}) {
  let lane = li % ${tpr}u;
  let r = (wid.y * nw.x + wid.x) * ${rpw}u + li / ${tpr}u;
  let n16 = p.cols >> 4u;
${mt ? `  var accs: array<f32, 4>;
  ${sw ? 'var accs2: array<f32, 4>;' : ''}
  let nt = min(st.ntok, 4u);
  if (r < p.rows) {
    for (var c = lane; c < n16; c += ${tpr}u) {
      for (var t = 0u; t < nt; t++) {
        let xb = ((t * p.cols) >> 2u) + (c << 2u);
        let x = mat4x4<f32>(X[xb], X[xb + 1u], X[xb + 2u], X[xb + 3u]);
        accs[t] += dot16(r, c, x);
        ${sw ? 'accs2[t] += dot16b(r, c, x);' : ''}
      }
    }
  }
  for (var t = 0u; t < nt; t++) {${reduce('accs[t]', 'accs2[t]')}
  }` : `  var acc = 0.0;
  ${sw ? 'var acc2 = 0.0;' : ''}
  if (r < p.rows) {
    for (var c = lane; c < n16; c += ${tpr}u) {
      let xb = c << 2u;
      let x = mat4x4<f32>(X[xb], X[xb + 1u], X[xb + 2u], X[xb + 3u]);
      acc += dot16(r, c, x);
      ${sw ? 'acc2 += dot16b(r, c, x);' : ''}
    }
  }${reduce('acc', 'acc2')}`}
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
    case 6: case 9: return `fn lut4(w: u32) -> u32 {
  var o = 0u;
  for (var k = 0u; k < 32u; k += 8u) { o |= (bitcast<u32>(i32(IQ4[(w >> k) & 15u])) & 255u) << k; }
  return o;
}
fn lut44(v: vec4<u32>) -> vec4<u32> { return vec4<u32>(lut4(v.x), lut4(v.y), lut4(v.z), lut4(v.w)); }
${kind === 9 ? `fn deqi8(r: u32, b: u32) -> WI8 {
  let blk = r * (p.cols >> 5u) + b;
  let q = W[blk];
  let d = h2f(wd(p.soff + (blk >> 1u)), blk);
  return WI8(lut44(q), lut44(q >> vec4<u32>(4u)), vec4<f32>(d, d, 0.0, 0.0));
}` : `fn deqi8(r: u32, b: u32) -> WI8 {
  let sb = (r * (p.cols >> 8u) + (b >> 3u)) * 9u;
  let ib = b & 7u;
  let h = W[sb];
  let q = W[sb + 1u + ib];
  let ls = ((h.y >> (ib << 2u)) & 15u) | (((h.x >> (16u + 2u * ib)) & 3u) << 4u);
  let a = unpack2x16float(h.x).x * f32(i32(ls) - 32);
  return WI8(lut44(q), lut44(q >> vec4<u32>(4u)), vec4<f32>(a, a, 0.0, 0.0));
}`}`;
    // Q2_K block b: sub-blocks 2(b&7), +1 = qs vec4 2((b&7)>>2), +1 at shift 2(b&3); weights a*q - m per half
    case 7: return `fn deqi8(r: u32, b: u32) -> WI8 {
  let s = r * (p.cols >> 8u) + (b >> 3u);
  let bb = b & 7u;
  let qi = s * 5u + ((bb >> 2u) << 1u);
  let sh = vec4<u32>((bb & 3u) << 1u);
  let scv = W[s * 5u + 4u];
  let dm = unpack2x16float(wd(p.soff + s));
  let s0 = bytev(scv, 2u * bb);
  let s1 = bytev(scv, 2u * bb + 1u);
  return WI8((W[qi] >> sh) & vec4<u32>(0x03030303u), (W[qi + 1u] >> sh) & vec4<u32>(0x03030303u),
    vec4<f32>(dm.x * f32(s0 & 15u), dm.x * f32(s1 & 15u), dm.y * f32(s0 >> 4u), dm.y * f32(s1 >> 4u)));
}`;
    // Q3_K block b: codes 0..7 (2 bits + the hmask bit b&7 of 4*((b&7)>>2) + (b&3)), weights c*(q - 4) per half
    case 8: return `fn deqi8(r: u32, b: u32) -> WI8 {
  let s = r * (p.cols >> 8u) + (b >> 3u);
  let bb = b & 7u;
  let qi = s * 7u + 2u + ((bb >> 2u) << 1u);
  let sh = vec4<u32>((bb & 3u) << 1u);
  let hb = vec4<u32>(bb);
  let scv = W[s * 7u + 6u];
  let d = h2f(wd(p.soff + (s >> 1u)), s);
  let c0 = d * f32(i32(q3s(scv, 2u * bb)) - 32);
  let c1 = d * f32(i32(q3s(scv, 2u * bb + 1u)) - 32);
  let q0 = ((W[qi] >> sh) & vec4<u32>(0x03030303u)) | (((W[s * 7u] >> hb) & vec4<u32>(0x01010101u)) << vec4<u32>(2u));
  let q1 = ((W[qi + 1u] >> sh) & vec4<u32>(0x03030303u)) | (((W[s * 7u + 1u] >> hb) & vec4<u32>(0x01010101u)) << vec4<u32>(2u));
  return WI8(q0, q1, vec4<f32>(c0, c1, 4.0 * c0, 4.0 * c1));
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
    case 1: case 9: return REPACK_HEAD + REPACK_MAIN('sw(p.src + 18u * (w >> 2u) + 2u + 4u * (w & 3u))', 'sh16(p.src + 36u * j) | (sh16(p.src + 36u * j + 18u) << 16u)');
    case 2: return REPACK_HEAD + REPACK_MAIN('sw(p.src + 20u * (w >> 2u) + 4u + 4u * (w & 3u))', 'sw(p.src + 20u * j)');
    case 4: return REPACK_HEAD + REPACK_MAIN('sw(p.src + 210u * (w / 52u) + 4u * (w % 52u))', 'sh16(p.src + 420u * j + 208u) | (sh16(p.src + 420u * j + 418u) << 16u)');
    // IQ4_XS: 136-byte super-blocks -> 144 (9 vec4: d | scales_h, scales_l, 0, 0, codes)
    case 6: return REPACK_HEAD + REPACK_MAIN('select(select(0u, sw(p.src + 136u * (w / 36u) + 4u * max(w % 36u, 2u) - 8u), (w % 36u) >= 4u), sw(p.src + 136u * (w / 36u) + 4u * (w % 36u)), (w % 36u) < 2u)', '0u');
    // Q2_K: 84-byte super-blocks -> 20 words (qs[64], scales[16]) + d | dmin words
    case 7: return REPACK_HEAD + REPACK_MAIN('sw(p.src + 84u * (w / 20u) + select(16u + 4u * (w % 20u), 4u * (w % 20u) - 64u, (w % 20u) >= 16u))', 'sw(p.src + 84u * j + 80u)');
    // Q3_K: 110-byte super-blocks -> 28 words (hmask, qs, scales: the first 108 bytes, + a zero word) + f16 d pairs
    case 8: return REPACK_HEAD + REPACK_MAIN('select(0u, sw(p.src + 110u * (w / 28u) + 4u * (w % 28u)), (w % 28u) < 27u)', 'sh16(p.src + 220u * j + 108u) | (sh16(p.src + 220u * j + 218u) << 16u)');
    // f32 rows from F16 / BF16 (p.p5: 1 = F16, 2 = BF16)
    case 10: return REPACK_HEAD + REPACK_MAIN('select(bitcast<u32>(unpack2x16float(sh16(p.src + 2u * w)).x), sh16(p.src + 2u * w) << 16u, p.p5 == 2u)', '0u');
  }
  throw new Error(`no repack kernel for kind ${kind}`);
}
/** Output words of a repack: { nq, ns } for `blocks` GGUF blocks (32 values; Q6_K: 256-value super-blocks). */
export function repackWords(kind, blocks) {
  switch (kind) {
    case 0: return { nq: blocks * 8, ns: blocks / 2 };
    case 1: case 9: return { nq: blocks * 4, ns: blocks / 2 };
    case 2: return { nq: blocks * 4, ns: blocks };
    case 4: return { nq: blocks * 52, ns: blocks / 2 };
    case 6: return { nq: blocks * 36, ns: 0 }; // blocks = super-blocks
    case 7: return { nq: blocks * 20, ns: blocks }; // blocks = super-blocks
    case 8: return { nq: blocks * 28, ns: blocks / 2 }; // blocks = super-blocks
    case 10: return { nq: blocks, ns: 0 }; // blocks = values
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

/** Gated RMSNorm per (value head, token), in place in O: norm(o) * ssm_norm * silu(z) (sig: sigmoid(z), Qwen4). */
export const dnGated = (dv, sig = false) => /* wgsl */ `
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
  O[i] = o * inv * SP[p.no + li] * (${sig ? '1.0' : 'z'} / (1.0 + exp(-z)));
}`;

/**
 * Decode attention (one token): one workgroup per (group of G q heads sharing a kv head, key split);
 * hd/2 threads. Scores of the split's keys (<= CH) for the G heads go to workgroup memory, then one
 * max and one sum reduction, then thread j accumulates dims 2j, 2j+1 over the keys. st.nsplit == 1:
 * O[h] = result; else per-head partials (m, l, acc[hd]) for attn_combine (flash-decoding).
 */
export const attnDecode = (hd, G, CH, masked = false, mq = false) => /* wgsl */ `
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
${masked ? '@group(0) @binding(7) var<storage, read> M: array<u32>;' : ''}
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
${mq ? `  // multi-query (speculative verification): token wid.z, its key split as a decode step at its position would get
  let t = wid.z;
  let nk = st.pos0 + t + 1u;
  let spl = max(1u, min(p.maxsplit, (nk + 63u) / 64u));
  let chunk = ((nk + spl - 1u) / spl + 63u) / 64u * 64u;
  let nsplit = (nk + chunk - 1u) / chunk;
  if (sp >= nsplit) { return; }
  let hq = t * p.nh;
  let mrow = t * p.p5;` : `  let nk = st.pos0 + 1u;
  let chunk = st.chunk;
  let nsplit = st.nsplit;
  let hq = 0u;
  let mrow = 0u;`}
  let k0 = sp * chunk;
  let k1 = min(nk, k0 + chunk);
  for (var e = li; e < G * Q4; e += H2) { qs[e] = Q[(hq + h0) * Q4 + e]; }
  workgroupBarrier();
  let kb = kvh * p.ctx;
  var mx = vec4<f32>(-1e30);
  for (var k = k0 + li; k < k1; k += H2) {
${masked ? `    if ((M[mrow + (k >> 5u)] & (1u << (k & 31u))) == 0u) {
${Array.from({ length: G }, (_, g) => `      sc[${g}u * CH + k - k0] = -1e30;`).join('\n')}
      continue;
    }` : ''}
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
${Array.from({ length: G }, (_, g) => (masked ? `    { let s = sc[${g}u * CH + k - k0]; let e = select(0.0, exp(s - mx[${g}]), s > -1e29); sc[${g}u * CH + k - k0] = e; sm[${g}] += e; }`
    : `    { let e = exp(sc[${g}u * CH + k - k0] - mx[${g}]); sc[${g}u * CH + k - k0] = e; sm[${g}] += e; }`)).join('\n')}
  }
  sm = rsum(sm, li);
${Array.from({ length: G }, (_, g) => `  var a${g} = vec2<f32>(0.0);`).join('\n')}
  for (var k = k0; k < k1; k++) {
${masked ? '    if ((M[mrow + (k >> 5u)] & (1u << (k & 31u))) == 0u) { continue; }' : ''}
    let v = unpack2x16float(V[(kb + k) * H2 + li]);
${Array.from({ length: G }, (_, g) => `    a${g} += sc[${g}u * CH + k - k0] * v;`).join('\n')}
  }
${Array.from({ length: G }, (_, g) => `  {
    let h = hq + h0 + ${g}u;
    if (nsplit == 1u) {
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
export const attnPrefill = (hd, masked = false) => {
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
${masked ? '@group(0) @binding(7) var<storage, read> M: array<u32>;' : ''}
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
${Array.from({ length: QB }, (_, q) => (masked ? `      if (k <= st.pos0 + t0 + ${q}u && (M[(t0 + ${q}u) * p.p5 + (k >> 5u)] & (1u << (k & 31u))) != 0u) { s${q} = d${q} * p.scale; }`
    : `      if (k <= st.pos0 + t0 + ${q}u) { s${q} = d${q} * p.scale; }`)).join('\n')}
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
    for (var j = rp; j < H2; j += RT) { let s = S[row * H2 + j]; let e = ${masked ? 'select(0.0, exp(s - mr), s > -1e29)' : 'exp(s - mr)'}; S[row * H2 + j] = e; sm += e; }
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
export const attnCombine = (hd, mq = false) => /* wgsl */ `
${ST}
struct PA { nh: u32, nkv: u32, ctx: u32, maxsplit: u32, scale: f32, p5: u32, p6: u32, p7: u32 }
const HD = ${hd}u;
@group(0) @binding(0) var<uniform> p: PA;
@group(0) @binding(1) var<uniform> st: St;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
@group(0) @binding(6) var<storage, read_write> Part: array<f32>;
@compute @workgroup_size(${hd / 2})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
${mq ? `  let t = wid.y;
  let nk = st.pos0 + t + 1u;
  let spl = max(1u, min(p.maxsplit, (nk + 63u) / 64u));
  let chunk = ((nk + spl - 1u) / spl + 63u) / 64u * 64u;
  let nsplit = (nk + chunk - 1u) / chunk;
  if (nsplit == 1u) { return; }
  let h = t * p.nh + wid.x;` : `  let nsplit = st.nsplit;
  let h = wid.x;`}
  var mx = -1e30;
  for (var s = 0u; s < nsplit; s++) { mx = max(mx, Part[(h * p.maxsplit + s) * (HD + 2u)]); }
  var l = 0.0;
  var acc = vec2<f32>(0.0);
  for (var s = 0u; s < nsplit; s++) {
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
    if (i < p.n) { let x = L[wid.y * p.p1 + i]; if (x > v) { v = x; k = i; } }
  }
  argred(li, v, k);
  let a = 2u * (wid.y * ((p.n + 1023u) / 1024u) + wid.x);
  if (li == 0u) { AM[a] = bitcast<u32>(bv[0]); AM[a + 1u] = bi[0]; }
}`;
export const argmax2 = () => /* wgsl */ `
struct PS { n: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PS;
@group(0) @binding(2) var<storage, read_write> AM: array<u32>;
@group(0) @binding(3) var<storage, read_write> R: array<u32>;
@group(0) @binding(4) var<storage, read_write> TOK: array<u32>;
${ARGRED}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  var v = -3.0e38;
  var k = 0xffffffffu;
  let nb = (p.n + 1023u) / 1024u;
  let r0 = wid.y * nb;
  for (var i = li; i < nb; i += 256u) {
    let x = bitcast<f32>(AM[2u * (r0 + i)]);
    let j = AM[2u * (r0 + i) + 1u];
    if (x > v || (x == v && j < k)) { v = x; k = j; }
  }
  argred(li, v, k);
  if (li == 0u) { R[wid.y] = bi[0]; if (wid.y == 0u) { TOK[0] = bi[0]; } }
}`;

// ------------------------------------------------------------------ Qwen4 (qwen4exp): hyper-connections, MoE, PLE
// The residual is hc parallel streams: RES[t] = hc rows of dim floats.

/** hc mix, step 1: XN[t][s] = rmsnorm(RES[t][s]) * gamma[s] (grid [hc, T]; p.last: only the last token, into row 0). */
export const hcNorm = () => /* wgsl */ `
${ST}
struct PH { dim: u32, hc: u32, eps: f32, goff: u32, last: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> p: PH;
@group(0) @binding(1) var<storage, read> RES: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> XN: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
${RED('red', 256, (a, b) => `${a} + ${b}`)}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let s = wid.x;
  let t = wid.y;
  let src = (select(t, st.ntok - 1u, p.last == 1u) * p.hc + s) * p.dim;
  let dst = (t * p.hc + s) * p.dim;
  var ss = 0.0;
  for (var i = li; i < p.dim; i += 256u) { let v = RES[src + i]; ss += v * v; }
  let inv = 1.0 / sqrt(red_all(ss, li) / f32(p.dim) + p.eps);
  for (var i = li; i < p.dim; i += 256u) { XN[dst + i] = RES[src + i] * inv * G[p.goff + s * p.dim + i]; }
}`;

/** hc mix, step 2: LOS[t][i] = silu(LOI[t][i] / hc) for i < rank (LOI rows: [lo (rank) | inject (hc)], ldx floats). */
export const hcLo = () => /* wgsl */ `
${ST}
struct PL { rank: u32, ldx: u32, hc: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PL;
@group(0) @binding(1) var<storage, read> LOI: array<f32>;
@group(0) @binding(3) var<storage, read_write> LOS: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let t = gid.y;
  if (i >= p.rank || t >= st.ntok) { return; }
  let v = LOI[t * p.ldx + i] / f32(p.hc);
  LOS[t * p.rank + i] = v / (1.0 + exp(-v));
}`;

/** hc mix, step 3: Y[t][i] = mean_s XN[t][s][i] * sigmoid(GATE[t][s][i]). */
export const hcMix = () => /* wgsl */ `
${ST}
struct PM2 { dim: u32, hc: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PM2;
@group(0) @binding(1) var<storage, read> XN: array<f32>;
@group(0) @binding(2) var<storage, read> GATE: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let t = gid.y;
  if (i >= p.dim || t >= st.ntok) { return; }
  var acc = 0.0;
  for (var s = 0u; s < p.hc; s++) {
    let o = (t * p.hc + s) * p.dim + i;
    acc += XN[o] / (1.0 + exp(-GATE[o]));
  }
  Y[t * p.dim + i] = acc / f32(p.hc);
}`;

/**
 * hc combine: RES[t][s][i] += y * 2 * sigmoid(LOI[t][rank + s] / hc), y = Y[t][i] (+ sigmoid(SG[t]) * Y2[t][i] with
 * p.has2: the MoE output plus the gated shared expert).
 */
export const hcCombine = () => /* wgsl */ `
${ST}
struct PC2 { dim: u32, hc: u32, rank: u32, ldl: u32, has2: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> p: PC2;
@group(0) @binding(1) var<storage, read_write> RES: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read> LOI: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@group(0) @binding(5) var<storage, read> Y2: array<f32>;
@group(0) @binding(6) var<storage, read> SG: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let t = gid.y;
  if (i >= p.dim || t >= st.ntok) { return; }
  var y = Y[t * p.dim + i];
  if (p.has2 == 1u) { y += Y2[t * p.dim + i] / (1.0 + exp(-SG[t])); }
  for (var s = 0u; s < p.hc; s++) {
    RES[(t * p.hc + s) * p.dim + i] += y * 2.0 / (1.0 + exp(-LOI[t * p.ldl + p.rank + s] / f32(p.hc)));
  }
}`;

/**
 * MoE router: softmax over the ne expert logits RL[t] (one workgroup of ne <= 256 threads per token), the top k
 * (ties: lower index first) -> SEL[t][k], weights renormalized to sum 1 (sum clamped at 6.1e-5, llama.cpp).
 */
export const moeRoute = (ne, route = false) => /* wgsl */ `
${ST}
struct PR2 { ne: u32, k: u32, dim: u32, sg: u32, ro: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> p: PR2;
@group(0) @binding(1) var<storage, read> RL: array<f32>;
@group(0) @binding(2) var<storage, read_write> SEL: array<u32>;
@group(0) @binding(3) var<storage, read_write> WTS: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@group(0) @binding(5) var<storage, read> X: array<f32>;
@group(0) @binding(6) var<storage, read> SP: array<f32>;
@group(0) @binding(7) var<storage, read_write> SG: array<f32>;
${route ? '@group(0) @binding(8) var<storage, read_write> ROUTE: array<u32>;' : ''}
${RED('rmax', ne, (a, b) => `max(${a}, ${b})`)}
${RED('rsum', ne, (a, b) => `${a} + ${b}`)}
var<workgroup> pr: array<f32, ${ne}>;
var<workgroup> wsel: array<u32, 32>;
var<workgroup> wwt: array<f32, 32>;
@compute @workgroup_size(${ne})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let t = wid.x;
  if (t >= st.ntok) { return; }
  var sg = 0.0;
  for (var i = li; i < p.dim; i += ${ne}u) { sg += X[t * p.dim + i] * SP[p.sg + i]; }
  let sgs = rsum_all(sg, li);
  if (li == 0u) { SG[t] = sgs; }
  let v = RL[t * p.ne + li];
  let m = rmax_all(v, li);
  let e = exp(v - m);
  let pv = e / rsum_all(e, li);
  pr[li] = pv;
  workgroupBarrier();
  var rank = 0u;
  for (var j = 0u; j < ${ne}u; j++) { let q = pr[j]; if (q > pv || (q == pv && j < li)) { rank++; } }
  if (rank < p.k) { wsel[rank] = li; wwt[rank] = pv; }
  workgroupBarrier();
  if (li < p.k) {
    var s = 0.0;
    for (var j = 0u; j < p.k; j++) { s += wwt[j]; }
    SEL[t * p.k + li] = wsel[li];
    WTS[t * p.k + li] = wwt[li] / max(s, 6.103515625e-5);${route ? `
    ROUTE[(p.ro * st.ntok + t) * p.k + li] = wsel[li];` : ''}
  }
}`;

/**
 * MoE expert matvec over the k selected experts of each token (grid [., T]); W = a chunk of a stacked expert tensor
 * holding experts [e0, e0 + ne), n rows each. mode 'gate': H[t][slot][r] = W_e[r] . X[t];
 * 'up': H[t][slot][r] = silu(H[t][slot][r]) * (W_e[r] . X[t]); 'down' (X = H): Y[t][r] (=, += unless p.first)
 * sum_slot WTS[t][slot] * W_e[r] . H[t][slot].
 */
export function moeMatvec(kind, { wg = 256, tpr = 64, mode = 'gate', map = false } = {}) {
  const rpw = wg / tpr, down = mode === 'down';
  // map (expert offload): W holds cache slots; MAP[p.mo + expert] = its slot (0xffffffff: not resident)
  const slotOf = (x) => (map ? `MAP[p.mo + ${x}]` : x);
  return /* wgsl */ `${ST}
struct PE { n: u32, cols: u32, soff: u32, e0: u32, ne: u32, k: u32, first: u32, mo: u32 }
@group(0) @binding(0) var<uniform> p: PE;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@group(0) @binding(5) var<storage, read> SEL: array<u32>;
${down ? '@group(0) @binding(6) var<storage, read> WTS: array<f32>;' : ''}
${map ? '@group(0) @binding(7) var<storage, read> MAP: array<u32>;' : ''}
${COMMON}
${kindFns(kind, 'W', '')}
var<workgroup> red: array<f32, ${wg}>;
@compute @workgroup_size(${wg})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let lane = li % ${tpr}u;
  let t = wid.y;
  if (t >= st.ntok) { return; }
  let n16 = p.cols >> 4u;
  var acc = 0.0;
${down ? `  let r = wid.x * ${rpw}u + li / ${tpr}u;
  if (r < p.n) {
    for (var slot = 0u; slot < p.k; slot++) {
      let e = ${slotOf('SEL[t * p.k + slot]')} - p.e0;
      if (e < p.ne) {
        var a = 0.0;
        let xr = (t * p.k + slot) * (p.cols >> 2u);
        for (var c = lane; c < n16; c += ${tpr}u) {
          let xb = xr + (c << 2u);
          a += dot16(e * p.n + r, c, mat4x4<f32>(X[xb], X[xb + 1u], X[xb + 2u], X[xb + 3u]));
        }
        acc += WTS[t * p.k + slot] * a;
      }
    }
  }` : `  let rr = wid.x * ${rpw}u + li / ${tpr}u;
  let slot = rr / p.n;
  let r = rr % p.n;
  var e = 0xffffffffu;
  if (slot < p.k) { e = ${slotOf('SEL[t * p.k + slot]')} - p.e0; }
  if (e < p.ne) {
    let xr = t * (p.cols >> 2u);
    for (var c = lane; c < n16; c += ${tpr}u) {
      let xb = xr + (c << 2u);
      acc += dot16(e * p.n + r, c, mat4x4<f32>(X[xb], X[xb + 1u], X[xb + 2u], X[xb + 3u]));
    }
  }`}
  red[li] = acc;
  for (var s = ${tpr >> 1}u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (lane < s) { red[li] += red[li + s]; }
  }
${down ? `  if (lane == 0u && r < p.n) {
    let o = t * p.n + r;
    if (p.first == 1u) { Y[o] = red[li]; } else { Y[o] += red[li]; }
  }` : `  if (lane == 0u && e < p.ne) {
    let o = (t * p.k + slot) * p.n + r;
    ${mode === 'gate' ? 'Y[o] = red[li];' : 'let g = Y[o]; Y[o] = g / (1.0 + exp(-g)) * red[li];'}
  }`}
}`;
}

/**
 * MoE prefill grouping (one workgroup of ne <= 256 threads): the T * k (token, slot) pairs of SEL by expert.
 * GRP[0 ..= ne] = start offsets (exclusive prefix sum of the counts), GRP[ne + 1 + o] = the pair indices t * k + slot.
 */
export const moeGroup = (ne) => /* wgsl */ `
${ST}
struct PG { ne: u32, k: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PG;
@group(0) @binding(1) var<storage, read> SEL: array<u32>;
@group(0) @binding(2) var<storage, read_write> GRP: array<u32>;
@group(0) @binding(4) var<uniform> st: St;
var<workgroup> cnt: array<atomic<u32>, ${ne}>;
var<workgroup> off: array<u32, ${ne}>;
@compute @workgroup_size(${ne})
fn main(@builtin(local_invocation_index) li: u32) {
  atomicStore(&cnt[li], 0u);
  workgroupBarrier();
  let n = st.ntok * p.k;
  for (var i = li; i < n; i += ${ne}u) { atomicAdd(&cnt[SEL[i]], 1u); }
  workgroupBarrier();
  var s = 0u;
  for (var j = 0u; j < li; j++) { s += atomicLoad(&cnt[j]); }
  off[li] = s;
  GRP[li] = s;
  if (li == ${ne - 1}u) { GRP[${ne}u] = s + atomicLoad(&cnt[li]); }
  workgroupBarrier();
  atomicStore(&cnt[li], 0u);
  workgroupBarrier();
  for (var i = li; i < n; i += ${ne}u) {
    let e = SEL[i];
    GRP[${ne + 1}u + off[e] + atomicAdd(&cnt[e], 1u)] = i;
  }
}`;

/**
 * MoE prefill, expert-major (grid [rows / (wg / tpr), experts of the chunk]): each workgroup takes the pairs routed to
 * one expert (GRP, see moeGroup) in groups of `nt` and dequantizes each weight block once per group instead of once
 * per token. W = a chunk of a stacked expert tensor holding experts [e0, e0 + ne), n rows each. Pair q = t * k + slot.
 * mode 'gate': Y[q][r] = W_e[r] . X[t]; 'up': Y[q][r] = silu(Y[q][r]) * (W_e[r] . X[t]); 'down' (X = H):
 * Y[q][r] = W_e[r] . X[q] (unweighted; moeCombine sums the slots).
 */
export function moeGroupMv(kind, { wg = 128, tpr = 4, mode = 'gate', nt = 8, map = false } = {}) {
  const rpw = wg / tpr, down = mode === 'down';
  const unroll = (f) => Array.from({ length: nt }, (_, j) => f(j)).join('\n');
  // map (expert offload): W holds cache slots; INV[p.mo + slot] = the expert in it for this pass (0xffffffff: none)
  return /* wgsl */ `${ST}
struct PE { n: u32, cols: u32, soff: u32, e0: u32, ne: u32, k: u32, lb: u32, mo: u32 }
@group(0) @binding(0) var<uniform> p: PE;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<storage, read> GRP: array<u32>;
${map ? '@group(0) @binding(6) var<storage, read> INV: array<u32>;' : ''}
${COMMON}
${kindFns(kind, 'W', '')}
var<workgroup> red: array<f32, ${wg * nt}>;
var<workgroup> wo: vec2<u32>;
@compute @workgroup_size(${wg})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let lane = li % ${tpr}u;
  let r = wid.x * ${rpw}u + li / ${tpr}u;
  let e = wid.y;
  if (li == 0u) {${map ? `
    let x = INV[p.mo + p.e0 + e];
    wo = vec2<u32>(0u, 0u);
    if (x < p.lb - 1u) { wo = vec2<u32>(GRP[x], GRP[x + 1u]); }` : `
    wo = vec2<u32>(GRP[p.e0 + e], GRP[p.e0 + e + 1u]);`}
  }
  let o = workgroupUniformLoad(&wo);
  let n16 = p.cols >> 4u;
  for (var b = o.x; b < o.y; b += ${nt}u) {
${unroll((j) => `    var a${j} = 0.0;
    let q${j} = GRP[p.lb + min(b + ${j}u, o.y - 1u)];
    let x${j} = ${down ? `q${j}` : `q${j} / p.k`} * (p.cols >> 2u);`)}
    if (r < p.n) {
      for (var c = lane; c < n16; c += ${tpr}u) {
        let w = deq16(e * p.n + r, c);
        let cb = c << 2u;
${unroll((j) => `        ${j ? `if (b + ${j}u < o.y) { ` : ''}a${j} += dot(w[0], X[x${j} + cb]) + dot(w[1], X[x${j} + cb + 1u]) + dot(w[2], X[x${j} + cb + 2u]) + dot(w[3], X[x${j} + cb + 3u]);${j ? ' }' : ''}`)}
      }
    }
${unroll((j) => `    red[${j * wg}u + li] = a${j};`)}
    for (var s = ${tpr >> 1}u; s > 0u; s >>= 1u) {
      workgroupBarrier();
      if (lane < s) {
${unroll((j) => `        red[${j * wg}u + li] += red[${j * wg}u + li + s];`)}
      }
    }
    if (lane == 0u && r < p.n) {
${unroll((j) => `      if (b + ${j}u < o.y) { let y = q${j} * p.n + r; ${mode === 'up' ? `let g = Y[y]; Y[y] = g / (1.0 + exp(-g)) * red[${j * wg}u + li];` : `Y[y] = red[${j * wg}u + li];`} }`)}
    }
    workgroupBarrier();
  }
}`;
}

/** MoE prefill: Y[t][i] = sum_slot WTS[t][slot] * D[t * k + slot][i] (the expert-major down outputs). */
export const moeCombine = () => /* wgsl */ `
${ST}
struct PC { dim: u32, k: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PC;
@group(0) @binding(1) var<storage, read> D: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@group(0) @binding(6) var<storage, read> WTS: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let i = gid.x;
  let t = wid.y;
  if (i >= p.dim || t >= st.ntok) { return; }
  var y = 0.0;
  for (var s = 0u; s < p.k; s++) { y += WTS[t * p.k + s] * D[(t * p.k + s) * p.dim + i]; }
  Y[t * p.dim + i] = y;
}`;

/**
 * PLE gate per (stream s, token t): k = rmsnorm(PK[t][s]) * nk[s], q = rmsnorm(RES[t][s]) * nq[s],
 * d = k.q / sqrt(dim), g = sigmoid(sign(d) * sqrt(max(|d|, 1e-6))); PG[t][s] = PV[t] * g;
 * PN[t][s] = rmsnorm(PG[t][s]) * nc[s] (the conv input).
 */
export const pleGate = () => /* wgsl */ `
${ST}
struct PP2 { dim: u32, hc: u32, eps: f32, nk: u32, nq: u32, nc: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> p: PP2;
@group(0) @binding(1) var<storage, read> PK: array<f32>;
@group(0) @binding(2) var<storage, read> RES: array<f32>;
@group(0) @binding(3) var<storage, read> PV: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@group(0) @binding(5) var<storage, read> SP: array<f32>;
@group(0) @binding(6) var<storage, read_write> PG: array<f32>;
@group(0) @binding(7) var<storage, read_write> PN: array<f32>;
${RED('red', 256, (a, b) => `${a} + ${b}`)}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let s = wid.x;
  let t = wid.y;
  if (t >= st.ntok) { return; }
  let base = (t * p.hc + s) * p.dim;
  let fd = f32(p.dim);
  var ks = 0.0;
  var qs = 0.0;
  for (var i = li; i < p.dim; i += 256u) { let k = PK[base + i]; let q = RES[base + i]; ks += k * k; qs += q * q; }
  let ik = 1.0 / sqrt(red_all(ks, li) / fd + p.eps);
  let iq = 1.0 / sqrt(red_all(qs, li) / fd + p.eps);
  var d = 0.0;
  for (var i = li; i < p.dim; i += 256u) { d += PK[base + i] * ik * SP[p.nk + s * p.dim + i] * RES[base + i] * iq * SP[p.nq + s * p.dim + i]; }
  d = red_all(d, li) / sqrt(fd);
  let g = 1.0 / (1.0 + exp(-(sign(d) * sqrt(max(abs(d), 1e-6)))));
  var gs = 0.0;
  for (var i = li; i < p.dim; i += 256u) { let v = PV[t * p.dim + i] * g; PG[base + i] = v; gs += v * v; }
  let ig = 1.0 / sqrt(red_all(gs, li) / fd + p.eps);
  for (var i = li; i < p.dim; i += 256u) { PN[base + i] = PG[base + i] * ig * SP[p.nc + s * p.dim + i]; }
}`;

/**
 * PLE causal depthwise conv (kernel K, dilation D) + SiLU, one thread per channel over the tokens in order:
 * RES[t][c] += PG[t][c] + silu(sum_k w[c][k] * PN[t - (K-1-k)*D][c]). The last (K-1)*D inputs are the state
 * (two parity slots like the Gated DeltaNet states; checkpoints at snap positions into CK).
 */
export const pleConv = (K, D) => {
  const H = (K - 1) * D;
  const taps = Array.from({ length: K }, (_, k) => (k === K - 1 ? `w[${k}] * x` : `w[${k}] * h[${H - (K - 1 - k) * D}]`)).join(' + ');
  return /* wgsl */ `
${ST}
struct PV2 { ch: u32, cw: u32, st0: u32, st1: u32, lw: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> p: PV2;
@group(0) @binding(1) var<storage, read_write> RES: array<f32>;
@group(0) @binding(2) var<storage, read> SP: array<f32>;
@group(0) @binding(3) var<storage, read_write> S: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@group(0) @binding(5) var<storage, read_write> CK: array<f32>;
@group(0) @binding(6) var<storage, read> PG: array<f32>;
@group(0) @binding(7) var<storage, read> PN: array<f32>;
${SNAP}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= p.ch) { return; }
  let rs = select(p.st0, p.st1, (st.pos0 & 1u) == 1u);
  let ws = select(p.st0, p.st1, ((st.pos0 + st.ntok) & 1u) == 1u);
  var h: array<f32, ${H}>;
  for (var j = 0u; j < ${H}u; j++) { h[j] = select(0.0, S[rs + j * p.ch + c], st.pos0 > 0u); }
  var w: array<f32, ${K}>;
  for (var k = 0u; k < ${K}u; k++) { w[k] = SP[p.cw + c * ${K}u + k]; }
  for (var t = 0u; t < st.ntok; t++) {
    let i = t * p.ch + c;
    let x = PN[i];
    let y = ${taps};
    RES[i] += PG[i] + y / (1.0 + exp(-y));
    for (var j = 0u; j < ${H - 1}u; j++) { h[j] = h[j + 1u]; }
    h[${H - 1}u] = x;
    let k = snap_slot(t + 1u);
    if (k >= 0) { for (var j = 0u; j < ${H}u; j++) { CK[u32(k) * p.lw + j * p.ch + c] = h[j]; } }
  }
  for (var j = 0u; j < ${H}u; j++) { S[ws + j * p.ch + c] = h[j]; }
}`;
};

/** hc residual start: RES[t][s] = X[t] for every stream s. */
export const hcInit = () => /* wgsl */ `
${ST}
struct PI { dim: u32, hc: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: PI;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> RES: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let t = gid.y;
  if (i >= p.dim || t >= st.ntok) { return; }
  let v = X[t * p.dim + i];
  for (var s = 0u; s < p.hc; s++) { RES[(t * p.hc + s) * p.dim + i] = v; }
}`;
