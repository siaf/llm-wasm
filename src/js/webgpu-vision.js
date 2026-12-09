// Vision encoder on the WebGPU backend (Qwen3.5 / Qwen3-VL mmproj, qwen3vl_merger): the same graph as
// src/wat/vision.wat, as one command buffer per image. Weights: Q8_0 (F16 / BF16 / F32 tensors quantized at
// load, src/js/vision.js) in the backend's Q8_0 layout, multiplied by the backend's prefill matmul kernel with
// f32 tiles (activations stay f32: no int8 activations, unlike the wasm encoder); LayerNorm, rope + per-head
// layout, non-causal attention (flash style, one query per thread, online softmax), GELU and residual adds
// are small WGSL kernels below. Loaded with a dynamic import() by webgpu.js when a projector is loaded.
import * as WG from './webgpu-kernels.js';
import { padMatrix, visionConfig, preprocess, positionEmbeddings, visionRope, imageLimits, smartResize, quantizeQ8_0 } from './vision.js';
import { GGML_TYPE, f16ArrayToF32 } from './gguf.js';

const alignUp = (n, a) => Math.ceil(n / a) * a;
const B = globalThis.GPUBufferUsage ?? {};
const f2u = (f) => new Uint32Array(new Float32Array([f]).buffer)[0];

const LN = /* wgsl */ `
struct P { d: u32, wo: u32, bo: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
var<workgroup> red: array<f32, 256>;
fn total(v: f32, li: u32) -> f32 {
  red[li] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let r = red[0];
  workgroupBarrier();
  return r;
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let o = wid.x * p.d;
  var s = 0.0;
  for (var i = li; i < p.d; i += 256u) { s += X[o + i]; }
  let m = total(s, li) / f32(p.d);
  var v = 0.0;
  for (var i = li; i < p.d; i += 256u) { let e = X[o + i] - m; v += e * e; }
  let r = inverseSqrt(total(v, li) / f32(p.d) + p.eps);
  for (var i = li; i < p.d; i += 256u) { Y[o + i] = (X[o + i] - m) * r * V[p.wo + i] + V[p.bo + i]; }
}`;

// QKV [n][3D] + bias -> rope q, k (pairs i, i + hd/2; ROPE [n][hd] = cos | sin) -> QH | KH | VH, each [H][n][hd]
const QKV_POST = (hd) => /* wgsl */ `
struct P { d: u32, n: u32, bo: u32, p3: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
@compute @workgroup_size(${hd / 2})
fn main(@builtin(local_invocation_index) i: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let t = wid.x;
  let h = wid.y;
  let half = ${hd / 2}u;
  let c = R[t * ${hd}u + i];
  let s = R[t * ${hd}u + half + i];
  let o = (h * p.n + t) * ${hd}u + i;
  let plane = p.n * p.d;
  for (var k = 0u; k < 2u; k++) {
    let x = t * 3u * p.d + k * p.d + h * ${hd}u + i;
    let b = p.bo + k * p.d + h * ${hd}u + i;
    let x0 = X[x] + V[b];
    let x1 = X[x + half] + V[b + half];
    Y[k * plane + o] = x0 * c - x1 * s;
    Y[k * plane + o + half] = x0 * s + x1 * c;
  }
  let x = t * 3u * p.d + 2u * p.d + h * ${hd}u + i;
  let b = p.bo + 2u * p.d + h * ${hd}u + i;
  Y[2u * plane + o] = X[x] + V[b];
  Y[2u * plane + o + half] = X[x + half] + V[b + half];
}`;

// non-causal attention: one query per thread (64 per workgroup), keys / values in blocks of 16 through
// workgroup memory, online softmax; O[t][h*hd ..]
const ATTN = (hd) => {
  const V4 = hd / 4;
  return /* wgsl */ `
struct P { d: u32, n: u32, scale: f32, p3: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
var<workgroup> ks: array<vec4<f32>, ${16 * V4}>;
var<workgroup> vs: array<vec4<f32>, ${16 * V4}>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let h = wid.y;
  let t = wid.x * 64u + li;
  let ok = t < p.n;
  let plane = p.n * p.d / 4u;
  let hb = h * p.n * ${V4}u;
  var q: array<vec4<f32>, ${V4}>;
  var acc: array<vec4<f32>, ${V4}>;
  for (var e = 0u; e < ${V4}u; e++) {
    q[e] = select(vec4<f32>(0.0), Q[hb + t * ${V4}u + e] * p.scale, ok);
    acc[e] = vec4<f32>(0.0);
  }
  var m = -3.0e38;
  var l = 0.0;
  for (var k0 = 0u; k0 < p.n; k0 += 16u) {
    for (var e = li; e < ${16 * V4}u; e += 64u) {
      let j = k0 + e / ${V4}u;
      var kv = vec4<f32>(0.0);
      var vv = vec4<f32>(0.0);
      if (j < p.n) { kv = Q[plane + hb + j * ${V4}u + e % ${V4}u]; vv = Q[2u * plane + hb + j * ${V4}u + e % ${V4}u]; }
      ks[e] = kv;
      vs[e] = vv;
    }
    workgroupBarrier();
    let nk = min(16u, p.n - k0);
    for (var j = 0u; j < nk; j++) {
      var s = 0.0;
      for (var e = 0u; e < ${V4}u; e++) { s += dot(q[e], ks[j * ${V4}u + e]); }
      let mn = max(m, s);
      let c = exp(m - mn);
      let w = exp(s - mn);
      l = l * c + w;
      for (var e = 0u; e < ${V4}u; e++) { acc[e] = acc[e] * c + vs[j * ${V4}u + e] * w; }
      m = mn;
    }
    workgroupBarrier();
  }
  if (ok) {
    let inv = 1.0 / l;
    for (var e = 0u; e < ${V4}u; e++) {
      let a = acc[e] * inv;
      let o = t * p.d + h * ${hd}u + 4u * e;
      O[o] = a.x; O[o + 1u] = a.y; O[o + 2u] = a.z; O[o + 3u] = a.w;
    }
  }
}`;
};

// elementwise over rows of `cols`: mode 0: X += Y (+ V[bo..] if bo != none); 1: X = gelu(X + V[bo..]); 2: X += V[bo..]
const ELEM = /* wgsl */ `
struct P { cols: u32, bo: u32, mode: u32, nrows: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
fn gelu(x: f32) -> f32 {
  if (x <= -10.0) { return 0.0; }
  if (x >= 10.0) { return x; }
  return 0.5 * x * (1.0 + tanh(0.7978845608 * x * (1.0 + 0.044715 * x * x)));
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let t = gid.y;
  if (c >= p.cols || t >= p.nrows) { return; }
  let i = t * p.cols + c;
  let b = select(0.0, V[p.bo + c], p.bo != 0xffffffffu);
  if (p.mode == 0u) { X[i] = X[i] + Y[i] + b; }
  else if (p.mode == 1u) { X[i] = gelu(X[i] + b); }
  else { X[i] = X[i] + b; }
}`;

/**
 * @param gpu {device, queue, matmul: {bm, bn, bk}} of the WebGPU backend
 * @param src mmproj source ({size, readInto}), header: its parsed GGUF header
 */
export async function createGpuVision(gpu, src, header, { onProgress = () => {}, signal, minTokens, maxTokens } = {}) {
  const t0 = performance.now();
  const cfg = visionConfig(header.metadata);
  const { device, queue } = gpu;
  const D = cfg.dim, F = cfg.ffn, MD = cfg.mergedDim, P = cfg.projDim, PD = 3 * cfg.patch * cfg.patch, L = cfg.layers, H = cfg.heads, hd = cfg.headDim;
  if (hd % 8) throw new Error(`vision head dim ${hd} not supported on WebGPU`);
  const buf = (size, usage, label) => device.createBuffer({ size: alignUp(Math.max(size, 16), 16), usage, label });
  const tensor = (n) => { const t = header.tensorMap.get(n); if (!t) throw new Error(`mmproj: missing tensor ${n}`); return t; };
  const readF32 = async (n) => {
    const t = tensor(n), b = new Uint8Array(t.nbytes);
    await src.readInto(t.offset, b);
    if (t.type === GGML_TYPE.F32) return new Float32Array(b.buffer, 0, t.nelements);
    if (t.type === GGML_TYPE.F16) return f16ArrayToF32(b);
    if (t.type === GGML_TYPE.BF16) { const o = new Float32Array(t.nelements), w = new Uint32Array(o.buffer); for (let i = 0; i < o.length; i++) w[i] = (b[2 * i] | (b[2 * i + 1] << 8)) << 16; return o; }
    throw new Error(`mmproj: ${n} is ${t.typeName}, expected F32/F16/BF16`);
  };

  // ---- pipelines (matmul with f32 tiles: the device's workgroup memory permitting 64 x 64 x 32)
  const wgMem = (c) => (c.bm + c.bn) * (c.bk / 4 + 1) * 16;
  let mm = { bm: 64, bn: 64, bk: 32 };
  if (wgMem(mm) > device.limits.maxComputeWorkgroupStorageSize) mm = { bm: 64, bn: 32, bk: 32 };
  const pipe = (code, label) => device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code, label }), entryPoint: 'main' }, label });
  const [pMM, pLN, pPost, pAttn, pElem] = await Promise.all([
    pipe(WG.matmul(0, { mode: 'set', ...mm }), 'vit-matmul'), pipe(LN, 'vit-ln'), pipe(QKV_POST(hd), 'vit-qkv'), pipe(ATTN(hd), 'vit-attn'), pipe(ELEM, 'vit-elem'),
  ]);

  // ---- weights: Q8_0 matrices (the backend's layout: int8 codes row-major, then f16 block scales), f32 vectors
  const vecs = [];
  let vWords = 0;
  const vec = (n, len) => { const v = { n, len, o: vWords }; vWords += alignUp(len, 64); vecs.push(v); return v; };
  const mats = [];
  const mat = (names, rows, cols, src = [rows, cols]) => { const m = { names, rows, cols, src }; mats.push(m); return m; };
  const patch = mat(['v.patch_embd.weight', 'v.patch_embd.weight.1'], D, PD);
  const post = [vec('v.post_ln.weight', D), vec('v.post_ln.bias', D)];
  const mm0 = mat(['mm.0.weight'], MD, MD), mm0b = vec('mm.0.bias', MD), mm2 = mat(['mm.2.weight'], P, MD), mm2b = vec('mm.2.bias', P);
  const layers = Array.from({ length: L }, (_, l) => {
    const b = `v.blk.${l}.`;
    return {
      ln1w: vec(b + 'ln1.weight', D), ln1b: vec(b + 'ln1.bias', D), qkv: mat([b + 'attn_qkv.weight'], 3 * D, D), qkvb: vec(b + 'attn_qkv.bias', 3 * D),
      o: mat([b + 'attn_out.weight'], D, D), ob: vec(b + 'attn_out.bias', D), ln2w: vec(b + 'ln2.weight', D), ln2b: vec(b + 'ln2.bias', D),
      up: mat([b + 'ffn_up.weight'], F, D, [cfg.ffnSrc, D]), upb: vec(b + 'ffn_up.bias', F), down: mat([b + 'ffn_down.weight'], D, F, [D, cfg.ffnSrc]), downb: vec(b + 'ffn_down.bias', D),
    };
  });
  const VEC = buf(vWords * 4, B.STORAGE | B.COPY_DST, 'vit-vectors');
  for (const v of vecs) queue.writeBuffer(VEC, v.o * 4, await readF32(v.n));
  const patchBias = await readF32('v.patch_embd.bias'), posTable = await readF32('v.position_embd.weight');
  const total = mats.reduce((s, m) => s + m.rows * m.cols, 0);
  let done = 0, weightBytes = 0;
  for (const m of mats) {
    signal?.throwIfAborted();
    const n = m.rows * m.cols, nb = n / 32, blocks = new Uint8Array(nb * 34), ts = m.names.map(tensor);
    for (const t of ts) if (t.nelements !== m.src[0] * m.src[1]) throw new Error(`mmproj: ${t.name} has ${t.nelements} values, expected ${m.src[0]}x${m.src[1]}`);
    if (ts.length === 1 && ts[0].type === GGML_TYPE.Q8_0 && m.src[0] * m.src[1] === n) await src.readInto(ts[0].offset, blocks);
    else {
      let x = null;
      for (const t of ts) { const y = await readF32(t.name); if (x) for (let i = 0; i < x.length; i++) x[i] += y[i]; else x = y.slice(); }
      quantizeQ8_0(padMatrix(x, m.src[0], m.src[1], m.rows, m.cols), blocks);
    }
    const size = alignUp(n + nb * 2, 16), out = new Uint8Array(size), sc = new Uint16Array(out.buffer, n, nb);
    for (let b = 0; b < nb; b++) { sc[b] = blocks[b * 34] | (blocks[b * 34 + 1] << 8); out.set(blocks.subarray(b * 34 + 2, b * 34 + 34), b * 32); }
    m.buf = buf(size, B.STORAGE | B.COPY_DST, 'vit-w');
    queue.writeBuffer(m.buf, 0, out);
    m.soff = n / 4;
    weightBytes += size;
    done += n;
    onProgress({ phase: 'vision-load', loaded: done, total });
  }
  const uni = (words) => { const u = buf(words.length * 4, B.UNIFORM | B.COPY_DST, 'vit-p'); queue.writeBuffer(u, 0, Uint32Array.from(words)); return u; };
  for (const m of mats) m.pm = uni([m.rows, m.cols, m.soff, 0, m.rows, 0, 0, 0]);
  const NONE = 0xffffffff;
  await queue.onSubmittedWorkDone();

  // ---- activations + the per-image program, rebuilt when an image needs more patches than the last one
  let act = null;
  const bindGroup = (p, entries) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: Object.entries(entries).map(([k, b]) => ({ binding: +k, resource: b.buffer ? b : { buffer: b } })) });
  function build(n) {
    if (act) for (const b of act.bufs) b.destroy();
    const S = B.STORAGE, m = n / 4, mk = (size, label, u = S) => buf(size, u, label);
    const a = { n };
    a.X = mk(n * D * 4, 'vit-x'); a.XB = mk(Math.max(n * D, m * MD) * 4, 'vit-xb'); a.QKV = mk(n * 3 * D * 4, 'vit-qkv'); a.QKVH = mk(n * 3 * D * 4, 'vit-qkvh');
    a.ATT = mk(n * D * 4, 'vit-att'); a.U = mk(n * Math.max(F, PD) * 4, 'vit-u', S | B.COPY_DST); a.ADD0 = mk(n * D * 4, 'vit-add0', S | B.COPY_DST);
    a.ROPE = mk(n * hd * 4, 'vit-rope', S | B.COPY_DST); a.OUT = mk(m * P * 4, 'vit-out', S | B.COPY_SRC); a.RB = mk(m * P * 4, 'vit-rb', B.MAP_READ | B.COPY_DST);
    a.STn = uni([0, n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]); a.STm = uni([0, m, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    a.bufs = [a.X, a.XB, a.QKV, a.QKVH, a.ATT, a.U, a.ADD0, a.ROPE, a.OUT, a.RB, a.STn, a.STm];
    const progs = [];
    const mmul = (M, X, Y, st, ntok) => progs.push({ p: pMM, bg: bindGroup(pMM, { 0: M.pm, 1: M.buf, 2: X, 3: Y, 4: st }), size: [Math.ceil(M.rows / mm.bm), Math.ceil(ntok / mm.bn), 1] });
    const elem = (X, Y, bo, mode, cols, rows) => {
      const u = uni([cols, bo, mode, rows]);
      a.bufs.push(u);
      progs.push({ p: pElem, bg: bindGroup(pElem, { 0: u, 1: X, 2: Y ?? a.ATT, 3: VEC }), size: [Math.ceil(cols / 256), rows, 1] });
    };
    const ln = (X, Y, w, b) => { const u = uni([D, w.o, b.o, f2u(cfg.eps)]); a.bufs.push(u); progs.push({ p: pLN, bg: bindGroup(pLN, { 0: u, 1: X, 2: Y, 3: VEC }), size: [n, 1, 1] }); };
    const pPostU = uni([D, n, 0, 0]), pAttnU = uni([D, n, f2u(1 / Math.sqrt(hd)), 0]);
    a.bufs.push(pPostU, pAttnU);
    // patch embedding: PATCH (in U) -> X, + bias + position embeddings
    mmul(patch, a.U, a.X, a.STn, n);
    elem(a.X, a.ADD0, NONE, 0, D, n);
    for (const Ly of layers) {
      ln(a.X, a.XB, Ly.ln1w, Ly.ln1b);
      mmul(Ly.qkv, a.XB, a.QKV, a.STn, n);
      const qu = uni([D, n, Ly.qkvb.o, 0]);
      a.bufs.push(qu);
      progs.push({ p: pPost, bg: bindGroup(pPost, { 0: qu, 1: a.QKV, 2: a.QKVH, 3: VEC, 4: a.ROPE }), size: [n, H, 1] });
      progs.push({ p: pAttn, bg: bindGroup(pAttn, { 0: pAttnU, 1: a.QKVH, 2: a.ATT }), size: [Math.ceil(n / 64), H, 1] });
      mmul(Ly.o, a.ATT, a.XB, a.STn, n);
      elem(a.X, a.XB, Ly.ob.o, 0, D, n);
      ln(a.X, a.XB, Ly.ln2w, Ly.ln2b);
      mmul(Ly.up, a.XB, a.U, a.STn, n);
      elem(a.U, null, Ly.upb.o, 1, F, n);
      mmul(Ly.down, a.U, a.XB, a.STn, n);
      elem(a.X, a.XB, Ly.downb.o, 0, D, n);
    }
    // post LN, 2x2 merge (4 consecutive rows = one MD row), mm0 + GELU, mm2 + bias
    ln(a.X, a.XB, post[0], post[1]);
    mmul(mm0, a.XB, a.U, a.STm, m);
    elem(a.U, null, mm0b.o, 1, MD, m);
    mmul(mm2, a.U, a.OUT, a.STm, m);
    elem(a.OUT, null, mm2b.o, 2, P, m);
    a.progs = progs;
    act = a;
  }

  const info = { backend: 'webgpu', weightBytes, loadMs: performance.now() - t0, config: cfg, limits: imageLimits(cfg, { minTokens, maxTokens }), matmul: `Q8_0 weights x f32 activations, ${mm.bm}x${mm.bn}x${mm.bk} tiles` };
  return {
    cfg, info,
    grid: (width, height, o = {}) => {
      const r = smartResize(width, height, cfg, { minTokens, maxTokens: o.maxTokens ?? maxTokens }), a = cfg.patch * cfg.merge;
      return { nx: r.width / a, ny: r.height / a };
    },
    async encode(img, { onProgress: prog = () => {}, maxTokens: mt } = {}) {
      const tA = performance.now();
      const pre = preprocess(img, cfg, { minTokens, maxTokens: mt ?? maxTokens }), n = pre.nPatches;
      if (!act || act.n !== n) build(n);
      const pe = positionEmbeddings(posTable, cfg, pre);
      for (let t = 0; t < n; t++) for (let e = 0; e < D; e++) pe[t * D + e] += patchBias[e];
      queue.writeBuffer(act.ADD0, 0, pe);
      queue.writeBuffer(act.U, 0, pre.patches);
      queue.writeBuffer(act.ROPE, 0, visionRope(pre, cfg));
      const tB = performance.now();
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      for (const x of act.progs) { pass.setPipeline(x.p); pass.setBindGroup(0, x.bg); pass.dispatchWorkgroups(...x.size); }
      pass.end();
      enc.copyBufferToBuffer(act.OUT, 0, act.RB, 0, pre.nTokens * P * 4);
      queue.submit([enc.finish()]);
      await act.RB.mapAsync(GPUMapMode.READ);
      const embeddings = new Float32Array(act.RB.getMappedRange()).slice(0, pre.nTokens * P);
      act.RB.unmap();
      prog({ phase: 'encode', done: 1, total: 1 });
      return { embeddings, nx: pre.nx, ny: pre.ny, nTokens: pre.nTokens, width: pre.width, height: pre.height, prepMs: tB - tA, ms: performance.now() - tA };
    },
    destroy() { if (act) for (const b of act.bufs) b.destroy(); for (const m of mats) m.buf?.destroy(); VEC.destroy(); },
  };
}
