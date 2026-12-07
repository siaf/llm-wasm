// Vision encoder on the wasm runtime (src/wat/vision.wat): loads an mmproj GGUF into the LLM's wasm memory
// (matrices as Q8_0x8 for the LLM module's int8 matmul: F16 / BF16 / F32 tensors are quantized to Q8_0 at
// load - llama.cpp's quantize_row_q8_0 - and Q8_0 tensors are repacked as they are), links vision.wasm into
// the worker pool and encodes images: JS preprocessing (src/js/vision.js) -> vit_embed / vit_layer x L /
// vit_merge on all workers -> [nTokens][projDim] embeddings for the LLM.
import { visionConfig, preprocess, positionEmbeddings, visionRope, imageLimits, smartResize } from './vision.js';
import { VARIANTS } from './features.js';
import { GGML_TYPE, f16ArrayToF32 } from './gguf.js';
import { KIND, matBytes, parseBuildName } from './quants.js';
import { loadWasmBytes } from './loader.js';

const F32 = new Float32Array(1), U32 = new Uint32Array(F32.buffer);
// f32 -> f16 bits, round to nearest even (incl. subnormals)
function f16bits(v) {
  F32[0] = v;
  const u = U32[0], sign = (u >>> 16) & 0x8000, x = Math.abs(F32[0]);
  if (x >= 65520) return sign | 0x7c00;
  if (x < 2 ** -14) { const y = x * 2 ** 24, r = Math.round(y); return sign | (y % 1 === 0.5 && r % 2 ? r - 1 : r); }
  const e = ((u >>> 23) & 0xff) - 112, m = u & 0x7fffff, rest = m & 0x1fff;
  let h = (e << 10) | (m >>> 13);
  if (rest > 0x1000 || (rest === 0x1000 && (h & 1))) h++;
  return sign | h;
}

/** f32 rows -> GGUF Q8_0 blocks (34 bytes: f16 d + 32 int8), as ggml quantize_row_q8_0_ref. */
export function quantizeQ8_0(x, out) {
  const f = Math.fround, nb = x.length / 32, dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let b = 0; b < nb; b++) {
    let amax = 0;
    for (let j = 0; j < 32; j++) amax = Math.max(amax, Math.abs(x[b * 32 + j]));
    const d = f(amax / 127), id = d ? f(1 / d) : 0, o = b * 34;
    dv.setUint16(o, f16bits(d), true);
    for (let j = 0; j < 32; j++) { const v = f(x[b * 32 + j] * id); out[o + 2 + j] = (v < 0 ? -Math.round(-v) : Math.round(v)) & 255; }
  }
}

/**
 * @param rt  wasm runtime (src/js/runtime.js) of a loaded LLM (its memory gets the vision weights + activations)
 * @param src mmproj source ({size, readInto}, src/js/model.js openSource), header: its parsed GGUF header
 */
export async function createWasmVision(rt, src, header, { threads, chunk = 1, onProgress = () => {}, signal, minTokens, maxTokens } = {}) {
  const cfg = visionConfig(header.metadata);
  const { tier } = parseBuildName(rt.buildName);
  if (tier === 'scalar') throw new Error('image input needs WebAssembly SIMD (this browser runs the scalar build)');
  const t0 = performance.now();
  const name = `vision${tier === 'relaxed' ? '' : '-simd'}${rt.shared ? '' : '-st'}`;
  await rt.link('vision', await WebAssembly.compile(await loadWasmBytes(name)));
  const nt = Math.min(threads ?? rt.pool?.threads ?? 1, rt.pool?.size ?? 1);
  const run = (fn, args) => rt.run(fn, args, nt, 'vision');
  const a = rt.arena, D = cfg.dim, F = cfg.ffn, MD = cfg.mergedDim, P = cfg.projDim, PD = 3 * cfg.patch * cfg.patch, L = cfg.layers;
  const mem = () => rt.memory.buffer;
  const tensor = (n) => { const t = header.tensorMap.get(n); if (!t) throw new Error(`mmproj: missing tensor ${n}`); return t; };

  // ---- weights: Q8_0x8 matrices, f32 vectors
  const vd = a.alloc(192 + 64 * L, 64);
  const mats = [], vecs = [];
  const mat = (names, rows, cols) => {
    const b = matBytes(KIND.Q8_0, rows, cols), m = { names, rows, cols, q: a.alloc(b.q, 64), s: a.alloc(b.s, 64) };
    mats.push(m);
    return m;
  };
  const vec = (n, len) => { const v = { n, len, p: a.alloc(len * 4, 64) }; vecs.push(v); return v; };
  const patch = mat(['v.patch_embd.weight', 'v.patch_embd.weight.1'], D, PD);
  const post = [vec('v.post_ln.weight', D), vec('v.post_ln.bias', D)];
  const mm0 = mat(['mm.0.weight'], MD, MD), mm0b = vec('mm.0.bias', MD), mm2 = mat(['mm.2.weight'], P, MD), mm2b = vec('mm.2.bias', P);
  const layers = Array.from({ length: L }, (_, l) => {
    const b = `v.blk.${l}.`;
    return {
      ln1w: vec(b + 'ln1.weight', D), ln1b: vec(b + 'ln1.bias', D), qkv: mat([b + 'attn_qkv.weight'], 3 * D, D), qkvb: vec(b + 'attn_qkv.bias', 3 * D),
      o: mat([b + 'attn_out.weight'], D, D), ob: vec(b + 'attn_out.bias', D), ln2w: vec(b + 'ln2.weight', D), ln2b: vec(b + 'ln2.bias', D),
      up: mat([b + 'ffn_up.weight'], F, D), upb: vec(b + 'ffn_up.bias', F), down: mat([b + 'ffn_down.weight'], D, F), downb: vec(b + 'ffn_down.bias', D),
    };
  });
  const weightBytes = a.mark() - vd;
  // JS side: patch bias + position embeddings (interpolated per image)
  const readF32 = async (n) => {
    const t = tensor(n), buf = new Uint8Array(t.nbytes);
    await src.readInto(t.offset, buf);
    if (t.type === GGML_TYPE.F32) return new Float32Array(buf.buffer, 0, t.nelements);
    if (t.type === GGML_TYPE.F16) return f16ArrayToF32(buf);
    if (t.type === GGML_TYPE.BF16) { const o = new Float32Array(t.nelements), w = new Uint32Array(o.buffer); for (let i = 0; i < o.length; i++) w[i] = (buf[2 * i] | (buf[2 * i + 1] << 8)) << 16; return o; }
    throw new Error(`mmproj: ${n} is ${t.typeName}, expected F32/F16/BF16`);
  };
  const patchBias = await readF32('v.patch_embd.bias'), posTable = await readF32('v.position_embd.weight');

  // ---- load: vectors copied, matrices quantized / repacked through a staging area (freed afterwards)
  const mark = a.mark();
  const stage = a.alloc(Math.max(...mats.map((m) => (m.rows * m.cols / 32) * 34)), 64);
  const total = mats.reduce((s, m) => s + m.rows * m.cols, 0);
  let done = 0;
  for (const v of vecs) new Float32Array(mem(), v.p, v.len).set(await readF32(v.n));
  for (const m of mats) {
    signal?.throwIfAborted();
    const st = new Uint8Array(mem(), stage, (m.rows * m.cols / 32) * 34);
    const ts = m.names.map(tensor);
    for (const t of ts) if (t.nelements !== m.rows * m.cols) throw new Error(`mmproj: ${t.name} has ${t.nelements} values, expected ${m.rows}x${m.cols}`);
    if (ts.length === 1 && ts[0].type === GGML_TYPE.Q8_0) await src.readInto(ts[0].offset, st);
    else {
      let x = null;
      for (const t of ts) { const y = await readF32(t.name); if (x) for (let i = 0; i < x.length; i++) x[i] += y[i]; else x = y.slice(); }
      quantizeQ8_0(x, new Uint8Array(mem(), stage, st.length)); // (re-view: readF32 may have awaited)
    }
    await rt.run('repack_q8_0', [stage, m.rows, m.cols, m.q, m.s, '$tid', '$n']);
    done += m.rows * m.cols;
    onProgress({ phase: 'vision-load', loaded: done, total });
  }
  a.reset(mark);

  // ---- descriptor (static part)
  const di = () => new Int32Array(mem(), vd, 48 + 16 * L), df = () => new Float32Array(mem(), vd, 8);
  {
    const d = di();
    d.set([0, D, F, cfg.heads, cfg.headDim, 0, VARIANTS[rt.variant], MD, P, PD], 0);
    d.set([patch.q, patch.s, post[0].p, post[1].p, mm0.q, mm0.s, mm0b.p, mm2.q, mm2.s, mm2b.p], 25);
    layers.forEach((Ly, l) => d.set([Ly.ln1w.p, Ly.ln1b.p, Ly.qkv.q, Ly.qkv.s, Ly.qkvb.p, Ly.o.q, Ly.o.s, Ly.ob.p,
      Ly.ln2w.p, Ly.ln2b.p, Ly.up.q, Ly.up.s, Ly.upb.p, Ly.down.q, Ly.down.s, Ly.downb.p], 48 + 16 * l));
    df()[5] = cfg.eps;
  }

  // ---- activations, sized for the largest image so far (the last allocation of the arena: regrown in place)
  let act = null;
  function ensure(n) {
    if (act && act.n >= n) return act;
    if (act && a.mark() === act.end) a.reset(act.start);
    const n8 = (n + 7) & ~7, start = a.mark(), f32 = (k) => a.alloc(k * 4, 64);
    const r = { n, start };
    r.X = f32(n * D); r.XB = f32(n * D); r.XQ = a.alloc(n * 4 * Math.max(F, PD, D), 64); r.XS = a.alloc(n * Math.max(F, PD, D) / 8, 64);
    r.QKV = f32(n * 3 * D); r.ATT = f32(n * D); r.U = f32(n * Math.max(F, 2 * D)); r.KT = f32(n8 * D); r.ROPE = f32(n * cfg.headDim);
    r.tstride = Math.ceil((4 * n8 * 4) / 256) * 256;
    r.tbase = a.alloc(r.tstride * (rt.pool?.size ?? 1), 256);
    r.ADD0 = r.U; r.PATCH = r.U + n * D * 4; // U is free during vit_embed (PD <= D assumed below)
    r.H1 = r.QKV; r.OUT = r.ATT;              // free during vit_merge
    r.end = a.mark();
    if (PD > D) throw new Error(`patch input ${PD} > dim ${D}`);
    return (act = r);
  }

  const limits = imageLimits(cfg, { minTokens, maxTokens });
  const info = { backend: 'wasm', module: name, threads: nt, weightBytes, loadMs: performance.now() - t0, config: cfg, limits };
  return {
    cfg, info,
    /** Number of image tokens (nx x ny merged patches) of an image of this size. */
    grid: (width, height) => {
      const r = smartResize(width, height, cfg, { minTokens, maxTokens }), a = cfg.patch * cfg.merge;
      return { nx: r.width / a, ny: r.height / a };
    },
    /** img {width, height, data: RGB u8} -> { embeddings [nTokens][projDim] f32, nx, ny, width, height, ms } */
    async encode(img, { onProgress: prog = () => {}, onLayer } = {}) {
      const tA = performance.now();
      const pre = preprocess(img, cfg, { minTokens, maxTokens }), n = pre.nPatches;
      const r = ensure(n);
      const pe = positionEmbeddings(posTable, cfg, pre);
      for (let t = 0; t < n; t++) for (let e = 0; e < D; e++) pe[t * D + e] += patchBias[e];
      new Float32Array(mem(), r.ADD0, n * D).set(pe);
      new Float32Array(mem(), r.PATCH, n * PD).set(pre.patches);
      new Float32Array(mem(), r.ROPE, n * cfg.headDim).set(visionRope(pre, cfg));
      const d = di();
      d[0] = n;
      d.set([r.X, r.XB, r.XQ, r.XS, r.QKV, r.ATT, r.U, r.KT, r.ROPE, r.ADD0, r.PATCH, r.tbase, r.tstride, r.OUT, r.H1], 10);
      const tB = performance.now();
      await run('vit_embed', [vd, '$tid', '$n', rt.ctl, chunk]);
      for (let l = 0; l < L; l++) {
        await run('vit_layer', [vd, l, '$tid', '$n', rt.ctl, chunk]);
        onLayer?.(l, new Float32Array(mem(), r.X, n * D));
        prog({ phase: 'encode', done: l + 1, total: L + 1 });
      }
      await run('vit_merge', [vd, '$tid', '$n', rt.ctl, chunk]);
      prog({ phase: 'encode', done: L + 1, total: L + 1 });
      const embeddings = new Float32Array(mem(), r.OUT, pre.nTokens * P).slice();
      return { embeddings, nx: pre.nx, ny: pre.ny, nTokens: pre.nTokens, width: pre.width, height: pre.height, prepMs: tB - tA, ms: performance.now() - tA };
    },
  };
}
