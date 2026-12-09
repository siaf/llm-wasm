// Qwen3.5 / Qwen3-VL vision input (mmproj GGUF, clip arch, projector qwen3vl_merger): image preprocessing,
// patch / position layout and the helpers shared by the wasm and WebGPU vision encoders and the JS reference.
// Mirrors llama.cpp tools/mtmd (b13041): mtmd-image.cpp (smart resize, Pillow bicubic), models/qwen3vl.cpp
// (patch embedding = two Conv2D of the Conv3D temporal kernel, learned position embeddings interpolated
// bilinearly with align-corners, 2x2 spatial merge order, 2D rope), mtmd-subcontext.cpp (positions).
// Loaded with a dynamic import() only when an image is used.

/** Vision hyper-parameters from an mmproj GGUF header (metadata Map). */
/** rows x cols f32 matrix from an sr x sc one, zero padded (see cfg.ffnSrc) */
export function padMatrix(x, sr, sc, rows, cols) {
  if (sr === rows && sc === cols) return x;
  const o = new Float32Array(rows * cols);
  for (let r = 0; r < sr; r++) o.set(x.subarray(r * sc, (r + 1) * sc), r * cols);
  return o;
}

export function visionConfig(md) {
  const g = (k) => md.get(`clip.vision.${k}`);
  const arch = md.get('general.architecture'), proj = md.get('clip.projector_type');
  if (arch !== 'clip' || !md.get('clip.has_vision_encoder')) throw new Error('not a vision projector (mmproj) GGUF');
  if (proj !== 'qwen3vl_merger') throw new Error(`unsupported vision projector ${proj} (this engine runs qwen3vl_merger: Qwen3-VL / Qwen3.5)`);
  const deepstack = Array.from(g('is_deepstack_layers') ?? []).some(Boolean);
  if (deepstack) throw new Error('vision projectors with deepstack layers are not supported yet');
  const cfg = {
    projector: proj, imageSize: g('image_size'), patch: g('patch_size'), dim: g('embedding_length'), ffn: g('feed_forward_length'),
    layers: g('block_count'), heads: g('attention.head_count'), eps: g('attention.layer_norm_epsilon') ?? 1e-6,
    mean: Array.from(g('image_mean') ?? [0.5, 0.5, 0.5]), std: Array.from(g('image_std') ?? [0.5, 0.5, 0.5]),
    merge: g('spatial_merge_size') ?? 2, projDim: g('projection_dim'), gelu: !!md.get('clip.use_gelu'),
    minPixels: g('image_min_pixels'), maxPixels: g('image_max_pixels'),
  };
  if (cfg.merge !== 2) throw new Error(`spatial_merge_size ${cfg.merge} is not supported (2)`);
  cfg.headDim = cfg.dim / cfg.heads;
  // FFN width padded to a multiple of 32 (Q8_0 blocks; e.g. Qwen4's 4304): zero rows of ffn_up / its bias and zero
  // columns of ffn_down add nothing (GELU(0) = 0)
  cfg.ffnSrc = cfg.ffn;
  cfg.ffn = Math.ceil(cfg.ffn / 32) * 32;
  cfg.mergedDim = cfg.dim * cfg.merge * cfg.merge;
  return cfg;
}

/**
 * Pixel budget of an image (llama.cpp hparams for qwen3vl): 8..4096 tokens, the max capped to 46x46 = 2116
 * tokens by default; GGUF image_min/max_pixels and the caller's minTokens / maxTokens take precedence.
 */
export function imageLimits(cfg, { minTokens, maxTokens } = {}) {
  const area = cfg.patch * cfg.patch * cfg.merge * cfg.merge;
  let min = (minTokens > 0 ? minTokens : 8) * area, max = (maxTokens > 0 ? maxTokens : 4096) * area;
  if (!(minTokens > 0) && cfg.minPixels) min = cfg.minPixels;
  if (!(maxTokens > 0) && cfg.maxPixels) max = cfg.maxPixels;
  if (!(maxTokens > 0) && max > 2116 * area) max = 2116 * area;
  return { minPixels: Math.min(min, max), maxPixels: max };
}

const f = Math.fround;
// round half to even (std::nearbyint), on an f32 value
const rint = (x) => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r; };

/** Resized image size (llama.cpp calc_size_preserved_ratio, Qwen smart_resize; f32 arithmetic as in C++). */
export function smartResize(width, height, cfg, opts = {}) {
  const { minPixels, maxPixels } = imageLimits(cfg, opts), a = cfg.patch * cfg.merge;
  const round = (x) => rint(f(f(x) / a)) * a, ceil = (x) => Math.ceil(f(f(x) / a)) * a, floor = (x) => Math.floor(f(f(x) / a)) * a;
  let w = Math.max(a, round(width)), h = Math.max(a, round(height));
  if (h * w > maxPixels) {
    const beta = f(Math.sqrt(f(f(f(height) * width) / maxPixels)));
    h = Math.max(a, floor(f(height / beta)));
    w = Math.max(a, floor(f(width / beta)));
  } else if (h * w < minPixels) {
    const beta = f(Math.sqrt(f(f(minPixels) / f(f(height) * width))));
    h = ceil(f(height * beta));
    w = ceil(f(width * beta));
  }
  return { width: w, height: h };
}

// Pillow-compatible separable bicubic resampling (a = -0.5), fixed point with 22 fractional bits, exactly as
// llama.cpp img_tool::resize_pillow (itself a port of Pillow's Resample.c): horizontal pass, then vertical.
function weights(inSize, outSize) {
  const scale = inSize / outSize, fs = Math.max(1, scale), support = 2 * fs, ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2), w = new Int32Array(outSize * ksize), pre = new Float64Array(ksize);
  const filter = (x) => {
    x = Math.abs(x);
    if (x < 1) return (1.5 * x - 2.5) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * -0.5;
    return 0;
  };
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale, ss = 1 / fs;
    const xmin = Math.max(0, Math.trunc(center - support + 0.5));
    const xmax = Math.min(inSize, Math.trunc(center + support + 0.5)) - xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) { pre[x] = filter((x + xmin - center + 0.5) * ss); ww += pre[x]; }
    for (let x = 0; x < ksize; x++) {
      const v = x < xmax ? (ww !== 0 ? pre[x] / ww : pre[x]) : 0;
      w[xx * ksize + x] = Math.trunc(v * 4194304 + (v < 0 ? -0.5 : 0.5));
    }
    bounds[2 * xx] = xmin;
    bounds[2 * xx + 1] = xmax;
  }
  return { bounds, w, ksize };
}
const clip8 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);

/** RGB u8 image (w x h) -> RGB u8 (tw x th), Pillow bicubic. */
export function resizeBicubic(src, w, h, tw, th) {
  let cur = src, cw = w;
  if (tw !== w) {
    const { bounds, w: k, ksize } = weights(w, tw), out = new Uint8Array(tw * h * 3);
    for (let y = 0; y < h; y++) {
      for (let xx = 0; xx < tw; xx++) {
        const xmin = bounds[2 * xx], n = bounds[2 * xx + 1];
        let s0 = 2097152, s1 = 2097152, s2 = 2097152, p = (y * w + xmin) * 3;
        for (let x = 0; x < n; x++, p += 3) { const kk = k[xx * ksize + x]; s0 += cur[p] * kk; s1 += cur[p + 1] * kk; s2 += cur[p + 2] * kk; }
        const o = (y * tw + xx) * 3;
        out[o] = clip8(s0 >> 22); out[o + 1] = clip8(s1 >> 22); out[o + 2] = clip8(s2 >> 22);
      }
    }
    cur = out;
    cw = tw;
  }
  if (th !== h) {
    const { bounds, w: k, ksize } = weights(h, th), row = cw * 3, out = new Uint8Array(row * th), acc = new Float64Array(row);
    for (let yy = 0; yy < th; yy++) {
      const ymin = bounds[2 * yy], n = bounds[2 * yy + 1];
      acc.fill(2097152);
      for (let y = 0; y < n; y++) {
        const kk = k[yy * ksize + y], o = (ymin + y) * row;
        for (let i = 0; i < row; i++) acc[i] += cur[o + i] * kk;
      }
      for (let i = 0; i < row; i++) out[yy * row + i] = clip8(acc[i] >> 22);
    }
    cur = out;
  }
  return cur === src ? src.slice() : cur;
}

/**
 * Image {width, height, data: RGB u8} -> the encoder input: resized size, patch grid gw x gh, token grid
 * nx x ny (= gw/2 x gh/2), patches [N][3*p*p] f32 (normalized, (c, ky, kx) order) in merge order (the 4
 * patches of a 2x2 block are consecutive, blocks in raster order), pos [N][2] (y, x) of each patch.
 */
export function preprocess(img, cfg, opts = {}) {
  const { width, height } = smartResize(img.width, img.height, cfg, opts);
  const rgb = width === img.width && height === img.height ? img.data : resizeBicubic(img.data, img.width, img.height, width, height);
  const P = cfg.patch, gw = width / P, gh = height / P, n = gw * gh, pd = 3 * P * P;
  const norm = [0, 1, 2].map((c) => { const t = new Float32Array(256); for (let u = 0; u < 256; u++) t[u] = f(f(f(u / 255) - cfg.mean[c]) / cfg.std[c]); return t; });
  const patches = new Float32Array(n * pd), pos = new Int32Array(n * 2);
  let k = 0;
  for (let ty = 0; ty < gh / 2; ty++) for (let tx = 0; tx < gw / 2; tx++) for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++, k++) {
    const y = 2 * ty + dy, x = 2 * tx + dx, o = k * pd;
    pos[2 * k] = y; pos[2 * k + 1] = x;
    for (let c = 0; c < 3; c++) for (let ky = 0; ky < P; ky++) for (let kx = 0; kx < P; kx++) {
      patches[o + c * P * P + ky * P + kx] = norm[c][rgb[((y * P + ky) * width + x * P + kx) * 3 + c]];
    }
  }
  return { width, height, gw, gh, nx: gw / 2, ny: gh / 2, nPatches: n, nTokens: n / 4, patches, pos };
}

/**
 * Learned position embeddings (table [side*side][dim] f32, raster rows) for a gw x gh patch grid, in merge
 * order: bilinear with align-corners when the grid differs from side x side (ggml_interpolate, f32).
 */
export function positionEmbeddings(table, cfg, pre) {
  const D = cfg.dim, side = Math.round(Math.sqrt(table.length / D)), { gw, gh, pos, nPatches: n } = pre;
  const out = new Float32Array(n * D);
  const same = gw === side && gh === side;
  const sf0 = gw > 1 ? f((gw - 1) / (side - 1)) : f(gw / side), sf1 = gh > 1 ? f((gh - 1) / (side - 1)) : f(gh / side);
  for (let k = 0; k < n; k++) {
    const y = pos[2 * k], x = pos[2 * k + 1], o = k * D;
    if (same) { out.set(table.subarray((y * side + x) * D, (y * side + x + 1) * D), o); continue; }
    const sy = f(y / sf1), sx = f(x / sf0);
    const y0 = Math.min(Math.floor(sy), side - 1), y1 = Math.min(y0 + 1, side - 1), x0 = Math.min(Math.floor(sx), side - 1), x1 = Math.min(x0 + 1, side - 1);
    const dy = Math.min(1, Math.max(0, f(sy - y0))), dx = Math.min(1, Math.max(0, f(sx - x0)));
    const a = (y0 * side + x0) * D, b = (y0 * side + x1) * D, c = (y1 * side + x0) * D, d = (y1 * side + x1) * D, ex = f(1 - dx), ey = f(1 - dy);
    for (let e = 0; e < D; e++) {
      out[o + e] = f(f(f(f(f(table[a + e] * ex) * ey) + f(f(table[b + e] * dx) * ey)) + f(f(table[c + e] * ex) * dy)) + f(f(table[d + e] * dx) * dy));
    }
  }
  return out;
}

/**
 * 2D rope of the ViT (ggml rope_multi, GGML_ROPE_TYPE_VISION, sections [hd/4 x 4], base 10000): per patch
 * [cos | sin] of hd/2 pairs (i, i + hd/2); pair i < hd/4 rotates by y * base^(-i/(hd/4)), the others by x.
 */
export function visionRope(pre, cfg) {
  const hd = cfg.headDim, half = hd / 2, q = hd / 4, n = pre.nPatches, out = new Float32Array(n * hd);
  const scale = f(Math.pow(10000, -2 / half));
  for (let k = 0; k < n; k++) {
    let th = 0;
    for (let i = 0; i < half; i++) {
      if (i % q === 0) th = f(pre.pos[2 * k + (i < q ? 0 : 1)]);
      out[k * hd + i] = Math.cos(th);
      out[k * hd + half + i] = Math.sin(th);
      th = f(th * scale);
    }
  }
  return out;
}

/** Browser: decode an image (Blob/File, ImageBitmap, HTMLImageElement, ...) to {width, height, data: RGB u8}. */
export async function decodeImage(source, { maxSide = 4096 } = {}) {
  const bmp = source instanceof Blob ? await createImageBitmap(source, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }) : source;
  let { width, height } = bmp;
  const s = Math.min(1, maxSide / Math.max(width, height));
  width = Math.max(1, Math.round(width * s)); height = Math.max(1, Math.round(height * s));
  const cv = new OffscreenCanvas(width, height), ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, width, height);
  if (source instanceof Blob) bmp.close?.();
  const rgba = ctx.getImageData(0, 0, width, height).data, data = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { data[j] = rgba[i]; data[j + 1] = rgba[i + 1]; data[j + 2] = rgba[i + 2]; }
  return { width, height, data };
}

// ---- mmproj weights: F16 / BF16 / F32 matrices are quantized to Q8_0 at load (both encoders' matmuls take Q8_0)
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
 * 64-bit content hash of an image's size and pixels (two independent FNV-1a-style lanes): the identity of an image for
 * the embedding cache and prefix reuse. 64 bits, as a page could otherwise craft a screenshot whose 32-bit hash
 * collides with an earlier one (the model would then see the earlier image).
 */
export function imageHash(img) {
  let h = (0x811c9dc5 ^ img.width ^ (img.height << 16)) >>> 0, g = (0x6a09e667 ^ img.height ^ (img.width << 16)) >>> 0;
  const d = img.data;
  for (let i = 0; i < d.length; i++) { h = Math.imul(h ^ d[i], 0x01000193); g = Math.imul((g ^ d[i]) + i, 0x5bd1e995); g ^= g >>> 15; }
  return (h >>> 0).toString(16).padStart(8, '0') + (g >>> 0).toString(16).padStart(8, '0');
}

/** A region {x, y, width, height} (pixels, clamped to the image) of an RGB image. */
export function cropImage(img, { x = 0, y = 0, width, height }) {
  const x0 = Math.max(0, Math.min(img.width - 1, Math.floor(x))), y0 = Math.max(0, Math.min(img.height - 1, Math.floor(y)));
  const w = Math.max(1, Math.min(img.width - x0, Math.floor(width ?? img.width))), h = Math.max(1, Math.min(img.height - y0, Math.floor(height ?? img.height)));
  const data = new Uint8Array(w * h * 3);
  for (let r = 0; r < h; r++) data.set(img.data.subarray(((y0 + r) * img.width + x0) * 3, ((y0 + r) * img.width + x0 + w) * 3), r * w * 3);
  return { width: w, height: h, data };
}

/**
 * Images in prompts (engine.js, once a projector is loaded). The chat template renders an image as
 * <|vision_start|><|image_pad|><|vision_end|>; expand() replaces each <|image_pad|> with the image's nx*ny tokens
 * as negative ids -1 - (key * IMG_STRIDE + i) (key: per-engine id of the image's pixels, so prefix reuse and
 * recurrent-state checkpoints treat an image as part of the prompt); backends write row i of the image's
 * embeddings into the residual stream for such ids (row()). M-RoPE (llama.cpp mtmd, Qwen3-VL): image token i
 * sits at (t, h, w) = (p0, p0 + i / nx, p0 + i % nx), the text after it continues at p0 + max(nx, ny); the rope
 * table is indexed by KV slot, so prepare() rewrites its rows from the first changed slot on (writeRope).
 */
export const IMG_STRIDE = 8192;
export class ImageContext {
  // cacheImages: embeddings of the most recently used images kept (an unchanged screenshot isn't encoded again)
  constructor(encoder, { padId, config, cacheImages = 8 }) {
    Object.assign(this, { encoder, padId, config, cacheImages });
    this.images = new Map(); this.byKey = []; this.decoded = new WeakMap(); this.hashes = new WeakMap(); this.spans = []; this.clock = 0;
  }
  imageOf(id) { return this.byKey[Math.floor((-1 - id) / IMG_STRIDE)]; }
  row(id) {
    const im = this.imageOf(id), i = (-1 - id) % IMG_STRIDE, D = this.config.dim;
    if (!im?.emb) throw new Error('image embeddings missing');
    return im.emb.subarray(i * D, (i + 1) * D);
  }
  async rgb(x) {
    if (x?.data && x.width && x.height) return x;
    if (!this.decoded.has(x)) this.decoded.set(x, await decodeImage(x));
    return this.decoded.get(x);
  }
  /**
   * tokens with <|image_pad|> -> tokens with the images' placeholder ids (items: the prompt's image items, in order; an
   * item may be { src, crop: {x, y, width, height}, maxTokens }: encode only that region / at most that many tokens)
   */
  async expand(tokens, items) {
    const list = [];
    for (const x of items) {
      const wrap = x && typeof x === 'object' && 'src' in x && (x.crop || x.maxTokens) ? x : null, mt = wrap?.maxTokens;
      let img = await this.rgb(wrap ? wrap.src : x);
      if (wrap?.crop) img = cropImage(img, wrap.crop);
      if (!this.hashes.has(img)) this.hashes.set(img, imageHash(img));
      const h = `${this.hashes.get(img)}:${img.width}x${img.height}:${mt ?? ''}`;
      let e = this.images.get(h);
      if (!e) {
        const { nx, ny } = this.encoder.grid(img.width, img.height, mt ? { maxTokens: mt } : undefined);
        e = { key: this.byKey.length, nx, ny, n: nx * ny, emb: null, used: 0, maxTokens: mt };
        this.images.set(h, e);
        this.byKey.push(e);
      }
      e.img = img;
      list.push(e);
    }
    const out = [];
    let k = 0;
    for (const id of tokens) {
      if (id !== this.padId) { out.push(id); continue; }
      const e = list[k++];
      if (!e) throw new Error('more <|image_pad|> tokens than images');
      for (let i = 0; i < e.n; i++) out.push(-1 - (e.key * IMG_STRIDE + i));
    }
    if (k !== list.length) throw new Error(`${list.length} images but ${k} <|image_pad|> tokens in the prompt`);
    return out;
  }
  spansOf(tokens) {
    const sp = [];
    for (let j = 0; j < tokens.length; j++) {
      if (tokens[j] >= 0 || (-1 - tokens[j]) % IMG_STRIDE) continue;
      const e = this.imageOf(tokens[j]);
      sp.push({ s0: j, n: e.n, nx: e.nx, ny: e.ny });
    }
    return sp;
  }
  /** rope rows of slots [from, to): (t, h, w) per slot -> [cos | sin] per rotary pair (interleaved M-RoPE sections, ggml IMROPE) */
  ropeRows(spans, from, to) {
    const cfg = this.config, rd = cfg.ropeDims ?? cfg.headDim, half = rd / 2, sec = cfg.ropeSections ?? [half, 0, 0, 0];
    const tot = sec[0] + sec[1] + sec[2] + sec[3];
    const comp = Array.from({ length: half }, (_, k) => {
      const c = k % tot;
      return c % 3 === 1 && c < 3 * sec[1] ? 1 : c % 3 === 2 && c < 3 * sec[2] ? 2 : c % 3 === 0 && c < 3 * sec[0] ? 0 : 3;
    });
    const freq = Float64Array.from({ length: half }, (_, i) => Math.pow(cfg.ropeTheta, (-2 * i) / rd));
    const rows = new Float32Array((to - from) * rd), p4 = [0, 0, 0, 0];
    let pos = 0, si = 0, j = 0;
    const put = (slot) => {
      if (slot < from) return;
      const o = (slot - from) * rd;
      for (let k = 0; k < half; k++) { const a = p4[comp[k]] * freq[k]; rows[o + k] = Math.cos(a); rows[o + half + k] = Math.sin(a); }
    };
    while (j < to) {
      const sp = spans[si];
      if (sp && sp.s0 === j) {
        for (let i = 0; i < sp.n && j < to; i++, j++) { p4[0] = pos; p4[1] = pos + Math.floor(i / sp.nx); p4[2] = pos + (i % sp.nx); p4[3] = 0; put(j); }
        pos += Math.max(sp.nx, sp.ny);
        si++;
      } else { p4[0] = p4[1] = p4[2] = pos; p4[3] = 0; put(j); pos++; j++; }
    }
    return rows;
  }
  /** before a prefill from slot p: encode the images not cached (events), rewrite the rope rows if the layout from p on changed */
  async* prepare(tokens, p, { stats, onImage, writeRope, ctx }) {
    const need = new Set();
    for (let j = p; j < tokens.length; j++) if (tokens[j] < 0) need.add(this.imageOf(tokens[j]));
    for (const e of need) e.used = ++this.clock;
    let idx = 0;
    for (const e of need) {
      idx++;
      if (!e.emb) {
        yield { type: 'image', status: 'encoding', index: idx, count: need.size, tokens: e.n };
        const r = await this.encoder.encode(e.img, { onProgress: (pr) => onImage?.({ index: idx, count: need.size, ...pr }), ...(e.maxTokens ? { maxTokens: e.maxTokens } : {}) });
        e.emb = r.embeddings;
        stats.imageEncodeMs += r.ms;
        yield { type: 'image', status: 'encoded', index: idx, count: need.size, tokens: e.n, ms: r.ms, width: r.width, height: r.height, nx: r.nx, ny: r.ny };
      }
      if (stats.imageTokens != null) stats.imageTokens += e.n;
    }
    // embeddings of the cacheImages most recently used images are kept
    for (const e of this.byKey.filter((x) => x.emb).sort((a, b) => b.used - a.used).slice(this.cacheImages)) if (!need.has(e)) e.emb = null;
    const sp = this.spansOf(tokens), key = (s) => JSON.stringify(s.filter((x) => x.s0 + x.n > p));
    if (key(sp) !== key(this.spans)) writeRope(p, this.ropeRows(sp, p, ctx));
    this.spans = sp;
  }
}
