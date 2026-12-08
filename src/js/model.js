// Qwen3 model loader (Q8_0, Q4_0/Q4_1, Q4_K, Q6_K weights, per tensor): memory plan, streaming
// tensor reads + repack into wasm memory, and the model descriptor the WAT forward pass reads
// (layout documented in src/wat/llm.wat). The GGUF file is never held in one JS ArrayBuffer: the
// tensor data is read in ~32 MB slabs (Blob.slice in browsers, fs reads in Node), SLOTS of them in
// flight, into a staging area inside wasm memory (the not-yet-used KV cache), and repacked there by
// the workers (repack_q8_0 / repack_q4_k / ...) while the next slabs are being read.
import { parseGGUFHeader, NeedMoreDataError, modelConfig, inprojParts, ARCHS, GGML_TYPE, GGML_TYPES, splitName, mergeSplitHeaders, f16ToF32 } from './gguf.js';
import { isNode, VARIANTS } from './features.js';
import { KIND, KINDS, kindOfType, matBytes, rowOffsets, ggufRowBytes, SUPPORTED_TYPES, guessTypes } from './quants.js';

const MiB = 1 << 20;
export const HEADER_PREFIX = 8 * MiB;
const SLOTS = 4; // staging slabs in flight (4 concurrent Blob reads: 1.0 s -> 0.3 s for 610 MiB)
const stageBytes = (kvTotal) => (kvTotal >= SLOTS * 32 * MiB ? 32 * MiB : 16 * MiB); // per slab
const pad8 = (n) => (n + 7) & ~7;
/** Matrix kinds understood by the WAT matrix records (src/wat/llm.wat, $mv / $mm). */
export { KIND };

// ---------------------------------------------------------------- model sources
/**
 * Wrap a model (Node file path, Blob/File, ArrayBuffer/Uint8Array) as { size, readInto(offset, u8), close }.
 * Split GGUFs (llama-gguf-split, `name-00001-of-0000N.gguf`): pass an array of the parts (paths / Files, in order),
 * or (Node) the path of any part - the others are opened from the same directory. The parts are read as one
 * virtual file (part i at offset sum(size of parts < i)); readHeader merges their headers onto those offsets.
 */
export async function openSource(model) {
  if (Array.isArray(model)) {
    if (model.length === 1) return openSource(model[0]);
    // parts in split order (a file picker may list them in any order)
    const order = (m) => splitName(String(typeof m === 'string' ? m : m?.name ?? '').split(/[\\/]/).pop())?.index ?? 0;
    model = [...model].sort((a, b) => order(a) - order(b));
    return multiSource(await Promise.all(model.map((m) => openOne(m))));
  }
  const name = typeof model === 'string' ? model : typeof Blob !== 'undefined' && model instanceof Blob ? model.name : null;
  const sp = name ? splitName(String(name).split(/[\\/]/).pop()) : null;
  if (sp && sp.count > 1) {
    if (typeof model !== 'string') throw new Error(`${name} is part ${sp.index + 1} of a ${sp.count}-part GGUF: select all ${sp.count} files`);
    const dir = model.slice(0, model.length - String(model).split(/[\\/]/).pop().length);
    return multiSource(await Promise.all(Array.from({ length: sp.count }, (_, i) => openOne(dir + sp.name(i)))));
  }
  return openOne(model);
}

function multiSource(parts) {
  const bases = [];
  let size = 0;
  for (const p of parts) { bases.push(size); size += p.size; }
  return {
    size, parts, bases,
    async readInto(offset, dst) {
      const jobs = [];
      for (let i = 0, done = 0; i < parts.length && done < dst.length; i++) {
        const o = offset + done, end = bases[i] + parts[i].size;
        if (o >= end) continue;
        const n = Math.min(dst.length - done, end - o);
        jobs.push(parts[i].readInto(o - bases[i], dst.subarray(done, done + n)));
        done += n;
      }
      await Promise.all(jobs);
    },
    // [{offset, dst}]: those within an HTTP part go to its readMany (one request per part)
    ...(parts.some((p) => p.readMany) ? {
      async readMany(reqs) {
        const by = parts.map(() => []);
        await Promise.all(reqs.map((q) => {
          const i = bases.findLastIndex((b) => b <= q.offset);
          return parts[i].readMany && q.offset + q.dst.length <= bases[i] + parts[i].size ? by[i].push({ offset: q.offset - bases[i], dst: q.dst }) : this.readInto(q.offset, q.dst);
        }).concat(by.map((qs, i) => qs.length && parts[i].readMany(qs))));
      },
    } : {}),
    async close() { await Promise.all(parts.map((p) => p.close())); },
  };
}

async function openOne(model) {
  if (model && typeof model.readInto === 'function' && Number.isFinite(model.size)) return model; // already a source
  if (typeof model === 'string' || model instanceof URL) {
    if (!isNode) throw new Error('model URLs must be fetched first (see model-cache.js fetchModel)');
    const { open } = await import('node:fs/promises');
    const fh = await open(model, 'r');
    const { size } = await fh.stat();
    return {
      size,
      async readInto(offset, dst) {
        for (let done = 0; done < dst.length;) {
          const { bytesRead } = await fh.read(dst, done, dst.length - done, offset + done);
          if (!bytesRead) throw new Error(`unexpected end of model file at ${offset + done}`);
          done += bytesRead;
        }
      },
      close: () => fh.close(),
    };
  }
  if (typeof Blob !== 'undefined' && model instanceof Blob) {
    return {
      size: model.size,
      async readInto(offset, dst) {
        const ab = await model.slice(offset, offset + dst.length).arrayBuffer();
        if (ab.byteLength !== dst.length) throw new Error(`short read at ${offset}: ${ab.byteLength}/${dst.length}`);
        dst.set(new Uint8Array(ab));
      },
      close() {},
    };
  }
  if (model instanceof ArrayBuffer || ArrayBuffer.isView(model)) {
    const u8 = model instanceof Uint8Array ? model : ArrayBuffer.isView(model)
      ? new Uint8Array(model.buffer, model.byteOffset, model.byteLength) : new Uint8Array(model);
    return { size: u8.length, async readInto(offset, dst) { dst.set(u8.subarray(offset, offset + dst.length)); }, close() {} };
  }
  throw new TypeError('model must be a file path (Node), Blob/File or ArrayBuffer');
}

/**
 * A model file read in place over HTTP Range requests (no OPFS copy): for files on the page's own server (the dev
 * server's models/ folder), e.g. split models of tens of GB, whose OPFS copy would double the disk use.
 * Reads are capped at `concurrency` in flight (browsers reject large bursts of requests with a bare "Failed to
 * fetch"), network errors and 5xx/429 responses are retried with backoff, and errors name the file and byte range.
 */
export async function httpSource(url, { fetch = globalThis.fetch, concurrency = 6, retries = 3, backoffMs = 250 } = {}) {
  const name = decodeURIComponent(String(url).split(/[?#]/)[0].split('/').pop());
  let head;
  try { head = await fetch(url, { method: 'HEAD' }); } catch (e) { throw readError(name, url, null, e); }
  const size = Number(head.headers.get('Content-Length') || 0);
  if (!head.ok || !size || head.headers.get('Accept-Ranges') !== 'bytes') throw new Error(`${url}: the server does not serve byte ranges (HTTP ${head.status})`);
  let active = 0;
  const waiting = [];
  const acquire = () => (active < concurrency ? (active++, Promise.resolve()) : new Promise((r) => waiting.push(r)));
  const release = () => { const next = waiting.shift(); if (next) next(); else active--; };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  let multi = true, multiFails = 0; // the server answers multi-range requests with multipart/byteranges (until it doesn't)
  const src = {
    size, name,
    async readInto(offset, dst) {
      const range = `bytes=${offset}-${offset + dst.length - 1}`;
      await acquire();
      try {
        for (let attempt = 0; ; attempt++) {
          let r;
          try {
            r = await fetch(url, { headers: { Range: range } });
          } catch (e) { // network-level failure (e.g. net::ERR_INSUFFICIENT_RESOURCES, connection reset)
            if (attempt < retries) { await sleep(backoffMs * 3 ** attempt); continue; }
            throw readError(name, url, range, e);
          }
          if ((r.status >= 500 || r.status === 429) && attempt < retries) { await sleep(backoffMs * 3 ** attempt); continue; }
          if (r.status !== 206) throw readError(name, url, range, new Error(`HTTP ${r.status}`));
          const b = new Uint8Array(await r.arrayBuffer());
          if (b.length !== dst.length) throw readError(name, url, range, new Error(`short read: ${b.length}/${dst.length} bytes`));
          dst.set(b);
          return;
        }
      } finally { release(); }
    },
    /**
     * Read several small ranges ([{offset, dst}], e.g. one token's 16 PLE rows) with one multi-range request: one
     * round trip instead of one request each (queued 6 at a time by the browser). Servers that ignore multi-range
     * requests (HTTP 200: the whole file - aborted) or fail get per-range readInto calls, also for later batches.
     */
    async readMany(reqs) {
      const rest = multi && reqs.length > 1 ? await readMulti(reqs).catch(() => { if (++multiFails >= 3) multi = false; return reqs; }) : reqs;
      await Promise.all(rest.map((q) => src.readInto(q.offset, q.dst)));
    },
    close() {},
  };
  // one multi-range request: the requests it didn't serve (all of them, and no more such requests, when the server
  // ignores multi-range requests: HTTP 200 = the whole file, aborted)
  async function readMulti(reqs) {
    const ac = new AbortController();
    await acquire();
    try {
      const r = await fetch(url, { headers: { Range: 'bytes=' + reqs.map((q) => `${q.offset}-${q.offset + q.dst.length - 1}`).join(',') }, signal: ac.signal });
      if (r.status !== 206 || !/^multipart\/byteranges/i.test(r.headers.get('Content-Type'))) { ac.abort(); multi = false; return reqs; }
      // multipart/byteranges body: per part, headers (Content-Range among them), a blank line, then the bytes; a
      // single-byte decoding keeps string indices = byte offsets
      const b = new Uint8Array(await r.arrayBuffer()), s = new TextDecoder('windows-1252').decode(b), parts = [];
      const re = /content-range: *bytes (\d+)-(\d+)\/[^\r]*\r\n(?:[^\r\n]+\r\n)*\r\n/gi;
      for (let m; (m = re.exec(s));) {
        const start = Number(m[1]), d0 = re.lastIndex;
        parts.push({ start, data: b.subarray(d0, (re.lastIndex = d0 + Number(m[2]) - start + 1)) });
      }
      return reqs.filter((q) => {
        const p = parts.find((x) => x.start <= q.offset && q.offset + q.dst.length <= x.start + x.data.length);
        if (p) q.dst.set(p.data.subarray(q.offset - p.start, q.offset - p.start + q.dst.length));
        return !p;
      });
    } finally { release(); }
  }
  return src;
}

/** Error for a failed model-file read: names the file and byte range; err.code 'model-read' lets the UI offer recovery. */
function readError(name, url, range, cause) {
  const e = new Error(`Couldn't read ${range ? `bytes ${range.slice(6)} of ` : ''}the model file ${name} from ${new URL(url, globalThis.location?.href).host || 'the server'} (${cause?.message || cause})`);
  e.code = 'model-read';
  e.cause = cause;
  return e;
}

/** Parse the GGUF header from a prefix of the source (8 MB, more if needed); split sources: every part's header, merged. */
export async function readHeader(src) {
  if (src.parts) {
    const hs = [];
    for (const [i, p] of src.parts.entries()) {
      const h = await readHeader(p);
      for (const t of h.tensors) t.offset += src.bases[i];
      hs.push(h);
    }
    return mergeSplitHeaders(hs);
  }
  let n = Math.min(HEADER_PREFIX, src.size);
  for (;;) {
    const buf = new Uint8Array(n);
    await src.readInto(0, buf);
    try {
      return parseGGUFHeader(buf);
    } catch (e) {
      if (!(e instanceof NeedMoreDataError) || n >= src.size) throw e;
      n = Math.min(src.size, Math.max(e.needed, n * 2));
    }
  }
}

// ---------------------------------------------------------------- memory plan
export function modelDims(cfg) {
  const { nLayers, dim, nHeads, nKvHeads, headDim, hiddenDim, vocabSize } = cfg;
  const qdim = nHeads * headDim, kvdim = nKvHeads * headDim;
  // Qwen3.5: each q head is followed by its output gate in the q projection (qstride = 2 * head_dim)
  const qstride = cfg.attnGate ? 2 * headDim : headDim, qkvRows = nHeads * qstride + 2 * kvdim;
  const types = cfg.layerTypes ?? Array(nLayers).fill('attn');
  const S = cfg.ssm;
  const inner = S ? S.nV * S.headV : 0, inprojRows = S ? S.convDim + inner + 2 * S.nV : 0;
  const hcDim = cfg.hc ? cfg.hc.n * dim : 0;
  return {
    nLayers, dim, nHeads, nKvHeads, headDim, hidden: hiddenDim, vocab: vocabSize, qdim, kvdim, qstride, qkvRows,
    ropeDims: cfg.ropeDims ?? headDim, types, nAttn: types.filter((t) => t === 'attn').length, ssm: S, inner, inprojRows,
    maxCols: Math.max(dim, qdim, hiddenDim, inner, hcDim), hcDim,
  };
}

// All allocations of the model, in order. `alloc(bytes, align)` returns a pointer in memory 0; run once
// with a counting allocator (planMemory) and once with the real Arena (loadModel). Weight matrix segments
// (q + s arrays, kept together) go through `walloc(bytes, align)` -> { mem, ptr }: memory 0 by default, any
// weight memory in a multi-memory plan (planMemory memories != 1); everything else stays in memory 0.
function layout(cfg, { ctx, tmax, threads, slots = defaultStateSlots(cfg) }, alloc, walloc = (bytes, align) => ({ mem: 0, ptr: alloc(bytes, align) })) {
  const m = modelDims(cfg);
  // A matrix = segments of consecutive parts (GGUF tensors) that share a quant type; fused matrices
  // (qkv, gate|up) whose parts differ (e.g. Q4_K_M's Q6_K attn_v) get one segment per run. Each
  // segment is a repacked array pair (kind: 0 Q8_0x8, 1 Q4_0x8, 2 Q4_1x8, 3 Q4_Kx8, 4 Q6_Kx8).
  const types = cfg.types ?? guessTypes(cfg);
  // F32 / F16 / BF16 matrices (Qwen4 router, PLE key / value) are re-quantized to Q8_0 at load (loadModel)
  const kindOf = (name) => { const t = types[name] ?? GGML_TYPE.Q8_0; return t === GGML_TYPE.F32 || t === GGML_TYPE.F16 || t === GGML_TYPE.BF16 ? KIND.Q8_0 : kindOfType(t); };
  const mat = (cols, parts) => {
    const segs = [], at = {};
    let end = 0;
    for (const [name, rows] of parts) {
      const kind = kindOf(name), last = segs.at(-1);
      if (kind < 0) throw new Error(`${name}: ${GGML_TYPES[types[name]]?.name ?? types[name]} weights are not supported (supported: ${SUPPORTED_TYPES.join(', ')})`);
      if (rows % 8 && parts.length > 1) throw new Error(`${name}: fused part with ${rows} rows (not a multiple of 8)`);
      const seg = last && last.kind === kind ? last : (segs.push({ kind, rows: 0, start: end }), segs.at(-1));
      at[name] = { seg, row0: seg.rows };
      seg.rows += rows;
      end += rows;
    }
    for (const g of segs) {
      const b = matBytes(g.kind, g.rows, cols), qb = Math.ceil(b.q / 64) * 64;
      const w = walloc(qb + b.s, 64);
      g.mem = w.mem; g.q = w.ptr; g.s = w.ptr + qb; g.end = g.start + g.rows;
      if (w.mem) wOther += qb + b.s;
    }
    return { rows: end, cols, segs, at, kind: segs[0].kind, q: segs[0].q, s: segs[0].s };
  };
  let wOther = 0; // matrix bytes outside memory 0
  const f32 = (n, align = 64) => alloc(n * 4, align);
  const p = { m, ctx, tmax, threads };
  const Q4X = cfg.arch === 'qwen4exp', HC = Q4X ? cfg.hc.n : 0, HR = Q4X ? cfg.hc.rank : 0, MOE = cfg.moe, PLE = cfg.ple;
  p.desc = alloc(256, 64);
  p.layerRecs = alloc((m.nLayers + (Q4X && cfg.mtpOn && cfg.nextnLayers ? 1 : 0)) * 512, 64);
  p.prof = alloc(16 * 8, 64); // f64 per-phase timers (llm-prof build)
  p.tok = mat(m.dim, [['token_embd.weight', m.vocab]]);
  p.out = cfg.tiedEmbeddings === false ? mat(m.dim, [['output.weight', m.vocab]]) : p.tok; // lm_head
  p.outNorm = Q4X ? 0 : f32(m.dim);
  p.layers = [];
  const S = m.ssm;
  let kvl = 0;
  const mkLayer = (l, type) => {
    const b = `blk.${l}.`, ffnNorm = cfg.arch === 'qwen35' ? 'post_attention_norm.weight' : 'ffn_norm.weight';
    const common = Q4X ? {
      // Qwen4: shared expert as the dense FFN slots (gate|up, down), hyper-connection mixers, router, stacked experts
      attnNorm: 0, ffnNorm: 0,
      gu: mat(m.dim, [[b + 'ffn_gate_shexp.weight', m.hidden], [b + 'ffn_up_shexp.weight', m.hidden]]), down: mat(m.hidden, [[b + 'ffn_down_shexp.weight', m.dim]]),
      hcAd: mat(m.hcDim, [[b + 'hc_attn_down_inject.weight', HR + HC]]), hcAu: mat(HR, [[b + 'hc_attn_up.weight', m.hcDim]]),
      hcFd: mat(m.hcDim, [[b + 'hc_ffn_down_inject.weight', HR + HC]]), hcFu: mat(HR, [[b + 'hc_ffn_up.weight', m.hcDim]]),
      router: mat(m.dim, [[b + 'ffn_gate_inp.weight', MOE.nExpert]]),
      ge: mat(m.dim, [[b + 'ffn_gate_exps.weight', MOE.nExpert * MOE.ffExp]]), ue: mat(m.dim, [[b + 'ffn_up_exps.weight', MOE.nExpert * MOE.ffExp]]),
      de: mat(MOE.ffExp, [[b + 'ffn_down_exps.weight', MOE.nExpert * m.dim]]),
      hcAn: f32(m.hcDim), hcFn: f32(m.hcDim), shg: f32(m.dim),
      ...(PLE && l === PLE.layer ? { pk: mat(m.dim, [[b + 'ple_key.weight', m.hcDim]]), pv: mat(m.dim, [[b + 'ple_value.weight', m.dim]]) } : {}),
    } : {
      attnNorm: f32(m.dim), ffnNorm: f32(m.dim), ffnNormName: b + ffnNorm,
      gu: mat(m.dim, [[b + 'ffn_gate.weight', m.hidden], [b + 'ffn_up.weight', m.hidden]]), down: mat(m.hidden, [[b + 'ffn_down.weight', m.dim]]),
    };
    if (type === 'deltanet') {
      // in-proj = [Wqkv (conv channels); Wz (inner); Wbeta (nV); Walpha (nV)]; states: conv [3][convDim], ssm [nV][dv][dk]
      return {
        ...common, type: 1, kvl: 0,
        inproj: mat(m.dim, inprojParts(cfg, l)),
        o: mat(m.inner, [[b + 'ssm_out.weight', m.dim]]),
        conv: f32(4 * S.convDim), a: f32(S.nV), dtb: f32(S.nV), ssmNorm: f32(S.headV),
      };
    }
    return {
      ...common, type: 0, kvl: kvl++,
      qkv: mat(m.dim, [[b + 'attn_q.weight', m.nHeads * m.qstride], [b + 'attn_k.weight', m.kvdim], [b + 'attn_v.weight', m.kvdim]]),
      qNorm: f32(m.headDim), kNorm: f32(m.headDim), o: mat(m.qdim, [[b + 'attn_output.weight', m.dim]]),
    };
  };
  for (let l = 0; l < m.nLayers; l++) p.layers.push(mkLayer(l, m.types[l]));
  // Qwen4 MTP (nextn) block, the draft model of speculative decoding (engine option speculative, cfg.mtpOn): one more
  // attention + MoE layer (its own KV layer) after the trunk, eh_proj + norms, its hc head (src/wat/llm.wat mtp_batch)
  const MTP = Q4X && cfg.mtpOn && cfg.nextnLayers ? (() => {
    const l = m.nLayers, b = `blk.${l}.nextn.`;
    return { l, L: mkLayer(l, 'attn'), eh: mat(2 * m.dim, [[b + 'eh_proj.weight', m.dim]]), hd: mat(m.hcDim, [[b + 'hc_head_down.weight', HR]]),
      hu: mat(HR, [[b + 'hc_head_up.weight', m.hcDim]]), enorm: f32(m.dim), hnorm: f32(m.hcDim), hn: f32(m.hcDim) };
  })() : null;
  p.mtp = MTP;
  if (Q4X) {
    p.hcHd = mat(m.hcDim, [['output_hc_down.weight', HR]]); p.hcHu = mat(HR, [['output_hc_up.weight', m.hcDim]]); p.hcHn = f32(m.hcDim);
    if (PLE) { p.pleNk = f32(m.hcDim); p.pleNq = f32(m.hcDim); p.pleNc = f32(m.hcDim); p.pleCw = f32(m.hcDim * PLE.conv); }
  }
  // QSA sparse attention (Qwen4, see the qwen4exp block of llm.wat): indexer [k_proj; q_proj] + norms per attention layer
  const QSA = qsaPlan(cfg, ctx);
  if (QSA) {
    for (const [l, L] of [...p.layers, ...(MTP ? [MTP.L] : [])].entries()) {
      if (L.type) continue;
      const b = `blk.${l}.`;
      L.ix = mat(m.dim, [[b + 'indexer.k_proj.weight', QSA.D], [b + 'indexer.q_proj.weight', QSA.NH * QSA.D]]);
      L.ixQn = f32(QSA.D); L.ixKn = f32(QSA.D);
    }
  }
  p.weightsEnd = alloc(0, 64);
  p.weightBytes = p.weightsEnd - p.desc + wOther; // incl. descriptor, records and norms (memory 0)
  // Gated DeltaNet recurrent states (fixed size, independent of ctx), contiguous so a checkpoint is one copy
  p.stateBase = alloc(0, 64);
  for (const L of p.layers) if (L.type === 1) { L.convState = f32(3 * S.convDim); L.ssmState = f32(S.nV * S.headV * S.headK); }
  if (Q4X && PLE) p.pleHist = f32((PLE.conv - 1) * PLE.nGram * m.hcDim); // PLE conv history: part of the state
  p.stateBytes = alloc(0, 64) - p.stateBase;
  // recurrent-state checkpoint slots (same layout as the state region) + the forward_batch snapshot table
  p.slots = S ? slots : 0;
  p.ckBase = alloc(p.slots * p.stateBytes, 64);
  p.snap = S ? alloc(64, 64) : 0;
  p.rope = f32(ctx * m.ropeDims);
  p.qkv = f32(pad8(Math.max(m.qkvRows, m.inprojRows))); p.att = f32(Math.max(m.qdim, m.inner)); p.proj = f32(pad8(m.dim)); p.gu = f32(pad8(2 * m.hidden));
  // logits; Qwen4 with MTP: up to MTP_VERIFY rows (speculative verification, $q4_heads)
  p.logits = f32(pad8(m.vocab) * (MTP ? MTP_VERIFY : 1));
  // per-thread region: x | xb | xq | xs | scores
  const a64 = (n) => Math.ceil(n / 64) * 64;
  p.t = { xb: a64(m.dim * 4) };
  p.t.xq = p.t.xb + a64(m.maxCols * 4);
  p.t.xs = p.t.xq + a64(4 * m.maxCols); // xq + kernel prep copy + sums (see llm.wat)
  p.t.sc = p.t.xs + a64(m.maxCols / 8);
  p.tstride = Math.ceil((p.t.sc + 8 * (ctx + 8) * 4) / 256) * 256; // 8 score rows (batched attention: 4 tokens x 2 heads)
  if (Q4X) {
    // Qwen4 per-thread: hc residual | mixer norm (also the MoE output) | expert hiddens | expert records | lo | misc
    p.t.res = p.tstride; p.t.xn = p.t.res + a64(m.hcDim * 4); p.t.h8 = p.t.xn + a64(m.hcDim * 4);
    p.t.recs = p.t.h8 + a64(Math.max(MOE.nUsed * MOE.ffExp, 2 * m.dim, MOE.nExpert) * 4); p.t.los = p.t.recs + 1024; p.t.misc = p.t.los + a64(HR * 4);
    p.tstride = Math.ceil((p.t.misc + 256) / 256) * 256;
    // QSA: per-thread gather buffer of the selected K / V rows of one kv head
    if (QSA) { p.t.gb = p.tstride; p.tstride += a64(2 * QSA.nsel * m.headDim * 2); }
    p.q4 = alloc(256, 64);
    p.loi = f32(pad8(HR + HC)); p.hgate = f32(m.hcDim); p.rl = f32(pad8(MOE.nExpert)); p.gu8 = f32(MOE.nUsed * 2 * MOE.ffExp); p.y8 = f32(MOE.nUsed * m.dim);
    p.proj2 = f32(pad8(m.dim));
    if (PLE) { p.pk = f32(m.hcDim); p.pv = f32(m.dim); p.pe = f32(tmax * PLE.heads * PLE.headDim); }
  }
  p.tbase = alloc(threads * p.tstride, 256);
  // batched prefill buffers
  p.bx = f32(tmax * m.dim); p.bxq = alloc(tmax * 4 * m.maxCols, 64); p.bxs = alloc(tmax * m.maxCols / 8, 64);
  p.bqkv = f32(tmax * Math.max(m.qkvRows, m.inprojRows)); p.batt = f32(tmax * Math.max(m.qdim, m.inner)); p.bproj = f32(tmax * m.dim);
  p.bgu = f32(tmax * 2 * m.hidden); p.btok = alloc(tmax * 4, 64);
  if (Q4X) {
    // Qwen4 batched prefill ($q4_batch; layout in the qwen4exp block of llm.wat): residual / mixer rows per token, router
    // picks, (token, slot) pairs grouped by expert, gathered expert inputs and outputs per pair
    if (MOE.nUsed > 8 || HC > 8) throw new Error(`qwen4exp: ${MOE.nUsed} experts per token / ${HC} streams (the batched program takes up to 8)`);
    const P = tmax * MOE.nUsed;
    p.qb = [f32(tmax * m.hcDim), f32(tmax * m.hcDim), f32(tmax * pad8(HR + HC)), f32(tmax * HR), f32(tmax * m.hcDim), f32(tmax * 8),
      f32(tmax * pad8(MOE.nExpert)), alloc(tmax * 64, 64), f32(tmax), alloc(P * 4, 64), alloc(P * 4, 64), alloc(3 * MOE.nExpert * 4, 64),
      alloc(MOE.nExpert * 4, 64), alloc(MOE.nExpert * 48, 64), alloc(P * 4 * m.dim, 64), alloc(P * m.dim / 8, 64), f32(P * 2 * MOE.ffExp),
      alloc(P * 4 * MOE.ffExp, 64), alloc(P * MOE.ffExp / 8, 64), f32(P * m.dim), f32(tmax * m.dim)];
  }
  // KV cache [attention layer][kv_head][pos][head_dim] bf16; doubles as the load staging area when big enough
  p.kvBytes = (m.nAttn + (MTP ? 1 : 0)) * ctx * m.kvdim * 2;
  p.kc = alloc(p.kvBytes, 4096);
  p.vc = alloc(p.kvBytes, 4096);
  if (QSA) {
    // raw indexer keys [ctx][D] f16 and pooled keys [ctx/R][D] f32 per attention layer; scores (+ 1 KB select histogram)
    // per thread, cell lists + lengths and projection / query rows per batch token
    for (const L of [...p.layers, ...(MTP ? [MTP.L] : [])]) if (!L.type) { L.ixK = alloc(ctx * QSA.D * 2, 64); L.ixP = f32(Math.ceil(ctx / QSA.R) * QSA.D); }
    p.qsa = alloc(64, 64);
    p.qsaScStride = Math.ceil((1024 + Math.ceil(ctx / QSA.R) * 4 + 64) / 64) * 64;
    p.qsaSc = alloc(threads * p.qsaScStride, 64);
    p.qsaSelStride = Math.ceil(QSA.nsel * 4 / 64) * 64;
    p.qsaSel = alloc(tmax * p.qsaSelStride, 64); p.qsaN = alloc(tmax * 4, 64);
    p.qsaY = f32(tmax * QSA.D * (QSA.NH + 1)); p.qsaQ = f32(tmax * QSA.D * QSA.NH);
  }
  // models over 4 GiB (multi-memory): 128 MB slabs (Qwen4-35B-A3B in Chromium: 27 s instead of 60 s for 22 GB, the
  // Blob reads + repacks have per-slab costs) for 512 MB of staging
  p.stage = p.weightBytes > 4 * 1024 * MiB ? 128 * MiB : stageBytes(2 * p.kvBytes);
  p.staging = 2 * p.kvBytes >= SLOTS * p.stage ? p.kc : alloc(SLOTS * p.stage, 4096); // kc and vc are contiguous
  if (MTP) {
    // MTP block (q4+252) + its h in / out rows and eh rows (MTP_ROWS rows per mtp_batch call)
    p.mtpBlk = alloc(256, 64);
    p.mtpH = f32(MTP_ROWS * m.hcDim); p.mtpHO = f32(MTP_ROWS * m.hcDim); p.mtpEH = f32(MTP_ROWS * HC * 2 * m.dim);
  }
  p.end = alloc(0, 64);
  return p;
}

/**
 * QSA sparse attention of a Qwen4 model at context ctx: { topK, R (block), D (key length), NH (indexer heads), first (first
 * position past top_k keys), nsel (max cells per token), ntop (blocks) } or null - no indexer, disabled (cfg.indexer.off,
 * engine option qsa: false) or no position of ctx past top_k keys (dense attention = llama.cpp there).
 */
export function qsaPlan(cfg, ctx) {
  const I = cfg.indexer;
  if (cfg.arch !== 'qwen4exp' || !I?.ratio || I.off || !I.topK || I.topK % I.ratio) return null;
  const first = I.topK + I.ratio - 1;
  if (ctx <= first) return null;
  return { topK: I.topK, R: I.ratio, D: I.keyLen, NH: I.heads, first, nsel: first, ntop: I.topK / I.ratio };
}
/**
 * Default context of a model when the caller doesn't ask for one (undefined: the engine picks by memory, 4096 at most).
 * Qwen4: 16384 - its sparse attention (QSA) keeps decode cost per token nearly flat past top_k keys; with QSA disabled
 * (qsa: false) top_k (2048), where dense attention equals llama.cpp's.
 */
export function defaultCtx(cfg) {
  if (cfg.arch !== 'qwen4exp' || !cfg.indexer?.topK) return undefined;
  return cfg.indexer.off ? cfg.indexer.topK : Math.min(16384, cfg.ctxLen || 16384);
}
/**
 * Default of the engine option speculative: MTP speculative decoding for models with an MTP (nextn) block (Qwen4: +15-29%
 * greedy decode on both backends, the same tokens; +0.6 GB). Not with WebGPU expert offload (the backend skips it).
 */
export const defaultSpeculative = (cfg) => (cfg.arch === 'qwen4exp' && cfg.nextnLayers > 0 ? 'mtp' : false);
/** Applies the engine's qsa option ({topK} override | false) to a model config. */
export function applyQsa(cfg, qsa) {
  if (!cfg.indexer || qsa == null) return cfg;
  cfg.indexer = qsa === false ? { ...cfg.indexer, off: true } : { ...cfg.indexer, ...(qsa.topK ? { topK: qsa.topK } : {}) };
  return cfg;
}

/** Qwen4 MTP: rows per mtp_batch call (its eh rows use the batch activation buffers: tmax * 4 cols) and logit rows of a verification. */
export const MTP_ROWS = 32, MTP_VERIFY = 4;

/** Bytes of one Gated DeltaNet state (conv + ssm states of all recurrent layers, + the Qwen4 PLE conv history); 0 for Qwen3. */
export function stateBytesOf(cfg) {
  const S = cfg.ssm;
  if (!S) return 0;
  const n = (cfg.layerTypes ?? []).filter((t) => t === 'deltanet').length;
  const ple = cfg.ple && cfg.hc ? (cfg.ple.conv - 1) * cfg.ple.nGram * cfg.hc.n * cfg.dim : 0;
  return (n * (3 * S.convDim + S.nV * S.headV * S.headK) + ple) * 4;
}
/** Default number of recurrent-state checkpoints: 4 (3 per prompt + 1 of the previous turn), 3 for big states (> 32 MiB). */
export const defaultStateSlots = (cfg) => (stateBytesOf(cfg) > 32 * MiB ? 3 : 4);

/**
 * Bytes of wasm memory needed for a model with this context length.
 * memories: 1 (default) = one memory (from address 0; total = its size); n >= 2 = weight matrices spread over n
 * memories in allocation order (layer groups), evenly by bytes (tests: forced multi-memory); 'auto' = one memory
 * when the plan fits `limit`, else as few memories of at most `limit` bytes as needed. The token embedding,
 * norms, records, recurrent states, KV cache and scratch always stay in memory 0.
 * Returns { total (sum of all memories), sizes: bytes per memory, assign (memory of each weight segment, in
 * allocation order; null for one memory), weights, kv, ... }. Throws a RangeError (code 'memory') when a
 * multi-memory plan is impossible (memory 0's fixed part or one segment exceeds `limit`). reserve: bytes of memory 0
 * kept free of weights in a multi-memory plan (room to grow it later, e.g. for a vision projector).
 */
export function planMemory(cfg, { ctx, tmax = 128, threads = 1, base = 8192, slots, memories = 1, limit = HARD_LIMIT, reserve = 0 } = {}) {
  const run = (place) => {
    let top = base;
    const alloc = (bytes, align = 64) => { const p = Math.ceil(top / align) * align; top = p + bytes; return p; };
    return layout(cfg, { ctx, tmax, threads, slots }, alloc, place && ((bytes, align) => place(bytes, align, alloc)));
  };
  const result = (p, sizes, assign) => ({
    total: sizes.reduce((a, b) => a + b, 0), sizes, assign, weights: p.weightBytes, kv: 2 * p.kvBytes, state: p.stateBytes,
    checkpoints: p.slots * p.stateBytes, slots: p.slots, ctx, tmax, threads,
  });
  const single = run();
  if (memories === 1 || (memories === 'auto' && single.end <= limit)) return result(single, [single.end], null);
  // memory 0 without any weight segment, and the segment sizes in allocation order
  const segs = [];
  const fixed = run((bytes) => { segs.push(bytes); return { mem: 1, ptr: 64 }; });
  const assign = packSegments(segs, fixed.end + reserve, memories === 'auto' ? 0 : memories, limit);
  const tops = [];
  let i = 0;
  const p = run((bytes, align, alloc) => {
    const k = assign[i++];
    if (!k) return { mem: 0, ptr: alloc(bytes, align) };
    const ptr = Math.ceil((tops[k] ?? 64) / align) * align;
    tops[k] = ptr + bytes;
    return { mem: k, ptr };
  });
  const sizes = [p.end];
  for (let k = 1; k < tops.length; k++) sizes.push(tops[k] ?? 64);
  return result(p, sizes, assign);
}

// Memory of each weight segment: segment 0 (the token embedding, read by $embed) in memory 0; n = 0: fill memory 0
// up to `limit` with its fixed part, then each further memory up to `limit`; n >= 2: n memories, even by bytes.
function packSegments(segs, fixed0, n, limit) {
  const slack = 1 << 20; // alignment padding
  const cap = (k) => (k ? limit - 64 : limit - fixed0) - slack;
  const err = (msg) => Object.assign(new RangeError(msg), { code: 'memory' });
  const total = segs.reduce((a, b) => a + b, 0), target = n ? total / n : 0;
  const used = [segs[0]], assign = [0];
  if (used[0] > cap(0)) throw err(`memory 0 needs ${((fixed0 + segs[0]) / 2 ** 30).toFixed(2)} GiB (token embedding, KV cache, scratch), more than one wasm memory`);
  let cur = 0, before = segs[0];
  for (let i = 1; i < segs.length; i++) {
    const b = segs[i];
    const want = n ? Math.min(n - 1, Math.floor((before + b / 2) / target)) : cur;
    if (want > cur) cur = want;
    if ((used[cur] ?? 0) + b > cap(cur)) {
      if (n && cur >= n - 1) throw err(`weights do not fit ${n} wasm memories`);
      cur++;
    }
    if (b > cap(cur)) throw err(`a weight matrix of ${(b / 2 ** 30).toFixed(2)} GiB does not fit one wasm memory`);
    used[cur] = (used[cur] ?? 0) + b;
    assign.push(cur);
    before += b;
  }
  return assign;
}

export const SOFT_LIMIT = 2048 * MiB; // prefer staying under 2 GiB (Safari, small devices)
export const HARD_LIMIT = 4096 * MiB - 65536; // wasm32: 65536 pages

/**
 * Context length: `ctx` if given (capped by the model), else the largest of 4096, 2048, ... 256
 * whose memory plan stays under SOFT_LIMIT (one memory), or - for models too big for that - under `limit`
 * per memory (with `memories` 'auto' / n: weights spread over several memories, see planMemory).
 * Throws a clear error if nothing fits.
 */
export function chooseCtx(cfg, { ctx, tmax, threads, limit = HARD_LIMIT, strict = false, slots, memories = 1 } = {}) {
  const maxCtx = cfg.ctxLen || 32768;
  const fits = (c, lim, mems = memories) => {
    try {
      return planMemory(cfg, { ctx: c, tmax, threads, slots, memories: mems, limit: lim }).sizes.every((s) => s <= lim);
    } catch (e) {
      if (e.code === 'memory') return false;
      throw e;
    }
  };
  // 'auto' spreads weights over several memories only for models that don't fit one memory at all; a long
  // context on a model that does fit is clamped as before
  if (memories === 'auto' && fits(256, limit, 1)) memories = 1;
  if (ctx) {
    ctx = Math.min(ctx, maxCtx);
    if (fits(ctx, limit)) return ctx;
    if (strict || !fits(256, limit)) throw memoryError(cfg, ctx, tmax, threads, limit, slots, memories);
    // largest multiple of 256 below the request that fits
    let lo = 1, hi = Math.floor(ctx / 256);
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (fits(mid * 256, limit)) lo = mid; else hi = mid - 1; }
    return lo * 256;
  }
  const cands = [4096, 2048, 1024, 512, 256].map((c) => Math.min(c, maxCtx));
  for (const [lim, mems] of [[Math.min(SOFT_LIMIT, limit), 1], [limit, memories]]) {
    const c = cands.find((c) => fits(c, lim, mems));
    if (c) return c;
  }
  throw memoryError(cfg, 256, tmax, threads, limit, slots, memories);
}

export function memoryError(cfg, ctx, tmax, threads, limit, slots, memories = 1) {
  const p = planMemory(cfg, { ctx, tmax, threads, slots });
  const gb = (b) => (b / 2 ** 30).toFixed(2) + ' GiB';
  const why = memories === 1 && p.total > HARD_LIMIT
    ? ` (one wasm32 memory holds at most 4 GiB; larger models need WebAssembly multi-memory - use the WebGPU backend or a smaller quant, e.g. Q4_K_M)`
    : memories !== 1 ? ` per memory, even with the weights spread over several memories` : '';
  const e = new RangeError(`model needs ${gb(p.total)} of wasm memory at ctx ${ctx} (weights ${gb(p.weights)}, `
    + `KV cache ${gb(p.kv)}${p.state ? `, recurrent state ${gb(p.state)} + ${p.slots} checkpoints ${gb(p.checkpoints)}` : ''}), more than this engine can allocate (${gb(limit)}${why})`);
  e.code = 'memory';
  return e;
}

// ---------------------------------------------------------------- loading
/** f32 -> f16 bits, round to nearest even (as ggml's GGML_FP32_TO_FP16). */
function f32ToF16(v) {
  const f = new Float32Array(1), u = new Uint32Array(f.buffer);
  f[0] = v;
  const x = u[0], sign = (x >>> 16) & 0x8000, e = (x >>> 23) & 0xff, mant = x & 0x7fffff;
  if (e === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  let ex = e - 127 + 15;
  if (ex >= 0x1f) return sign | 0x7c00;
  if (ex <= 0) {
    if (ex < -10) return sign;
    const m = mant | 0x800000, sh = 14 - ex, half = 1 << (sh - 1), r = m & ((1 << sh) - 1);
    let h = m >>> sh;
    if (r > half || (r === half && (h & 1))) h++;
    return sign | h;
  }
  let h = (ex << 10) | (mant >>> 13);
  const r = mant & 0x1fff;
  if (r > 0x1000 || (r === 0x1000 && (h & 1))) h++;
  return sign | h;
}
/**
 * F32 / F16 / BF16 rows (bytes `u8`, rows of `cols` values) -> GGUF Q8_0 blocks, in place (a Q8_0 block is never longer
 * than its source): llama.cpp's quantize_row_q8_0_ref (d = amax / 127 as f16, q = round(x / d), halves away from 0).
 */
export function requantQ8(u8, type, cols) {
  const bpv = type === GGML_TYPE.F32 ? 4 : 2, n = u8.length / bpv, dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const x = new Float32Array(32), w = new Uint32Array(1), wf = new Float32Array(w.buffer);
  const get = (i) => (type === GGML_TYPE.F32 ? dv.getFloat32(4 * i, true) : type === GGML_TYPE.F16 ? f16ToF32(dv.getUint16(2 * i, true)) : (w[0] = dv.getUint16(2 * i, true) << 16, wf[0]));
  for (let b = 0; b < n / 32; b++) {
    let amax = 0;
    for (let j = 0; j < 32; j++) { x[j] = get(b * 32 + j); amax = Math.max(amax, Math.abs(x[j])); }
    const d = Math.fround(amax / 127), id = d ? Math.fround(1 / d) : 0, o = b * 34;
    dv.setUint16(o, f32ToF16(d), true);
    for (let j = 0; j < 32; j++) { const v = Math.fround(x[j] * id); dv.setInt8(o + 2 + j, Math.sign(v) * Math.round(Math.abs(v))); }
  }
  if (cols % 32) throw new Error(`Q8_0 re-quantization: ${cols} columns`);
}
/**
 * Allocate everything in rt.arena, stream the weights in and write the descriptor.
 * onProgress({phase:'load', loaded, total}) with byte counts of tensor data.
 * assign: planMemory(...).assign of a multi-memory plan (weight segment -> memory; rt.addWeightMemories(sizes.slice(1))
 * must have been called), null / omitted for one memory.
 */
export async function loadModel(rt, src, header, { ctx, tmax = 128, slots, assign = null, onProgress = () => {}, signal, qsa, mtp = false } = {}) {
  const cfg = applyQsa(modelConfig(header.metadata, header.tensors), qsa);
  cfg.mtpOn = !!mtp;
  if (!ARCHS.includes(cfg.arch) && cfg.arch !== 'qwen4exp') throw new Error(`unsupported architecture ${cfg.arch}`);
  if (cfg.arch === 'qwen4exp' && !rt.exports.qwen4exp) throw new Error(`wasm build ${rt.buildName} has no Qwen4 MoE (qwen4exp) program`);
  if (cfg.arch === 'qwen35' && !rt.exports.qwen35) throw new Error(`wasm build ${rt.buildName} has no Qwen3.5 (Gated DeltaNet) layers`);
  if (cfg.ssm && (cfg.ssm.convKernel !== 4 || cfg.ssm.headK % 16 || cfg.ssm.headV % 32)) throw new Error(`unsupported Gated DeltaNet shape ${JSON.stringify(cfg.ssm)}`);
  const threads = rt.pool?.size ?? 1;
  const mems = rt.memories ?? [rt.memory];
  // weight segments outside memory 0: bump-allocated per memory exactly as planMemory placed them
  const tops = [];
  let si = 0;
  const walloc = assign && ((bytes, align) => {
    const k = assign[si++];
    if (k == null) throw new Error('memory plan does not match the model');
    if (!k) return { mem: 0, ptr: rt.arena.alloc(bytes, align) };
    if (k >= mems.length) throw new Error(`memory plan needs weight memory ${k}; the runtime has ${mems.length - 1} (rt.addWeightMemories)`);
    const ptr = Math.ceil((tops[k] ?? 64) / align) * align;
    tops[k] = ptr + bytes;
    if (tops[k] > mems[k].buffer.byteLength) throw new RangeError(`weight memory ${k} is too small (${tops[k]} > ${mems[k].buffer.byteLength} bytes)`);
    return { mem: k, ptr };
  });
  const p = layout(cfg, { ctx, tmax, threads, slots }, (bytes, align) => rt.arena.alloc(bytes, align), walloc || undefined);
  if (p.tok.segs.some((g) => g.mem)) throw new Error('the token embedding must be in memory 0');
  const { m } = p;
  const mem = () => rt.memory.buffer;
  const u8 = (ptr, n) => new Uint8Array(mem(), ptr, n);
  const run = (fn, args, mod) => rt.run(fn, args, threads, mod);

  const tensor = (name) => {
    const t = header.tensorMap.get(name);
    if (!t) throw new Error(`missing tensor ${name}`);
    return t;
  };
  let total = 0; // bytes of the tensors read (set below; unused tensors such as an MTP block are skipped)
  let loaded = 0;
  const progress = (n) => { loaded += n; onProgress({ phase: 'load', loaded, total }); };

  const now = () => performance.now(), tLoad = now();
  const timings = { readMs: 0, repackMs: 0 }; // summed over slabs / pieces; they overlap
  const timed = (key, promise) => { const t0 = now(); return promise.then((v) => { timings[key] += now() - t0; return v; }); };

  // Pieces in file order: weight tensors in chunks of whole 8-row groups (repacked from staging
  // into their place in a (fused) matrix segment by repack_<type>), F32 tensors (copied).
  const pieces = [];
  const kinds = rt.exports.kinds?.() ?? 1;
  const RQ = new Set([GGML_TYPE.F32, GGML_TYPE.F16, GGML_TYPE.BF16]); // re-quantized to Q8_0 (small matrices: Qwen4 router, PLE)
  function q8(name, rows, cols, mat) {
    const t = tensor(name), { seg, row0 } = mat.at[name], kind = seg.kind, fn = `repack_${KINDS[kind].name.toLowerCase()}`;
    const requant = RQ.has(t.type) ? { type: t.type } : null;
    if ((requant ? KIND.Q8_0 : kindOfType(t.type)) !== kind) throw new Error(`${name}: type ${t.typeName} does not match the memory plan`);
    if (t.dims[0] !== cols || t.dims.slice(1).reduce((a, b) => a * b, 1) !== rows) throw new Error(`${name}: dims [${t.dims}] != [${cols}, ${rows}]`);
    if (!(kinds & (1 << kind)) || !rt.exports[fn]) throw new Error(`${name}: wasm build ${rt.buildName} has no ${KINDS[kind].name} kernels`);
    const rowBytes = ggufRowBytes(t.type, cols);
    const chunkRows = Math.max(8, Math.floor(p.stage / (rowBytes * 8)) * 8);
    for (let r0 = 0; r0 < rows; r0 += chunkRows) {
      const n = Math.min(chunkRows, rows - r0), o = rowOffsets(kind, row0 + r0, cols);
      pieces.push({ off: t.offset + r0 * rowBytes, len: n * rowBytes, fn, mod: seg.mem ? `w${seg.mem}` : undefined, repack: [n, cols, seg.q + o.q, seg.s + o.s], requant, cols });
    }
  }
  function f32(name, ptr, n) {
    const t = tensor(name);
    if ((t.type !== GGML_TYPE.F32 && t.type !== GGML_TYPE.F16) || t.nelements !== n) throw new Error(`${name}: expected F32[${n}], got ${t.typeName}[${t.nelements}]`);
    pieces.push({ off: t.offset, len: n * (t.type === GGML_TYPE.F16 ? 2 : 4), dst: ptr, f16: t.type === GGML_TYPE.F16 }); // F16 vectors are widened
  }
  const Q4X = cfg.arch === 'qwen4exp';
  q8('token_embd.weight', m.vocab, m.dim, p.tok);
  if (p.out !== p.tok) q8('output.weight', m.vocab, m.dim, p.out);
  if (Q4X) {
    const HR = cfg.hc.rank;
    q8('output_hc_down.weight', HR, m.hcDim, p.hcHd); q8('output_hc_up.weight', m.hcDim, HR, p.hcHu); f32('output_hc_norm.weight', p.hcHn, m.hcDim);
    if (cfg.ple) {
      const b = `blk.${cfg.ple.layer}.`;
      f32(b + 'ple_norm_key.weight', p.pleNk, m.hcDim); f32(b + 'ple_norm_query.weight', p.pleNq, m.hcDim);
      f32(b + 'ple_norm_conv.weight', p.pleNc, m.hcDim); f32(b + 'ple_conv1d.weight', p.pleCw, m.hcDim * cfg.ple.conv);
    }
  } else f32('output_norm.weight', p.outNorm, m.dim);
  const layerSets = p.layers.map((L, l) => [l, L]);
  if (p.mtp) {
    const b = `blk.${p.mtp.l}.nextn.`;
    layerSets.push([p.mtp.l, p.mtp.L]);
    q8(b + 'eh_proj.weight', m.dim, 2 * m.dim, p.mtp.eh); q8(b + 'hc_head_down.weight', cfg.hc.rank, m.hcDim, p.mtp.hd); q8(b + 'hc_head_up.weight', m.hcDim, cfg.hc.rank, p.mtp.hu);
    f32(b + 'enorm.weight', p.mtp.enorm, m.dim); f32(b + 'hnorm.weight', p.mtp.hnorm, m.hcDim); f32(b + 'hc_head_norm.weight', p.mtp.hn, m.hcDim);
  }
  for (const [l, L] of layerSets) {
    const b = `blk.${l}.`;
    if (Q4X) {
      const HR = cfg.hc.rank, HC = cfg.hc.n, M = cfg.moe;
      q8(b + 'hc_attn_down_inject.weight', HR + HC, m.hcDim, L.hcAd); q8(b + 'hc_attn_up.weight', m.hcDim, HR, L.hcAu);
      q8(b + 'hc_ffn_down_inject.weight', HR + HC, m.hcDim, L.hcFd); q8(b + 'hc_ffn_up.weight', m.hcDim, HR, L.hcFu);
      f32(b + 'hc_attn_norm.weight', L.hcAn, m.hcDim); f32(b + 'hc_ffn_norm.weight', L.hcFn, m.hcDim); f32(b + 'ffn_gate_inp_shexp.weight', L.shg, m.dim);
      q8(b + 'ffn_gate_inp.weight', M.nExpert, m.dim, L.router);
      q8(b + 'ffn_gate_exps.weight', M.nExpert * M.ffExp, m.dim, L.ge); q8(b + 'ffn_up_exps.weight', M.nExpert * M.ffExp, m.dim, L.ue);
      q8(b + 'ffn_down_exps.weight', M.nExpert * m.dim, M.ffExp, L.de);
      if (L.pk) { q8(b + 'ple_key.weight', m.hcDim, m.dim, L.pk); q8(b + 'ple_value.weight', m.dim, m.dim, L.pv); }
    } else f32(b + 'attn_norm.weight', L.attnNorm, m.dim);
    if (L.type === 1) {
      const S = m.ssm;
      for (const [name, rows] of inprojParts(cfg, l)) q8(name, rows, m.dim, L.inproj);
      q8(b + 'ssm_out.weight', m.dim, m.inner, L.o);
      f32(b + 'ssm_conv1d.weight', L.conv, 4 * S.convDim); // [convDim][4], transposed below
      f32(b + 'ssm_a', L.a, S.nV);
      f32(b + 'ssm_dt.bias', L.dtb, S.nV);
      f32(b + 'ssm_norm.weight', L.ssmNorm, S.headV);
    } else {
      q8(b + 'attn_q.weight', m.nHeads * m.qstride, m.dim, L.qkv);
      q8(b + 'attn_k.weight', m.kvdim, m.dim, L.qkv);
      q8(b + 'attn_v.weight', m.kvdim, m.dim, L.qkv);
      f32(b + 'attn_q_norm.weight', L.qNorm, m.headDim);
      f32(b + 'attn_k_norm.weight', L.kNorm, m.headDim);
      q8(b + 'attn_output.weight', m.dim, m.qdim, L.o);
      if (L.ix) {
        q8(b + 'indexer.k_proj.weight', cfg.indexer.keyLen, m.dim, L.ix); q8(b + 'indexer.q_proj.weight', cfg.indexer.heads * cfg.indexer.keyLen, m.dim, L.ix);
        f32(b + 'indexer.q_norm.weight', L.ixQn, cfg.indexer.keyLen); f32(b + 'indexer.k_norm.weight', L.ixKn, cfg.indexer.keyLen);
      }
    }
    if (Q4X) {
      q8(b + 'ffn_gate_shexp.weight', m.hidden, m.dim, L.gu); q8(b + 'ffn_up_shexp.weight', m.hidden, m.dim, L.gu);
      q8(b + 'ffn_down_shexp.weight', m.dim, m.hidden, L.down);
      continue;
    }
    f32(L.ffnNormName, L.ffnNorm, m.dim);
    q8(b + 'ffn_gate.weight', m.hidden, m.dim, L.gu);
    q8(b + 'ffn_up.weight', m.hidden, m.dim, L.gu);
    q8(b + 'ffn_down.weight', m.dim, m.hidden, L.down);
  }
  // Slabs: consecutive pieces (file order) whose span fits a staging slot are read with one call.
  pieces.sort((x, y) => x.off - y.off);
  for (const pc of pieces) total += pc.len;
  const slabs = [];
  for (const pc of pieces) {
    const s = slabs.at(-1);
    if (s && pc.off >= s.end && pc.off + pc.len - s.off <= p.stage) { s.pieces.push(pc); s.end = pc.off + pc.len; } else slabs.push({ off: pc.off, end: pc.off + pc.len, pieces: [pc] });
  }
  // SLOTS slabs in flight: read into a free slot, then repack / copy its pieces (the workers run
  // repacks in submission order; a slot is reused once all repacks reading it are done).
  const free = Array.from({ length: SLOTS }, (_, i) => p.staging + i * p.stage), waiters = [];
  const acquire = () => (free.length ? Promise.resolve(free.pop()) : new Promise((r) => waiters.push(r)));
  const release = (slot) => (waiters.length ? waiters.shift()(slot) : free.push(slot));
  const inflight = new Set();
  let failed = null;
  for (const s of slabs) {
    if (failed) break;
    signal?.throwIfAborted();
    const slot = await acquire();
    const job = (async () => {
      await timed('readMs', src.readInto(s.off, u8(slot, s.end - s.off)));
      const reps = [];
      for (const pc of s.pieces) {
        const at = slot + (pc.off - s.off);
        if (pc.requant) requantQ8(u8(at, pc.len), pc.requant.type, pc.cols);
        if (pc.repack) reps.push(timed('repackMs', run(pc.fn, [at, ...pc.repack, '$tid', '$n'], pc.mod)));
        else if (pc.f16) { const h = new Uint16Array(u8(at, pc.len).slice().buffer); new Float32Array(mem(), pc.dst, h.length).set(Array.from(h, f16ToF32)); }
        else u8(pc.dst, pc.len).set(u8(at, pc.len));
      }
      await Promise.all(reps);
      progress(s.pieces.reduce((a, pc) => a + pc.len, 0));
    })().catch((e) => { failed ??= e; }).finally(() => release(slot));
    inflight.add(job);
    job.finally(() => inflight.delete(job));
  }
  await Promise.all([...inflight]);
  if (failed) throw failed;  timings.tensorsMs = now() - tLoad;
  let t1 = now();

  // RoPE table: row pos = [cos(pos*f_i) | sin(pos*f_i)], f_i = theta^(-2i/rd), NeoX pairs (i, i+rd/2) of the
  // first rd dims of a head (rd = head_dim unless partial; Qwen3.5 text: M-RoPE with t = h = w = pos)
  const rd = m.ropeDims, half = rd / 2, rope = new Float32Array(mem(), p.rope, ctx * rd);
  const freq = Float64Array.from({ length: half }, (_, i) => Math.pow(cfg.ropeTheta, (-2 * i) / rd));
  for (let pos = 0; pos < ctx; pos++) {
    for (let i = 0; i < half; i++) {
      const a = pos * freq[i];
      rope[pos * rd + i] = Math.cos(a);
      rope[pos * rd + half + i] = Math.sin(a);
    }
  }
  // Gated DeltaNet conv taps: GGUF [channel][4] -> [4][channel] (the kernel runs over channels)
  for (const L of p.layers) {
    if (L.type !== 1) continue;
    const cd = m.ssm.convDim, w = new Float32Array(mem(), L.conv, 4 * cd), raw = w.slice();
    for (let c = 0; c < cd; c++) for (let i = 0; i < 4; i++) w[i * cd + c] = raw[c * 4 + i];
  }

  timings.ropeMs = now() - t1;

  // descriptor
  const di = new Int32Array(mem(), p.desc, 64), df = new Float32Array(mem(), p.desc, 64);
  di.fill(0); // The arena may contain scratch data left by kernel qualification.
  di.set([m.nLayers, m.dim, m.nHeads, m.nKvHeads, m.headDim, m.hidden, m.vocab, ctx], 0);
  df[8] = cfg.rmsEps;
  di[9] = VARIANTS[rt.variant];
  di[12] = p.outNorm; di[13] = p.rope; di[14] = p.kc; di[15] = p.vc;
  di[16] = p.qkv; di[17] = p.att; di[18] = p.proj; di[19] = p.gu; di[20] = p.logits;
  di[21] = p.tbase; di[22] = p.tstride; di[23] = p.layerRecs; df[24] = 1 / Math.sqrt(m.headDim);
  di.set([p.bx, p.bxq, p.bxs, p.bqkv, p.batt, p.bproj, p.bgu, tmax, p.t.xb, p.t.xq, p.t.xs, p.t.sc, p.btok], 25);
  di[40] = p.prof;
  di.set([m.qstride, m.qkvRows, m.ropeDims], 52); // 208..
  if (m.ssm) di.set([m.ssm.nK, m.ssm.nV, m.ssm.headK, m.ssm.headV, m.ssm.convDim, m.inprojRows, p.snap], 55); // 220..
  if (p.snap) new Int32Array(mem(), p.snap, 1)[0] = 0;
  // matrix records: one 16-byte {kind, q, s, end row} per segment, `slots` slots (see llm.wat); a segment in weight
  // memory k > 0 has kind + k * rt.kindStride (its kernels are table copy k, see runtime.js addWeightMemories)
  const rec = (M, slots = 1) => {
    if (M.segs.length > slots) throw new Error('too many segments');
    return Array.from({ length: slots }, (_, i) => {
      const g = M.segs[i];
      return g ? [g.kind + g.mem * rt.kindStride, g.q, g.s, g.end] : [0, 0, 0, 0];
    }).flat();
  };
  di.set(rec(p.tok), 44); // 176: token_embd
  di.set(rec(p.out), 48); // 192: lm_head
  const allLayers = [...p.layers, ...(p.mtp ? [p.mtp.L] : [])];
  const lr = new Int32Array(mem(), p.layerRecs, allLayers.length * 128);
  lr.fill(0); // records of matrices a layer doesn't have must read as empty (the arena may hold scratch data)
  allLayers.forEach((L, l) => {
    const o = l * 128;
    lr.set([L.attnNorm, L.qNorm ?? 0, L.kNorm ?? 0, L.ffnNorm], o);
    if (L.qkv) lr.set(rec(L.qkv, 3), o + 4);
    lr.set([...rec(L.o), ...rec(L.gu, 2), ...rec(L.down)], o + 16);
    lr.set([L.type, L.kvl], o + 32);
    if (L.type === 1) {
      lr.set([L.conv, L.a, L.dtb, L.ssmNorm, L.convState, L.ssmState], o + 34);
      lr.set(rec(L.inproj, 4), o + 40);
    }
    if (Q4X) {
      // Qwen4 fields (see the qwen4exp block of llm.wat): hc mixers, router, stacked experts (+ bytes per expert), PLE
      const M = cfg.moe, per = (X, rows) => { const k = X.segs[0].kind, r = rowOffsets(k, rows, X.cols); return [r.q, r.s]; };
      for (const X of [L.ge, L.ue, L.de]) if (X.segs.length !== 1) throw new Error('stacked experts must be one segment');
      lr.set([...rec(L.hcAd), ...rec(L.hcAu), ...rec(L.hcFd), ...rec(L.hcFu), ...rec(L.router), ...rec(L.ge), ...rec(L.ue), ...rec(L.de),
        L.hcAn, L.hcFn, L.shg, ...per(L.ge, M.ffExp), ...per(L.ue, M.ffExp), ...per(L.de, m.dim)], o + 64);
      if (L.pk) lr.set([...rec(L.pk), ...rec(L.pv)], o + 105);
      if (L.ix) lr.set([...rec(L.ix), L.ixQn, L.ixKn, L.ixK, L.ixP], o + 113); // 452..
    }
  });
  if (Q4X) {
    const q = new Int32Array(mem(), p.q4, 64), P = cfg.ple, M = cfg.moe;
    q.set([cfg.hc.n, cfg.hc.rank, M.nExpert, M.nUsed, M.ffExp, P ? P.layer : -1, P ? P.heads * P.headDim : 0, m.hcDim], 0);
    q.set([...rec(p.hcHd), ...rec(p.hcHu), p.hcHn, p.loi, p.hgate, p.rl, p.gu8, p.y8, p.pk ?? 0, p.pv ?? 0, p.pe ?? 0, p.pleHist ?? 0,
      p.pleNk ?? 0, p.pleNq ?? 0, p.pleNc ?? 0, p.pleCw ?? 0, p.t.res, p.t.xn, p.t.h8, p.t.recs, p.t.los, p.t.misc, p.proj2, P?.conv ?? 0, P?.nGram ?? 0], 8);
    q.set(p.qb, 40); // 160..240: batched prefill buffers
    const Q = qsaPlan(cfg, ctx);
    if (Q) {
      const qi = new Int32Array(mem(), p.qsa, 16), qf = new Float32Array(mem(), p.qsa, 16);
      qi.set([Q.ntop, Q.R, Q.D, Q.NH, Q.first, p.qsaSc, p.qsaScStride, p.qsaSel, p.qsaSelStride, p.qsaN, p.qsaY, p.t.gb - p.t.sc, p.qsaQ, 0, Q.nsel, 0]);
      qf[13] = 1 / Math.sqrt(Q.D);
      q[62] = p.qsa; // 248
    } else q[62] = 0;
    if (p.mtp) {
      const mb = new Int32Array(mem(), p.mtpBlk, 64);
      mb.fill(0);
      mb.set([...rec(p.mtp.eh), ...rec(p.mtp.hd), ...rec(p.mtp.hu), p.mtp.enorm, p.mtp.hnorm, p.mtp.hn, p.layerRecs + p.mtp.l * 512, p.mtpH, p.mtpHO, p.mtpEH], 0);
      q[63] = p.mtpBlk; // 252
    } else q[63] = 0;
    di[63] = p.q4; // 252
  }

  const memorySizes = mems.map((x) => x.buffer.byteLength), memoryBytes = memorySizes.reduce((a, b) => a + b, 0);
  const weightBytes = p.weightBytes, kvBytes = 2 * p.kvBytes;
  return {
    cfg, plan: p, desc: p.desc, logits: p.logits, btok: p.btok, timings, bytesRead: loaded,
    memoryBytes, memorySizes, weightBytes, kvBytes, stateBytes: p.stateBytes, checkpointBytes: p.slots * p.stateBytes, stateSlots: p.slots,
    scratchBytes: memoryBytes - weightBytes - kvBytes,
  };
}
