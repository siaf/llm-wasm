// PLE (per-layer n-gram embeddings, Qwen4 / qwen4exp): each token's 16 hashed rows of the IQ4_NL table
// per_layer_token_embd (11 GB, never loaded whole) are read from the model file on demand. Used by both backends.
import { pleRows, GGML_TYPES } from './gguf.js';
import { dequantRow, ggufRowBytes, DEQUANT_ROW_TYPES } from './quants-ref.js';

/** The n-gram table tensor, if its type can be read row by row; else throws. engine.js checks it while reading the header,
 *  so an unsupported table fails before the weights load, not at the first token. */
export function checkPleTable(header) {
  const t = header.tensorMap.get('per_layer_token_embd.weight');
  if (!t) throw new Error('missing tensor per_layer_token_embd.weight');
  if (!DEQUANT_ROW_TYPES.has(t.type)) {
    const names = [...DEQUANT_ROW_TYPES].map((k) => GGML_TYPES[k].name).join(', ');
    throw new Error(`per_layer_token_embd.weight: ${GGML_TYPES[t.type]?.name ?? `type ${t.type}`} n-gram tables are not supported (supported: ${names})`);
  }
  return t;
}

/**
 * @param src model source ({ readInto(offset, u8) }, open while generating)
 * @returns { embed(tokens, pos0) -> Float32Array [tokens.length][heads * headDim], prefetch(tokens, pos0) }  (positions in
 *   order; prefix reuse may rewind pos0: the tokens before it, needed as n-gram predecessors, are kept by position;
 *   prefetch reads the rows of the next positions into the cache, e.g. while the previous batch computes)
 */
export function createPleReader(src, header, cfg, ctx, { cacheRows = 65536, concurrency = 6, gap = 64 * 1024 } = {}) {
  const P = cfg.ple, t = checkPleTable(header);
  const rb = ggufRowBytes(t.type, P.headDim), width = P.heads * P.headDim;
  const tokAt = new Int32Array(ctx).fill(-1), cache = new Map();
  // Every prompt token needs 16 hashed rows, so a prefill would otherwise issue thousands of reads at once (one HTTP
  // Range request each on a URL source: browsers reject such bursts, "Failed to fetch"). Rows missing from the cache
  // are deduplicated, sorted, merged into ranges when they lie within `gap` bytes, and read `concurrency` at a time.
  async function load(rows) {
    const ranges = [], got = new Map();
    for (const r of rows) {
      const last = ranges.at(-1);
      if (last && (r - last.end) * rb <= gap) { last.end = r; last.rows.push(r); } else ranges.push({ start: r, end: r, rows: [r] });
    }
    // sources with readMany (HTTP: one multi-range request) take up to 64 ranges per call, e.g. a decode token's 16 rows
    const per = src.readMany ? 64 : 1, batches = [];
    for (let i = 0; i < ranges.length; i += per) batches.push(ranges.slice(i, i + per));
    let next = 0;
    const worker = async () => {
      while (next < batches.length) {
        const gs = batches[next++].map((g) => ({ g, offset: t.offset + g.start * rb, dst: new Uint8Array((g.end - g.start + 1) * rb) }));
        await (gs.length > 1 ? src.readMany(gs.map(({ offset, dst }) => ({ offset, dst }))) : src.readInto(gs[0].offset, gs[0].dst));
        for (const { g, dst } of gs) for (const r of g.rows) got.set(r, dequantRow(t.type, dst, (r - g.start) * rb, P.headDim));
      }
    };
    await Promise.all(Array.from({ length: Math.min(concurrency, batches.length) }, worker));
    return got;
  }
  // (row, offset in the output) of every head of tokens at pos0..; records the tokens by position
  function rowsOf(tokens, pos0) {
    const want = [];
    tokens.forEach((id, i) => { tokAt[pos0 + i] = id < 0 ? P.image : id; }); // image tokens hash as the image token id
    for (let i = 0; i < tokens.length; i++) {
      const p = pos0 + i, prev = Array.from({ length: P.nGram - 1 }, (_, s) => (p - s - 1 >= 0 ? tokAt[p - s - 1] : -1));
      pleRows(P, tokAt[p], prev).forEach((r, h) => want.push([r, i * width + h * P.headDim]));
    }
    return want;
  }
  const missingOf = (want) => [...new Set(want.map(([r]) => r).filter((r) => !cache.has(r)))].sort((a, b) => a - b);
  let pending = null; // a prefetch in flight
  return {
    width,
    /** The token at each position (n-gram contexts), for sessions (engine.js): a copy of [0, n) / restore from `from` on */
    history: (n) => tokAt.slice(0, n),
    setHistory(h, from = 0) { tokAt.set(h.subarray(from), from); tokAt.fill(-1, h.length); },
    prefetch(tokens, pos0) {
      const before = pending;
      pending = (async () => {
        await before;
        const missing = missingOf(rowsOf(tokens, pos0));
        if (missing.length) for (const [r, v] of await load(missing)) cache.set(r, v);
      })().catch(() => {}); // a failed read is retried by embed
      return pending;
    },
    async embed(tokens, pos0) {
      await pending;
      const E = new Float32Array(tokens.length * width), want = rowsOf(tokens, pos0);
      const missing = missingOf(want);
      const got = missing.length ? await load(missing) : new Map();
      for (const [r, off] of want) {
        const v = got.get(r) ?? cache.get(r);
        E.set(v, off);
        cache.delete(r); // LRU touch / insert
        cache.set(r, v);
      }
      while (cache.size > cacheRows) cache.delete(cache.keys().next().value);
      return E;
    },
  };
}
