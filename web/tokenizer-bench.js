// Tokenizer microbenchmark core, shared by the Node driver (scripts/tokenizer-bench.mjs) and the browser page
// (web/tokenizer-bench.html): encode / decode throughput of src/js/tokenizer.js vs input size and content type.
// Measurement only; it doesn't change the tokenizer (it clears its pre-token cache between cold runs).

export const SIZES = [1024, 4096, 16384, 65536, 262144];
export const TEXT_CATS = ['prose-en', 'html-raw', 'html-min', 'html-pretty', 'code', 'json', 'cjk'];
export const ADV_CATS = ['adv-letters', 'adv-base64', 'adv-spaces', 'adv-space-run', 'adv-digits', 'adv-punct', 'adv-repeat'];
export const CATS = [...TEXT_CATS, ...ADV_CATS];
const now = () => performance.now();

/** Deterministic PRNG (mulberry32). */
function rng(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const randStr = (n, alphabet, seed) => {
  const r = rng(seed);
  let s = '';
  for (let i = 0; i < n; i++) s += alphabet[(r() * alphabet.length) | 0];
  return s;
};
function base64(n, seed) {
  const r = rng(seed), bytes = new Uint8Array(Math.ceil((n * 3) / 4));
  for (let i = 0; i < bytes.length; i++) bytes[i] = (r() * 256) | 0;
  let bin = '';
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin).slice(0, n);
}

function spaceRuns(n, seed) {
  const r = rng(seed), parts = [];
  for (let len = 0; len < n; ) {
    const p = ' '.repeat(16 + ((r() * 4080) | 0)) + randStr(3 + ((r() * 6) | 0), 'abcdefghijklmnopqrstuvwxyz', (r() * 1e9) | 0) + (r() < 0.5 ? '\n' : '');
    parts.push(p);
    len += p.length;
  }
  return parts.join('');
}

/** Collapse whitespace between and inside tags (minified HTML). */
export const minifyHtml = (h) => h.replace(/>\s+</g, '><').replace(/\s{2,}/g, ' ');
/** One tag per line, two-space indent per open element (pretty-printed HTML). */
export function prettyHtml(h) {
  const VOID = /^(area|base|br|col|embed|hr|img|input|link|meta|source|track|wbr|!doctype|!--)/i;
  const out = [];
  let depth = 0;
  for (const part of minifyHtml(h).split(/(<[^>]+>)/)) {
    if (!part || !part.trim()) continue;
    if (part[0] === '<') {
      const close = part[1] === '/', name = part.slice(close ? 2 : 1).match(/^[!\w-]+/)?.[0] ?? '';
      if (close) depth = Math.max(0, depth - 1);
      out.push('  '.repeat(depth) + part);
      if (!close && !VOID.test(name) && !part.endsWith('/>')) depth++;
    } else out.push('  '.repeat(depth) + part.trim());
  }
  return out.join('\n');
}

/**
 * The base text of each category (long enough for the largest size), from sources:
 * { prose: string, html: string, code: string, json: string, cjk: string }. Adversarial ones are synthetic.
 */
export function baseTexts(src, maxChars = 4e6) {
  const t = {
    'prose-en': src.prose, 'html-raw': src.html, 'html-min': minifyHtml(src.html), 'html-pretty': prettyHtml(src.html),
    code: src.code, json: src.json, cjk: src.cjk,
  };
  const n = Math.min(maxChars, 3e6);
  Object.assign(t, {
    'adv-letters': randStr(n, 'abcdefghijklmnopqrstuvwxyz', 1), // one pre-token: a single huge BPE word
    'adv-base64': base64(n, 2), // data-URI-like blob: letter runs split by digits and +/
    'adv-spaces': spaceRuns(n, 5), // whitespace runs of 16-4096 spaces between short words (padding, indentation)
    'adv-space-run': ' '.repeat(1e6), // one 1M-character whitespace run (one pre-token of ~8K tokens)
    'adv-digits': randStr(n, '0123456789', 3), // one pre-token per digit
    'adv-punct': randStr(n, '!#$%&()*+,-./:;<=>?@[]^_{|}~', 4), // one huge punctuation pre-token
    'adv-repeat': 'a'.repeat(n), // one huge pre-token with many identical merges
  });
  return t;
}

const cutAt = (s, n) => {
  if (n >= s.length) return s;
  const c = s.charCodeAt(n - 1);
  return s.slice(0, c >= 0xd800 && c < 0xdc00 ? n - 1 : n); // don't split a surrogate pair
};

/** Prefix of `text` of about `target` tokens (chars/token estimated from a sample, then corrected once). */
export function sizedInput(tok, text, target) {
  const sample = cutAt(text, Math.min(text.length, 200000));
  tok.cache.clear();
  const cpt = sample.length / Math.max(1, tok.encode(sample, { allowSpecial: false }).length);
  let chars = Math.round(target * cpt);
  if (chars > text.length) return { text, short: true };
  // correct with a cheap estimate on the actual prefix when it fits the sample
  if (chars <= sample.length) {
    const got = tok.encode(cutAt(text, chars), { allowSpecial: false }).length;
    chars = Math.round((chars * target) / Math.max(1, got));
  }
  return { text: cutAt(text, Math.min(chars, text.length)), short: chars > text.length };
}

const median = (a) => { const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const repsFor = (tokens) => (tokens <= 20000 ? 9 : tokens <= 80000 ? 7 : 5);

/**
 * Benchmark one input. Cold = pre-token cache cleared before each run (a new page: nothing cached), warm = the same
 * text again (cache filled). Breakdown on cold runs: NFC normalize, pre-tokenizer regex alone, rest (byte mapping +
 * BPE + cache + id copy) = total - nfc - regex.
 */
export function benchInput(tok, text, { reps } = {}) {
  const opts = { allowSpecial: false };
  tok.cache.clear();
  const t00 = now();
  const ids = tok.encode(text, opts);
  const first = now() - t00;
  reps ??= first > 5000 ? 2 : first > 1000 ? 3 : repsFor(ids.length);
  const cold = [], warm = [], nfc = [], regex = [];
  for (let r = 0; r < reps; r++) {
    tok.cache.clear();
    let t0 = now();
    tok.encode(text, opts);
    cold.push(now() - t0);
    t0 = now();
    tok.encode(text, opts);
    warm.push(now() - t0);
    t0 = now();
    const norm = text.normalize('NFC');
    nfc.push(now() - t0);
    t0 = now();
    let n = 0;
    const re = new RegExp(tok.preRe.source, 'gu');
    for (const _ of norm.matchAll(re)) n++;
    regex.push(now() - t0);
    if (!n && text.length) throw new Error('regex matched nothing');
  }
  // decode: whole sequence at once, and streaming (one push per token, as during generation)
  const dec = [], stream = [];
  for (let r = 0; r < Math.min(reps, 3); r++) {
    tok.decodeCache.fill(undefined);
    let t0 = now();
    const s = tok.decode(ids);
    dec.push(now() - t0);
    if (r === 0 && s.normalize('NFC') !== text.normalize('NFC')) throw new Error('decode(encode(x)) != x');
    tok.decodeCache.fill(undefined);
    const d = tok.createDecoder();
    t0 = now();
    for (const id of ids) d.push(id);
    d.flush();
    stream.push(now() - t0);
  }
  tok.cache.clear();
  const m = (a) => +median(a).toFixed(3);
  const coldMs = m(cold);
  return {
    chars: text.length, utf8Bytes: new TextEncoder().encode(text).length, tokens: ids.length, reps,
    coldMs, warmMs: m(warm), nfcMs: m(nfc), regexMs: m(regex), restMs: +(coldMs - m(nfc) - m(regex)).toFixed(3),
    coldMin: +Math.min(...cold).toFixed(3), coldMax: +Math.max(...cold).toFixed(3), coldAll: cold.map((x) => +x.toFixed(3)),
    tokPerS: Math.round((ids.length * 1000) / coldMs), warmTokPerS: Math.round((ids.length * 1000) / m(warm)),
    usPerTok: +((coldMs * 1000) / ids.length).toFixed(3),
    decodeMs: m(dec), streamUsPerTok: +((m(stream) * 1000) / ids.length).toFixed(3),
  };
}

/** Full sweep: every category × size. onRow(row) after each. */
export async function runSweep(tok, bases, { sizes = SIZES, cats = CATS, onRow = () => {}, yieldFn = async () => {} } = {}) {
  // JIT warm-up on a mid-size mixed text
  for (const c of ['prose-en', 'html-raw', 'code']) if (bases[c]) tok.encode(bases[c].slice(0, 50000), { allowSpecial: false });
  const rows = [];
  for (const cat of cats) {
    if (!bases[cat]) continue;
    for (const target of sizes) {
      const { text, short } = sizedInput(tok, bases[cat], target);
      const row = { cat, target, ...(short ? { short: true } : {}), ...benchInput(tok, text) };
      rows.push(row);
      onRow(row);
      await yieldFn();
      if (short) break;
    }
  }
  return rows;
}

/** Tokenizer build cost from GGUF metadata (what createEngine pays at load), median of reps. */
export function benchBuild(Tokenizer, metadata, reps = 5) {
  const t = [];
  let tok;
  for (let r = 0; r < reps; r++) { const t0 = now(); tok = Tokenizer.fromGGUF(metadata); t.push(now() - t0); }
  return { vocab: tok.vocabSize, merges: metadata.get('tokenizer.ggml.merges').length, pre: tok.pre, buildMs: +median(t).toFixed(1), buildMin: +Math.min(...t).toFixed(1) };
}
