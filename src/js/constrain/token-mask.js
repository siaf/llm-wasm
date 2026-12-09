// Vocabulary byte trie + grammar-driven token masks.
//
// All non-special tokens are sorted by their bytes and stored in a trie (typed arrays); every
// trie node covers a contiguous range of the sorted tokens. A mask for a grammar state is a DFS
// over the trie that advances the state byte by byte and prunes a subtree as soon as the state
// rejects its prefix, so structural states (after `{`, inside a key or a number, ...) touch only
// a handful of nodes. Inside a free string almost every token is allowed: the subtree's range is
// scanned linearly, and only tokens containing `"`, `\` or a control byte (precomputed) are
// simulated. Masks are cached per grammar state key.
import { adv, advBytes, inFreeString, stateKey, K } from './json-grammar.js';

const tries = new WeakMap();

/** Build (once per tokenizer, cached) the byte trie over all non-special tokens. */
export function getTokenTrie(tokenizer) {
  let t = tries.get(tokenizer);
  if (!t) { t = buildTrie(tokenizer); tries.set(tokenizer, t); }
  return t;
}

function buildTrie(tok) {
  const t0 = performance.now();
  const V = tok.vocabSize, list = [];
  for (let id = 0; id < V; id++) {
    if (tok.isSpecial(id)) continue;
    const b = tok.tokenBytes(id);
    if (b.length) list.push({ id, b, s: String.fromCharCode.apply(null, b) });
  }
  list.sort((x, y) => (x.s < y.s ? -1 : x.s > y.s ? 1 : x.id - y.id));
  const n = list.length;
  const sorted = new Int32Array(n), bytes = new Array(n), lastSpecial = new Int16Array(n);
  let nodes = 1;
  for (let j = 0; j < n; j++) {
    const b = list[j].b;
    sorted[j] = list[j].id;
    bytes[j] = b;
    let ls = -1;
    for (let k = 0; k < b.length; k++) if (b[k] === 0x22 || b[k] === 0x5c || b[k] < 0x20) ls = k;
    lastSpecial[j] = ls;
    nodes += b.length - (j ? lcp(bytes[j - 1], b) : 0);
  }
  const first = new Int32Array(nodes).fill(-1), next = new Int32Array(nodes).fill(-1), last = new Int32Array(nodes).fill(-1);
  const byte = new Uint8Array(nodes), lo = new Int32Array(nodes), hi = new Int32Array(nodes), term = new Int32Array(nodes);
  let count = 1;
  const path = [0];
  for (let j = 0; j < n; j++) {
    const b = bytes[j], l = j ? lcp(bytes[j - 1], b) : 0;
    while (path.length > l + 1) hi[path.pop()] = j;
    for (let d = l; d < b.length; d++) {
      const parent = path[d], c = count++;
      byte[c] = b[d];
      lo[c] = j;
      if (last[parent] < 0) first[parent] = c; else next[last[parent]] = c;
      last[parent] = c;
      path.push(c);
    }
    term[path[b.length]]++;
  }
  while (path.length) hi[path.pop()] = n;
  // for free-string states: tokens that need simulating, and tokens never allowed in a JSON body
  const quoted = [];
  for (let j = 0; j < n; j++) if (lastSpecial[j] >= 0) quoted.push(j);
  const inTrie = new Uint8Array(V);
  for (let j = 0; j < n; j++) inTrie[sorted[j]] = 1;
  const never = [];
  for (let id = 0; id < V; id++) if (!inTrie[id]) never.push(id);
  return {
    first, next, byte, lo, hi, term, sorted, bytes, lastSpecial, nodes: count, tokens: n, vocabSize: V,
    quoted: Int32Array.from(quoted), never: Int32Array.from(never), buildMs: performance.now() - t0,
  };
}

function lcp(a, b) {
  const m = Math.min(a.length, b.length);
  let i = 0;
  while (i < m && a[i] === b[i]) i++;
  return i;
}

/** Ids of all non-special tokens whose bytes are accepted from grammar state f (byte-exact). */
export function allowedTokens(trie, f) {
  const { first, next, byte, lo, hi, term, sorted, bytes, lastSpecial } = trie;
  const out = [];
  const scan = (node, g, depth) => {
    for (let j = lo[node] + (node ? term[node] : 0); j < hi[node]; j++) {
      if (lastSpecial[j] < depth) { out.push(sorted[j]); continue; }
      const b = bytes[j];
      let h = g;
      for (let k = depth; k < b.length && h; k++) h = adv(h, b[k]);
      if (h) out.push(sorted[j]);
    }
  };
  const visit = (node, g, depth) => {
    if (inFreeString(g)) { scan(node, g, depth); return; }
    for (let c = first[node]; c >= 0; c = next[c]) {
      const h = adv(g, byte[c]);
      if (!h) continue;
      for (let j = lo[c], e = lo[c] + term[c]; j < e; j++) out.push(sorted[j]);
      if (first[c] >= 0) visit(c, h, depth + 1);
    }
  };
  visit(0, f, 0);
  return out;
}

/**
 * Grammar-state -> token mask, with a cache. `extra(f)` may add special token ids (e.g. the
 * closing tag once the grammar is complete).
 */
export function createMasker(tokenizer, { maxCache = 2048 } = {}) {
  const trie = getTokenTrie(tokenizer);
  const cache = new Map();
  const stats = { masks: 0, hits: 0, buildMs: 0 };
  function maskFor(f, extraIds = []) {
    const key = stateKey(f) + (extraIds.length ? '+' + extraIds.join(',') : '');
    let m = cache.get(key);
    if (m) { stats.hits++; return m; }
    const t0 = performance.now();
    const V = trie.vocabSize;
    if (inFreeString(f) && !extraIds.length) {
      // plain tokens all continue the string: deny = never-allowed + rejected quote/escape tokens
      const deny = Array.from(trie.never);
      for (const j of trie.quoted) if (!advBytes(f, trie.bytes[j])) deny.push(trie.sorted[j]);
      m = { deny: Int32Array.from(deny), size: V - deny.length, vocabSize: V };
    } else {
      const allow = f.k === K.DONE ? [] : allowedTokens(trie, f);
      for (const id of extraIds) allow.push(id);
      if (allow.length > V / 2) {
        const bits = new Uint8Array(V);
        for (const id of allow) bits[id] = 1;
        const deny = [];
        for (let i = 0; i < V; i++) if (!bits[i]) deny.push(i);
        m = { deny: Int32Array.from(deny), size: allow.length, vocabSize: V };
      } else m = { allow: Int32Array.from(allow), size: allow.length };
    }
    if (cache.size >= maxCache) cache.clear();
    cache.set(key, m);
    stats.masks++;
    stats.buildMs += performance.now() - t0;
    return m;
  }
  return { trie, maskFor, stats, cache };
}

/** Apply a mask (from maskFor or {allow: ids}) to logits in place: disallowed entries -> -Infinity. */
export function applyMask(logits, m) {
  if (m.deny) {
    const d = m.deny;
    for (let i = 0; i < d.length; i++) logits[d[i]] = -Infinity;
    // rows beyond the tokenizer vocab (padded output matrix) are never allowed
    if (m.vocabSize < logits.length) logits.fill(-Infinity, m.vocabSize);
    return;
  }
  const a = m.allow, vals = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) vals[i] = logits[a[i]];
  logits.fill(-Infinity);
  for (let i = 0; i < a.length; i++) logits[a[i]] = vals[i];
}

/**
 * The mask as a bitset over the model's V output rows (bit id set = allowed; for a masked argmax on the device).
 * Cached on the mask object (masks are cached per grammar state, so each state builds its bitset once).
 */
export function maskBits(m, V) {
  if (m.bits?.V === V) return m.bits.words;
  const words = new Uint32Array(Math.ceil(V / 32));
  if (m.deny) {
    const n = Math.min(V, m.vocabSize ?? V);
    words.fill(0xffffffff, 0, n >>> 5);
    for (let i = n & ~31; i < n; i++) words[i >>> 5] |= 1 << (i & 31);
    for (const id of m.deny) if (id < V) words[id >>> 5] &= ~(1 << (id & 31));
  } else for (const id of m.allow) if (id < V) words[id >>> 5] |= 1 << (id & 31);
  m.bits = { V, words };
  return words;
}
