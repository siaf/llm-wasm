// Byte-level BPE tokenizer for Qwen2/Qwen3, built from GGUF tokenizer metadata.

const TOKEN_TYPE = { NORMAL: 1, UNKNOWN: 2, CONTROL: 3, USER_DEFINED: 4, UNUSED: 5, BYTE: 6 };

// Qwen2 pre-tokenizer split pattern (HF tokenizer.json / llama.cpp "qwen2"):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// rewritten without inline (?i:) and with \s as Unicode White_Space (Oniguruma semantics).
// Qwen3.5 ("qwen35") puts combining marks into letter runs: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ and
// ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35).
const S = '\\p{White_Space}';
const preSource = (marks) => {
  const L = marks ? '[\\p{L}\\p{M}]' : '\\p{L}', M = marks ? '\\p{M}' : '';
  return "'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])" +
    `|[^\\r\\n\\p{L}\\p{N}]?${L}+` +
    '|\\p{N}' +
    `| ?[^${S}\\p{L}${M}\\p{N}]+[\\r\\n]*` +
    `|${S}*[\\r\\n]+` +
    `|${S}+(?!\\P{White_Space})` +
    `|${S}+`;
};
const PRETOKENIZE_SOURCE = preSource(false);
const PRETOKENIZERS = { qwen2: PRETOKENIZE_SOURCE, qwen35: preSource(true), qwen4: preSource(true) }; // llama.cpp: qwen4 = QWEN35

function bytesToUnicode() {
  const bs = [];
  for (let i = 0x21; i <= 0x7e; i++) bs.push(i);
  for (let i = 0xa1; i <= 0xac; i++) bs.push(i);
  for (let i = 0xae; i <= 0xff; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n++);
    }
  }
  const enc = new Array(256);
  const dec = new Map();
  for (let i = 0; i < bs.length; i++) {
    enc[bs[i]] = String.fromCharCode(cs[i]);
    dec.set(cs[i], bs[i]);
  }
  return { enc, dec };
}

const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

// Min-heap of [rank, pos, left, right] candidate merges.
class Heap {
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  less(x, y) { return x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]); }
  push(v) {
    const a = this.a;
    a.push(v);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!this.less(a[i], a[p])) break;
      [a[i], a[p]] = [a[p], a[i]];
      i = p;
    }
  }
  pop() {
    const a = this.a;
    const top = a[0];
    const last = a.pop();
    if (a.length) {
      a[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < a.length && this.less(a[l], a[m])) m = l;
        if (r < a.length && this.less(a[r], a[m])) m = r;
        if (m === i) break;
        [a[i], a[m]] = [a[m], a[i]];
        i = m;
      }
    }
    return top;
  }
}

export class Tokenizer {
  /**
   * @param {{tokens: string[], merges: string[], tokenTypes?: ArrayLike<number>, pre?: string}} opts
   */
  constructor({ tokens, merges, tokenTypes, pre = 'qwen2', eosId, bosId }) {
    if (!PRETOKENIZERS[pre]) throw new Error(`Unsupported pre-tokenizer "${pre}" (expected ${Object.keys(PRETOKENIZERS).join(' or ')})`);
    this.pre = pre;
    this.tokens = tokens;
    this.tokenTypes = tokenTypes ?? new Uint8Array(tokens.length).fill(TOKEN_TYPE.NORMAL);
    this.eosId = eosId;
    this.bosId = bosId;
    this.vocab = new Map();
    for (let i = 0; i < tokens.length; i++) this.vocab.set(tokens[i], i);
    this.ranks = new Map();
    for (let i = 0; i < merges.length; i++) this.ranks.set(merges[i], i);

    const { enc, dec } = bytesToUnicode();
    this.byteEnc = enc;
    this.byteDec = dec;

    // Control tokens are only matched with allowSpecial; user-defined ones (e.g. <think>) always are.
    const control = [], userDefined = [];
    for (let i = 0; i < tokens.length; i++) {
      const t = this.tokenTypes[i];
      if (t === TOKEN_TYPE.CONTROL) control.push(tokens[i]);
      else if (t === TOKEN_TYPE.USER_DEFINED) userDefined.push(tokens[i]);
    }
    const mk = (list) => {
      if (!list.length) return null;
      list = [...list].sort((a, b) => b.length - a.length);
      return new RegExp(list.map(escapeRe).join('|'), 'g');
    };
    this.specialRe = mk([...control, ...userDefined]);
    this.userDefinedRe = mk(userDefined);
    this.preRe = new RegExp(PRETOKENIZERS[pre], 'gu');
    this.cache = new Map();
    this.decodeCache = new Array(tokens.length);
    this.utf8 = new TextEncoder();
  }

  static fromGGUF(metadata) {
    const get = (k) => (metadata instanceof Map ? metadata.get(k) : metadata[k]);
    const model = get('tokenizer.ggml.model');
    if (model !== 'gpt2') throw new Error(`Unsupported tokenizer model "${model}" (expected gpt2 BPE)`);
    return new Tokenizer({
      tokens: get('tokenizer.ggml.tokens'),
      merges: get('tokenizer.ggml.merges'),
      tokenTypes: get('tokenizer.ggml.token_type'),
      pre: get('tokenizer.ggml.pre') ?? 'qwen2',
      eosId: get('tokenizer.ggml.eos_token_id'),
      bosId: get('tokenizer.ggml.bos_token_id'),
    });
  }

  get vocabSize() { return this.tokens.length; }

  tokenToId(token) { return this.vocab.get(token); }
  idToToken(id) { return this.tokens[id]; }
  isSpecial(id) {
    const t = this.tokenTypes[id];
    return t === TOKEN_TYPE.CONTROL || t === TOKEN_TYPE.USER_DEFINED || t === TOKEN_TYPE.UNUSED;
  }

  /** Encode text to token ids. With allowSpecial, control tokens like <|im_start|> in the text are matched atomically. */
  encode(text, { allowSpecial = true } = {}) {
    const out = [];
    const re = allowSpecial ? this.specialRe : this.userDefinedRe;
    if (!re) {
      this._encodeOrdinary(text, out);
      return out;
    }
    re.lastIndex = 0;
    let last = 0;
    for (let m; (m = re.exec(text)); ) {
      if (m.index > last) this._encodeOrdinary(text.slice(last, m.index), out);
      out.push(this.vocab.get(m[0]));
      last = m.index + m[0].length;
    }
    if (last < text.length) this._encodeOrdinary(text.slice(last), out);
    return out;
  }

  _encodeOrdinary(text, out) {
    text = text.normalize('NFC');
    this.preRe.lastIndex = 0;
    for (const m of text.matchAll(this.preRe)) {
      const piece = m[0];
      let ids = this.cache.get(piece);
      if (!ids) {
        let mapped = '';
        for (const b of this.utf8.encode(piece)) mapped += this.byteEnc[b];
        ids = this._bpe(mapped);
        if (this.cache.size > 50000) this.cache.clear();
        this.cache.set(piece, ids);
      }
      for (const id of ids) out.push(id);
    }
  }

  _bpe(word) {
    const n = word.length; // byte-mapped chars are all in the BMP
    if (n === 1) return [this.vocab.get(word)];
    const sym = word.split('');
    const next = new Int32Array(n), prev = new Int32Array(n);
    for (let i = 0; i < n; i++) { prev[i] = i - 1; next[i] = i + 1 < n ? i + 1 : -1; }
    const heap = new Heap();
    const tryPush = (l) => {
      const r = next[l];
      if (r < 0) return;
      const rank = this.ranks.get(sym[l] + ' ' + sym[r]);
      if (rank !== undefined) heap.push([rank, l, sym[l], sym[r]]);
    };
    for (let i = 0; i < n - 1; i++) tryPush(i);
    while (heap.size) {
      const [, l, ls, rs] = heap.pop();
      const r = next[l];
      // Skip stale entries whose symbols have since been merged.
      if (sym[l] !== ls || r < 0 || sym[r] !== rs) continue;
      sym[l] = ls + rs;
      sym[r] = null;
      next[l] = next[r];
      if (next[r] >= 0) prev[next[r]] = l;
      if (prev[l] >= 0) tryPush(prev[l]);
      tryPush(l);
    }
    const ids = [];
    for (let i = 0; i >= 0; i = next[i]) {
      const id = this.vocab.get(sym[i]);
      if (id !== undefined) ids.push(id);
      else for (const ch of sym[i]) ids.push(this.vocab.get(ch));
    }
    return ids;
  }

  /** Raw UTF-8 bytes of a token (special tokens yield their literal text). */
  tokenBytes(id) {
    let b = this.decodeCache[id];
    if (b) return b;
    const tok = this.tokens[id];
    if (tok === undefined) throw new RangeError(`token id ${id} out of range`);
    if (this.isSpecial(id)) b = this.utf8.encode(tok);
    else {
      b = new Uint8Array(tok.length);
      for (let i = 0; i < tok.length; i++) b[i] = this.byteDec.get(tok.charCodeAt(i)) ?? 0x3f;
    }
    this.decodeCache[id] = b;
    return b;
  }

  /** Decode ids to a string. skipSpecial drops control/user-defined tokens. */
  decode(ids, { skipSpecial = false } = {}) {
    const parts = [];
    let len = 0;
    for (const id of ids) {
      if (skipSpecial && this.isSpecial(id)) continue;
      const b = this.tokenBytes(id);
      parts.push(b);
      len += b.length;
    }
    const all = new Uint8Array(len);
    let o = 0;
    for (const p of parts) { all.set(p, o); o += p.length; }
    return new TextDecoder().decode(all);
  }

  /** Streaming decoder: push(id) returns newly completed text, holding back partial UTF-8 sequences. */
  createDecoder({ skipSpecial = false } = {}) {
    const td = new TextDecoder('utf-8');
    return {
      push: (id) => (skipSpecial && this.isSpecial(id) ? '' : td.decode(this.tokenBytes(id), { stream: true })),
      flush: () => td.decode(),
    };
  }
}

export { TOKEN_TYPE, PRETOKENIZE_SOURCE, PRETOKENIZERS };
