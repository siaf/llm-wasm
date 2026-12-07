// Built-in demo tools in the registry format used by agent.js:
//   {name, description, parameters /* JSON schema */, call(args, {signal}) -> string | object}
//
// fetch_page_text: in browsers the fetch is subject to CORS (most sites don't allow cross-origin
// reads; it works for CORS-enabled pages or through a proxy you control); in Node it works for any URL.

// ---- calculator: a small recursive-descent parser (never eval) ----

const FUNCS = {
  sqrt: Math.sqrt, cbrt: Math.cbrt, abs: Math.abs, round: Math.round, floor: Math.floor, ceil: Math.ceil,
  sin: Math.sin, cos: Math.cos, tan: Math.tan, asin: Math.asin, acos: Math.acos, atan: Math.atan,
  exp: Math.exp, ln: Math.log, log: Math.log10, log10: Math.log10, log2: Math.log2,
  min: Math.min, max: Math.max, pow: Math.pow,
};
const CONSTS = { pi: Math.PI, e: Math.E, tau: 2 * Math.PI };

/** Evaluate an arithmetic expression: numbers, + - * / % ^ (or **), parentheses, unary minus, postfix %, functions (sqrt, ln, log, min, max, ...), pi, e. */
export function evaluateExpression(src) {
  const s = String(src).replace(/[×✕]/g, '*').replace(/÷/g, '/').replace(/−/g, '-').replace(/(\d),(?=\d{3}\b)/g, '$1');
  let i = 0;
  const ws = () => { while (i < s.length && /\s/.test(s[i])) i++; };
  const peek = () => { ws(); return s[i]; };
  const fail = (msg) => { throw new Error(`${msg} at position ${i} in "${s}"`); };
  const eat = (c) => { if (peek() === c) { i++; return true; } return false; };
  function expr() {
    let v = term();
    for (;;) {
      if (eat('+')) v += term();
      else if (peek() === '-') { i++; v -= term(); } else return v;
    }
  }
  function term() {
    let v = unary();
    for (;;) {
      ws();
      if (s.startsWith('**', i)) return v; // handled in power()
      if (eat('*')) v *= unary();
      else if (eat('/')) v /= unary();
      else if (eat('%')) v %= unary(); // a postfix percent was already consumed by postfix()
      else return v;
    }
  }
  function unary() {
    if (eat('-')) return -unary();
    if (eat('+')) return unary();
    return power();
  }
  function power() {
    const base = postfix();
    ws();
    if (s.startsWith('**', i)) { i += 2; return base ** unary(); }
    if (eat('^')) return base ** unary();
    return base;
  }
  function postfix() {
    let v = primary();
    // "50%" (percent) when % is not followed by an operand
    while (peek() === '%' && /^\s*($|[)+\-*/,^])/.test(s.slice(i + 1))) { i++; v /= 100; }
    return v;
  }
  function primary() {
    ws();
    if (eat('(')) { const v = expr(); if (!eat(')')) fail('expected ")"'); return v; }
    const num = /^(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?/.exec(s.slice(i));
    if (num) { i += num[0].length; return parseFloat(num[0]); }
    const id = /^[a-zA-Z_]\w*/.exec(s.slice(i));
    if (id) {
      i += id[0].length;
      const name = id[0].toLowerCase();
      if (name in CONSTS && peek() !== '(') return CONSTS[name];
      const f = FUNCS[name];
      if (!f) fail(`unknown name "${id[0]}"`);
      if (!eat('(')) fail(`expected "(" after ${name}`);
      const args = [];
      if (!eat(')')) {
        do args.push(expr()); while (eat(','));
        if (!eat(')')) fail('expected ")"');
      }
      return f(...args);
    }
    fail(i >= s.length ? 'unexpected end of expression' : `unexpected "${s[i]}"`);
  }
  const v = expr();
  if (peek() !== undefined) fail(`unexpected "${s[i]}"`);
  if (typeof v !== 'number' || Number.isNaN(v)) throw new Error(`"${s}" is not a number`);
  return v;
}

const fmtNumber = (v) => (Number.isInteger(v) || !Number.isFinite(v) ? String(v) : String(Number(v.toPrecision(12))));

export const calculator = {
  name: 'calculator',
  description: 'Evaluate an arithmetic expression and return the exact numeric result. Supports + - * / % ^, parentheses and functions such as sqrt, ln, log, sin, cos, min, max, round, plus constants pi and e.',
  parameters: {
    type: 'object',
    properties: { expression: { type: 'string', description: 'The expression, e.g. "(17 * 23) + sqrt(144)"' } },
    required: ['expression'],
  },
  call: ({ expression }) => fmtNumber(evaluateExpression(expression)),
};

// ---- current_time ----

export const currentTime = {
  name: 'current_time',
  description: 'Get the current date and time, optionally in a given IANA time zone (e.g. "Europe/Paris").',
  parameters: {
    type: 'object',
    properties: { timezone: { type: 'string', description: 'IANA time zone name such as "America/New_York"; default: the local time zone' } },
  },
  call({ timezone } = {}, { now = new Date() } = {}) {
    const tz = timezone || Intl.DateTimeFormat().resolvedOptions().timeZone;
    let fmt;
    try {
      fmt = new Intl.DateTimeFormat('en-US', { timeZone: tz, dateStyle: 'full', timeStyle: 'long' });
    } catch {
      throw new Error(`unknown time zone "${timezone}" (use an IANA name such as "Europe/Paris")`);
    }
    return { timezone: tz, local: fmt.format(now), iso_utc: now.toISOString() };
  },
};

// ---- fetch_page_text ----

const ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', mdash: '—', ndash: '–', hellip: '…', copy: '©', reg: '®', rsquo: '’', lsquo: '‘', rdquo: '”', ldquo: '“' };

/** Readable text from HTML: drops script/style/nav chrome, keeps block breaks, decodes entities. */
export function htmlToText(html) {
  const title = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(html)?.[1];
  let s = html
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/<(script|style|noscript|svg|template|head|title|nav|footer|iframe)\b[\s\S]*?<\/\1\s*>/gi, ' ')
    .replace(/<(br|hr)\b[^>]*>/gi, '\n')
    .replace(/<\/?(p|div|section|article|main|header|h[1-6]|li|ul|ol|tr|table|blockquote|pre|dd|dt|figcaption)\b[^>]*>/gi, '\n')
    .replace(/<[^>]+>/g, ' ');
  s = decodeEntities(s).replace(/[ \t\f\v\r\u00a0]+/g, ' ').replace(/ *\n */g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  return { title: title ? decodeEntities(title).replace(/\s+/g, ' ').trim() : '', text: s };
}

function decodeEntities(s) {
  return s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e) => {
    if (e[0] === '#') {
      const cp = e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
      return cp > 0 && cp < 0x110000 ? String.fromCodePoint(cp) : m;
    }
    return ENTITIES[e.toLowerCase()] ?? m;
  });
}

export const fetchPageText = {
  name: 'fetch_page_text',
  description: 'Fetch a web page (http/https URL) and return its title and readable text, truncated.',
  parameters: {
    type: 'object',
    properties: {
      url: { type: 'string', description: 'Absolute http(s) URL' },
      max_chars: { type: 'integer', description: 'Maximum characters of text to return (default 4000)' },
    },
    required: ['url'],
  },
  async call({ url, max_chars: maxChars = 4000 }, { signal, fetch: f = globalThis.fetch } = {}) {
    let u;
    try { u = new URL(url); } catch { throw new Error(`invalid URL "${url}"`); }
    if (u.protocol !== 'http:' && u.protocol !== 'https:') throw new Error('only http(s) URLs are supported');
    let res;
    try {
      res = await f(u, { signal, redirect: 'follow', headers: { accept: 'text/html,text/plain;q=0.9,*/*;q=0.5' } });
    } catch (e) {
      if (e.name === 'AbortError') throw e;
      const cors = typeof window !== 'undefined' ? ' (in a browser this is usually CORS: the site must allow cross-origin reads)' : '';
      throw new Error(`fetch failed: ${e.message}${cors}`);
    }
    if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText}`);
    const type = res.headers.get('content-type') ?? '';
    const body = await res.text();
    const { title, text } = /html|xml/i.test(type) || /^\s*</.test(body) ? htmlToText(body) : { title: '', text: body.trim() };
    const max = Math.max(100, maxChars | 0);
    return { url: res.url || String(u), title, text: text.length > max ? text.slice(0, max) + ' …[truncated]' : text, truncated: text.length > max };
  },
};

/** The built-in demo tools. */
export const builtinTools = [calculator, currentTime, fetchPageText];
