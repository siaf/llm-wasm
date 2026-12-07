// Built-in demo tools in the registry format used by agent.js:
//   {name, description, parameters /* JSON schema */, call(args, {signal, now?, timeZone?}) -> string | object}
// (now / timeZone: an optional pinned clock and default zone for current_time and date_math, e.g. for evals)
//
// fetch_page_text: in browsers the fetch is subject to CORS (most sites don't allow cross-origin
// reads; it works for CORS-enabled pages or through a proxy you control); in Node it works for any URL.

import { runJs, createRunJs } from './run-js.js';

export { runJs, createRunJs };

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

// ---- dates: calendar arithmetic on civil dates (no time of day, so DST never shifts a count) ----

const WEEKDAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const MONTHS = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december'];
const pad = (n, w = 2) => String(n).padStart(w, '0');
const isLeap = (y) => (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0;
const daysInMonth = (y, m) => [31, isLeap(y) ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1];
/** Days since 1970-01-01 of a civil date (proleptic Gregorian). */
export function dayNumber({ y, m, d }) {
  const t = new Date(0);
  t.setUTCFullYear(y, m - 1, d);
  return Math.round(t.getTime() / 864e5);
}
function fromDayNumber(n) {
  const t = new Date(n * 864e5);
  return { y: t.getUTCFullYear(), m: t.getUTCMonth() + 1, d: t.getUTCDate() };
}
const isoDate = ({ y, m, d }) => (y < 0 ? '-' + pad(-y, 6) : y > 9999 ? '+' + pad(y, 6) : pad(y, 4)) + '-' + pad(m) + '-' + pad(d);
const weekdayOf = (c) => WEEKDAYS[(((dayNumber(c) + 4) % 7) + 7) % 7];
const dayOfYear = (c) => dayNumber(c) - dayNumber({ y: c.y, m: 1, d: 1 }) + 1;

const nowOf = (ctx) => (typeof ctx?.now === 'function' ? ctx.now() : ctx?.now ?? new Date());
function zoneOf(timezone, ctx) {
  const tz = timezone || ctx?.timeZone || Intl.DateTimeFormat().resolvedOptions().timeZone;
  try { new Intl.DateTimeFormat('en-US', { timeZone: tz }); } catch {
    throw new Error(`unknown time zone "${timezone}" (use an IANA name such as "Europe/Paris")`);
  }
  return tz;
}
/** The civil date (and time) of instant `now` in time zone tz. */
function civilIn(now, tz) {
  const parts = {};
  for (const p of new Intl.DateTimeFormat('en-US', { timeZone: tz, year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', minute: 'numeric', second: 'numeric', hourCycle: 'h23' }).formatToParts(now)) parts[p.type] = p.value;
  return { y: +parts.year, m: +parts.month, d: +parts.day, time: `${pad(+parts.hour)}:${pad(+parts.minute)}:${pad(+parts.second)}` };
}

/**
 * Parse a date: `YYYY-MM-DD` (a time part is ignored; `/` also accepted), "today" / "tomorrow" /
 * "yesterday" (in the time zone), or English month names ("January 1, 2027", "1 Jan 2027").
 */
export function parseDate(s, { now = new Date(), timeZone } = {}) {
  const str = String(s ?? '').trim().toLowerCase();
  const rel = { today: 0, now: 0, tomorrow: 1, yesterday: -1 }[str];
  if (rel !== undefined) { const c = civilIn(now, timeZone); return fromDayNumber(dayNumber(c) + rel); }
  let y, m, d, k;
  if ((k = /^([+-]?\d{4,6})[-/](\d{1,2})[-/](\d{1,2})(?:[t\s].*)?$/.exec(str))) [y, m, d] = [+k[1], +k[2], +k[3]];
  else {
    const month = (w) => MONTHS.findIndex((n) => w.length >= 3 && n.startsWith(w.replace(/\.$/, ''))) + 1;
    const noDay = str.replace(/^(sun|mon|tue|wed|thu|fri|sat)[a-z]*,?\s+/, '');
    if ((k = /^([a-z.]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{1,6})$/.exec(noDay))) [y, m, d] = [+k[3], month(k[1]), +k[2]];
    else if ((k = /^(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z.]+),?\s+(\d{1,6})$/.exec(noDay))) [y, m, d] = [+k[3], month(k[2]), +k[1]];
  }
  if (y === undefined || !(m >= 1 && m <= 12) || !(d >= 1 && d <= daysInMonth(y, m))) {
    throw new Error(`invalid date "${s}": use YYYY-MM-DD (e.g. "2027-01-01") or "today"`);
  }
  return { y, m, d };
}

function addToDate(c, amount, unit) {
  const n = Math.trunc(Number(amount));
  if (!Number.isFinite(n)) throw new Error(`amount must be a whole number, got ${JSON.stringify(amount)}`);
  switch (unit) {
    case 'days': case 'day': case undefined: case null: case '': return fromDayNumber(dayNumber(c) + n);
    case 'weeks': case 'week': return fromDayNumber(dayNumber(c) + 7 * n);
    case 'months': case 'month': case 'years': case 'year': {
      const months = c.y * 12 + (c.m - 1) + (unit.startsWith('month') ? n : 12 * n);
      const y = Math.floor(months / 12), m = months - 12 * y + 1;
      return { y, m, d: Math.min(c.d, daysInMonth(y, m)) }; // Jan 31 + 1 month = Feb 28 / 29
    }
    default: throw new Error(`unknown unit "${unit}" (days, weeks, months or years)`);
  }
}

export const dateMath = {
  name: 'date_math',
  description: 'Exact calendar arithmetic. operation "days_between": number of days from date to end_date. ' +
    'operation "add": the date that is amount days / weeks / months / years after date (negative amount = before). ' +
    'operation "weekday": the day of the week of date. Dates are YYYY-MM-DD or "today". ' +
    'Use it instead of counting days yourself, e.g. days until New Year: {"operation": "days_between", "date": "today", "end_date": "2027-01-01"}.',
  parameters: {
    type: 'object',
    properties: {
      operation: { type: 'string', enum: ['days_between', 'add', 'weekday'] },
      date: { type: 'string', description: 'The (start) date: YYYY-MM-DD or "today"' },
      end_date: { type: 'string', description: 'days_between: the end date, YYYY-MM-DD or "today"' },
      amount: { type: 'integer', description: 'add: how many units to add (negative to subtract)' },
      unit: { type: 'string', enum: ['days', 'weeks', 'months', 'years'], description: 'add: the unit of amount (default days)' },
      timezone: { type: 'string', description: 'IANA time zone that defines "today" (default: the local time zone)' },
    },
    required: ['operation', 'date'],
  },
  call({ operation, date, end_date: endDate, amount, unit, timezone } = {}, ctx = {}) {
    const opts = { now: nowOf(ctx), timeZone: zoneOf(timezone, ctx) };
    const a = parseDate(date, opts);
    const label = (c) => `${weekdayOf(c)}, ${isoDate(c)}`;
    // every result carries today's date: small models otherwise assume the year of their training data
    const today = parseDate('today', opts), todayText = label(today);
    switch (operation) {
      case 'days_between': {
        if (endDate == null || endDate === '') throw new Error('days_between needs end_date');
        const b = parseDate(endDate, opts);
        const days = dayNumber(b) - dayNumber(a);
        const abs = Math.abs(days), w = Math.floor(abs / 7);
        const past = dayNumber(b) < dayNumber(today) && dayNumber(a) >= dayNumber(today);
        return {
          from: isoDate(a), to: isoDate(b), days, weeks_and_days: `${w} weeks and ${abs - 7 * w} days`, today: todayText,
          text: (days >= 0 ? `${label(b)} is ${days} day${days === 1 ? '' : 's'} after ${label(a)}.` : `${label(b)} is ${abs} day${abs === 1 ? '' : 's'} before ${label(a)}.`) +
            (past ? ` Note: ${isoDate(b)} is in the past (today is ${todayText}); for a date that is still ahead, use a later year.` : ''),
        };
      }
      case 'add': {
        const u = unit || 'days', r = addToDate(a, amount ?? 0, u);
        return { date: isoDate(a), amount: Math.trunc(Number(amount ?? 0)), unit: u, result: isoDate(r), weekday: weekdayOf(r), today: todayText, text: `${label(a)} ${Number(amount) < 0 ? '-' : '+'} ${Math.abs(Math.trunc(Number(amount ?? 0)))} ${u} = ${label(r)}.` };
      }
      case 'weekday':
        return { date: isoDate(a), weekday: weekdayOf(a), day_of_year: dayOfYear(a), today: todayText, text: `${isoDate(a)} is a ${weekdayOf(a)}.` };
      default: throw new Error(`unknown operation "${operation}" (days_between, add or weekday)`);
    }
  },
};

// ---- current_time ----

export const currentTime = {
  name: 'current_time',
  description: 'Get the current date and time, optionally in a given IANA time zone (e.g. "Europe/Paris"): the local date (YYYY-MM-DD), time, weekday, day of the year and the days left in the year.',
  parameters: {
    type: 'object',
    properties: { timezone: { type: 'string', description: 'IANA time zone name such as "America/New_York"; default: the local time zone' } },
  },
  call({ timezone } = {}, ctx = {}) {
    const now = nowOf(ctx), tz = zoneOf(timezone, ctx);
    const fmt = new Intl.DateTimeFormat('en-US', { timeZone: tz, dateStyle: 'full', timeStyle: 'long' });
    const c = civilIn(now, tz), today = { y: c.y, m: c.m, d: c.d };
    return {
      timezone: tz, local: fmt.format(now), date: isoDate(today), time: c.time, weekday: weekdayOf(today),
      day_of_year: dayOfYear(today),
      // including today, i.e. the number of days until January 1 of next year
      days_left_in_year: dayNumber({ y: c.y + 1, m: 1, d: 1 }) - dayNumber(today),
      iso_utc: now.toISOString(), unix: Math.floor(now.getTime() / 1000),
    };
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
export const builtinTools = [calculator, currentTime, dateMath, fetchPageText, runJs];
