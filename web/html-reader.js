// Reader-mode text extraction for the large-HTML benchmark (scripts/html-bench.mjs, web/html-bench.html): the main
// content element (<main> / <article> / role=main / Wikipedia's #mw-content-text) without navigation, sidebars,
// citation markers, reference lists and other boilerplate; headings as "#", list items as "- ", table cells as
// " | ". Plain string scanning (no DOM), so Node and every browser give the same text. Benchmark code: a candidate for
// fetch_page_text (src/js/tools/builtin.js htmlToText keeps everything outside script / style / nav / footer).

const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr', 'param', 'keygen']);
const DROP_TAGS = new Set(['nav', 'aside', 'footer', 'form', 'button', 'select', 'textarea', 'input', 'menu', 'dialog', 'figure', 'audio', 'video', 'canvas', 'map', 'object']);
// class / id words of boilerplate blocks (site chrome, Wikipedia / MediaWiki and MDN chrome, ads, cookie banners)
// a class / id token is boilerplate when it is one of WHOLE, or one of its - / _ separated parts is in PART
const WHOLE = new Set(['reference', 'references', 'reflist', 'mw-references-wrap', 'mw-cite-backlink', 'mw-editsection', 'mw-jump-link', 'mw-indicators', 'catlinks', 'printfooter', 'noprint', 'hatnote', 'ambox', 'metadata', 'shortdescription', 'sistersitebox', 'mw-empty-elt', 'sr-only', 'visually-hidden', 'baseline-indicator', 'bc-data', 'bc-table', 'bc-github-link', 'portal', 'navigation-not-searchable']);
const PART = new Set(['nav', 'navbar', 'navbox', 'navigation', 'menu', 'sidebar', 'breadcrumb', 'breadcrumbs', 'toc', 'footer', 'share', 'social', 'cookie', 'consent', 'banner', 'advert', 'ad', 'ads', 'promo', 'related', 'newsletter', 'skip']);
const boilerToken = (t) => WHOLE.has(t) || t.split(/[-_]+/).some((p) => PART.has(p));
const DROP_CLASS = { test: (v) => !!v && v.toLowerCase().split(/\s+/).some(boilerToken) };
const DROP_ROLE = /^(navigation|banner|contentinfo|complementary|search|menu|menubar|toolbar|dialog|alert)$/i;
const ATTR = (attrs, name) => new RegExp(`\\s${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s>]+))`, 'i').exec(attrs)?.slice(1).find((x) => x != null) ?? '';
const ENT = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', mdash: '—', ndash: '–', hellip: '…', copy: '©', reg: '®', rsquo: '’', lsquo: '‘', rdquo: '”', ldquo: '“', times: '×', minus: '−', deg: '°', middot: '·', bull: '•', euro: '€', pound: '£', yen: '¥' };
const decode = (s) => s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e) => {
  if (e[0] === '#') { const cp = e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10); return cp > 0 && cp < 0x110000 ? String.fromCodePoint(cp) : m; }
  return ENT[e.toLowerCase()] ?? m;
});

/** Elements of `html` for which pred(name, attrs) holds: [{start, innerStart, innerEnd, end}] (implicitly closed ones end at the parent's close). */
function elements(html, pred, { first = false } = {}) {
  const re = /<(\/?)([a-zA-Z][\w:-]*)((?:[^>"']|"[^"]*"|'[^']*')*)>/g;
  const stack = [], out = [];
  for (let m; (m = re.exec(html)); ) {
    const [tag, close, rawName, attrs] = m;
    const name = rawName.toLowerCase();
    if (!close) {
      if (VOID.has(name) || attrs.endsWith('/')) continue;
      stack.push({ name, attrs, start: m.index, innerStart: re.lastIndex, hit: pred(name, attrs) });
      continue;
    }
    let i = stack.length - 1;
    while (i >= 0 && stack[i].name !== name) i--;
    if (i < 0) continue; // stray close tag
    while (stack.length > i) {
      const e = stack.pop();
      const closed = stack.length === i;
      if (e.hit) {
        out.push({ start: e.start, innerStart: e.innerStart, innerEnd: closed ? m.index : m.index, end: closed ? m.index + tag.length : m.index });
        if (first) return out;
      }
    }
  }
  for (const e of stack) if (e.hit) out.push({ start: e.start, innerStart: e.innerStart, innerEnd: html.length, end: html.length });
  return out.sort((a, b) => a.start - b.start);
}

function removeRanges(html, ranges) {
  let out = '', at = 0;
  for (const r of ranges) {
    if (r.start < at) continue; // nested in a removed one
    out += html.slice(at, r.start) + ' ';
    at = r.end;
  }
  return out + html.slice(at);
}

const isMain = (name, attrs) => name === 'main' || name === 'article' || /\srole\s*=\s*["']?main/i.test(attrs) || /\sid\s*=\s*["']?(mw-content-text|main-content|content-main|maincontent)\b/i.test(attrs);
const isBoilerplate = (name, attrs) => DROP_TAGS.has(name) || DROP_CLASS.test(ATTR(attrs, 'class')) || DROP_CLASS.test(ATTR(attrs, 'id')) || DROP_ROLE.test(ATTR(attrs, 'role')) || /\saria-hidden\s*=\s*["']?true/i.test(attrs) || /\shidden(\s|=|$)/i.test(attrs) || /display\s*:\s*none/i.test(ATTR(attrs, 'style'));

/** Reader-mode text of an HTML page: { title, text, main: which root was used }. */
export function readerText(html) {
  const title = decode(/<title[^>]*>([\s\S]*?)<\/title>/i.exec(html)?.[1] ?? '').replace(/\s+/g, ' ').trim();
  let s = html.replace(/<!--[\s\S]*?-->/g, ' ').replace(/<(script|style|noscript|svg|template|head|iframe|math)\b[\s\S]*?<\/\1\s*>/gi, ' ');
  // the main content: the largest <main> / <article> / role=main / #mw-content-text element
  // priority: a known content id > <main> / role=main > a single <article> (several: a listing; keep the parent)
  const rank = (e) => { const open = s.slice(e.start, e.innerStart); return /\sid\s*=/i.test(open) && /mw-content-text|main-content|content-main|maincontent/i.test(open) ? 3 : /^<article/i.test(open) ? 1 : 2; };
  let mains = elements(s, isMain).map((e) => ({ ...e, rank: rank(e) }));
  if (mains.filter((e) => e.rank === 1).length > 1) mains = mains.filter((e) => e.rank !== 1);
  let main = 'body';
  if (mains.length) {
    const top = Math.max(...mains.map((e) => e.rank));
    const best = mains.filter((e) => e.rank === top).reduce((a, b) => (b.innerEnd - b.innerStart > a.innerEnd - a.innerStart ? b : a));
    main = /<(\w+)/.exec(s.slice(best.start, best.start + 40))?.[1] ?? 'main';
    s = s.slice(best.innerStart, best.innerEnd);
  }
  s = removeRanges(s, elements(s, isBoilerplate));
  s = s
    .replace(/<h([1-6])\b[^>]*>/gi, (_, l) => `\n\n${'#'.repeat(+l)} `).replace(/<\/h[1-6]\s*>/gi, '\n')
    .replace(/<li\b[^>]*>/gi, '\n- ')
    .replace(/<(td|th)\b[^>]*>/gi, ' | ')
    .replace(/<(br|hr)\b[^>]*>/gi, '\n')
    .replace(/<\/?(p|div|section|article|main|header|ul|ol|dl|tr|table|tbody|thead|blockquote|pre|dd|dt|figcaption|caption)\b[^>]*>/gi, '\n')
    .replace(/<[^>]+>/g, '');
  s = decode(s).replace(/[ \t\f\v\r\u00a0]+/g, ' ').replace(/ *\n */g, '\n').replace(/\n\| /g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  return { title, text: s, main };
}
