// Small, safe markdown renderer for model output. parse*() are pure (testable in Node);
// render*() build DOM nodes with textContent only — model text never reaches innerHTML.

const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([\w+#.-]*)/;
const HEADING = /^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const HR = /^ {0,3}([-*_])(\s*\1){2,}\s*$/;
const QUOTE = /^ {0,3}>\s?/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const TABLE_SEP = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

const isBlank = (l) => !l.trim();
const startsBlock = (l) => FENCE.test(l) || HEADING.test(l) || HR.test(l) || QUOTE.test(l) || ITEM.test(l);

/** Split text into top-level blocks: {type, src, ...}. src identifies the block for DOM reuse. */
export function parseBlocks(text) {
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (isBlank(line)) { i++; continue; }
    const start = i;
    let m;
    if ((m = FENCE.exec(line))) {
      const fence = m[1];
      const body = [];
      let closed = false;
      for (i++; i < lines.length; i++) {
        if (lines[i].trim().startsWith(fence[0].repeat(fence.length)) && !lines[i].trim().replace(/[`~]/g, '')) { closed = true; i++; break; }
        body.push(lines[i]);
      }
      blocks.push({ type: 'code', lang: m[2] || '', text: body.join('\n'), closed, src: lines.slice(start, i).join('\n') });
      continue;
    }
    if ((m = HEADING.exec(line))) {
      blocks.push({ type: 'heading', level: m[1].length, text: m[2], src: line });
      i++;
      continue;
    }
    if (HR.test(line)) { blocks.push({ type: 'hr', src: line }); i++; continue; }
    if (QUOTE.test(line)) {
      const body = [];
      while (i < lines.length && !isBlank(lines[i]) && (QUOTE.test(lines[i]) || !startsBlock(lines[i]))) {
        body.push(lines[i].replace(QUOTE, ''));
        i++;
      }
      blocks.push({ type: 'quote', children: parseBlocks(body.join('\n')), src: lines.slice(start, i).join('\n') });
      continue;
    }
    if (ITEM.test(line)) {
      const body = [];
      const first = ITEM.exec(line);
      const kind = (m) => /\d/.test(m[2]);
      // another list type at the same indent starts a new list
      const foreign = (l) => { const m = ITEM.exec(l); return m && m[1].length <= first[1].length + 1 && kind(m) !== kind(first); };
      while (i < lines.length) {
        const l = lines[i];
        if (isBlank(l)) {
          // a blank line continues the list only if the next line is an item or indented
          const next = lines[i + 1];
          if (next !== undefined && ((ITEM.test(next) && !foreign(next)) || /^\s{2,}\S/.test(next))) { body.push(l); i++; continue; }
          break;
        }
        if (i > start && foreign(l)) break;
        if (!ITEM.test(l) && !/^\s/.test(l) && startsBlock(l)) break;
        body.push(l);
        i++;
      }
      blocks.push({ ...parseList(body), src: lines.slice(start, i).join('\n') });
      continue;
    }
    if (line.includes('|') && i + 1 < lines.length && TABLE_SEP.test(lines[i + 1]) && lines[i + 1].includes('-')) {
      const header = splitRow(line);
      const align = splitRow(lines[i + 1]).map((c) => (c.endsWith(':') ? (c.startsWith(':') ? 'center' : 'right') : 'left'));
      const rows = [];
      for (i += 2; i < lines.length && lines[i].includes('|') && !isBlank(lines[i]); i++) rows.push(splitRow(lines[i]));
      blocks.push({ type: 'table', header, align, rows, src: lines.slice(start, i).join('\n') });
      continue;
    }
    const body = [];
    while (i < lines.length && !isBlank(lines[i]) && (i === start || !startsBlock(lines[i]))) { body.push(lines[i]); i++; }
    blocks.push({ type: 'p', text: body.join('\n'), src: body.join('\n') });
  }
  return blocks;
}

function splitRow(line) {
  let s = line.trim();
  if (s.startsWith('|')) s = s.slice(1);
  if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);
  return s.split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, '|'));
}

// Items with a deeper indent than the list's first marker nest under the previous item.
function parseList(lines) {
  const first = ITEM.exec(lines[0]);
  const base = first[1].length;
  const ordered = /\d/.test(first[2]);
  const items = [];
  let cur = null;
  for (const l of lines) {
    const m = ITEM.exec(l);
    if (m && m[1].length <= base + 1) {
      cur = { lines: [m[3]] };
      items.push(cur);
    } else if (cur) {
      cur.lines.push(l);
    }
  }
  return {
    type: 'list',
    ordered,
    start: ordered ? parseInt(first[2], 10) : 1,
    items: items.map((it) => {
      const [head, ...rest] = it.lines;
      const nestedAt = rest.findIndex((l) => ITEM.test(l));
      const textLines = [head, ...(nestedAt < 0 ? rest : rest.slice(0, nestedAt))].map((l) => l.trim()).filter(Boolean);
      const nested = nestedAt < 0 ? [] : rest.slice(nestedAt);
      return { text: textLines.join('\n'), children: nested.length ? parseBlocks(dedent(nested).join('\n')) : [] };
    }),
  };
}

function dedent(lines) {
  const n = Math.min(...lines.filter((l) => l.trim()).map((l) => /^\s*/.exec(l)[0].length));
  return lines.map((l) => l.slice(n));
}

const ESCAPABLE = /[\\`*_{}[\]()#+\-.!~|>]/;
const AUTOLINK = /^https?:\/\/[^\s<>"']*[^\s<>"'.,:;!?)\]}*_]/;

/** Inline markdown -> [{t:'text'|'code'|'strong'|'em'|'del'|'link'|'br', ...}] */
export function parseInline(s) {
  const out = [];
  let buf = '';
  const flush = () => { if (buf) { out.push({ t: 'text', text: buf }); buf = ''; } };
  const push = (node) => { flush(); out.push(node); };
  let i = 0;
  while (i < s.length) {
    const c = s[i];
    if (c === '\\' && ESCAPABLE.test(s[i + 1] || '')) { buf += s[i + 1]; i += 2; continue; }
    if (c === '\n') { push({ t: 'br' }); i++; continue; }
    if (c === '`') {
      let n = 1;
      while (s[i + n] === '`') n++;
      const fence = '`'.repeat(n);
      const end = s.indexOf(fence, i + n);
      if (end > i + n - 1 && end > -1) {
        let code = s.slice(i + n, end);
        if (/^ .* $/.test(code)) code = code.slice(1, -1);
        push({ t: 'code', text: code });
        i = end + n;
        continue;
      }
      buf += fence; i += n; continue;
    }
    if ((c === '*' || c === '_') && s[i + 1] === c) {
      const end = findClose(s, c + c, i + 2);
      if (end > 0) { push({ t: 'strong', children: parseInline(s.slice(i + 2, end)) }); i = end + 2; continue; }
    }
    if (c === '*' || (c === '_' && !/\w/.test(s[i - 1] || ''))) {
      const end = findClose(s, c, i + 1);
      if (end > 0 && (c === '*' || !/\w/.test(s[end + 1] || ''))) {
        push({ t: 'em', children: parseInline(s.slice(i + 1, end)) });
        i = end + 1;
        continue;
      }
    }
    if (c === '~' && s[i + 1] === '~') {
      const end = findClose(s, '~~', i + 2);
      if (end > 0) { push({ t: 'del', children: parseInline(s.slice(i + 2, end)) }); i = end + 2; continue; }
    }
    if (c === '[') {
      const m = /^\[([^\]\n]+)\]\(\s*<?([^\s)>]+)>?(?:\s+"[^"]*")?\s*\)/.exec(s.slice(i));
      if (m) {
        const href = safeHref(m[2]);
        push(href ? { t: 'link', href, children: parseInline(m[1]) } : { t: 'text', text: m[1] });
        i += m[0].length;
        continue;
      }
    }
    if (c === 'h' && !/\w/.test(s[i - 1] || '')) {
      const m = AUTOLINK.exec(s.slice(i));
      if (m) { push({ t: 'link', href: m[0], children: [{ t: 'text', text: m[0] }] }); i += m[0].length; continue; }
    }
    buf += c;
    i++;
  }
  flush();
  return out;
}

// Closing delimiter: non-empty content, not preceded by whitespace; single '*' skips '**' pairs.
function findClose(s, delim, from) {
  if (/\s/.test(s[from] || ' ')) return -1;
  for (let j = from + 1; j <= s.length - delim.length; j++) {
    if (s[j] === '`') { const e = s.indexOf('`', j + 1); if (e > 0) { j = e; continue; } }
    if (s.startsWith(delim, j) && !/\s/.test(s[j - 1])) {
      if (delim.length === 1 && s[j + 1] === delim) { j++; continue; }
      return j;
    }
  }
  return -1;
}

export function safeHref(href) {
  try {
    const u = new URL(href, 'https://invalid.example/');
    if (u.origin === 'https://invalid.example') return null; // relative links: no target in a chat
    return /^(https?|mailto):$/.test(u.protocol) ? u.href : null;
  } catch { return null; }
}

/** Split raw generated text into reasoning (null if none) and answer. */
export function splitThink(raw) {
  const t = raw.replace(/^\s+/, '');
  if (t.startsWith('<think>')) {
    const rest = t.slice(7);
    const end = rest.indexOf('</think>');
    if (end < 0) return { reasoning: trimPartial(rest, '</think>').trim(), answer: '', thinking: true };
    return { reasoning: rest.slice(0, end).trim(), answer: rest.slice(end + 8).replace(/^\s+/, ''), thinking: false };
  }
  if (t && '<think>'.startsWith(t)) return { reasoning: null, answer: '', thinking: false };
  const end = t.indexOf('</think>');
  if (end >= 0) return { reasoning: t.slice(0, end).trim(), answer: t.slice(end + 8).replace(/^\s+/, ''), thinking: false };
  return { reasoning: null, answer: t, thinking: false };
}
function trimPartial(s, tag) {
  for (let k = Math.min(tag.length - 1, s.length); k > 0; k--) if (s.endsWith(tag.slice(0, k))) return s.slice(0, -k);
  return s;
}

// ---- DOM ----

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

function renderInline(nodes, parent) {
  for (const n of nodes) {
    if (n.t === 'text') parent.append(n.text);
    else if (n.t === 'br') parent.append(el('br'));
    else if (n.t === 'code') parent.append(el('code', null, n.text));
    else if (n.t === 'link') {
      const a = el('a');
      a.href = n.href;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      renderInline(n.children, a);
      parent.append(a);
    } else {
      const e = el(n.t === 'strong' ? 'strong' : n.t === 'em' ? 'em' : 'del');
      renderInline(n.children, e);
      parent.append(e);
    }
  }
  return parent;
}

/** Hooks set by the app: makeCopyButton(getText, label), makeIcon(name). */
export const hooks = { makeCopyButton: null, makeIcon: null };

function renderCode(b) {
  const wrap = el('div', 'code-block');
  const head = el('div', 'code-head');
  head.append(el('span', 'code-lang', b.lang || 'code'), el('span', 'code-status'));
  const tools = el('span', 'code-tools');
  const wrapBtn = el('button', 'btn ghost icon code-wrap');
  wrapBtn.type = 'button';
  wrapBtn.title = 'Wrap long lines';
  wrapBtn.setAttribute('aria-label', 'Wrap long lines');
  wrapBtn.setAttribute('aria-pressed', 'false');
  if (hooks.makeIcon) wrapBtn.append(hooks.makeIcon('wrap')); else wrapBtn.textContent = '\u21a9';
  wrapBtn.addEventListener('click', () => {
    const on = wrap.classList.toggle('wrapped');
    wrapBtn.setAttribute('aria-pressed', String(on));
  });
  tools.append(wrapBtn);
  if (hooks.makeCopyButton) tools.append(hooks.makeCopyButton(() => wrap.querySelector('code').textContent, 'Copy code'));
  head.append(tools);
  const pre = el('pre');
  pre.tabIndex = 0; // scrollable region must be keyboard reachable
  const code = el('code', null, b.text);
  if (b.lang) code.dataset.lang = b.lang;
  pre.append(code);
  wrap.append(head, pre);
  return wrap;
}

function renderBlock(b) {
  switch (b.type) {
    case 'code': return renderCode(b);
    case 'heading': return renderInline(parseInline(b.text), el('h' + Math.min(6, b.level + 2)));
    case 'hr': return el('hr');
    case 'quote': { const q = el('blockquote'); for (const c of b.children) q.append(renderBlock(c)); return q; }
    case 'list': {
      const list = el(b.ordered ? 'ol' : 'ul');
      if (b.ordered && b.start !== 1) list.start = b.start;
      for (const it of b.items) {
        const li = renderInline(parseInline(it.text), el('li'));
        for (const c of it.children) li.append(renderBlock(c));
        list.append(li);
      }
      return list;
    }
    case 'table': {
      const wrap = el('div', 'table-wrap');
      wrap.tabIndex = 0;
      const t = el('table');
      const tr = el('tr');
      b.header.forEach((h, k) => { const th = renderInline(parseInline(h), el('th')); th.style.textAlign = b.align[k] || 'left'; tr.append(th); });
      const thead = el('thead');
      thead.append(tr);
      t.append(thead);
      const body = el('tbody');
      for (const r of b.rows) {
        const row = el('tr');
        b.header.forEach((_, k) => { const td = renderInline(parseInline(r[k] ?? ''), el('td')); td.style.textAlign = b.align[k] || 'left'; row.append(td); });
        body.append(row);
      }
      t.append(body);
      wrap.append(t);
      return wrap;
    }
    default: return renderInline(parseInline(b.text), el('p'));
  }
}

/**
 * Render markdown into container, reusing DOM for blocks whose source is unchanged
 * (while streaming, usually only the last block changes). state is a per-container object.
 */
export function renderMarkdown(container, text, state, { streaming = false } = {}) {
  const blocks = parseBlocks(text);
  const prev = state.blocks || [];
  const next = [];
  blocks.forEach((b, k) => {
    const key = b.type + '\u0000' + b.src;
    const old = prev[k];
    if (old && old.key === key) { next.push(old); return; }
    if (old && b.type === 'code' && old.type === 'code' && old.lang === b.lang) {
      old.node.querySelector('code').textContent = b.text; // streaming code: update in place
      next.push({ key, type: 'code', lang: b.lang, node: old.node });
      return;
    }
    const node = renderBlock(b);
    if (old) container.replaceChild(node, old.node); else container.append(node);
    next.push({ key, type: b.type, lang: b.lang, node });
  });
  for (let k = blocks.length; k < prev.length; k++) prev[k].node.remove();
  state.blocks = next;
  // a code block whose closing fence hasn't streamed in yet is still being written
  blocks.forEach((b, k) => {
    if (b.type !== 'code') return;
    const open = streaming && !b.closed;
    const node = next[k].node;
    if (node.classList.contains('writing') === open) return;
    node.classList.toggle('writing', open);
    node.querySelector('.code-status').textContent = open ? 'writing…' : '';
    const copy = node.querySelector('.code-tools button:last-child');
    if (copy) copy.disabled = open;
  });
}
