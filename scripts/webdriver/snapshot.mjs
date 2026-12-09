// The page as the agent sees it: a compact accessibility-style outline built in the page through WebDriver
// `execute/sync` (roles from ARIA / implicit HTML semantics, accessible names, values and states), with a number per
// element the actions refer to. Optionally refined with the remote end's own `computedrole` / `computedlabel`.
import { ELEMENT } from './client.mjs';

// Runs in the page (execute/sync). Returns {url, title, nodes: [{depth, role, name, ...}], elements: [WebElement]};
// node k (k ≥ 1) is elements[k - 1].
export const SNAPSHOT_SCRIPT = `
const MAX_NODES = arguments[0] || 250, MAX_TEXT = 100;
const INTERACTIVE = new Set(['button', 'link', 'textbox', 'searchbox', 'checkbox', 'radio', 'combobox', 'listbox', 'option', 'slider', 'spinbutton', 'switch', 'tab', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'treeitem']);
const KEEP = new Set([...INTERACTIVE, 'heading', 'listitem', 'row', 'cell', 'columnheader', 'rowheader', 'img', 'alert', 'status', 'dialog', 'tabpanel', 'tablist', 'table', 'list', 'progressbar', 'meter', 'figure', 'canvas', 'navigation', 'main', 'form', 'region', 'group']);
const LEAF = new Set(['button', 'link', 'heading', 'tab', 'option', 'menuitem', 'textbox', 'searchbox', 'img', 'columnheader', 'rowheader', 'checkbox', 'radio', 'slider', 'spinbutton', 'switch']);
const clip = (s) => { s = String(s ?? '').replace(/\\s+/g, ' ').trim(); return s.length > MAX_TEXT ? s.slice(0, MAX_TEXT - 1) + '…' : s; };
function implicitRole(e) {
  const t = e.tagName;
  if (t === 'A' || t === 'AREA') return e.hasAttribute('href') ? 'link' : null;
  if (t === 'BUTTON' || t === 'SUMMARY') return 'button';
  if (t === 'INPUT') {
    const ty = (e.getAttribute('type') || 'text').toLowerCase();
    return { button: 'button', submit: 'button', reset: 'button', image: 'button', checkbox: 'checkbox', radio: 'radio', range: 'slider', number: 'spinbutton', search: 'searchbox', hidden: null, file: 'button', color: 'button' }[ty] ?? 'textbox';
  }
  if (t === 'SELECT') return e.multiple || e.size > 1 ? 'listbox' : 'combobox';
  if (t === 'TEXTAREA') return 'textbox';
  if (t === 'OPTION') return 'option';
  if (/^H[1-6]$/.test(t)) return 'heading';
  return { UL: 'list', OL: 'list', LI: 'listitem', TABLE: 'table', TR: 'row', TH: 'columnheader', TD: 'cell', NAV: 'navigation', MAIN: 'main', FORM: 'form', IMG: 'img', DIALOG: 'dialog', PROGRESS: 'progressbar', METER: 'meter', FIGURE: 'figure', CANVAS: 'canvas', OUTPUT: 'status', FIELDSET: 'group' }[t] ?? null;
}
function hidden(e) {
  if (e.hidden || e.getAttribute('aria-hidden') === 'true' || e.inert) return true;
  const cs = getComputedStyle(e);
  if (cs.display === 'none') return true;
  return false;
}
function shown(e) { const cs = getComputedStyle(e); return cs.visibility !== 'hidden' && e.getClientRects().length > 0; }
function nameOf(e, role) {
  const al = e.getAttribute('aria-label'); if (al) return clip(al);
  const lb = e.getAttribute('aria-labelledby');
  if (lb) { const s = lb.split(/\\s+/).map((id) => document.getElementById(id)?.textContent || '').join(' '); if (s.trim()) return clip(s); }
  if (e.labels && e.labels.length) return clip([...e.labels].map((l) => l.textContent).join(' '));
  if (e.tagName === 'IMG') return clip(e.alt);
  if (e.tagName === 'INPUT' && /^(button|submit|reset)$/i.test(e.type)) return clip(e.value || e.type);
  if (LEAF.has(role) && !/^(textbox|searchbox|slider|spinbutton|checkbox|radio)$/.test(role)) return clip(e.innerText ?? e.textContent);
  return clip(e.title || e.getAttribute('placeholder') || '');
}
const nodes = [], elements = [];
function add(e, depth, node) { if (nodes.length >= MAX_NODES) return false; elements.push(e); nodes.push({ depth, ...node }); return true; }
function walk(parent, depth) {
  for (const n of parent.childNodes) {
    if (nodes.length >= MAX_NODES) return;
    if (n.nodeType === 3) {
      const tx = clip(n.textContent);
      const host = n.parentElement;
      // a label's text is already its control's name
      if (tx && host && host !== document.documentElement && !(host.tagName === 'LABEL' && host.control) && shown(host)) add(host, depth, { role: 'text', name: tx, text: true });
      continue;
    }
    if (n.nodeType !== 1) continue;
    const e = n;
    if (/^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|HEAD|META|LINK|TITLE|svg)$/i.test(e.tagName) || hidden(e)) continue;
    let role = e.getAttribute('role') || implicitRole(e);
    if (role === 'presentation' || role === 'none') role = null;
    const tab = e.getAttribute('tabindex');
    if (!role && (e.isContentEditable || (tab != null && Number(tab) >= 0) || e.hasAttribute('onclick'))) role = e.isContentEditable ? 'textbox' : 'generic-clickable';
    const keep = role && (KEEP.has(role) || role === 'generic-clickable') && shown(e);
    if (keep) {
      const node = { role, name: nameOf(e, role) };
      if (e.id) node.id = e.id;
      if (/^(textbox|searchbox|spinbutton|slider|combobox)$/.test(role) && 'value' in e) node.value = clip(e.tagName === 'SELECT' ? e.selectedOptions[0]?.textContent : e.value);
      if (e.tagName === 'SELECT') node.options = [...e.options].slice(0, 20).map((o) => clip(o.textContent));
      if (role === 'checkbox' || role === 'radio' || role === 'switch') node.checked = e.checked ?? e.getAttribute('aria-checked') === 'true';
      if (role === 'heading') node.level = Number(e.getAttribute('aria-level') || e.tagName.slice(1)) || 2;
      for (const a of ['aria-selected', 'aria-expanded', 'aria-pressed']) if (e.hasAttribute(a)) node[a.slice(5)] = e.getAttribute(a);
      if (e.disabled || e.getAttribute('aria-disabled') === 'true') node.disabled = true;
      if (e.tagName === 'CANVAS') node.size = e.width + 'x' + e.height;
      if (INTERACTIVE.has(role) || role === 'generic-clickable') node.interactive = true;
      // a container without child elements (a cell, a list item, a status line) carries its text as its name
      if (!LEAF.has(role) && !node.name && e.children.length === 0) node.name = clip(e.textContent);
      if (!add(e, depth, node)) return;
      if (LEAF.has(role) || e.tagName === 'SELECT' || e.children.length === 0) continue;
      walk(e, depth + 1);
    } else {
      // an element with an id but no role (e.g. <span id="count">) keeps its id on its text
      if (e.id && shown(e) && e.children.length === 0 && clip(e.textContent)) { if (!add(e, depth, { role: 'text', name: clip(e.textContent), id: e.id, text: true })) return; continue; }
      walk(e, depth);
    }
  }
}
walk(document.body || document.documentElement, 0);
return { url: location.href, title: document.title, nodes, elements, scrollY: Math.round(scrollY), scrollMax: Math.max(0, Math.round(document.documentElement.scrollHeight - innerHeight)) };
`;

/**
 * Take a snapshot. roles: 'webdriver' refines interactive elements' role / name with the remote end's computedrole /
 * computedlabel (when it supports them; else it falls back to the script's for the rest of the run), 'script' doesn't.
 */
export async function snapshot(wd, { roles = 'webdriver', maxNodes = 250, state = {} } = {}) {
  const v = await wd.executeSync(SNAPSHOT_SCRIPT, [maxNodes]);
  const nodes = v.nodes.map((n, i) => ({ ...n, ref: v.elements[i] }));
  if (roles === 'webdriver' && state.computed !== false) {
    for (const n of nodes) {
      if (!n.interactive) continue;
      try {
        const [role, label] = await Promise.all([wd.computedRole(n.ref), wd.computedLabel(n.ref)]);
        state.computed = true;
        // a <select> stays a combobox / listbox (WebKit reports a pop-up <select> as a button): actions depend on it
        if (role && role !== 'generic' && role !== 'none' && !n.options) n.role = role;
        if (label) n.name = String(label).replace(/\s+/g, ' ').trim().slice(0, 100);
      } catch (e) {
        if (!state.computed) { state.computed = false; state.computedError = e.error ?? e.message; break; }
      }
    }
  }
  return { url: v.url, title: v.title, nodes, scrollY: v.scrollY, scrollMax: v.scrollMax };
}

/** The outline text: `[3] button "Add" #add`, indented by depth; ids are the element numbers. */
export function formatSnapshot(s) {
  const q = (x) => JSON.stringify(x);
  const lines = s.nodes.map((n, i) => {
    const bits = [`[${i + 1}]`, n.role === 'generic-clickable' ? 'clickable' : n.role];
    if (n.name) bits.push(q(n.name));
    if (n.level) bits.push(`level=${n.level}`);
    if (n.value != null && n.value !== '') bits.push(`value=${q(n.value)}`);
    if (n.options) bits.push(`options=${q(n.options)}`);
    if (n.checked != null) bits.push(n.checked ? 'checked' : 'unchecked');
    for (const k of ['selected', 'expanded', 'pressed']) if (n[k] != null) bits.push(`${k}=${n[k]}`);
    if (n.disabled) bits.push('disabled');
    if (n.size) bits.push(n.size);
    if (n.id) bits.push(`#${n.id}`);
    return '  '.repeat(Math.min(n.depth, 8)) + bits.join(' ');
  });
  const scroll = s.scrollMax > 0 ? `\nscroll: ${s.scrollY} of ${s.scrollMax} px` : '';
  return `url: ${s.url}\ntitle: ${q(s.title)}${scroll}\n${lines.join('\n') || '(empty page)'}`;
}

export const isElementRef = (x) => x && typeof x === 'object' && ELEMENT in x;
