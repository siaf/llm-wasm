// "Choose a model" dialog: recommended catalog, models on this machine (dev server), models
// downloaded in this browser (OPFS), Hugging Face search and other sources (URL / local file).
// Every file is checked for compatibility (GGUF header) before it can be started.
import {
  CATALOG, hfFileUrl, fileName, sourceLabel, quickVerdict, checkModel, estimateMemory, slimCfg,
  fetchLocalModels, searchHF, listHFFiles, fmtSize,
} from './models.js';

const COMPAT_KEY = 'llmwasm.compat.v1';
const abs = (url) => { try { return new URL(url, location.href).href; } catch { return url; } };

// compatibility results survive reloads (keyed by URL + size; local files by name + size + mtime)
const compatCache = {
  all() { try { return JSON.parse(localStorage.getItem(COMPAT_KEY) || '{}'); } catch { return {}; } },
  get(key) { return this.all()[key] || null; },
  set(key, r) {
    if (r.error) return; // network trouble: ask again next time
    const all = this.all();
    all[key] = { ok: r.ok, reason: r.reason, name: r.name, cfg: slimCfg(r.cfg), t: Date.now() };
    const keys = Object.keys(all).sort((a, b) => all[b].t - all[a].t);
    for (const k of keys.slice(60)) delete all[k];
    try { localStorage.setItem(COMPAT_KEY, JSON.stringify(all)); } catch { /* quota */ }
  },
};
export const compatKey = (url, size) => `${abs(url)}|${size ?? ''}`;

function relTime(t) {
  if (!t) return '';
  const d = Math.floor((Date.now() - t) / 86400000);
  if (d <= 0) return 'today';
  if (d === 1) return 'yesterday';
  if (d < 30) return `${d} days ago`;
  return new Date(t).toLocaleDateString();
}

/**
 * ui: { el, icon, fmtBytes, announce, backend, getCtx(), current() -> {url?, file?}, engineLoaded(),
 *       choose(src, { download }) } where src = { kind:'url'|'file', url|file, name, size, cfg }.
 */
export function createPicker(ui) {
  const { el, icon, announce } = ui;
  const dlg = document.getElementById('picker');
  const $ = (id) => document.getElementById(id);
  let ac = null; // aborts header checks / searches when the dialog closes
  let queue = Promise.resolve();
  dlg.addEventListener('close', () => { ac?.abort(); });

  const ramText = (cfg) => {
    if (!cfg) return null;
    const est = estimateMemory(cfg, ui.getCtx());
    return `~${ui.fmtBytes(est.bytes)} RAM at ${est.ctx.toLocaleString()} ctx`;
  };

  const statusBadge = (st) => {
    if (!st) return el('span', { class: 'badge muted', text: 'Not checked' });
    if (st.checking) return el('span', { class: 'badge muted checking', text: 'Checking…' });
    return st.ok ? el('span', { class: 'badge ok', text: 'Runs here' }) : el('span', { class: 'badge bad', text: st.error ? 'Couldn\'t check' : 'Not supported' });
  };

  /** One model row. o: { title, tag, meta: [str], note, status, current, actions: [Element] } */
  function row(o) {
    const li = el('li', { class: 'model-row' + (o.current ? ' current' : '') });
    const head = el('div', { class: 'mr-title' }, el('span', { class: 'mr-name', text: o.title }));
    if (o.tag) head.append(el('span', { class: 'tag', text: o.tag }));
    if (o.current) head.append(el('span', { class: 'badge current', text: o.current }));
    head.append(statusBadge(o.status));
    const main = el('div', { class: 'mr-main' }, head, el('div', { class: 'mr-meta', text: o.meta.filter(Boolean).join(' · ') }));
    const note = el('div', { class: 'mr-note', text: o.status && !o.status.ok && o.status.reason ? o.status.reason : o.note || '' });
    if (!note.textContent) note.hidden = true;
    main.append(note);
    li.append(main, el('div', { class: 'mr-actions' }, ...o.actions));
    li._note = note;
    return li;
  }

  /** Update a row in place once its compatibility check finishes. */
  function applyStatus(li, st, { metaFor, button } = {}) {
    li.querySelector('.badge:not(.current):not(.tag)').replaceWith(statusBadge(st));
    if (st && !st.checking) {
      li._note.textContent = st.ok ? li._note.dataset.ok || '' : st.reason || '';
      li._note.hidden = !li._note.textContent;
      if (st.ok && metaFor) li.querySelector('.mr-meta').textContent = metaFor(st.cfg);
    }
    if (button) {
      button.hidden = st?.ok === false; // never startable: no dead button
      button.disabled = !st?.ok;
      button.title = st?.ok ? '' : st?.checking ? 'Checking compatibility…' : st?.reason || '';
    }
  }

  function check(key, source, opts) {
    const hit = compatCache.get(key);
    if (hit) return Promise.resolve(hit);
    const signal = ac.signal;
    const p = queue.then(() => (signal.aborted ? null : checkModel(source, { ...opts, signal })));
    queue = p.catch(() => {});
    return p.then((r) => { if (r) compatCache.set(key, r); return r; });
  }

  const isCurrent = (url) => { const c = ui.current(); return c.url && abs(c.url) === abs(url); };
  const currentLabel = (url) => (isCurrent(url) ? (ui.engineLoaded() ? 'In use' : 'Selected') : null);

  function actionButton(label, onClick, { primary = false, disabled = false, describedBy } = {}) {
    const b = el('button', { type: 'button', class: 'btn' + (primary ? ' primary' : ''), text: label });
    b.disabled = disabled;
    if (describedBy) b.setAttribute('aria-label', `${label} ${describedBy}`);
    b.addEventListener('click', onClick);
    return b;
  }

  function choose(src, download) {
    dlg.close();
    ui.choose(src, { download });
  }

  // ------------------------------------------------------------- sections
  async function renderCatalog(locals, cached) {
    const list = $('pk-catalog');
    list.replaceChildren(...CATALOG.map((e) => {
      const local = locals?.find((m) => m.name === e.file && m.size === e.size);
      const hfUrl = hfFileUrl(e.repo, e.file);
      const hit = cached.find((c) => c.complete && (c.url === abs(hfUrl) || (local && c.url === abs(local.url))));
      const url = local ? local.url : hit ? hit.url : hfUrl;
      const where = local ? 'On this machine' : hit ? 'Downloaded' : `${fmtSize(e.size)} download`;
      const status = e.supported ? { ok: true } : { ok: false, reason: 'Coming soon.' };
      const src = { kind: 'url', url, name: e.name, size: e.size, cfg: e.cfg, quant: e.quant };
      const needsDownload = !local && !hit;
      const cur = currentLabel(url);
      const actions = cur && ui.engineLoaded() ? [] : [actionButton(needsDownload ? 'Select' : 'Load', () => choose(src, needsDownload), { primary: !needsDownload, disabled: !status.ok, describedBy: e.name })];
      return row({ title: e.name, tag: e.quant, meta: [fmtSize(e.size), ramText(e.cfg), where], note: e.blurb, status, current: cur, actions });
    }));
  }

  async function renderLocal(locals) {
    const list = $('pk-local-list'), note = $('pk-local-note');
    if (!locals) {
      note.textContent = 'Not available here: this page isn\'t served by the llm.wasm dev server (npm run serve), which lists the .gguf files in its models/ folder.';
      list.replaceChildren();
      return;
    }
    note.textContent = locals.length ? 'GGUF files in the server\'s models/ folder.' : 'No .gguf files in the server\'s models/ folder yet.';
    const rows = locals.map((m) => {
      const key = compatKey(m.url, m.size + ':' + (m.mtime ?? ''));
      let st = compatCache.get(key) || { checking: true };
      const name = m.name.replace(/\.gguf$/i, '');
      const btn = actionButton('Load', () => choose({ kind: 'url', url: m.url, name, size: m.size, cfg: st.cfg }, false), { primary: true, describedBy: name });
      const cur = currentLabel(m.url);
      const li = row({ title: name, tag: quickVerdict(m.name).quant, meta: [fmtSize(m.size), ramText(st.cfg), `models/${m.name}`], status: st, current: cur, actions: cur && ui.engineLoaded() ? [] : [btn] });
      applyStatus(li, st, { button: btn });
      if (st.checking) {
        check(key, m.url, { size: m.size }).then((r) => {
          if (!r) return;
          st = r;
          applyStatus(li, r, { button: btn, metaFor: (cfg) => [fmtSize(m.size), ramText(cfg), `models/${m.name}`].filter(Boolean).join(' · ') });
        });
      }
      return li;
    });
    list.replaceChildren(...rows);
  }

  async function renderCached(cached) {
    const list = $('pk-cached-list'), note = $('pk-cached-note');
    if (cached === null) { note.textContent = 'This browser doesn\'t support the storage used for downloads (OPFS).'; list.replaceChildren(); return; }
    note.textContent = cached.length ? 'Stored in this browser; they load without the network.' : 'Nothing downloaded yet. Models you download are kept here.';
    list.replaceChildren(...cached.map((c) => {
      const name = fileName(c.url).replace(/\.gguf$/i, '');
      const key = compatKey(c.url, c.size);
      const cat = CATALOG.find((e) => fileName(c.url) === e.file && c.size === e.size);
      const st = compatCache.get(key) || (cat ? { ok: true, cfg: cat.cfg } : null);
      const cur = currentLabel(c.url);
      const meta = [
        c.complete ? fmtSize(c.size) : `Partial: ${fmtSize(c.downloaded)} of ${fmtSize(c.size)}`,
        ramText(st?.cfg), sourceLabel(c.url), c.lastUsed ? `used ${relTime(c.lastUsed)}` : null,
      ];
      const src = { kind: 'url', url: c.url, name, size: c.size, cfg: st?.cfg };
      const actions = [];
      if (!(cur && ui.engineLoaded())) {
        actions.push(actionButton(c.complete ? 'Load' : 'Resume', () => choose(src, !c.complete), { primary: c.complete, disabled: st ? !st.ok : false, describedBy: name }));
      }
      const del = el('button', { type: 'button', class: 'btn ghost icon danger', title: `Delete ${name} from this browser`, 'aria-label': `Delete ${name} from this browser` }, icon('trash'));
      del.addEventListener('click', async () => {
        if (!confirm(`Delete ${name} (${fmtSize(c.downloaded)}) from this browser's storage?`)) return;
        try { await ui.backend.deleteCachedModel(c.url); announce(`${name} deleted.`); } catch (e) { alert('Could not delete: ' + (e.message || e)); }
        refresh();
        ui.onCacheChange?.();
      });
      actions.push(del);
      return row({ title: name, tag: quickVerdict(fileName(c.url)).quant, meta, status: st, current: cur, actions });
    }));
  }

  // Hugging Face search
  let searchSeq = 0;
  async function runSearch(q) {
    const seq = ++searchSeq;
    const status = $('pk-hf-status'), out = $('pk-hf-results');
    status.textContent = 'Searching Hugging Face…';
    out.replaceChildren();
    let repos;
    try { repos = await searchHF(q, { signal: ac.signal }); } catch (e) {
      if (seq !== searchSeq || e.name === 'AbortError') return;
      status.textContent = `Couldn't reach Hugging Face (${navigator.onLine === false ? 'you are offline' : e.message || 'network error'}). Local models and the URL option still work.`;
      return;
    }
    if (seq !== searchSeq) return;
    status.textContent = repos.length ? `${repos.length} GGUF repositories, most downloaded first. Open one to see its files.` : 'No GGUF repositories found.';
    out.replaceChildren(...repos.map(repoItem));
  }

  function repoItem(r) {
    const li = el('li', { class: 'repo' });
    const files = el('ul', { class: 'model-list files', hidden: true });
    const filesId = 'pk-files-' + r.id.replace(/\W/g, '-');
    files.id = filesId;
    const hint = r.tags.includes('qwen3') ? el('span', { class: 'tag', text: 'qwen3' }) : null;
    const btn = el('button', { type: 'button', class: 'repo-btn', 'aria-expanded': 'false', 'aria-controls': filesId },
      el('span', { class: 'chev', 'aria-hidden': 'true' }), el('span', { class: 'repo-id', text: r.id }), hint,
      el('span', { class: 'repo-stats', text: `${compact(r.downloads)} downloads · ${compact(r.likes)} likes` }));
    let loaded = false;
    btn.addEventListener('click', async () => {
      const open = btn.getAttribute('aria-expanded') !== 'true';
      btn.setAttribute('aria-expanded', String(open));
      files.hidden = !open;
      if (!open || loaded) return;
      loaded = true;
      files.replaceChildren(el('li', { class: 'hint', text: 'Loading files…' }));
      let list;
      try { list = await listHFFiles(r.id, { signal: ac.signal }); } catch (e) {
        loaded = false;
        files.replaceChildren(el('li', { class: 'hint', text: `Couldn't list files (${e.message || e}).` }));
        return;
      }
      if (!list.length) { files.replaceChildren(el('li', { class: 'hint', text: 'No .gguf files in this repository.' })); return; }
      // likely-compatible files first (unsupported quantizations are recognised by name)
      const rank = (f) => (quickVerdict(f.name).ok === false ? 1 : 0);
      files.replaceChildren(...list.sort((a, b) => rank(a) - rank(b) || a.size - b.size).map((f) => fileRow(r.id, f)));
    });
    li.append(btn, files);
    return li;
  }

  function fileRow(repo, f) {
    const key = compatKey(f.url, f.size);
    const quick = quickVerdict(f.name);
    let st = quick.ok === false ? quick : compatCache.get(key) || { checking: true };
    const title = f.name.replace(/\.gguf$/i, '');
    const btn = actionButton('Select', () => choose({ kind: 'url', url: f.url, name: title, size: f.size, cfg: st.cfg }, true), { describedBy: title });
    const meta = (cfg) => [fmtSize(f.size), ramText(cfg)].filter(Boolean).join(' · ');
    const li = row({ title, tag: quick.quant, meta: [meta(st.cfg)], status: st, actions: [btn] });
    applyStatus(li, st, { button: btn });
    if (st.checking) {
      check(key, f.url, { size: f.size }).then((r) => { if (r) { st = r; applyStatus(li, r, { button: btn, metaFor: meta }); } });
    }
    return li;
  }

  // other sources: URL and local file, both checked before use
  async function useUrl(raw) {
    const out = $('pk-url-result');
    let url;
    try { url = new URL(raw, location.href); } catch { url = null; }
    if (!url || !/^https?:$/.test(url.protocol)) { out.textContent = 'Enter an http(s) URL to a .gguf file.'; return; }
    const href = url.origin === location.origin ? url.pathname + url.search : url.href;
    out.textContent = 'Checking the file header…';
    const r = await check(compatKey(href), href, {});
    if (!r) return;
    if (!r.ok) { out.textContent = `Can't use this file: ${r.reason}`; return; }
    out.textContent = '';
    choose({ kind: 'url', url: href, name: fileName(href).replace(/\.gguf$/i, ''), cfg: r.cfg }, true);
  }

  /** Check a local File and load it, or explain why not. Used by the file input and drag-and-drop. */
  async function useFile(file) {
    if (!ac || ac.signal.aborted) ac = new AbortController();
    const r = await checkModel(file);
    if (!r.ok) {
      announce(`Can't use ${file.name}: ${r.reason}`);
      if (!dlg.open) open('pk-other');
      $('pk-file-result').textContent = `Can't use ${file.name}: ${r.reason}`;
      return false;
    }
    if (dlg.open) dlg.close();
    ui.choose({ kind: 'file', file, name: file.name.replace(/\.gguf$/i, ''), size: file.size, cfg: r.cfg }, { download: false });
    return true;
  }

  $('pk-search').addEventListener('submit', (e) => { e.preventDefault(); const q = $('pk-q').value.trim(); if (q) runSearch(q); });
  $('pk-url-form').addEventListener('submit', (e) => { e.preventDefault(); useUrl($('pk-url').value.trim()); });
  $('pk-file').addEventListener('change', (e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) useFile(f); });

  async function refresh() {
    if (!ac || ac.signal.aborted) ac = new AbortController();
    const [locals, cached] = await Promise.all([
      fetchLocalModels({ signal: ac.signal }),
      ui.backend.listCachedModels ? ui.backend.listCachedModels().catch(() => null) : Promise.resolve(null),
    ]);
    await renderCatalog(locals, cached || []);
    await renderLocal(locals);
    await renderCached(cached);
  }

  function open(focusSection) {
    ac?.abort();
    ac = new AbortController();
    $('pk-file-result').textContent = '';
    $('pk-url-result').textContent = '';
    if (!dlg.open) dlg.showModal();
    refresh();
    if (focusSection) $(focusSection)?.scrollIntoView({ block: 'start' });
  }

  return { open, refresh, useFile };
}

const compact = (n) => (n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(1) + 'k' : String(n));
