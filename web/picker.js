// "Choose a model" dialog: recommended catalog, models on this machine (dev server), models
// downloaded in this browser (OPFS), Hugging Face search and other sources (URL / local file).
// Every file is checked for compatibility (GGUF header) before it can be started.
import {
  CATALOG, DEFAULT_ENTRY, FAMILIES, catalogEntry, fitState, hfFileUrl, fileName, sourceLabel, quickVerdict, checkModel, estimateMemory, slimCfg,
  fetchLocalModels, searchHFPage, projectorFor, listHFFiles, fmtSize, repoVerdict, fileVerdict, fitsBudget, trustOf, trustScore, fmtParams, RUNS, getTabLimit,
} from './models.js';

const COMPAT_KEY = 'llmwasm.compat.v1';
const abs = (url) => { try { return new URL(url, location.href).href; } catch { return url; } };

// compatibility results survive reloads (keyed by URL + size; local files by name + size + mtime)
const compatCache = {
  all() { try { return JSON.parse(localStorage.getItem(COMPAT_KEY) || '{}'); } catch { return {}; } },
  // memory verdicts depend on the browser (multi-memory): checked again
  get(key) { const r = this.all()[key]; return r && !(r.ok === false && /WebAssembly memory/.test(r.reason || '')) ? r : null; },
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
 * ui: { el, icon, fmtBytes, announce, backend, getCtx(url) -> ctx | undefined (Auto), current() -> {url?, file?}, engineLoaded(),
 *       choose(src, { download }) } where src = { kind:'url'|'file', url|file, name, size, cfg }.
 */
export function createPicker(ui) {
  const { el, icon, announce } = ui;
  const dlg = document.getElementById('picker');
  const $ = (id) => document.getElementById(id);
  let ac = null; // aborts header checks / searches when the dialog closes
  let queue = Promise.resolve();
  dlg.addEventListener('close', () => { ac?.abort(); });

  // RAM at the context length saved for that model (Auto = what the engine would pick)
  const ramText = (cfg, url) => {
    if (!cfg) return null;
    const est = estimateMemory(cfg, ui.getCtx(url));
    const capped = !ui.getCtx(url) && est.ctx < Math.min(4096, cfg.ctxLen || 4096);
    return `~${ui.fmtBytes(est.bytes)} RAM at ${est.ctx.toLocaleString()} ctx${capped ? ' (capped to fit)' : ''}`;
  };
  // does a model that runs here also fit comfortably? (Runs here / Tight fit / Not supported)
  const withFit = (st, url) => (st?.ok && st.cfg ? { ...st, fit: fitState(st.cfg, ui.getCtx(url)) } : st);

  const statusBadge = (st) => {
    if (!st) return el('span', { class: 'badge muted', text: 'Not checked' });
    if (st.checking) return el('span', { class: 'badge muted checking', text: 'Checking…' });
    if (st.vision) return el('span', { class: 'badge muted vision', text: 'Vision projector' });
    if (st.ok && st.fit?.kind === 'tight') return el('span', { class: 'badge warn', text: st.fit.offload ? 'GPU + offload' : 'Tight fit', title: st.fit.reason });
    if (st.ok && st.fit?.kind === 'bad') return el('span', { class: 'badge bad', text: st.fit.tab ? `Doesn't fit in ${getTabLimit()?.browser || 'this browser'}` : 'Not supported', title: st.fit.reason });
    return st.ok ? el('span', { class: 'badge ok', text: 'Runs here' }) : el('span', { class: 'badge bad', text: st.error ? 'Couldn\'t check' : 'Not supported' });
  };
  const noteFor = (st, fallback = '') => (st && !st.ok && st.reason ? st.reason : st?.fit?.reason || fallback);

  /** One model row. o: { title, tag, meta: [str], note, status, current, actions: [Element] } */
  function row(o) {
    const li = el('li', { class: 'model-row' + (o.current ? ' current' : '') });
    const head = el('div', { class: 'mr-title' }, el('span', { class: 'mr-name', text: o.title }));
    if (o.tag) head.append(el('span', { class: 'tag', text: o.tag }));
    if (o.current) head.append(el('span', { class: 'badge current', text: o.current }));
    head.append(statusBadge(o.status));
    const main = el('div', { class: 'mr-main' }, head, el('div', { class: 'mr-meta', text: o.meta.filter(Boolean).join(' · ') }));
    const note = el('div', { class: 'mr-note', text: noteFor(o.status, o.note) });
    note.dataset.ok = o.note || '';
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
      li._note.textContent = st.ok ? st.fit?.reason || li._note.dataset.ok || '' : st.reason || '';
      li._note.hidden = !li._note.textContent;
      li.classList.toggle('tight', st.fit?.kind === 'tight');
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
    // a check cut short by closing the dialog is not an error (null, as when it never started)
    return p.then((r) => { if (r) compatCache.set(key, r); return r; }, (e) => { if (e?.name === 'AbortError') return null; throw e; });
  }

  const isCurrent = (url) => { const c = ui.current(); return c.url && abs(c.url) === abs(url); };
  const currentLabel = (url) => (isCurrent(url) ? (ui.engineLoaded() ? 'In use' : 'Selected') : null);
  // a catalog model is current whichever copy of it is used (models/ folder, Hugging Face, OPFS): by file name
  const catalogCurrent = (e) => {
    const c = ui.current();
    if (!c.url || fileName(c.url) !== e.file) return null;
    return ui.engineLoaded() ? 'In use' : 'Selected';
  };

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
  const CAP_LABEL = { images: 'Images', tools: 'Tools' };
  const capChips = (e) => (e.caps || []).map((c) => el('span', { class: `cap cap-${c}`, text: CAP_LABEL[c] || c }));

  /** Where a catalog entry comes from here: models/ folder, this browser (OPFS) or a Hugging Face download. */
  function resolveEntry(e, locals, cached) {
    const local = locals?.find((m) => fileName(m.name) === e.file && m.size === e.size); // models/ or a sub-folder (split files)
    const hfUrl = hfFileUrl(e.repo, e.path ?? e.file);
    const hit = cached.find((c) => c.complete && (c.url === abs(hfUrl) || (local && c.url === abs(local.url))));
    const url = local ? local.url : hit ? hit.url : hfUrl;
    const needsDownload = !local && !hit;
    const where = local ? 'On this machine' : hit ? 'Downloaded' : `${fmtSize(e.size)} download`;
    const status = withFit(e.supported ? { ok: true, cfg: e.cfg } : { ok: false, reason: 'Coming soon.' }, url);
    return { url, needsDownload, where, status, src: { kind: 'url', url, name: e.name, size: e.size, cfg: e.cfg, quant: e.quant } };
  }

  function entryButton(e, r, { primary = false } = {}) {
    const label = r.needsDownload ? (primary ? `Download (${fmtSize(e.size)})` : 'Download') : 'Load';
    if (r.status.ok && r.status.fit?.overridable) return overrideButton(r.needsDownload ? 'Download' : 'Load', () => choose({ ...r.src, tabOverride: true }, r.needsDownload), `${e.name} ${e.quant}`);
    return actionButton(label, () => choose(r.src, r.needsDownload), { primary, disabled: !r.status.ok || r.status.fit?.kind === 'bad', describedBy: `${e.name} ${e.quant}` });
  }

  // over a per-tab memory limit (Safari): "Try anyway", then a second, explicit confirmation before loading
  function overrideButton(verb, onConfirm, describedBy) {
    const b = actionButton('Try anyway', () => {
      if (!b.classList.contains('danger')) {
        b.classList.add('danger');
        b.textContent = `${verb} anyway — may crash this tab`;
        b.setAttribute('aria-label', `${b.textContent} ${describedBy}`);
        announce(`Warning: ${describedBy} needs more memory than this browser allows a tab. Loading it may crash the tab. Press again to ${verb.toLowerCase()} it anyway.`);
        return;
      }
      onConfirm();
    }, { describedBy });
    b.classList.add('override');
    return b;
  }

  async function renderCatalog(locals, cached) {
    // "Start here": the one default for most devices
    const d = DEFAULT_ENTRY, rd = resolveEntry(d, locals, cached), curD = catalogCurrent(d);
    const start = el('div', { class: 'start-card' + (curD ? ' current' : '') },
      el('div', { class: 'sc-kicker', text: 'Start here — best for most devices' }),
      el('div', { class: 'mr-title' }, el('span', { class: 'mr-name', text: d.name }), el('span', { class: 'tag', text: d.quant }), ...capChips(d),
        curD ? el('span', { class: 'badge current', text: curD }) : null, statusBadge(rd.status)),
      el('p', { class: 'sc-blurb', text: d.blurb }),
      el('div', { class: 'mr-meta', text: [fmtSize(d.size), ramText(d.cfg, rd.url), rd.where].filter(Boolean).join(' · ') }),
      rd.status.fit?.reason ? el('div', { class: 'mr-note', text: rd.status.fit.reason }) : null,
      curD && ui.engineLoaded() ? null : el('div', { class: 'sc-actions' }, entryButton(d, rd, { primary: true })));
    $('pk-start').replaceChildren(start);

    // the rest, grouped by family; one row per model with its quantizations as a smaller-vs-better choice
    const groups = FAMILIES.map((f) => {
      const names = [...new Set(CATALOG.filter((e) => e.family === f.id).map((e) => e.name))];
      const rows = names.map((name) => {
        const variants = CATALOG.filter((e) => e.family === f.id && e.name === name).sort((a, b) => b.size - a.size);
        const first = variants[0];
        const li = el('li', { class: 'model-row family-row' });
        const vlist = el('ul', { class: 'variants', 'aria-label': `${name} versions` }, ...variants.map((e, k) => {
          const r = resolveEntry(e, locals, cached), cur = catalogCurrent(e);
          if (cur) li.classList.add('current');
          const kind = variants.length < 2 ? '' : k === 0 ? 'better quality' : 'smaller, faster';
          return el('li', { class: 'variant model-row' + (cur ? ' current' : '') + (r.status.fit?.kind === 'tight' ? ' tight' : '') },
            el('div', { class: 'mr-main' },
              el('div', { class: 'mr-title' }, el('span', { class: 'tag', text: e.quant }), kind ? el('span', { class: 'v-kind', text: kind }) : null,
                cur ? el('span', { class: 'badge current', text: cur }) : null, statusBadge(r.status)),
              el('div', { class: 'mr-meta', text: [fmtSize(e.size), ramText(e.cfg, r.url), r.where].filter(Boolean).join(' · ') }),
              r.status.fit?.reason ? el('div', { class: 'mr-note', text: r.status.fit.reason }) : null),
            el('div', { class: 'mr-actions' }, ...(cur && ui.engineLoaded() ? [] : [entryButton(e, r)])));
        }));
        li.append(el('div', { class: 'mr-main' },
          el('div', { class: 'mr-title' }, el('span', { class: 'mr-name', text: name }), ...capChips(first)),
          el('div', { class: 'mr-note', text: first.blurb }), vlist));
        return li;
      });
      return el('li', { class: 'family' }, el('h4', { class: 'family-title', text: f.title }), el('ul', { class: 'model-list' }, ...rows));
    });
    $('pk-catalog').replaceChildren(...groups);
  }

  async function renderLocal(locals) {
    const list = $('pk-local-list'), note = $('pk-local-note');
    if (!locals) {
      note.textContent = 'Not available here: this page isn\'t served by the llm.wasm dev server (npm run serve), which lists the .gguf files in its models/ folder.';
      list.replaceChildren();
      return;
    }
    // the recommended models found here are listed (as "On this machine") under Recommended
    const known = locals.filter((m) => catalogEntry(m.name, m.size));
    const others = locals.filter((m) => !catalogEntry(m.name, m.size));
    note.textContent = !locals.length ? 'No .gguf files in the server\'s models/ folder yet.'
      : `Other GGUF files in the server's models/ folder${known.length ? ` (${known.length} recommended model${known.length === 1 ? ' is' : 's are'} listed above)` : ''}.`;
    const rows = others.map((m) => {
      const key = compatKey(m.url, m.size + ':' + (m.mtime ?? ''));
      let st = withFit(compatCache.get(key), m.url) || { checking: true };
      const name = m.name.replace(/\.gguf$/i, '');
      const btn = actionButton('Load', () => choose({ kind: 'url', url: m.url, name, size: m.size, cfg: st.cfg }, false), { describedBy: name });
      const cur = currentLabel(m.url);
      const metaFor = (cfg) => [fmtSize(m.size), ramText(cfg, m.url), `models/${m.name}`].filter(Boolean).join(' · ');
      const li = row({ title: name, tag: quickVerdict(m.name).quant, meta: [metaFor(st.cfg)], status: st, current: cur, actions: cur && ui.engineLoaded() ? [] : [btn] });
      applyStatus(li, st, { button: btn });
      if (st.checking) {
        check(key, m.url, { size: m.size }).then((r) => {
          if (!r) return;
          st = withFit(r, m.url);
          applyStatus(li, st, { button: btn, metaFor });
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
      const qv = quickVerdict(fileName(c.url));
      const st = withFit(qv.ok === false ? qv : compatCache.get(key) || (cat ? { ok: true, cfg: cat.cfg } : null), c.url);
      const cur = currentLabel(c.url);
      const meta = [
        c.complete ? fmtSize(c.size) : `Partial: ${fmtSize(c.downloaded)} of ${fmtSize(c.size)}`,
        ramText(st?.cfg, c.url), sourceLabel(c.url), c.lastUsed ? `used ${relTime(c.lastUsed)}` : null,
      ];
      const src = { kind: 'url', url: c.url, name, size: c.size, cfg: st?.cfg };
      const actions = [];
      if (!(cur && ui.engineLoaded()) && !qv.vision) {
        actions.push(actionButton(c.complete ? 'Load' : 'Resume', () => choose(src, !c.complete), { disabled: st ? !st.ok : false, describedBy: name }));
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

  // Hugging Face search. Most Qwen GGUFs on the Hub are newer architectures this engine doesn't run
  // yet, so with "Supported only" on we page through the results (Link: rel="next" cursor) and keep
  // the qwen3 / qwen35 chat repos, streaming matches in as they're found. Everything is pre-filtered from
  // search metadata (architecture, parameter count) and file names/sizes; only plausible files get
  // their header Range-read to confirm.
  const SCAN = { maxRepos: 600, budgetMs: 25000, enough: 12 };
  const SUGGEST = ['Qwen3-0.6B', 'Qwen3-1.7B', 'Qwen3.5-0.8B'];
  let searchSeq = 0;
  let searchAc = null;
  let search = null; // { q, items: [{ r, v, files, error, i }], scanned, next, scanning, done, autoOpened }
  const filters = () => ({ supported: $('pk-f-supported').checked, fits: $('pk-f-fits').checked });

  async function runSearch(q) {
    searchAc?.abort();
    searchAc = new AbortController();
    ac.signal.addEventListener('abort', () => searchAc.abort(), { once: true });
    const seq = ++searchSeq;
    search = { q, items: [], ids: new Set(), scanned: 0, next: null, scanning: true, done: false, autoOpened: false, error: null };
    $('pk-hf-results').replaceChildren();
    $('pk-hf-near').replaceChildren();
    $('pk-hf-near').hidden = true;
    renderSearch();
    await scan(seq);
  }

  async function scan(seq) {
    if (searchAc.signal.aborted && !ac.signal.aborted) searchAc = new AbortController(); // "Scan more" after "Stop"
    const signal = searchAc.signal;
    const s = search;
    s.scanning = true;
    const t0 = performance.now(), start = s.scanned;
    try {
      for (;;) {
        const page = await searchHFPage({ query: s.q, next: s.next, signal });
        if (seq !== searchSeq) return;
        s.next = page.next;
        s.scanned += page.repos.length;
        const fresh = page.repos.filter((r) => !s.ids.has(r.id)).map((r) => ({ r, v: repoVerdict(r), files: null, error: null, i: s.items.length }));
        fresh.forEach((it, k) => { it.i = s.items.length + k; s.ids.add(it.r.id); });
        // file lists (small JSON) only for repos that could hold a runnable model
        const todo = fresh.filter((it) => it.v.ok !== false);
        let next = 0;
        await Promise.all(Array.from({ length: 6 }, async () => {
          while (next < todo.length && !signal.aborted) {
            const it = todo[next++];
            try { it.files = (await listHFFiles(it.r.id, { signal })).map((f) => ({ f, v: fileVerdict(f) })); } catch (e) {
              if (e.name === 'AbortError') throw e;
              it.error = e.message || String(e);
            }
          }
        }));
        if (seq !== searchSeq) return;
        s.items.push(...fresh);
        verifyUnknown(fresh);
        if (!s.next) s.done = true;
        const found = s.items.filter((it) => repoState(it).kind === 'ok').length;
        const stop = s.done || !filters().supported || s.scanned - start >= SCAN.maxRepos
          || performance.now() - t0 > SCAN.budgetMs || found >= SCAN.enough;
        if (stop) break;
        renderSearch();
      }
    } catch (e) {
      if (seq !== searchSeq || e.name === 'AbortError') { if (seq === searchSeq) { s.scanning = false; renderSearch(); } return; }
      s.error = navigator.onLine === false ? 'you are offline' : e.message || 'network error';
    }
    s.scanning = false;
    renderSearch();
  }

  /** Repos without gguf metadata: header-check their smallest candidate file in the background. */
  function verifyUnknown(items) {
    for (const it of items) {
      if (it.r.arch || it.v.ok === false || !it.files) continue;
      const c = it.files.filter((x) => x.v.ok !== false).sort((a, b) => a.f.size - b.f.size)[0];
      if (!c) continue;
      check(compatKey(c.f.url, c.f.size), c.f.url, { size: c.f.size }).then((r) => { if (r && search?.items.includes(it)) renderSearch(); });
    }
  }

  /** Per-file state, folding in header-check results we already have. */
  function fileState(x) {
    if (x.v.ok === false) return { kind: 'bad', reason: x.v.reason };
    const hit = compatCache.get(compatKey(x.f.url, x.f.size));
    if (hit && !hit.ok) return { kind: 'bad', reason: hit.reason, header: true };
    const large = hit?.cfg ? !fitsBudget(hit.cfg) : x.v.large;
    return { kind: large ? 'large' : 'ok', checked: !!hit };
  }

  /**
   * ok: has a file that runs here (and fits, with the fits filter on);
   * near: a Qwen3 chat repo whose files can't run yet (other quantizations, too large);
   * bad: everything else (other architectures, non-chat models, errors).
   */
  function repoState(it) {
    const { fits } = filters();
    if (it.v.ok === false) return { kind: it.v.near ? 'near' : 'bad', reason: it.v.reason };
    if (it.error) return { kind: 'bad', reason: `Couldn't list files (${it.error}).` };
    const st = (it.files || []).map(fileState);
    const ok = st.filter((x) => x.kind === 'ok').length, large = st.filter((x) => x.kind === 'large').length;
    const qwen3 = !!it.r.arch; // metadata says qwen3 (repoVerdict rejected the others)
    if (!qwen3 && (ok || large) && !st.some((x) => x.checked && x.kind !== 'bad')) {
      return { kind: 'bad', unverified: true, reason: 'No architecture metadata; checking a file header…' };
    }
    if (ok || (large && !fits)) return { kind: 'ok', ok, large };
    if (large) return { kind: qwen3 ? 'near' : 'bad', large, reason: 'Its files need more than the ~2 GB memory budget.' };
    if (!it.files?.length) return { kind: 'bad', reason: 'No .gguf files.' };
    const failed = st.find((x) => x.header); // a candidate whose header says otherwise
    if (failed && !qwen3) return { kind: 'bad', reason: failed.reason };
    const quants = [...new Set(it.files.map((x) => x.v.quant).filter(Boolean))];
    const what = quants.length ? quants.slice(0, 4).join(', ') + (quants.length > 4 ? '…' : '') : 'other formats';
    return qwen3
      ? { kind: 'near', reason: `Only ${what} files (${RUNS}).` }
      : { kind: 'bad', reason: `No supported Qwen3 files (${what}).` };
  }

  function renderSearch({ autoOpen = false } = {}) {
    if (!search) return;
    const s = search;
    const { supported } = filters();
    const groups = { ok: [], near: [], bad: [] };
    for (const it of s.items) { it.state = repoState(it); groups[it.state.kind].push(it); }
    const rank = (a, b) => trustScore(b.r.id) - trustScore(a.r.id) || a.i - b.i; // official, trusted, then downloads
    groups.ok.sort(rank); groups.near.sort(rank);
    const main = supported ? groups.ok : [...groups.ok, ...groups.near, ...groups.bad].sort((a, b) => (a.state.kind === 'bad') - (b.state.kind === 'bad') || rank(a, b));

    // status: progress while scanning, then a summary with "show unsupported" / "scan more"
    const status = $('pk-hf-status');
    const n = (k, one, many) => `${k} ${k === 1 ? one : many}`;
    if (s.error && !s.items.length) {
      status.textContent = `Couldn't reach Hugging Face (${s.error}). Local models and the URL option still work.`;
    } else {
      const parts = [];
      const nOk = groups.ok.length, unsupported = groups.bad.length + groups.near.length;
      const scope = s.done ? '' : ` in the first ${s.scanned.toLocaleString()} results`;
      parts.push(s.scanning
        ? `Scanning Hugging Face… ${n(s.scanned, 'repository', 'repositories')} checked, ${nOk} compatible.`
        : (nOk ? `${n(nOk, 'compatible repository', 'compatible repositories')}${scope} (official and trusted publishers first).`
          : `No compatible repositories${scope}.`)
          + (s.error ? ` (Stopped: ${s.error}.)` : ''));
      status.replaceChildren(parts.join(' '));
      const link = (label, fn) => { const b = el('button', { type: 'button', class: 'link-btn', text: label }); b.addEventListener('click', fn); status.append(' ', b); };
      if (s.scanning) link('Stop', () => { searchAc.abort(); });
      else if (!s.done && s.next) link('Scan more', () => scan(searchSeq));
      // one count for everything the filter hides (other architectures, near misses, errors)
      if (supported && unsupported) link(`Show ${unsupported} unsupported`, () => { $('pk-f-supported').checked = false; renderSearch(); });
    }

    const open = new Set([...document.querySelectorAll('#pk-hf .repo-btn[aria-expanded=true]')].map((b) => b.dataset.id));
    const out = $('pk-hf-results');
    out.replaceChildren(...main.map((it) => repoItem(it, open.has(it.r.id))));
    if (supported && !groups.ok.length && !s.scanning && !(s.error && !s.items.length)) out.append(emptyState(s.q));

    // near misses: Qwen3 chat models in formats this engine can't run yet
    const near = $('pk-hf-near');
    near.hidden = !supported || !groups.near.length;
    if (!near.hidden) {
      const list = el('ul', { class: 'repo-list' }, ...groups.near.map((it) => repoItem(it, open.has(it.r.id))));
      const wasOpen = near.querySelector('details')?.open;
      const det = el('details', { class: 'near' }, el('summary', {},
        el('span', { text: `${n(groups.near.length, 'Qwen3 repository', 'Qwen3 repositories')} in formats not supported yet` }),
        el('span', { class: 'hint', text: ' — other quantizations (IQ, Q5, Q3, F16, …) or too large for browser memory.' })), list);
      det.open = !!wasOpen;
      near.replaceChildren(det);
    }
    if ((autoOpen || !s.autoOpened) && groups.ok.length) {
      s.autoOpened = true;
      if (!open.size) out.querySelector('.repo-btn:not([disabled])')?.click(); // show the best match's files
    }
  }

  function emptyState(q) {
    const sugg = el('div', { class: 'row' }, ...SUGGEST.filter((x) => x.toLowerCase() !== q.toLowerCase()).map((x) => {
      const b = el('button', { type: 'button', class: 'btn', text: x });
      b.addEventListener('click', () => { $('pk-q').value = x; runSearch(x); });
      return b;
    }));
    return el('li', { class: 'empty-search' },
      el('p', {}, el('strong', { text: 'No compatible models found. ' }),
        `Most Qwen GGUFs on Hugging Face are newer architectures (Qwen3.8, Qwen4, MoE, vision / audio variants) that this engine doesn't support yet. It runs Qwen3 and Qwen3.5 (text) chat models with Q8_0, Q6_K, Q5_K, Q4_K or Q4_0 weights — try:`),
      sugg);
  }

  function repoItem(it, wasOpen) {
    const { r, state } = it;
    const { supported, fits } = filters();
    const li = el('li', { class: 'repo' + (state.kind === 'bad' ? ' unsupported' : state.kind === 'near' ? ' near-miss' : '') });
    const filesId = 'pk-files-' + r.id.replace(/\W/g, '-');
    const files = el('ul', { class: 'model-list files', id: filesId, hidden: true });
    const trust = trustOf(r.id);
    // the size range of the files this repo is counted for (projectors, unsupported and filtered-out files excluded)
    const sizes = (it.files || []).filter((x) => { const k = fileState(x).kind; return k === 'ok' || (k === 'large' && !fits); }).map((x) => x.f.size);
    const count = state.ok + (fits ? 0 : state.large);
    const summary = state.kind !== 'ok' ? state.reason
      : `${count} compatible file${count === 1 ? '' : 's'}`
        + (sizes.length ? ` · ${fmtSize(Math.min(...sizes))}${sizes.length > 1 ? ` – ${fmtSize(Math.max(...sizes))}` : ''}` : '');
    const btn = el('button', { type: 'button', class: 'repo-btn', 'aria-expanded': 'false', 'aria-controls': filesId },
      el('span', { class: 'chev', 'aria-hidden': 'true' }), el('span', { class: 'repo-id', text: r.id }),
      trust ? el('span', { class: 'badge current', text: trust === 'Official' ? 'Official' : 'Trusted' })
        : el('span', { class: 'badge muted', text: 'Community', title: 'Uploaded by a community member, not by Qwen or a widely trusted publisher' }),
      r.arch ? el('span', { class: 'tag', text: r.arch }) : null,
      r.params ? el('span', { class: 'tag', text: fmtParams(r.params) }) : null,
      el('span', { class: 'repo-stats', text: `${compact(r.downloads)} downloads · ${compact(r.likes)} likes` }),
      el('span', { class: 'repo-summary' + (state.kind === 'ok' ? '' : ' bad'), text: summary }));
    btn.dataset.id = r.id;
    if (!it.files?.length) { btn.disabled = true; btn.removeAttribute('aria-expanded'); }
    btn.addEventListener('click', () => {
      const open = btn.getAttribute('aria-expanded') !== 'true';
      btn.setAttribute('aria-expanded', String(open));
      files.hidden = !open;
      if (open && !files.childElementCount) fillFiles();
    });
    function fillFiles() {
      const sorted = it.files.map((x) => ({ ...x, s: fileState(x) }))
        .sort((a, b) => (a.s.kind === 'bad') - (b.s.kind === 'bad') || a.f.size - b.f.size);
      // near-miss repos show their files with reasons; otherwise the filters apply
      const hide = (x) => state.kind === 'ok' && ((supported && x.s.kind === 'bad') || (fits && x.s.kind === 'large'));
      const visible = sorted.filter((x) => !hide(x));
      const rows = visible.map((x) => fileRow(x, it.files.map((y) => y.f)));
      const nHidden = sorted.length - visible.length;
      if (nHidden) rows.push(el('li', { class: 'hint', text: `${nHidden} other file${nHidden === 1 ? '' : 's'} hidden (${[supported && 'unsupported', fits && 'too large'].filter(Boolean).join(' or ')}).` }));
      files.replaceChildren(...rows);
    }
    li.append(btn, files);
    if (wasOpen && it.files?.length) { btn.setAttribute('aria-expanded', 'true'); files.hidden = false; fillFiles(); }
    return li;
  }

  function fileRow({ f, v }, siblings = []) {
    const key = compatKey(f.url, f.size);
    let st = v.ok === false ? v : compatCache.get(key) || { checking: true };
    const title = f.name.replace(/\.gguf$/i, '');
    // a vision projector in the same repo goes with the model (downloaded when an image is attached)
    const mmproj = projectorFor({ kind: 'url', url: f.url }, siblings);
    const btn = actionButton('Select', () => choose({ kind: 'url', url: f.url, name: title, size: f.size, cfg: st.cfg, ...(mmproj && { mmproj }) }, true), { describedBy: title });
    const meta = (cfg) => [fmtSize(f.size), ramText(cfg, f.url)].filter(Boolean).join(' · ');
    const li = row({ title, tag: v.quant, meta: [meta(st.cfg)], status: st, actions: [btn] });
    const settle = (r) => {
      applyStatus(li, withFit(r, f.url), { button: btn, metaFor: meta });
      // a candidate that failed its header check: re-render so filters and counts account for it
      if (!r.ok && search) renderSearch();
    };
    applyStatus(li, st, { button: btn });
    if (st.checking) check(key, f.url, { size: f.size }).then((r) => { if (r) { st = r; settle(r); } });
    else if (st.ok) settle(st);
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

  /** Check a local File (or the parts of a split GGUF) and load it, or explain why not. Used by the file input and drag-and-drop. */
  async function useFile(file) {
    if (!ac || ac.signal.aborted) ac = new AbortController();
    let parts = null;
    if (Array.isArray(file)) {
      // a split GGUF: every part, in order; the first part's header is checked
      const idx = (f) => Number(/-(\d{5})-of-\d{5}\.gguf$/i.exec(f.name)?.[1] ?? 0);
      parts = [...file].sort((a, b) => idx(a) - idx(b));
      const n = Number(/-of-(\d{5})\.gguf$/i.exec(parts[0].name)?.[1] ?? 0);
      if (parts.length === 1) return useFile(parts[0]);
      if (n !== parts.length || idx(parts[0]) !== 1) {
        $('pk-file-result').textContent = `Choose all ${n || 'the'} parts of one split GGUF (…-00001-of-…, …-00002-of-…), or a single .gguf file.`;
        return false;
      }
      file = parts[0];
    } else if (/-00001-of-(\d{5})\.gguf$/i.test(file.name)) {
      const n = /-of-(\d{5})\.gguf$/i.exec(file.name)[1];
      $('pk-file-result').textContent = `${file.name} is part 1 of a ${Number(n)}-part GGUF: choose all ${Number(n)} files together.`;
      if (!dlg.open) open('pk-other'); else jump('pk-other');
      return false;
    }
    const r = await checkModel(file);
    if (!r.ok) {
      announce(`Can't use ${file.name}: ${r.reason}`);
      if (!dlg.open) open('pk-other'); else jump('pk-other');
      $('pk-file-result').textContent = `Can't use ${file.name}: ${r.reason}`;
      return false;
    }
    if (dlg.open) dlg.close();
    const name = file.name.replace(/(-00001-of-\d{5})?\.gguf$/i, '');
    ui.choose({ kind: 'file', file: parts ?? file, name, size: parts ? parts.reduce((n, f) => n + f.size, 0) : file.size, cfg: r.cfg }, { download: false });
    return true;
  }

  $('pk-search').addEventListener('submit', (e) => { e.preventDefault(); const q = $('pk-q').value.trim(); if (q) runSearch(q); });
  for (const id of ['pk-f-supported', 'pk-f-fits']) {
    $(id).addEventListener('change', () => {
      renderSearch();
      // turning "Supported only" back on after a shallow scan: keep looking for compatible repos
      const s = search;
      if (s && !s.scanning && !s.done && s.next && filters().supported && s.items.filter((it) => it.state?.kind === 'ok').length < SCAN.enough) scan(searchSeq);
    });
  }
  $('pk-url-form').addEventListener('submit', (e) => { e.preventDefault(); useUrl($('pk-url').value.trim()); });
  $('pk-file').addEventListener('change', (e) => { const fs = [...(e.target.files ?? [])]; e.target.value = ''; if (fs.length) useFile(fs.length > 1 ? fs : fs[0]); });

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

  // scroll the sheet body (never the dialog itself) so a section starts at its top
  function jump(id) {
    const body = dlg.querySelector('.sheet-body'), t = $(id);
    if (!body || !t) return;
    body.scrollTop += t.getBoundingClientRect().top - body.getBoundingClientRect().top;
  }
  for (const b of dlg.querySelectorAll('[data-jump]')) b.addEventListener('click', () => { jump(b.dataset.jump); $(b.dataset.jump)?.querySelector('h3')?.focus({ preventScroll: true }); });
  // Esc in the search box closes the picker (instead of clearing the query)
  $('pk-q').addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.preventDefault(); dlg.close(); } });

  function open(focusSection) {
    ac?.abort();
    ac = new AbortController();
    $('pk-file-result').textContent = '';
    $('pk-url-result').textContent = '';
    if (!dlg.open) dlg.showModal();
    const done = refresh();
    if (focusSection) {
      jump(focusSection);
      $(focusSection)?.querySelector('h3')?.focus({ preventScroll: true });
      done.then(() => jump(focusSection)); // the lists above it change height once they're filled in
    }
  }

  return { open, refresh, useFile };
}

const compact = (n) => (n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(1) + 'k' : String(n));
