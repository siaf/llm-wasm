// Tools (M3.5) for the chat UI: the tools panel (built-in tools, constrained decoding, max steps,
// MCP servers) and running a turn through the agent loop with inline tool-call cards.
// Loaded with import() only when tools are used; it in turn lazy-loads src/js/agent.js,
// src/js/tools/builtin.js and src/js/mcp.js, so none of them are in the core bundle.
import { renderMarkdown } from './markdown.js';

export const DEFAULT_TOOL_SETTINGS = {
  enabled: false,
  builtin: { calculator: true, current_time: true, date_math: true, fetch_page_text: false, run_js: false },
  confirmCode: true, // run_js: ask before running model-written code
  constrained: true,
  maxSteps: 4,
  servers: [], // [{ url, enabled, tools: { [name]: false } }] (tools default to enabled)
};

const BUILTIN_NOTES = {
  fetch_page_text: 'Only works for pages that allow cross-origin reads (CORS).',
  run_js: 'Runs code the model writes in an isolated sandbox: no network, no access to this page or your data, stopped after 2 s.',
};
// built-ins added after a user's settings were saved get their default
const withDefaults = (c) => {
  for (const [k, v] of Object.entries(DEFAULT_TOOL_SETTINGS.builtin)) if (c.builtin[k] === undefined) c.builtin[k] = v;
  if (c.confirmCode === undefined) c.confirmCode = true;
  return c;
};

/**
 * ui: { el, icon, $, announce, nf, settings, saveSettings, backend, getEngine(), copyButton, onChange() }
 * settings.tools holds the persisted tool settings (see DEFAULT_TOOL_SETTINGS).
 */
export function createToolsUi(ui) {
  const { el, icon, $, announce } = ui;
  const cfg = () => withDefaults(ui.settings.tools);
  const save = () => { ui.saveSettings(); ui.onChange?.(); };
  const conns = new Map(); // url -> { status: 'connecting'|'connected'|'error', tools, serverInfo, client, error, promise }
  let mods = null;
  let prepared = null; // tokenizer the constraint index was built for

  /** agent (real or mock), built-in tools and MCP client modules. */
  async function load() {
    if (mods) return mods;
    const [agent, builtin, mcp] = await Promise.all([
      ui.backend.mock && ui.backend.runAgent ? Promise.resolve({ runAgent: ui.backend.runAgent, prepareConstraint: ui.backend.prepareConstraint }) : import('../src/js/agent.js'),
      import('../src/js/tools/builtin.js'),
      import('../src/js/mcp.js'),
    ]);
    mods = { runAgent: agent.runAgent, prepareConstraint: agent.prepareConstraint, systemPrompt: agent.TOOL_SYSTEM_PROMPT, builtinTools: builtin.builtinTools, createRunJs: builtin.createRunJs, connectMcp: mcp.connectMcp };
    return mods;
  }

  /** Build the constraint vocabulary index for the loaded model (~0.25 s, once per model). */
  async function prepare() {
    await load();
    const engine = ui.getEngine();
    const tok = engine?.tokenizer;
    if (cfg().constrained && tok && prepared !== tok && mods.prepareConstraint) {
      prepared = tok;
      await new Promise((r) => setTimeout(r, 0)); // let the UI paint first
      try { mods.prepareConstraint(tok); } catch (e) { console.warn('prepareConstraint failed', e); }
    }
    for (const s of cfg().servers) if (s.enabled && !conns.has(s.url)) connect(s.url);
  }

  function connect(url) {
    const c = { status: 'connecting', tools: [], serverInfo: null, client: null, error: null };
    conns.set(url, c);
    renderPanel();
    c.promise = (async () => {
      await load();
      try {
        const r = await mods.connectMcp(url, { signal: AbortSignal.timeout(15000) });
        Object.assign(c, { status: 'connected', tools: r.tools, serverInfo: r.serverInfo, client: r.client });
        announce(`Connected to ${r.serverInfo?.name || url}: ${r.tools.length} tools.`);
      } catch (e) {
        const msg = String(e?.message || e);
        Object.assign(c, { status: 'error', error: mcpErrorText(msg) });
      }
      renderPanel();
      ui.onChange?.();
    })();
    return c.promise;
  }

  function disconnect(url) {
    const c = conns.get(url);
    conns.delete(url);
    c?.client?.close?.().catch?.(() => {});
  }

  /** The tools the model gets: enabled built-ins + enabled tools of connected servers (first name wins). */
  // run_js cards waiting for "Ask before running code", in call order (the agent runs calls in order)
  const codeCards = [];
  const confirmRun = (code, { signal } = {}) => {
    const card = codeCards.shift();
    return card ? card.confirm(signal) : Promise.resolve(false);
  };
  async function activeTools() {
    await load();
    const out = [], seen = new Set();
    for (const t of mods.builtinTools) {
      if (!cfg().builtin[t.name] || seen.has(t.name)) continue;
      seen.add(t.name);
      // run_js asks before every run (in its tool-call card) unless the user turned that off
      out.push(t.name === 'run_js' && cfg().confirmCode && mods.createRunJs ? mods.createRunJs({ confirm: confirmRun }) : t);
    }
    for (const s of cfg().servers) {
      if (!s.enabled) continue;
      const c = conns.get(s.url) || (connect(s.url), conns.get(s.url));
      await c.promise;
      if (c.status !== 'connected') continue;
      for (const t of c.tools) if (s.tools?.[t.name] !== false && !seen.has(t.name)) { seen.add(t.name); out.push(t); }
    }
    return out;
  }

  /** Short label for the composer toggle: number of tools that will be offered. */
  function enabledCount() {
    let n = Object.values(cfg().builtin).filter(Boolean).length;
    for (const s of cfg().servers) {
      const c = conns.get(s.url);
      if (s.enabled && c?.status === 'connected') n += c.tools.filter((t) => s.tools?.[t.name] !== false).length;
    }
    return n;
  }

  // ------------------------------------------------------------------ panel
  const dlg = $('tools-dialog');
  function openPanel() {
    renderPanel();
    if (!dlg.open) dlg.showModal();
    load().then(renderPanel);
    for (const s of cfg().servers) if (s.enabled && !conns.has(s.url)) connect(s.url);
  }

  function check(label, checked, onChange, { hint, disabled, ariaLabel } = {}) {
    const input = el('input', { type: 'checkbox', 'aria-label': ariaLabel || null });
    input.checked = !!checked;
    input.disabled = !!disabled;
    input.addEventListener('change', () => onChange(input.checked));
    return el('label', { class: 'check tool-check' }, input, el('span', {}, el('span', { class: 'tool-name', text: label }), hint ? el('small', { text: hint }) : null));
  }

  function renderPanel() {
    if (!dlg) return;
    const c = cfg();
    // built-in tools
    const builtinList = $('tools-builtin');
    builtinList.replaceChildren(...(mods?.builtinTools || Object.keys(DEFAULT_TOOL_SETTINGS.builtin).map((name) => ({ name }))).map((t) => el('li', {},
      check(t.name, c.builtin[t.name], (v) => { c.builtin[t.name] = v; save(); renderPanel(); }, { hint: [t.name === 'run_js' ? null : t.description, BUILTIN_NOTES[t.name]].filter(Boolean).join(' ') }),
      t.name === 'run_js' ? el('div', { class: 'tool-sub' }, check('Ask before running code', c.confirmCode, (v) => { c.confirmCode = v; save(); },
        { disabled: !c.builtin.run_js, hint: 'Shows the code in the chat with Run / Don’t run buttons.' })) : null)));
    for (const sub of builtinList.querySelectorAll('.tool-sub')) sub.style.cssText = 'margin:4px 0 0 28px';
    $('tools-constrained').checked = c.constrained;
    $('tools-max-steps').value = c.maxSteps;
    // MCP servers
    const list = $('tools-servers');
    list.replaceChildren(...c.servers.map((s) => serverItem(s)));
    $('tools-servers-empty').hidden = c.servers.length > 0;
  }

  function serverItem(s) {
    const c = conns.get(s.url);
    const status = !s.enabled ? { cls: 'muted', text: 'Disabled' }
      : !c || c.status === 'connecting' ? { cls: 'muted checking', text: 'Connecting…' }
        : c.status === 'connected' ? { cls: 'ok', text: 'Connected' } : { cls: 'bad', text: 'Error' };
    const name = c?.serverInfo?.name ? `${c.serverInfo.name}${c.serverInfo.version ? ' ' + c.serverInfo.version : ''}` : hostOf(s.url);
    const head = el('div', { class: 'srv-head' },
      check('', s.enabled, (v) => { s.enabled = v; save(); if (v) connect(s.url); else disconnect(s.url); renderPanel(); }, { ariaLabel: `Use server ${name}` }),
      el('div', { class: 'srv-main' }, el('div', { class: 'srv-name', text: name }), el('div', { class: 'srv-url', text: s.url })),
      el('span', { class: `badge ${status.cls}`, text: status.text }));
    const actions = el('div', { class: 'srv-actions' });
    if (s.enabled && c?.status === 'error') {
      const retry = el('button', { type: 'button', class: 'btn', text: 'Retry' });
      retry.addEventListener('click', () => connect(s.url));
      actions.append(retry);
    }
    const remove = el('button', { type: 'button', class: 'btn ghost icon danger', title: `Remove ${s.url}`, 'aria-label': `Remove server ${name}` }, icon('trash'));
    remove.addEventListener('click', () => {
      cfg().servers = cfg().servers.filter((x) => x !== s);
      disconnect(s.url);
      save();
      renderPanel();
      announce('Server removed.');
    });
    actions.append(remove);
    head.append(actions);
    const li = el('li', { class: 'srv' }, head);
    if (s.enabled && c?.status === 'error') li.append(el('p', { class: 'srv-error', role: 'alert', text: c.error }));
    if (s.enabled && c?.status === 'connected') {
      li.append(el('ul', { class: 'srv-tools' }, ...c.tools.map((t) => el('li', {},
        check(t.name, s.tools?.[t.name] !== false, (v) => { s.tools = { ...s.tools, [t.name]: v }; save(); }, { hint: t.description }))),
      c.tools.length ? null : el('li', { class: 'hint', text: 'This server has no tools.' })));
    }
    return li;
  }

  $('tools-constrained')?.addEventListener('change', (e) => { cfg().constrained = e.target.checked; save(); if (e.target.checked) prepare(); });
  $('tools-max-steps')?.addEventListener('change', (e) => {
    const v = Math.max(1, Math.min(12, Math.round(Number(e.target.value)) || DEFAULT_TOOL_SETTINGS.maxSteps));
    e.target.value = v;
    cfg().maxSteps = v;
    save();
  });
  $('tools-add-server')?.addEventListener('submit', (e) => {
    e.preventDefault();
    const input = $('tools-server-url');
    let url;
    try { url = new URL(input.value.trim()); } catch { url = null; }
    if (!url || !/^https?:$/.test(url.protocol)) { input.setCustomValidity('Enter the http(s) URL of a Streamable HTTP MCP endpoint, e.g. http://127.0.0.1:8765/mcp'); input.reportValidity(); return; }
    input.setCustomValidity('');
    if (cfg().servers.some((s) => s.url === url.href)) { input.value = ''; return; }
    cfg().servers.push({ url: url.href, enabled: true, tools: {} });
    input.value = '';
    save();
    connect(url.href);
  });
  $('tools-server-url')?.addEventListener('input', (e) => e.target.setCustomValidity(''));

  // ------------------------------------------------------------------ running a turn
  /**
   * Run one assistant turn through the agent loop, rendering into entry.body:
   * text segments (markdown) and tool-call cards, in order. Returns { stats, error, messages }.
   */
  async function run(entry, history, opts, hooks) {
    await prepare();
    const tools = await activeTools();
    const c = cfg();
    const flow = entry.body;
    flow.classList.add('agent-flow');
    flow.replaceChildren();
    let seg = null;
    const cards = new Map(); // index within step -> card
    const byId = new Map();
    codeCards.length = 0;
    let thinkText = '';
    const newSeg = () => { seg = { el: el('div', { class: 'ag-seg' }), md: {}, raw: '' }; flow.append(seg.el); return seg; };
    const render = (final = false) => {
      for (const s of flow.querySelectorAll('.ag-seg')) s.querySelector('.cursor')?.classList.remove('cursor');
      if (seg) {
        renderMarkdown(seg.el, seg.raw.replace(/^\s+/, ''), seg.md, { streaming: !final });
        if (!final && seg.raw.trim()) seg.el.lastElementChild?.classList.add('cursor');
      }
      for (const s of flow.querySelectorAll('.ag-seg')) if (!s.childElementCount) s.remove();
      if (thinkText) {
        entry.reasoning.hidden = false;
        entry.reasoning.querySelector('.think').textContent = thinkText.trim();
      }
      hooks.onRender(final);
    };
    let raf = 0;
    const schedule = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; render(); }); };
    const toolTime = { ms: 0, calls: 0 };
    let done = null, error = null;
    // without a system prompt of the user's, small models often answer from memory instead of calling a tool
    if (tools.length && mods.systemPrompt && history[0]?.role !== 'system') history = [{ role: 'system', content: mods.systemPrompt }, ...history];
    const inputLen = history.length;
    try {
      for await (const ev of mods.runAgent(ui.getEngine(), history, {
        ...opts, tools, maxSteps: c.maxSteps, constrained: c.constrained, toolChoice: 'auto', toolTimeoutMs: 30000,
      })) {
        switch (ev.type) {
          case 'step_start': newSeg(); cards.clear(); hooks.onStep?.(ev.step); break;
          case 'text':
            hooks.onToken();
            if (ev.thinking) { thinkText += ev.text; hooks.onThinking(true); } else { hooks.onThinking(false); seg.raw += ev.text; }
            schedule();
            break;
          case 'tool_call_start': {
            hooks.onToken();
            const card = toolCard(ev);
            cards.set(ev.index, card);
            render();
            flow.append(card.el);
            newSeg(); // text after the call goes below the card
            break;
          }
          case 'tool_call_delta': hooks.onToken(); cards.get(ev.index)?.delta(ev.text); break;
          case 'tool_call': {
            const card = cards.get(ev.index) || (() => { const k = toolCard(ev); cards.set(ev.index, k); flow.append(k.el); return k; })();
            card.call(ev);
            byId.set(ev.id, card);
            if (ev.name === 'run_js' && !ev.error) codeCards.push(card);
            announce(ev.error ? `Tool call to ${ev.name || 'unknown tool'} is invalid.` : `Calling ${ev.name}…`);
            break;
          }
          case 'tool_result': {
            byId.get(ev.id)?.result(ev);
            toolTime.ms += ev.durationMs || 0;
            toolTime.calls++;
            break;
          }
          case 'done': done = ev; break;
          default: break;
        }
      }
    } catch (e) {
      if (e?.name === 'AbortError' || opts.signal?.aborted) done = done || { stopReason: 'abort', text: seg?.raw || '', steps: [], totals: {} };
      else error = e;
    }
    cancelAnimationFrame(raf);
    for (const card of cards.values()) card.settle();
    for (const card of byId.values()) card.settle();
    render(true);
    entry.content = done?.text ?? '';
    entry.raw = flow.textContent; // non-empty when anything was shown
    const t = done?.totals || {};
    const last = done?.steps?.at(-1) || {};
    const stats = done ? {
      promptTokens: t.promptTokens ?? 0, cachedTokens: last.cachedTokens ?? 0, genTokens: t.genTokens ?? entry.tokens,
      prefillMs: t.prefillMs ?? 0, decodeMs: t.decodeMs ?? 0,
      prefillTokS: t.prefillMs ? ((t.prefilledTokens ?? 0) * 1000) / t.prefillMs : 0,
      decodeTokS: t.decodeMs ? ((t.genTokens ?? 0) * 1000) / t.decodeMs : 0,
      stopReason: { answer: 'eos', max_steps: 'max_steps' }[done.stopReason] ?? done.stopReason,
      steps: t.steps ?? done.steps?.length ?? 0, toolCalls: toolTime.calls, toolMs: toolTime.ms, constraintMs: t.constraintMs ?? 0,
      ctxUsed: (last.promptTokens ?? 0) + (last.genTokens ?? 0),
    } : null;
    const messages = done?.messages ? done.messages.slice(inputLen) : null;
    return { stats, error, messages };
  }

  /** A collapsible card for one tool call: name, arguments (streaming JSON), status, result, duration. */
  function toolCard(ev) {
    const details = el('details', { class: 'tool-card running' });
    const status = el('span', { class: 'tc-status' }, el('span', { class: 'spinner', 'aria-hidden': 'true' }), el('span', { class: 'sr-only', text: 'running' }));
    const nameEl = el('span', { class: 'tc-name', text: ev.name || 'tool call' });
    const preview = el('span', { class: 'tc-preview' });
    const dur = el('span', { class: 'tc-dur' });
    const summary = el('summary', {}, el('span', { class: 'tc-icon', 'aria-hidden': 'true' }, icon('wrench')), nameEl, preview, dur, status);
    const args = el('pre', { class: 'tc-args', tabindex: '0' });
    const result = el('pre', { class: 'tc-result', tabindex: '0', hidden: true });
    const resultLabel = el('div', { class: 'tc-label', text: 'Result', hidden: true });
    details.append(summary, el('div', { class: 'tc-body' }, el('div', { class: 'tc-label', text: 'Arguments' }), args, resultLabel, result));
    let raw = '';
    let settled = false;
    const setStatus = (kind, text) => {
      details.classList.remove('running');
      details.classList.add(kind);
      status.replaceChildren(icon(kind === 'ok' ? 'check' : 'x'), el('span', { class: 'sr-only', text }));
    };
    return {
      el: details,
      delta(text) {
        raw += text;
        const fn = /<function=([^>\n]*)>/.exec(raw);
        if (fn) {
          // Qwen3.5 XML: `<function=NAME>\n<parameter=K>\nV\n</parameter>\n…`; show `K: V` lines while it streams
          nameEl.textContent = fn[1];
          args.textContent = raw.slice(fn.index + fn[0].length).replace(/<\/function>[\s\S]*$/, '')
            .replace(/<parameter=([^>\n]*)>\n?/g, '$1: ').replace(/\n?<\/parameter>\n?/g, '\n').replace(/<\/?[\w=]*$/, '').trim();
          return;
        }
        if (/^\s*</.test(raw)) { args.textContent = ''; return; } // an XML call before its <function=…> tag is complete
        // the stream is `{"name": "...", "arguments": {...}}`; show the name as soon as it's known
        const m = /"name"\s*:\s*"([^"]*)"/.exec(raw);
        if (m) nameEl.textContent = m[1];
        const a = raw.indexOf('"arguments"');
        args.textContent = a >= 0 ? raw.slice(raw.indexOf(':', a) + 1).trim().replace(/\}\s*$/, '') : raw;
      },
      call(c) {
        if (c.name) nameEl.textContent = c.name;
        const code = c.name === 'run_js' && typeof c.arguments?.code === 'string' ? c.arguments.code : null;
        if (code != null) {
          // show the code itself (monospace, as written), not its JSON-escaped form
          details.classList.add('code-call');
          args.previousElementSibling.textContent = 'Code';
          args.textContent = code;
          const first = code.trim().split('\n')[0];
          preview.textContent = first.length > 60 ? first.slice(0, 59) + '…' : first;
        } else {
          if (c.arguments != null) args.textContent = JSON.stringify(c.arguments, null, 2);
          const flat = c.arguments && typeof c.arguments === 'object'
            ? Object.entries(c.arguments).map(([k, v]) => `${k}: ${JSON.stringify(v)}`).join(', ') : '';
          preview.textContent = flat ? `(${flat.length > 60 ? flat.slice(0, 59) + '…' : flat})` : '';
        }
        if (c.error) { settled = true; setStatus('err', 'invalid call'); details.classList.add('has-error'); preview.textContent += ' — ' + c.error; }
      },
      /** run_js "Ask before running code": Run / Don't run in the card; resolves true to run. */
      confirm(signal) {
        details.open = true;
        return new Promise((resolve) => {
          const run = el('button', { type: 'button', class: 'btn primary', text: 'Run' });
          const skip = el('button', { type: 'button', class: 'btn', text: 'Don’t run' });
          const bar = el('div', { class: 'tc-confirm', role: 'group', 'aria-label': 'Run this code?' },
            el('span', { text: 'Run this code in the sandbox? (no network, no access to this page)' }), run, skip);
          bar.style.cssText = 'display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:8px 0';
          const finish = (v) => { bar.remove(); signal?.removeEventListener('abort', onAbort); resolve(v); };
          const onAbort = () => finish(false);
          // Run starts disabled and ignores activation for 500 ms, and focus goes to the group (not to Run), so
          // a key typed at the moment the prompt appears can't approve the code
          const shownAt = performance.now();
          run.disabled = true;
          setTimeout(() => { run.disabled = false; }, 500);
          run.addEventListener('click', () => { if (performance.now() - shownAt >= 500) finish(true); });
          skip.addEventListener('click', () => finish(false));
          signal?.addEventListener('abort', onAbort, { once: true });
          bar.tabIndex = -1;
          args.after(bar);
          announce('The model wants to run code. Review it, then choose Run or Don’t run.');
          bar.focus({ preventScroll: true });
        });
      },
      result(r) {
        settled = true;
        resultLabel.hidden = false;
        result.hidden = false;
        let out = r.output ?? '';
        try { out = JSON.stringify(JSON.parse(out), null, 2); } catch { /* plain text */ }
        result.textContent = out.length > 4000 ? out.slice(0, 4000) + '\n…' : out;
        dur.textContent = `${Math.round(r.durationMs)} ms`;
        if (r.ok) setStatus('ok', 'done');
        else { setStatus('err', 'failed'); result.classList.add('err'); }
      },
      settle() { if (!settled) { settled = true; setStatus('err', 'not run'); dur.textContent = 'not run'; } },
    };
  }

  return { openPanel, prepare, activeTools, enabledCount, run, load, conns };
}

/** "127.0.0.1:8765" for a server URL (its row title until the server tells its name). */
const hostOf = (url) => { try { return new URL(url).host; } catch { return url; } };

/** A connection error in words: what to check, and the origin a server has to allow (CORS). */
export function mcpErrorText(msg, origin = globalThis.location?.origin) {
  const code = /HTTP (\d{3})/i.exec(msg)?.[1];
  if (code === '404') return 'Nothing found at this address (HTTP 404). Check the path; Streamable HTTP servers usually serve /mcp.';
  if (code === '401' || code === '403') return `The server refused the connection (HTTP ${code}); servers that need sign-in aren't supported yet.`;
  if (code) return `The server answered with an error (HTTP ${code}).`;
  if (/fetch|network|cors|load failed/i.test(msg)) return `Couldn't connect. Is the server running, and does it allow cross-origin requests (CORS) from ${origin}?`;
  return msg;
}
