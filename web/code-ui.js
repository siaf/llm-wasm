// Code mode of the chat UI: describe a web app, the loaded model writes it (HTML / CSS / JS in one file) into an
// editor as it streams, the app runs in a sandboxed preview (web/code-sandbox.js), and errors or failed checks go back
// to the model for a fix (web/code-gen.js). "Test suite" runs the fixed task set (web/code-tasks.js) and reports
// pass rate, rounds, tokens and speed. Loaded with import() when Code mode opens.
import { CODE_TASKS } from './code-tasks.js';
import { codeLoop, runSuite, engineGenerator, partialCode, suiteMarkdown } from './code-gen.js';
import { createPreview } from './code-sandbox.js';

const MAX_TOKENS = 4096;

/** ui: { el, icon, $, announce, nf, copyButton, getEngine(), isBusy(), onExit(), onBusy(busy) } */
export function createCodeUi(ui) {
  const { el, icon, announce, nf } = ui;
  const root = ui.$('code-view');
  let task = null; // the example whose checks apply (while the prompt is its text)
  let run = null; // { controller }
  let session = null, sessionOf = null;
  let suite = null; // last suite result
  let editorDirty = false;

  // ---------- markup ----------
  const promptBox = el('textarea', { id: 'code-prompt', rows: '5', placeholder: 'Describe a small web app, e.g. "a tip calculator with a slider for the tip percentage"', 'aria-describedby': 'code-checks-note' });
  const checksNote = el('p', { id: 'code-checks-note', class: 'hint' });
  const examples = el('div', { class: 'code-examples', role: 'group', 'aria-label': 'Examples' },
    ...CODE_TASKS.map((t) => el('button', { type: 'button', class: 'chip-btn', 'data-task': t.id, title: t.prompt, onclick: () => pickTask(t) }, t.title)));
  const rounds = el('select', { id: 'code-rounds', 'aria-label': 'Fix rounds' }, ...[1, 2, 3, 4, 5].map((n) => el('option', { value: String(n), ...(n === 3 ? { selected: true } : {}) }, n === 1 ? '1 round (no fixes)' : `up to ${n} rounds`)));
  const genBtn = el('button', { type: 'button', id: 'code-generate', class: 'btn primary', onclick: () => generate() }, icon('play'), el('span', { text: 'Generate' }));
  const stopBtn = el('button', { type: 'button', id: 'code-stop', class: 'btn', hidden: true, onclick: () => stop() }, icon('stop'), el('span', { text: 'Stop' }));
  const log = el('ol', { id: 'code-log', class: 'code-log', 'aria-label': 'Generation rounds' });
  const suiteBtn = el('button', { type: 'button', id: 'code-suite-run', class: 'btn', onclick: () => runTests() }, `Run all ${CODE_TASKS.length} tasks`);
  const suiteOut = el('div', { id: 'code-suite-out', class: 'code-suite-out' });
  const noModel = el('div', { id: 'code-no-model', class: 'code-no-model', hidden: true },
    el('p', {}, el('strong', { text: 'Load a model first.' }), ' Code mode uses the model loaded in chat. Larger models write much better apps (Qwen4-35B-A3B on WebGPU; Qwen3.5-4B for a smaller one).'),
    el('button', { type: 'button', class: 'btn primary', onclick: () => ui.onExit({ load: true }) }, 'Choose and load a model'));

  const editor = el('textarea', { id: 'code-editor', class: 'code-editor', spellcheck: 'false', autocapitalize: 'off', autocomplete: 'off', wrap: 'off', 'aria-label': 'Generated code (editable)', placeholder: 'The generated index.html appears here.' });
  editor.addEventListener('input', () => { editorDirty = true; runEditedBtn.disabled = !editor.value.trim() || !!run; });
  const editorStatus = el('span', { class: 'muted code-status', id: 'code-editor-status' });
  const runEditedBtn = el('button', { type: 'button', class: 'btn ghost', id: 'code-run-edited', disabled: true, title: 'Run the code in the editor (your edits included) and its checks', onclick: () => runEdited() }, icon('redo'), el('span', { class: 'lbl', text: 'Run' }));
  const frameWrap = el('div', { class: 'code-frame-wrap', id: 'code-frame-wrap' });
  const consoleList = el('ol', { class: 'code-console', id: 'code-console', 'aria-label': 'Preview console', role: 'log' });
  const checkBadge = el('span', { class: 'code-badge', id: 'code-check-badge', hidden: true });

  root.replaceChildren(
    el('div', { class: 'code-side' },
      el('h1', { class: 'code-title', text: 'Build a web app' }),
      el('p', { class: 'muted code-lead', text: 'The model writes the HTML, CSS and JavaScript on this device. The app runs in a sandboxed preview with no network and no access to this page; errors and failed checks go back to the model to fix.' }),
      noModel,
      el('label', { for: 'code-prompt', class: 'sr-only', text: 'App description' }), promptBox,
      el('p', { class: 'code-ex-label muted', text: 'Examples (with automatic checks):' }), examples, checksNote,
      el('div', { class: 'code-row' }, rounds, el('span', { class: 'spacer' }), stopBtn, genBtn),
      log,
      el('details', { class: 'code-suite', id: 'code-suite' },
        el('summary', { text: 'Test suite' }),
        el('p', { class: 'hint', text: `Generates all ${CODE_TASKS.length} example apps in turn (greedy, up to the selected rounds each) and runs their checks in the preview: pass rate, rounds, tokens, time to first token and generation speed per task.` }),
        suiteBtn, suiteOut)),
    el('div', { class: 'code-main' },
      el('section', { class: 'code-pane code-editor-pane', 'aria-label': 'Code' },
        el('header', { class: 'code-pane-head' }, el('span', { class: 'code-file', text: 'index.html' }), editorStatus, el('span', { class: 'spacer' }), runEditedBtn, ui.copyButton(() => editor.value, 'Copy code')),
        editor),
      el('section', { class: 'code-pane code-preview-pane', 'aria-label': 'Preview' },
        el('header', { class: 'code-pane-head' }, el('span', { class: 'code-file', text: 'Preview' }), checkBadge, el('span', { class: 'spacer' }), el('span', { class: 'muted code-sandbox-note', text: 'sandboxed · no network' })),
        frameWrap, consoleList)),
  );

  const preview = createPreview(frameWrap, { onLog: addConsole });
  promptBox.addEventListener('input', () => { if (task && promptBox.value.trim() !== task.prompt) setTask(null); updateButtons(); });
  promptBox.addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); generate(); } });

  // ---------- helpers ----------
  function setTask(t) {
    task = t;
    for (const b of examples.children) b.setAttribute('aria-pressed', String(b.dataset.task === t?.id));
    checksNote.textContent = t ? `${t.checks.length} automatic checks for "${t.title}": ${t.checks.map((c) => c.name).join('; ')}. Uncaught errors also count as failures.`
      : 'Free-form request: uncaught errors and console errors in the preview go back to the model.';
  }
  function pickTask(t) {
    promptBox.value = t.prompt;
    setTask(t);
    updateButtons();
    promptBox.focus();
  }
  function addConsole({ level, text }) {
    consoleList.append(el('li', { class: `lvl-${level}` }, el('span', { class: 'lvl', text: level === 'log' || level === 'info' ? '›' : level === 'warn' ? '⚠' : '✕' }), el('span', { text })));
    while (consoleList.children.length > 200) consoleList.firstChild.remove();
    consoleList.scrollTop = consoleList.scrollHeight;
  }
  function setBadge(checks, errors) {
    if (!checks.length && !errors.length) { checkBadge.hidden = true; return; }
    const ok = checks.filter((c) => c.ok).length;
    const good = ok === checks.length && !errors.length;
    checkBadge.hidden = false;
    checkBadge.className = `code-badge ${good ? 'ok' : 'bad'}`;
    checkBadge.textContent = checks.length ? `${ok} / ${checks.length} checks${errors.length ? ` · ${errors.length} error${errors.length > 1 ? 's' : ''}` : ''}` : `${errors.length} error${errors.length > 1 ? 's' : ''}`;
  }
  function updateButtons() {
    const busy = !!run;
    const loaded = !!ui.getEngine();
    noModel.hidden = loaded;
    genBtn.disabled = busy || !loaded || !promptBox.value.trim();
    genBtn.hidden = busy;
    stopBtn.hidden = !busy;
    suiteBtn.disabled = busy || !loaded;
    runEditedBtn.disabled = busy || !editor.value.trim();
    editor.readOnly = busy;
    promptBox.readOnly = busy;
    for (const b of examples.children) b.disabled = busy;
    rounds.disabled = busy;
    ui.onBusy?.(busy);
  }
  const fmtS = (ms) => (ms == null ? '–' : `${nf(ms / 1000, ms < 10000 ? 2 : 1)} s`);
  const statsText = (s) => !s ? '' : [`${nf(s.genTokens ?? 0)} tokens`, s.decodeTokS ? `${nf(s.decodeTokS, 1)} tok/s` : null, `TTFT ${fmtS(s.ttftMs)}`, s.cachedTokens ? `${nf(s.cachedTokens)} cached` : null].filter(Boolean).join(' · ');

  async function generatorFor(engine) {
    if (sessionOf !== engine) {
      session?.close?.();
      // a conversation of its own (engine.session): the chat's KV cache stays parked instead of being overwritten
      session = typeof engine.session === 'function' ? await engine.session({ partition: 'code' }).catch(() => null) : null;
      sessionOf = engine;
    }
    return engineGenerator(session ?? engine, { maxTokens: MAX_TOKENS, temperature: 0 });
  }

  /** Stream one loop into the log / editor / preview; returns its 'done' event. */
  async function drive(loop, { label } = {}) {
    let card = null, raw = '', paint = 0, done = null;
    const repaint = () => {
      paint = 0;
      const code = partialCode(raw);
      if (code) { editor.value = code; editor.scrollTop = editor.scrollHeight; }
      card?.querySelector('.code-round-text')?.replaceChildren(document.createTextNode(explanationSoFar(raw) || '…'));
    };
    for await (const ev of loop) {
      if (ev.type === 'round') {
        raw = '';
        editorStatus.textContent = `writing (round ${ev.round})…`;
        card = el('li', { class: 'code-round', 'aria-busy': 'true' },
          el('div', { class: 'code-round-head' }, el('strong', { text: `${label ? label + ' · ' : ''}Round ${ev.round}` }), el('span', { class: 'muted code-round-stats', text: 'writing…' })),
          el('p', { class: 'code-round-text', text: '…' }));
        log.append(card);
        card.scrollIntoView({ block: 'nearest' });
        if (ev.round > 1) consoleList.replaceChildren();
      } else if (ev.type === 'token') {
        raw = ev.raw;
        if (!paint) paint = requestAnimationFrame(repaint);
      } else if (ev.type === 'code') {
        if (paint) { cancelAnimationFrame(paint); paint = 0; }
        editor.value = ev.code || partialCode(ev.raw);
        editorDirty = false;
        editorStatus.textContent = ev.code ? `${nf(ev.code.split('\n').length)} lines · checking…` : 'no code in the answer';
        card.querySelector('.code-round-text').textContent = ev.explanation || (ev.code ? '' : ev.raw.slice(0, 400));
        card.querySelector('.code-round-stats').textContent = statsText(ev.stats);
        consoleList.replaceChildren();
      } else if (ev.type === 'report') {
        card.removeAttribute('aria-busy');
        const r = ev.report;
        setBadge(r.checks ?? [], r.errors ?? []);
        editorStatus.textContent = editor.value ? `${nf(editor.value.split('\n').length)} lines` : '';
        const list = el('ul', { class: 'code-checks' },
          ...(r.checks ?? []).map((c) => el('li', { class: c.ok ? 'ok' : 'bad' }, el('span', { class: 'mark', 'aria-hidden': 'true', text: c.ok ? '✓' : '✕' }), el('span', { text: c.ok ? c.name : `${c.name}: ${c.error}` }))),
          ...(r.fatal ? [el('li', { class: 'bad' }, el('span', { class: 'mark', 'aria-hidden': 'true', text: '✕' }), el('span', { text: r.fatal }))] : []),
          ...(r.errors ?? []).map((e) => el('li', { class: 'bad' }, el('span', { class: 'mark', 'aria-hidden': 'true', text: '✕' }), el('span', { text: e }))));
        card.append(list);
        card.classList.add(ev.problems.length ? 'bad' : 'ok');
        if (!ev.problems.length) card.append(el('p', { class: 'code-pass', text: (r.checks ?? []).length ? 'All checks passed.' : 'Runs without errors.' }));
      } else if (ev.type === 'done') done = ev;
    }
    return done;
  }
  const explanationSoFar = (raw) => {
    const s = raw.replace(/^[\s\S]*<\/think>/, '');
    const i = s.indexOf('```');
    return (i >= 0 ? s.slice(0, i) : s).trim().slice(0, 600);
  };

  // ---------- actions ----------
  async function generate() {
    const engine = ui.getEngine();
    const text = promptBox.value.trim();
    if (!engine || !text || run) return;
    if (ui.isBusy?.()) { announce('The model is busy answering in chat. Stop it or wait, then try again.'); return; }
    run = { controller: new AbortController() };
    updateButtons();
    log.replaceChildren();
    try {
      const done = await drive(codeLoop({
        generate: await generatorFor(engine), evaluate: (code, checks, o) => preview.evaluate(code, checks, o),
        prompt: text, checks: task?.checks ?? [], maxRounds: Number(rounds.value), signal: run.controller.signal,
      }));
      if (done) {
        const t = done.totals;
        log.append(el('li', { class: `code-summary ${done.passed ? 'ok' : 'bad'}` },
          el('strong', { text: done.passed ? `Done in ${t.rounds} round${t.rounds > 1 ? 's' : ''}` : run.controller.signal.aborted ? 'Stopped' : `Still failing after ${t.rounds} round${t.rounds > 1 ? 's' : ''}` }),
          el('span', { class: 'muted', text: ` · ${nf(t.genTokens)} tokens · ${t.decodeTokS ? nf(t.decodeTokS, 1) + ' tok/s · ' : ''}${fmtS(t.wallMs)}` })));
        announce(done.passed ? 'The app is ready and passes its checks.' : 'The app still has problems; see the rounds list.');
      }
    } catch (e) {
      console.warn(e);
      log.append(el('li', { class: 'code-summary bad' }, el('strong', { text: 'Generation failed: ' }), String(e?.message || e)));
    } finally {
      run = null;
      updateButtons();
    }
  }

  async function runEdited() {
    if (run || !editor.value.trim()) return;
    run = { controller: new AbortController() };
    updateButtons();
    consoleList.replaceChildren();
    try {
      const r = await preview.evaluate(editor.value, task?.checks ?? [], { signal: run.controller.signal });
      setBadge(r.checks, r.errors);
      announce(`${r.checks.filter((c) => c.ok).length} of ${r.checks.length} checks passed, ${r.errors.length} errors.`);
    } finally { run = null; updateButtons(); }
  }

  async function runTests({ ids } = {}) {
    const tasks = ids ? CODE_TASKS.filter((t) => ids.includes(t.id)) : CODE_TASKS;
    const engine = ui.getEngine();
    if (!engine || run) return;
    run = { controller: new AbortController() };
    updateButtons();
    log.replaceChildren();
    const table = el('table', { class: 'code-suite-table' },
      el('thead', {}, el('tr', {}, ...['Task', 'Result', 'Rounds', 'Checks', 'Tokens', 'TTFT', 'tok/s', 'Time'].map((h) => el('th', { scope: 'col', text: h })))),
      el('tbody'));
    const summary = el('p', { class: 'code-suite-summary', role: 'status', text: 'Running…' });
    suiteOut.replaceChildren(summary, table);
    const rowOf = new Map();
    for (const t of tasks) {
      const tr = el('tr', { 'data-task': t.id }, el('th', { scope: 'row', text: t.title }), ...Array.from({ length: 7 }, () => el('td', { text: '' })));
      table.tBodies[0].append(tr);
      rowOf.set(t.id, tr);
    }
    const gen = await generatorFor(engine);
    const t0 = performance.now();
    try {
      const done = new Set();
      const suiteRun = runSuite({
        tasks, generate: gen, evaluate: (code, checks, o) => preview.evaluate(code, checks, o), maxRounds: Number(rounds.value),
        signal: run.controller.signal,
        consume: (t, loop) => {
          promptBox.value = t.prompt;
          setTask(t);
          rowOf.get(t.id).cells[1].textContent = 'running…';
          return drive(loop, { label: t.title });
        },
        onResult: (r) => {
          const tr = rowOf.get(r.id), tt = r.totals;
          const vals = [r.passed ? 'pass' : 'fail', String(r.rounds), `${r.checks.filter((c) => c.ok).length} / ${r.checks.length}`, nf(tt.genTokens ?? 0), fmtS(tt.ttftMs), tt.decodeTokS ? nf(tt.decodeTokS, 1) : '–', fmtS(tt.taskMs)];
          vals.forEach((v, i) => { tr.cells[i + 1].textContent = v; });
          tr.className = r.passed ? 'ok' : 'bad';
          done.add(r);
          summary.textContent = `${[...done].filter((x) => x.passed).length} of ${done.size} passed so far…`;
        },
      });
      suite = await suiteRun;
      suite.wallMs = performance.now() - t0;
      suite.model = engine.info?.config?.name ?? null;
      suite.backend = engine.info?.backend ?? null;
      suite.markdown = suiteMarkdown(suite);
      summary.textContent = `Passed ${suite.passed} of ${suite.total} (${nf(suite.passRate * 100)} %) in ${fmtS(suite.wallMs)}.`;
      announce(summary.textContent);
    } catch (e) {
      console.warn(e);
      summary.textContent = `The test suite stopped: ${e?.message || e}`;
    } finally {
      run = null;
      updateButtons();
    }
    return suite;
  }

  function stop() { run?.controller.abort(); }

  setTask(null);
  updateButtons();
  return {
    show() { updateButtons(); if (!promptBox.value) promptBox.focus(); },
    update: updateButtons,
    stop,
    get busy() { return !!run; },
    get suite() { return suite; },
    runTests, generate, pickTask: (id) => pickTask(CODE_TASKS.find((t) => t.id === id)),
    setPrompt(text) { promptBox.value = text; setTask(CODE_TASKS.find((t) => t.prompt === text) ?? null); updateButtons(); },
    get editor() { return editor.value; },
    get dirty() { return editorDirty; },
  };
}
