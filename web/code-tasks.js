// Code-generation task set: a request for a small web app and objective checks of the result.
//
// A check is the body of an async function that runs inside the generated page, with `t` (makeCheckHelpers below) in
// scope; it throws (or t.assert fails) when the app misbehaves. The same source runs in the UI's sandboxed preview
// (web/code-sandbox.js) and, through WebDriver `execute/async`, in a real browser (scripts/webdriver/). Each check
// starts from a freshly loaded page with empty storage, so it sets up the state it needs. A check with
// `afterReload` reloads the page (the sandbox keeps the page's localStorage across the reload) and runs that body too.
// Every task also fails on uncaught errors and console.error output of the page.

/** Helpers for checks, `t` in a check body. Self-contained: serialized with toString() into the page. */
export function makeCheckHelpers() {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];
  const need = (s) => {
    const e = typeof s === 'string' ? $(s) : s;
    if (!e) throw new Error(`no element matches ${s}`);
    return e;
  };
  const text = (s) => need(s).textContent.replace(/\s+/g, ' ').trim();
  // rAF stalls in hidden or throttled pages: a frame is a rAF or 100 ms, whichever comes first
  const frame = () => new Promise((r) => { const id = setTimeout(r, 100); requestAnimationFrame(() => { clearTimeout(id); r(); }); });
  const frames = async (n = 1) => { for (let i = 0; i < n; i++) await frame(); };
  const visible = (s) => {
    const e = need(s);
    if (e.hidden || e.closest('[hidden]')) return false;
    const cs = getComputedStyle(e);
    return cs.display !== 'none' && cs.visibility !== 'hidden' && e.getClientRects().length > 0;
  };
  const assert = (cond, msg) => { if (!cond) throw new Error(msg); };
  const eq = (got, want, what) => { if (String(got) !== String(want)) throw new Error(`${what}: expected ${JSON.stringify(String(want))}, got ${JSON.stringify(String(got))}`); };
  async function click(s) { need(s).click(); await frames(2); }
  /** Set an input's value as typing does (input + change events); enter: then press Enter (keydown / keyup, form submit). */
  async function type(s, value, { enter = false } = {}) {
    const e = need(s);
    e.focus();
    const set = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(e), 'value')?.set;
    if (set) set.call(e, String(value)); else e.value = String(value);
    e.dispatchEvent(new Event('input', { bubbles: true }));
    e.dispatchEvent(new Event('change', { bubbles: true }));
    if (enter) {
      const k = { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true };
      const go = e.dispatchEvent(new KeyboardEvent('keydown', k));
      e.dispatchEvent(new KeyboardEvent('keypress', k));
      e.dispatchEvent(new KeyboardEvent('keyup', k));
      if (go && e.form) e.form.requestSubmit();
    }
    await frames(2);
  }
  /** A canvas's pixels: {nonBlank: share of pixels unlike the top-left one, hash}. */
  function canvas(s) {
    const c = need(s);
    const w = c.width, h = c.height;
    if (!w || !h) return { nonBlank: 0, hash: 0 };
    let ctx = c.getContext('2d'), data;
    if (ctx) data = ctx.getImageData(0, 0, w, h).data;
    else { // a WebGL canvas: copy it to a 2D one
      const o = document.createElement('canvas'); o.width = w; o.height = h;
      const oc = o.getContext('2d'); oc.drawImage(c, 0, 0); data = oc.getImageData(0, 0, w, h).data;
    }
    let diff = 0, hash = 2166136261;
    for (let i = 0; i < data.length; i += 4) {
      if (data[i] !== data[0] || data[i + 1] !== data[1] || data[i + 2] !== data[2] || data[i + 3] !== data[3]) diff++;
      hash = Math.imul(hash ^ (data[i] + 7 * data[i + 1] + 31 * data[i + 2] + 127 * data[i + 3]), 16777619);
    }
    return { nonBlank: diff / (w * h), hash: hash >>> 0 };
  }
  return { sleep, $, $$, need, text, frame, frames, visible, assert, eq, click, type, canvas };
}

/** Source of an async function (t) => { body } for a check body. */
export const checkFunctionSource = (body) => `async (t) => {\n${body}\n}`;

const TABLE_DATA = [
  ['Alice', 34, 'Paris'], ['Bob', 27, 'Berlin'], ['Carmen', 45, 'Madrid'],
  ['Daniel', 19, 'Toronto'], ['Erin', 52, 'Dublin'], ['Frank', 31, 'Oslo'],
];

/**
 * @typedef {{name: string, run: string, afterReload?: string}} Check
 * @typedef {{id: string, title: string, prompt: string, checks: Check[], smoke?: boolean}} CodeTask
 * @type {CodeTask[]}
 */
export const CODE_TASKS = [
  {
    id: 'hello',
    title: 'Hello page',
    smoke: true,
    prompt: 'Make a page with a heading <h1 id="title"> whose text is exactly "Hello, world!", centered on a dark background (#111111) with white text.',
    checks: [
      { name: 'the heading says "Hello, world!"', run: 't.eq(t.text("#title"), "Hello, world!", "#title text"); t.assert(t.need("#title").tagName === "H1", "#title is not an <h1>");' },
      { name: 'the heading text is light', run: 'const [r, g, b] = getComputedStyle(t.need("#title")).color.match(/\\d+/g).map(Number); t.assert(r + g + b > 600, `heading color is ${getComputedStyle(t.need("#title")).color}`);' },
    ],
  },
  {
    id: 'counter',
    title: 'Counter',
    prompt: 'Make a counter: a number in <span id="count"> that starts at 0, and three buttons: <button id="inc"> adds 1, <button id="dec"> subtracts 1, <button id="reset"> sets it back to 0. Style it as a centered card with large buttons.',
    checks: [
      { name: 'starts at 0', run: 't.eq(t.text("#count"), "0", "#count");' },
      { name: '+1 three times shows 3, -1 then shows 2', run: 'for (let i = 0; i < 3; i++) await t.click("#inc"); t.eq(t.text("#count"), "3", "#count after 3 × #inc"); await t.click("#dec"); t.eq(t.text("#count"), "2", "#count after #dec");' },
      { name: 'reset shows 0', run: 'await t.click("#inc"); await t.click("#reset"); t.eq(t.text("#count"), "0", "#count after #reset");' },
    ],
  },
  {
    id: 'fizzbuzz',
    title: 'FizzBuzz list',
    prompt: 'Make a page that uses JavaScript to fill an ordered list <ol id="out"> with 30 <li> items for the numbers 1 to 30: "Fizz" for multiples of 3, "Buzz" for multiples of 5, "FizzBuzz" for multiples of both, otherwise the number. Show the list in three columns.',
    checks: [
      { name: '30 items', run: 't.eq(t.$$("#out > li").length, 30, "number of #out > li");' },
      { name: 'values are right', run: 'const v = t.$$("#out > li").map((li) => li.textContent.trim()); for (let n = 1; n <= 30; n++) t.eq(v[n - 1], n % 15 === 0 ? "FizzBuzz" : n % 3 === 0 ? "Fizz" : n % 5 === 0 ? "Buzz" : n, `item ${n}`);' },
    ],
  },
  {
    id: 'temperature',
    title: 'Temperature converter',
    prompt: 'Make a temperature converter with two number inputs, <input id="celsius" type="number"> and <input id="fahrenheit" type="number">, each with a visible <label>. Typing in one updates the other immediately (on the "input" event), rounded to at most one decimal place (F = C × 9/5 + 32).',
    checks: [
      { name: '100 °C → 212 °F', run: 'await t.type("#celsius", "100"); t.eq(Number(t.need("#fahrenheit").value), 212, "#fahrenheit for 100 °C");' },
      { name: '32 °F → 0 °C', run: 'await t.type("#fahrenheit", "32"); t.eq(Number(t.need("#celsius").value), 0, "#celsius for 32 °F");' },
      { name: '37 °C → 98.6 °F', run: 'await t.type("#celsius", "37"); t.eq(Number(t.need("#fahrenheit").value), 98.6, "#fahrenheit for 37 °C");' },
      { name: 'inputs have labels', run: 'for (const id of ["celsius", "fahrenheit"]) t.assert(t.need("#" + id).labels?.length > 0, `#${id} has no <label>`);' },
    ],
  },
  {
    id: 'tabs',
    title: 'Accessible tabs',
    prompt: 'Make an accessible tabs component: an element with role="tablist" holding three <button role="tab"> elements labelled "One", "Two" and "Three", each controlling a panel with role="tabpanel" (aria-controls / id). Only the selected tab\'s panel is visible (use the hidden attribute on the others); the selected tab has aria-selected="true" and the others aria-selected="false". The first tab is selected at start; clicking a tab selects it.',
    checks: [
      { name: 'three tabs, the first selected', run: 'const tabs = t.$$("[role=tab]"); t.eq(tabs.length, 3, "number of [role=tab]"); t.eq(tabs.map((x) => x.textContent.trim()).join(","), "One,Two,Three", "tab labels"); t.eq(tabs[0].getAttribute("aria-selected"), "true", "aria-selected of the first tab");' },
      { name: 'one panel visible at start', run: 't.eq(t.$$("[role=tabpanel]").filter((p) => t.visible(p)).length, 1, "visible tab panels");' },
      {
        name: 'clicking "Two" selects it and shows its panel',
        run: 'const tabs = t.$$("[role=tab]"); await t.click(tabs[1]); t.eq(tabs.map((x) => x.getAttribute("aria-selected")).join(","), "false,true,false", "aria-selected after clicking Two");'
          + ' const shown = t.$$("[role=tabpanel]").filter((p) => t.visible(p)); t.eq(shown.length, 1, "visible tab panels");'
          + ' const want = tabs[1].getAttribute("aria-controls"); if (want) t.eq(shown[0].id, want, "visible panel id"); else t.assert(shown[0] === t.$$("[role=tabpanel]")[1], "the second panel should be the visible one");',
      },
    ],
  },
  {
    id: 'table',
    title: 'Sortable, filterable table',
    prompt: 'Make a sortable, filterable table component for this data (name, age, city): '
      + TABLE_DATA.map((r) => r.join(', ')).join('; ') + '. Render a <table id="people"> with a <thead> of three <th> headers "Name", "Age", "City" '
      + '(with data-key="name", data-key="age", data-key="city") and one <tbody> row per person. An <input id="filter"> above the table shows only rows whose name contains '
      + 'the typed text (case-insensitive). Clicking a header sorts the rows by that column ascending (ages as numbers); clicking the same header again sorts descending.',
    checks: [
      { name: 'six rows', run: 't.eq(t.$$("#people tbody tr").length, 6, "rows");' },
      { name: 'filter "an" leaves Daniel and Frank', run: 'await t.type("#filter", "an"); const rows = t.$$("#people tbody tr").filter((r) => t.visible(r)); t.eq(rows.map((r) => r.cells[0].textContent.trim()).sort().join(","), "Daniel,Frank", "visible names for filter an"); await t.type("#filter", "");' },
      {
        name: 'age header sorts ascending, then descending',
        run: 'const ages = () => t.$$("#people tbody tr").filter((r) => t.visible(r)).map((r) => Number(r.cells[1].textContent.trim()));'
          + ' await t.click("#people th[data-key=age]"); t.eq(ages().join(","), "19,27,31,34,45,52", "ages after one click");'
          + ' await t.click("#people th[data-key=age]"); t.eq(ages().join(","), "52,45,34,31,27,19", "ages after two clicks");',
      },
    ],
  },
  {
    id: 'todo',
    title: 'Todo app with localStorage',
    prompt: 'Make a small todo app: an <input id="new-todo"> and a <button id="add">. Adding (the button or the Enter key) appends an <li> with the text to <ul id="list">; each <li> also has a <button class="delete"> that removes it. Empty text adds nothing. Save the todos in localStorage and restore them when the page loads.',
    checks: [
      { name: 'adds two items', run: 'await t.type("#new-todo", "milk"); await t.click("#add"); await t.type("#new-todo", "eggs"); await t.click("#add"); const li = t.$$("#list li"); t.eq(li.length, 2, "items after adding two"); t.assert(li[0].textContent.includes("milk") && li[1].textContent.includes("eggs"), "the items should read milk, eggs");' },
      { name: 'empty text adds nothing', run: 'const n = t.$$("#list li").length; await t.type("#new-todo", ""); await t.click("#add"); t.eq(t.$$("#list li").length, n, "items after adding empty text");' },
      { name: 'Enter adds an item', run: 'const n = t.$$("#list li").length; await t.type("#new-todo", "bread", { enter: true }); t.eq(t.$$("#list li").length, n + 1, "items after Enter");' },
      {
        name: 'delete removes an item and the rest survives a reload',
        run: 'for (const x of ["milk", "eggs"]) { await t.type("#new-todo", x); await t.click("#add"); } const milk = t.$$("#list li").find((li) => li.textContent.includes("milk")); t.assert(milk, "no milk item"); await t.click(t.need(milk.querySelector(".delete") ?? "#list li .delete")); const left = t.$$("#list li"); t.eq(left.length, 1, "items after deleting one of two"); t.assert(left[0].textContent.includes("eggs"), "eggs should remain");',
        afterReload: 'const li = t.$$("#list li"); t.assert(li.length >= 1, "no items after a reload (are they saved in localStorage?)"); t.assert(li.some((x) => x.textContent.includes("eggs")), "eggs is missing after a reload"); t.assert(!li.some((x) => x.textContent.includes("milk")), "the deleted milk came back after a reload");',
      },
    ],
  },
  {
    id: 'particles',
    title: 'Canvas particle simulation',
    prompt: 'Make a canvas particle simulation with controls: a <canvas id="sim" width="400" height="300"> (2D context) where at least 50 colored particles move and bounce off the walls, animated with requestAnimationFrame; an <input type="range" id="count" min="10" max="500"> that sets the number of particles; and a <button id="pause"> that pauses and resumes the animation.',
    checks: [
      { name: 'canvas is 400 × 300 and drawn', run: 'const c = t.need("#sim"); t.eq(`${c.width}x${c.height}`, "400x300", "canvas size"); await t.frames(10); t.assert(t.canvas("#sim").nonBlank > 0.001, "the canvas is blank after 10 frames");' },
      { name: 'it animates', run: 'const a = t.canvas("#sim").hash; await t.frames(10); t.assert(t.canvas("#sim").hash !== a, "the canvas did not change in 10 frames");' },
      { name: 'pause stops it, a second click resumes', run: 'await t.click("#pause"); await t.frames(3); const a = t.canvas("#sim").hash; await t.frames(10); t.eq(t.canvas("#sim").hash, a, "canvas hash while paused"); await t.click("#pause"); await t.frames(10); t.assert(t.canvas("#sim").hash !== a, "the canvas did not change after resuming");' },
      { name: 'the range input exists', run: 'const r = t.need("#count"); t.eq(r.type, "range", "#count type");' },
    ],
  },
];

export const taskById = (id) => CODE_TASKS.find((x) => x.id === id);
