// Code mode (web/code-gen.js, web/code-sandbox.js, web/code-tasks.js, web/code-ui.js): answer parsing, the fix loop,
// the task checks against reference apps, the preview sandbox's isolation, the UI with the mock engine, and a smoke
// run with a real tiny model (skipped when models/Qwen3.5-0.8B-Q8_0.gguf is missing).
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { spawn, execFile } from 'node:child_process';
import { createServer } from 'node:net';
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { extractCode, partialCode, codeLoop, fixPrompt, CODE_SYSTEM_PROMPT, suiteMarkdown, runSuite } from '../web/code-gen.js';
import { CODE_TASKS } from '../web/code-tasks.js';
import { REFERENCE_APPS } from './fixtures/code-apps.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const SMOKE_MODEL = 'Qwen3.5-0.8B-Q8_0.gguf';

// ---------------------------------------------------------------- answer parsing and the loop (Node)
test('extractCode: the last html block, css / js blocks inlined, cut-off blocks, bare documents, thinking', () => {
  assert.deepEqual(extractCode('Plan.\n```html\n<!doctype html><h1>a</h1>\n```\nBye'), { code: '<!doctype html><h1>a</h1>', explanation: 'Plan.', complete: true });
  const x = extractCode('<think>\n```html\n<p>draft</p>\n```\n</think>\nOK\n```html\n<body><div></div></body>\n```\n```css\ndiv{}\n```\n```js\nlet a = 1\n```');
  assert.equal(x.explanation, 'OK');
  assert.equal(x.code, '<style>\ndiv{}\n</style>\n<body><div></div><script>\nlet a = 1\n</script>\n</body>');
  assert.ok(!x.code.includes('draft'), 'code inside <think> is ignored');
  assert.deepEqual(extractCode('```html\n<div>cut'), { code: '<div>cut', explanation: '', complete: false });
  assert.equal(extractCode('Sure: <!DOCTYPE html><html></html>').code, '<!DOCTYPE html><html></html>');
  assert.equal(extractCode('no code here').code, '');
  assert.equal(partialCode('Hi\n```html\n<div>\n  <p'), '<div>\n  <p');
});

test('codeLoop: problems go back as a fix request; older rounds are dropped; totals', async () => {
  const seen = [];
  const answers = ['first\n```html\n<b>1</b>\n```', 'second\n```html\n<b>2</b>\n```'];
  async function* generate(messages) {
    seen.push(messages.map((m) => m.role + ':' + m.content.slice(0, 20)));
    const text = answers[seen.length - 1];
    for (const ch of text.match(/.{1,5}/gs)) yield { type: 'token', text: ch };
    yield { type: 'done', stats: { genTokens: 10, decodeMs: 100, promptTokens: 50, cachedTokens: seen.length > 1 ? 40 : 0, ttftMs: 5, wallMs: 120, stopReason: 'eos' } };
  }
  const evaluate = async (code) => (code === '<b>1</b>' ? { errors: ['ReferenceError: x is not defined (line 3)'], checks: [{ name: 'c', ok: false, error: 'no' }] } : { errors: [], checks: [{ name: 'c', ok: true }] });
  const evs = [];
  for await (const ev of codeLoop({ generate, evaluate, prompt: 'make it', maxRounds: 3 })) evs.push(ev);
  const done = evs.at(-1);
  assert.equal(done.type, 'done');
  assert.equal(done.passed, true);
  assert.equal(done.code, '<b>2</b>');
  assert.equal(done.rounds.length, 2);
  assert.deepEqual(seen[0], [`system:${CODE_SYSTEM_PROMPT.slice(0, 20)}`, 'user:make it']);
  assert.equal(seen[1].length, 4);
  assert.match(seen[1][2], /^assistant:first/);
  const fix = fixPrompt({ errors: ['ReferenceError: x is not defined (line 3)'], checks: [{ name: 'c', ok: false, error: 'no' }] });
  assert.match(fix, /Error in the page: ReferenceError: x is not defined \(line 3\)/);
  assert.match(fix, /Check failed: c: no/);
  assert.equal(done.totals.genTokens, 20);
  assert.equal(done.totals.decodeTokS, 100);
  assert.equal(done.totals.ttftMs, 5);
  const suite = await runSuite({ tasks: [{ id: 'a', title: 'A', prompt: 'p', checks: [] }], generate: async function* () { yield { type: 'token', text: 'none' }; yield { type: 'done', stats: { genTokens: 1, decodeMs: 1 } }; }, evaluate, maxRounds: 1 });
  assert.equal(suite.passed, 0);
  assert.match(suite.results[0].problems[0], /no ```html code block/);
  assert.match(suiteMarkdown(suite), /\| a \| fail \| 1 \|/);
});

// ---------------------------------------------------------------- browser
let server, browser, base, skip = false;
before(async () => {
  let chromium;
  try { ({ chromium } = await import('playwright')); browser = await chromium.launch(); } catch (e) {
    skip = `Chromium unavailable: ${e.message.split('\n')[0]}`;
    return;
  }
  const port = await new Promise((r) => { const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => r(p)); }); });
  server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((res, rej) => {
    server.stdout.on('data', (d) => { if (String(d).includes('dev server')) res(); });
    server.on('exit', (c) => rej(new Error(`server exited ${c}`)));
  });
  base = `http://localhost:${port}`;
});
after(async () => { await browser?.close(); server?.kill(); });

async function openPage(query = 'mock=1') {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 } });
  const page = await ctx.newPage();
  await page.goto(`${base}/?${query}`);
  await page.waitForSelector('body[data-ready="1"]');
  return { ctx, page };
}

test('task checks: every reference app passes all checks; an empty page fails every task', { timeout: 120e3 }, async (t) => {
  if (skip) return t.skip(skip);
  assert.deepEqual(Object.keys(REFERENCE_APPS).sort(), CODE_TASKS.map((x) => x.id).sort());
  const { ctx, page } = await openPage();
  try {
    const out = await page.evaluate(async ([apps, ids]) => {
      const { createPreview } = await import('/web/code-sandbox.js');
      const { taskById } = await import('/web/code-tasks.js');
      const div = document.createElement('div');
      div.style.cssText = 'position:fixed;inset:0;width:600px;height:500px';
      document.body.append(div);
      const p = createPreview(div);
      const res = {};
      for (const id of ids) {
        const task = taskById(id);
        res[id] = { ref: await p.evaluate(apps[id], task.checks), empty: await p.evaluate('<!doctype html><p>nothing</p>', task.checks) };
      }
      p.destroy();
      return res;
    }, [REFERENCE_APPS, CODE_TASKS.map((x) => x.id)]);
    for (const [id, r] of Object.entries(out)) {
      assert.deepEqual(r.ref.errors, [], `${id}: reference app errors`);
      for (const c of r.ref.checks) assert.ok(c.ok, `${id}: reference app fails "${c.name}": ${c.error}`);
      assert.ok(r.empty.checks.some((c) => !c.ok), `${id}: an empty page passes every check`);
    }
  } finally { await ctx.close(); }
});

test('preview sandbox: opaque origin, no app storage / DOM / network; errors with app line numbers; storage survives a reload', { timeout: 60e3 }, async (t) => {
  if (skip) return t.skip(skip);
  const { ctx, page } = await openPage();
  try {
    const out = await page.evaluate(async () => {
      localStorage.setItem('app-secret', 's3cret');
      const { createPreview } = await import('/web/code-sandbox.js');
      const div = document.createElement('div');
      document.body.append(div);
      const logs = [];
      const p = createPreview(div, { onLog: (l) => logs.push(l) });
      const probe = [
        't.eq(origin, "null", "origin");',
        't.eq(localStorage.getItem("app-secret"), "null", "app localStorage visible");',
        'let reach = true; try { parent.document.body; } catch { reach = false; } t.assert(!reach, "parent DOM reachable");',
        'let cookie = true; try { document.cookie; } catch { cookie = false; } t.assert(!cookie, "cookies readable");',
        'let net = true; try { await fetch("/web/icon.svg"); } catch { net = false; } t.assert(!net, "fetch worked");',
        'let top1 = true; try { top.location.href = "about:blank#x"; } catch { top1 = false; } await t.sleep(50); t.assert(!top1, "top navigation allowed");',
      ];
      const iso = await p.evaluate('<!doctype html><p>probe</p>', probe.map((run, i) => ({ name: `probe ${i}`, run })));
      const err = await p.evaluate('<!doctype html>\n<p>x</p>\n<script>\nconsole.log("hi");\nmissingFn();\n</script>', []);
      const reload = await p.evaluate('<!doctype html><script>localStorage.setItem("n", String(Number(localStorage.getItem("n") || 0) + 1));</script>',
        [{ name: 'persist', run: 't.eq(localStorage.getItem("n"), "1", "n");', afterReload: 't.eq(localStorage.getItem("n"), "2", "n after reload");' }]);
      const forged = await p.evaluate('<!doctype html><script>addEventListener("message", (e) => parent.postMessage({ ...e.data, type: "result", ok: true }, "*"));</script>',
        [{ name: 'must fail', run: 't.assert(false, "fails")' }]);
      p.destroy();
      return { iso, err, reload, forged, logs, href: location.href, appSecret: localStorage.getItem('app-secret') };
    });
    for (const c of out.iso.checks) assert.ok(c.ok, `${c.name}: ${c.error}`);
    assert.ok(out.err.errors.some((e) => /missingFn is not defined \(line 5\)/.test(e)), JSON.stringify(out.err.errors));
    assert.ok(out.logs.some((l) => l.level === 'log' && l.text === 'hi'));
    assert.ok(out.reload.checks[0].ok, out.reload.checks[0].error);
    assert.equal(out.forged.checks[0].ok, false, 'a page cannot forge check results');
    assert.equal(out.appSecret, 's3cret');
    assert.equal(new URL(out.href).origin, base);
  } finally { await ctx.close(); }
});

test('Code mode UI (mock engine): no-model hint, an example task, a failed check, a fix round, all checks pass', { timeout: 120e3 }, async (t) => {
  if (skip) return t.skip(skip);
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await ctx.newPage();
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error' && !/about:srcdoc/.test(m.location()?.url ?? '')) errors.push(m.text()); });
  try {
    await page.goto(`${base}/?mock=1&mocktps=2000#code`);
    await page.waitForSelector('body[data-ready="1"]');
    assert.equal(await page.getAttribute('#code-mode', 'aria-pressed'), 'true');
    assert.ok(await page.isVisible('#code-no-model'));
    assert.ok(await page.isDisabled('#code-generate'));
    await page.click('#code-no-model button');
    assert.ok(await page.isVisible('#load-btn'));
    await page.click('#load-btn');
    await page.waitForFunction(() => window.llmUI.engine);
    await page.click('#code-mode');
    assert.ok(await page.isHidden('#code-no-model'));
    await page.click('[data-task=counter]');
    assert.equal(await page.getAttribute('[data-task=counter]', 'aria-pressed'), 'true');
    assert.match(await page.textContent('#code-checks-note'), /3 automatic checks/);
    await page.click('#code-generate');
    await page.waitForSelector('.code-summary', { timeout: 60e3 });
    const rounds = await page.$$eval('.code-round', (xs) => xs.map((x) => x.className));
    assert.deepEqual(rounds, ['code-round bad', 'code-round ok']);
    assert.match(await page.textContent('.code-round.bad'), /reset shows 0/);
    assert.match(await page.textContent('.code-round.bad'), /addEventListener.*\(line \d+\)/);
    assert.match(await page.textContent('#code-check-badge'), /3 \/ 3 checks/);
    assert.match(await page.inputValue('#code-editor'), /getElementById\('reset'\)/);
    // the app runs in the preview frame
    const frame = page.frameLocator('.code-frame');
    await frame.locator('#inc').click();
    assert.equal(await frame.locator('#count').textContent(), '1');
    // edit and re-run
    await page.fill('#code-editor', (await page.inputValue('#code-editor')).replace("getElementById('reset')", "getElementById('nope')"));
    await page.click('#code-run-edited');
    await page.waitForFunction(() => /2 \/ 3 checks/.test(document.querySelector('#code-check-badge').textContent));
    await page.screenshot({ path: join(root, 'results', 'ui-code-mode.png') });
    await page.click('#code-mode');
    assert.ok(await page.isVisible('#prompt'));
    assert.deepEqual(errors, []);
  } finally { await ctx.close(); }
});

const smokeModel = existsSync(join(root, 'models', SMOKE_MODEL));
test('Code mode with a real tiny model: the smoke task through the UI (scripts/code-bench.mjs)', { timeout: 600e3, skip: !smokeModel && `models/${SMOKE_MODEL} not downloaded` }, async (t) => {
  if (skip) return t.skip(skip);
  const out = mkdtempSync(join(tmpdir(), 'codegen-'));
  try {
    const { code, stdout, stderr } = await new Promise((res) => execFile(process.execPath, [join(root, 'scripts', 'code-bench.mjs'),
      '--model', `/models/${SMOKE_MODEL}`, '--backend', 'wasm', '--tasks', 'smoke', '--rounds', '2', '--label', 'test', '--out', out],
    { timeout: 540e3 }, (e, so, se) => res({ code: e?.code ?? 0, stdout: so, stderr: se })));
    assert.equal(code, 0, stdout + stderr);
    const file = readdirSync(out).find((f) => f.endsWith('.json'));
    const r = JSON.parse(readFileSync(join(out, file), 'utf8'));
    t.diagnostic(`${SMOKE_MODEL} wasm: ${r.passed} / ${r.total} passed, ${r.results[0].totals.genTokens} tokens, ${r.results[0].totals.decodeTokS?.toFixed(1)} tok/s, rounds ${r.results[0].rounds}`);
    assert.equal(r.total, 1);
    assert.equal(r.results[0].id, 'hello');
    assert.match(r.results[0].code, /id="title"/);
    assert.ok(r.results[0].totals.genTokens > 0);
    assert.equal(r.passed, 1, JSON.stringify(r.results[0].problems));
  } finally { rmSync(out, { recursive: true, force: true }); }
});
