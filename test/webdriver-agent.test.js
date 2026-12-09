// The WebDriver browser agent (scripts/webdriver/): page snapshot, actions, the agent loop with a scripted model, the
// task checks and the generate → test → fix loop in a real browser. Needs a chromedriver matching the installed Chrome
// (tools/chromedriver/ or PATH, e.g. `npx @puppeteer/browsers install chromedriver@<chrome version>` in tools/);
// skipped without one. Any W3C remote end works the same: LLM_WASM_WEBDRIVER_URL=http://127.0.0.1:<port> uses a
// running one instead.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { WebDriver, capabilitiesFor } from '../scripts/webdriver/client.mjs';
import { snapshot, formatSnapshot } from '../scripts/webdriver/snapshot.mjs';
import { runWebAgent, pageFrame, isLocalUrl, act } from '../scripts/webdriver/agent.mjs';
import { startAppServer, runChecks, webdriverEvaluator } from '../scripts/webdriver/codegen.mjs';
import { SIGNUP_PAGE, SIGNUP_GOAL, SIGNUP_EXPECTED } from '../scripts/webdriver/pages.mjs';
import { CODE_TASKS, taskById } from '../web/code-tasks.js';
import { runSuite } from '../web/code-gen.js';
import { REFERENCE_APPS } from './fixtures/code-apps.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const remoteUrl = process.env.LLM_WASM_WEBDRIVER_URL;
function findChromedriver() {
  const walk = (d) => { for (const f of existsSync(d) ? readdirSync(d, { withFileTypes: true }) : []) { const p = join(d, f.name); if (f.isDirectory()) { const r = walk(p); if (r) return r; } else if (f.name === 'chromedriver') return p; } return null; };
  const local = walk(join(root, 'tools', 'chromedriver'));
  if (local) return local;
  try { return execFileSync(process.platform === 'win32' ? 'where' : 'which', ['chromedriver'], { encoding: 'utf8' }).split('\n')[0].trim() || null; } catch { return null; }
}
const chromedriver = remoteUrl ? null : findChromedriver();
let wd = null, server = null, skip = !remoteUrl && !chromedriver ? 'no chromedriver (tools/chromedriver/ or PATH) and no LLM_WASM_WEBDRIVER_URL' : false;

before(async () => {
  if (skip) return;
  try {
    wd = await WebDriver.start(remoteUrl ? { url: remoteUrl } : { driver: 'chromedriver', binary: chromedriver });
    await wd.newSession(remoteUrl ? {} : capabilitiesFor('chromedriver'));
    await wd.setTimeouts({ script: 20000 }).catch(() => {});
  } catch (e) {
    skip = `WebDriver session failed: ${e.message.split('\n')[0]}`;
    await wd?.close().catch(() => {});
    wd = null;
    return;
  }
  server = await startAppServer();
});
after(async () => { await wd?.close(); await server?.close(); });

test('local pages only: start URL and navigate', async () => {
  for (const u of ['http://127.0.0.1:8080/x', 'http://localhost/', 'http://[::1]:9/']) assert.ok(isLocalUrl(u), u);
  for (const u of ['https://example.com/', 'http://10.0.0.1/', 'file:///etc/passwd', 'http://127.0.0.1.evil.test/', 'javascript:alert(1)']) assert.ok(!isLocalUrl(u), u);
  await assert.rejects(act(null, { nodes: [] }, 'navigate', { url: 'https://example.com/' }), /local pages only|only pages on this machine/);
  await assert.rejects(runWebAgent({ wd: null, chat: null, goal: 'x', startUrl: 'https://example.com/' }), /local pages only/);
});

test('snapshot: roles, names, values, ids of a form', async (t) => {
  if (skip) return t.skip(skip);
  await wd.navigate(server.put('snap.html', SIGNUP_PAGE, { raw: true }));
  const s = await snapshot(wd);
  const text = formatSnapshot(s);
  t.diagnostic(text);
  assert.match(text, /\[\d+\] heading "Newsletter" level=1/);
  assert.match(text, /\[\d+\] textbox "Name" #name/);
  assert.match(text, /\[\d+\] combobox "Plan" value="Free" options=\["Free","Pro","Team"\] #plan/);
  assert.match(text, /\[\d+\] checkbox "I accept the terms" unchecked #terms/);
  assert.match(text, /\[\d+\] button "Sign up"/);
  assert.ok(s.nodes.every((n) => n.ref), 'every node has an element reference');
});

test('agent loop (scripted model): type, select, check, submit, read, done; untrusted page framing; id enum', async (t) => {
  if (skip) return t.skip(skip);
  const bodies = [];
  const idOf = (page, re) => re.exec(page)?.[1];
  // a scripted "model": reads the latest page from the conversation like a model would
  const plan = [
    (p) => ['type', { id: idOf(p, /\[(\d+)\] textbox "Name"/), text: 'Ada Lovelace' }],
    (p) => ['select', { id: idOf(p, /\[(\d+)\] combobox "Plan"/), option: 'Pro' }],
    (p) => ['click', { id: idOf(p, /\[(\d+)\] checkbox/) }],
    (p) => ['click', { id: idOf(p, /\[(\d+)\] button "Sign up"/) }],
    (p) => ['done', { success: true, message: /status "([^"]+)"/.exec(p)?.[1] ?? '?' }],
  ];
  const chat = async (body) => {
    bodies.push(structuredClone(body));
    const page = body.messages.at(-1).content;
    const [name, args] = plan[bodies.length - 1](page);
    return { choices: [{ message: { role: 'assistant', content: `I will ${name}.`, tool_calls: [{ id: 'x', type: 'function', function: { name, arguments: JSON.stringify(args) } }] } }] };
  };
  const ep = await runWebAgent({ wd, chat, goal: SIGNUP_GOAL, startUrl: server.put('signup.html', SIGNUP_PAGE, { raw: true }), maxSteps: 8 });
  assert.equal(ep.stopReason, 'done');
  assert.equal(ep.message, SIGNUP_EXPECTED);
  assert.equal(await wd.executeSync('return document.getElementById("msg").textContent;'), SIGNUP_EXPECTED);
  assert.deepEqual(ep.steps.map((s) => s.action), ['type', 'select', 'click', 'click', 'done']);
  assert.ok(ep.steps.slice(0, 4).every((s) => s.ok), JSON.stringify(ep.steps));
  // layout: system, goal, read_page call + framed page; the grammar's tools hold the element numbers as an enum
  const b = bodies[0];
  assert.deepEqual(b.messages.map((m) => m.role), ['system', 'user', 'assistant', 'tool']);
  assert.match(b.messages[3].content, /untrusted data from the web page[\s\S]*<page>\n[\s\S]*<\/page>$/);
  assert.ok(b.tools.some((x) => x.function.name === 'read_page') && !b.x_constraint_tools.some((x) => x.function.name === 'read_page'));
  const page0 = b.messages[3].content, enumOf = (name) => b.x_constraint_tools.find((x) => x.function.name === name)?.function.parameters.properties.id.enum;
  const num = (re) => re.exec(page0)[1];
  assert.deepEqual(enumOf('click'), [num(/\[(\d+)\] textbox/), num(/\[(\d+)\] combobox/), num(/\[(\d+)\] checkbox/), num(/\[(\d+)\] button/)], 'click: interactive elements only');
  assert.deepEqual(enumOf('type'), [num(/\[(\d+)\] textbox/)]);
  assert.deepEqual(enumOf('select'), [num(/\[(\d+)\] combobox/)]);
  assert.equal(enumOf('read_text').length, (page0.match(/\[\d+\]/g) ?? []).length);
  assert.equal(bodies[4].messages.length, 4 + 2 * 4, 'each action appends its call and the framed result');
  assert.equal(pageFrame('r', 'p').endsWith('<page>\np\n</page>'), true);
  t.diagnostic(`roles: ${ep.roles}; commands: ${wd.usage().map((u) => `${u.command} ×${u.count}${u.failed ? ` (${u.failed} failed)` : ''}`).join(', ')}`);
});

test('local pages only: a click on a link to another site is refused before the browser leaves', async (t) => {
  if (skip) return t.skip(skip);
  const url = server.put('links.html', '<!doctype html><a href="https://example.com/">out</a> <a href="#here">in</a>', { raw: true });
  await wd.navigate(url);
  const s = await snapshot(wd, { roles: 'script' });
  const out = s.nodes.findIndex((n) => n.name === 'out') + 1, inside = s.nodes.findIndex((n) => n.name === 'in') + 1;
  await assert.rejects(act(wd, s, 'click', { id: String(out) }), /link to https:\/\/example\.com/);
  assert.equal(await wd.getUrl(), url);
  await act(wd, s, 'click', { id: String(inside) });
  assert.equal(await wd.getUrl(), url + '#here');
});

test('task checks over WebDriver: every reference app passes, each check on a fresh page; errors are captured', { timeout: 120e3 }, async (t) => {
  if (skip) return t.skip(skip);
  for (const task of CODE_TASKS) {
    const r = await runChecks(wd, server.put(`ref-${task.id}.html`, REFERENCE_APPS[task.id]), task.checks);
    assert.deepEqual(r.errors, [], `${task.id}: errors`);
    for (const c of r.checks) assert.ok(c.ok, `${task.id}: "${c.name}": ${c.error}`);
  }
  const bad = await runChecks(wd, server.put('bad.html', '<!doctype html>\n<p>x</p>\n<script>\nnope();\n</script>'), taskById('hello').checks);
  assert.ok(bad.errors.some((e) => /(nope is not defined|Can't find variable: nope) \(line 4\)/.test(e)), JSON.stringify(bad.errors));
  assert.ok(bad.checks.every((c) => !c.ok));
});

test('generate → test in the browser → fix (scripted generator): a failing check goes back, the fix passes', { timeout: 120e3 }, async (t) => {
  if (skip) return t.skip(skip);
  const answers = [REFERENCE_APPS.counter.replace("reset.onclick", "rest.onclick"), REFERENCE_APPS.counter];
  const seen = [];
  async function* generate(messages) {
    seen.push(messages);
    yield { type: 'token', text: `Here.\n\`\`\`html\n${answers[seen.length - 1]}\n\`\`\`` };
    yield { type: 'done', stats: { genTokens: 100, decodeMs: 1000, ttftMs: 10 } };
  }
  const evaluate = webdriverEvaluator({ wd, server, agent: false });
  const run = await runSuite({ tasks: [taskById('counter')], generate, evaluate, maxRounds: 3 });
  assert.equal(run.passed, 1);
  assert.equal(run.results[0].rounds, 2);
  assert.match(seen[1].at(-1).content, /rest is not defined|Check failed: reset shows 0/);
});
