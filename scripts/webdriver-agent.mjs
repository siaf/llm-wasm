// A browser agent over W3C WebDriver, with the model in llm.wasm. Three modes:
//   --smoke                 a local signup form: type, select, check, submit, read the confirmation
//   --goal "<text>" --url   a goal on a local page (127.0.0.1 / localhost only: a test tool, not for live sites)
//   --codegen               generate → test in a real browser → fix: the model writes each app of the code-generation
//                           task set (web/code-tasks.js), the bridge serves it, the task's checks run in the browser and
//                           the agent tests the app by using it; problems go back to the model (up to --rounds)
//
// Browser (any W3C WebDriver remote end):
//   --driver chromedriver (default; --chromedriver <path>, else PATH or tools/chromedriver/) [--headed]
//   --driver safaridriver (Safari: Develop → Allow Remote Automation, once)
//   --webdriver-url http://127.0.0.1:<port> [--capabilities '<json>']   a running remote end
// Model (an OpenAI-style endpoint; llm.wasm in Chrome via scripts/agent-server.mjs):
//   --endpoint http://127.0.0.1:8091   or   --model models/<file>.gguf [--backend webgpu|wasm] [--budget none] [--ctx N]
// Options: --max-steps 12, --tool-choice auto|required, --roles webdriver|script (element roles from the remote end's
//   computedrole / computedlabel, or from the page script only), --tasks <ids>|all, --rounds 3, --no-agent (codegen:
//   checks only), --label, --out results/, --screenshots <dir>
//
// Writes results/webdriver-<date>-<label>.json / .md: outcome, steps, timings, and the WebDriver commands used (and
// those that failed) on this remote end.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { join, resolve, basename } from 'node:path';
import { parseArgs, root, today, sleep } from './lib/common.mjs';
import { WebDriver, capabilitiesFor, freePort } from './webdriver/client.mjs';
import { runWebAgent, endpointChat, isLocalUrl } from './webdriver/agent.mjs';
import { startAppServer, webdriverEvaluator, endpointGenerator } from './webdriver/codegen.mjs';
import { SIGNUP_PAGE, SIGNUP_GOAL, SIGNUP_EXPECTED } from './webdriver/pages.mjs';
import { CODE_TASKS } from '../web/code-tasks.js';
import { runSuite, suiteMarkdown } from '../web/code-gen.js';

const a = parseArgs();
if (a.url && !isLocalUrl(a.url)) { console.error(`--url ${a.url}: local pages only (http://127.0.0.1 or localhost)`); process.exit(2); }
const mode = a.codegen ? 'codegen' : a.goal ? 'goal' : 'smoke';
const driver = a['webdriver-url'] ? 'remote' : a.driver ?? 'chromedriver';
const maxSteps = Number(a['max-steps'] ?? 12), toolChoice = a['tool-choice'] ?? 'auto', roles = a.roles ?? 'webdriver';
const outDir = a.out ? resolve(a.out) : join(root, 'results');
const shots = a.screenshots ? resolve(a.screenshots) : null;
if (shots) mkdirSync(shots, { recursive: true });

function findChromedriver() {
  if (a.chromedriver) return resolve(a.chromedriver);
  const dir = join(root, 'tools', 'chromedriver');
  const walk = (d) => { for (const f of existsSync(d) ? readdirSync(d, { withFileTypes: true }) : []) { const p = join(d, f.name); if (f.isDirectory()) { const r = walk(p); if (r) return r; } else if (f.name === 'chromedriver') return p; } return null; };
  return walk(dir) ?? 'chromedriver';
}

// ---- model endpoint ----
let modelProc = null, endpoint = a.endpoint;
if (!endpoint) {
  if (!a.model) { console.error('need --endpoint <url> or --model <gguf> (see the header of this file)'); process.exit(2); }
  const port = await freePort();
  const args = [join(root, 'scripts', 'agent-server.mjs'), '--model', a.model, '--port', String(port), '--backend', a.backend ?? 'webgpu'];
  for (const k of ['budget', 'ctx', 'threads', 'mmproj']) if (a[k] != null) args.push(`--${k}`, String(a[k]));
  modelProc = spawn(process.execPath, args, { stdio: ['ignore', 'pipe', 'inherit'] });
  modelProc.stdout.on('data', (d) => process.stdout.write(`[model] ${d}`));
  endpoint = `http://127.0.0.1:${port}`;
  for (let i = 0; ; i++) {
    if (modelProc.exitCode != null) { console.error('agent-server exited'); process.exit(1); }
    try { if ((await fetch(`${endpoint}/health`)).ok) break; } catch { /* loading */ }
    await sleep(1000);
  }
}
const health = await (await fetch(`${endpoint}/health`)).json();
const chat = endpointChat(endpoint);

// ---- browser ----
const wd = await WebDriver.start({ driver, binary: driver === 'chromedriver' ? findChromedriver() : undefined, url: a['webdriver-url'] });
const caps = a.capabilities ? JSON.parse(a.capabilities) : capabilitiesFor(driver, { headless: !a.headed });
const session = await wd.newSession(caps);
await wd.setTimeouts({ script: 30000, pageLoad: 30000, implicit: 0 }).catch(() => {});
const browserInfo = { driver, name: session.capabilities?.browserName ?? null, version: session.capabilities?.browserVersion ?? null, platform: session.capabilities?.platformName ?? null };
console.log(`browser: ${browserInfo.name} ${browserInfo.version ?? ''} via ${driver}; model: ${health.model} (${health.backend})`);
const server = await startAppServer();
const screenshot = shots ? async (tag) => { const b64 = await wd.screenshot(); const f = join(shots, `webdriver-${a.label ?? mode}-${tag}.png`); writeFileSync(f, Buffer.from(b64, 'base64')); return basename(f); } : null;
const logStep = (s) => console.log(`  step ${s.step}: ${s.action ?? '(no action)'} ${s.args ? JSON.stringify(s.args) : ''}${s.result ? ` → ${s.result.slice(0, 100)}` : ''}${s.error ? ` ✕ ${s.error}` : ''}${s.note ? ` [${s.note}]` : ''}${s.thought ? `  // ${s.thought.slice(0, 80)}` : ''}`);

let out = { date: new Date().toISOString(), mode, model: health.model, engine: health.backend, browser: browserInfo, toolChoice, roles };
let md = '';
let exitCode = 0;
try {
  if (mode === 'codegen') {
    const ids = a.tasks == null || a.tasks === 'all' ? CODE_TASKS.map((t) => t.id) : String(a.tasks).split(',');
    const tasks = CODE_TASKS.filter((t) => ids.includes(t.id));
    const rounds = [];
    const evaluate = webdriverEvaluator({
      wd, server, chat, agent: !a['no-agent'], maxSteps, toolChoice, roles, onStep: logStep,
      onRound: (r) => {
        rounds.push(r);
        const rep = r.report;
        console.log(`  ${r.task} round ${r.round}: checks ${rep.checks.filter((c) => c.ok).length} / ${rep.checks.length}, ${rep.errors.length} errors${rep.agent ? `; tester: ${rep.agent.stopReason === 'done' ? (rep.agent.success ? 'works' : `fails: ${rep.agent.message}`) : rep.agent.stopReason ?? rep.agent.error} (agrees: ${rep.agent.agrees})` : ''}`);
      },
    });
    const run = await runSuite({
      tasks, generate: endpointGenerator(chat), evaluate, maxRounds: Number(a.rounds ?? 3),
      onEvent: (ev) => { if (ev.type === 'code') console.log(`${ev.task} round ${ev.round}: ${ev.stats?.genTokens ?? '?'} tokens, ${ev.code.split('\n').length} lines`); },
      onResult: (r) => console.log(`${r.id}: ${r.passed ? 'PASS' : 'FAIL'} in ${r.rounds} round(s)${r.problems.length ? ` — ${r.problems[0]}` : ''}`),
    });
    const agentRounds = rounds.filter((r) => r.report.agent && r.report.agent.agrees != null);
    out = { ...out, ...run, rounds: rounds.map((r) => ({ task: r.task, round: r.round, checks: r.report.checks, errors: r.report.errors, agent: r.report.agent ?? null, checksMs: r.report.checksMs })),
      agentAgreement: agentRounds.length ? agentRounds.filter((r) => r.report.agent.agrees).length / agentRounds.length : null };
    md = suiteMarkdown(run, { title: `Generate → test in ${browserInfo.name} over WebDriver → fix: ${health.model} (${health.backend})` })
      + (out.agentAgreement != null ? `\nTester agent's verdict agrees with the checks in ${Math.round(out.agentAgreement * 100)} % of ${agentRounds.length} rounds.\n` : '');
    exitCode = 0;
  } else {
    const url = mode === 'smoke' ? server.put('signup.html', SIGNUP_PAGE, { raw: true }) : a.url;
    const goal = mode === 'smoke' ? SIGNUP_GOAL : String(a.goal);
    console.log(`goal: ${goal}\nurl: ${url}`);
    const ep = await runWebAgent({ wd, chat, goal, startUrl: url, maxSteps, toolChoice, roles, onStep: logStep, screenshot });
    let verified = null;
    if (mode === 'smoke') {
      const msg = await wd.executeSync('return document.getElementById("msg")?.textContent ?? null;').catch(() => null);
      verified = { pageMessage: msg, expected: SIGNUP_EXPECTED, ok: msg === SIGNUP_EXPECTED && ep.stopReason === 'done' && ep.success && ep.message.includes('Ada Lovelace') };
      exitCode = verified.ok ? 0 : 1;
    }
    out = { ...out, goal, url: mode === 'smoke' ? '(local signup page)' : url, success: ep.success, message: ep.message, stopReason: ep.stopReason, verified, totals: ep.totals, rolesUsed: ep.roles, steps: ep.steps };
    console.log(`→ ${ep.stopReason}: success=${ep.success} "${ep.message}"${verified ? ` · verified: ${verified.ok}` : ''}`);
    md = `### WebDriver agent (${mode}): ${health.model} (${health.backend}) in ${browserInfo.name} ${browserInfo.version ?? ''}\n\nGoal: ${goal}\n\n`
      + `Result: ${ep.stopReason}, success ${ep.success}${verified ? `, verified ${verified.ok}` : ''}: "${ep.message}"\n\n| step | action | result | gen tokens | model s |\n|---|---|---|---|---|\n`
      + ep.steps.map((s) => `| ${s.step} | ${s.action ?? '–'} ${s.args ? JSON.stringify(s.args).replace(/\|/g, '&#124;') : ''} | ${(s.result ?? s.error ?? '').slice(0, 80).replace(/\|/g, '&#124;')} | ${s.timings?.genTokens ?? '–'} | ${(s.modelMs / 1000).toFixed(2)} |`).join('\n') + '\n';
  }
  out.webdriver = { roles: out.rolesUsed ?? null, commands: wd.usage() };
  md += `\nWebDriver commands (${driver}):\n\n| command | count | failed | errors |\n|---|---|---|---|\n${wd.usage().map((u) => `| \`${u.command}\` | ${u.count} | ${u.failed} | ${Object.entries(u.errors).map(([k, v]) => `${k} × ${v}`).join(', ')} |`).join('\n')}\n`;
  if (a.label !== false) {
    mkdirSync(outDir, { recursive: true });
    const base = join(outDir, `webdriver-${today()}-${a.label ?? `${mode}-${health.model}-${driver}`}`);
    writeFileSync(`${base}.json`, JSON.stringify(out, null, 2));
    writeFileSync(`${base}.md`, md);
    console.log(`→ ${base}.json`);
  }
} catch (e) {
  console.error(e);
  exitCode = 1;
} finally {
  await wd.close().catch(() => {});
  await server.close();
  modelProc?.kill();
}
process.exit(exitCode);
