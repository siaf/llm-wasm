// Generate → test in a real browser → fix: the code-generation loop (web/code-gen.js) with a WebDriver browser as the
// test bench. A local server (127.0.0.1) serves each generated app as a top-level page (remote ends may act on the
// top-level document only, so no iframes), with a one-line error-capture prelude and a CSP without network access.
// Each round: the task's objective checks (web/code-tasks.js) run through `execute/async` on a fresh page each, then
// the agent (agent.mjs) uses the app through real WebDriver input and reports whether it works. Problems from both
// go back to the model.
import { createServer } from 'node:http';
import { makeCheckHelpers, checkFunctionSource } from '../../web/code-tasks.js';
import { runWebAgent } from './agent.mjs';

export const APP_CSP = "default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src data:; connect-src 'none'; frame-src 'none'; form-action 'none'; base-uri 'none'";

// one line: the app's line numbers stay those of its own file
const PRELUDE = '<script>(() => { const E = window.__codeErrors = []; const f = (v) => { try { return v instanceof Error ? v.name + ": " + v.message : typeof v === "string" ? v : JSON.stringify(v); } catch { return String(v); } };'
  + ' addEventListener("error", (e) => E.push((e.error ? f(e.error) : String(e.message || "error")) + (e.lineno ? " (line " + e.lineno + ")" : "")));'
  + ' addEventListener("unhandledrejection", (e) => E.push("Unhandled promise rejection: " + f(e.reason)));'
  + ' const ce = console.error.bind(console); console.error = (...a) => { E.push("console.error: " + a.map(f).join(" ")); ce(...a); }; })();</script>';

/** Serves apps: put(key, html) -> URL; also static pages (put(key, html, {raw: true})). */
export async function startAppServer() {
  const pages = new Map();
  const srv = createServer((req, res) => {
    const key = decodeURIComponent(new URL(req.url, 'http://x').pathname.replace(/^\/app\//, ''));
    const p = pages.get(key);
    if (!p) { res.writeHead(404, { 'Content-Type': 'text/plain' }).end('not found'); return; }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store', 'Content-Security-Policy': APP_CSP }).end(p);
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const origin = `http://127.0.0.1:${srv.address().port}`;
  return {
    origin,
    put(key, html, { raw = false } = {}) {
      const app = String(html).replace(/^[^\S\n]*<!doctype[^>]*>/i, '');
      pages.set(key, raw ? html : `<!doctype html>${PRELUDE}${app}`);
      return `${origin}/app/${encodeURIComponent(key)}`;
    },
    close: () => new Promise((r) => srv.close(r)),
  };
}

const CHECK_WRAPPER = (body) => `const done = arguments[arguments.length - 1];
const t = (${makeCheckHelpers.toString()})();
(${checkFunctionSource(body)})(t).then(() => done({ ok: true }), (e) => done({ ok: false, error: e instanceof Error && e.name === 'Error' ? e.message : String(e && e.message ? e.name + ': ' + e.message : e) }));`;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Run a task's checks on `url`, each on a fresh page with empty storage. Returns {checks, errors}. */
export async function runChecks(wd, url, checks, { settleMs = 300 } = {}) {
  const results = [], errors = [];
  const collect = async () => { for (const e of (await wd.executeSync('return window.__codeErrors || [];').catch(() => [])) ?? []) errors.push(e); };
  const fresh = async () => {
    await wd.navigate(url);
    await wd.executeSync('try { localStorage.clear(); sessionStorage.clear(); } catch {}');
    await wd.refresh();
    await sleep(settleMs);
  };
  await fresh();
  await collect();
  for (const c of checks) {
    await fresh();
    let r;
    try { r = await wd.executeAsync(CHECK_WRAPPER(c.run)); } catch (e) { r = { ok: false, error: `the check could not run: ${e.message}` }; }
    await collect();
    if (r?.ok && c.afterReload) {
      await wd.refresh();
      await sleep(settleMs);
      try { r = await wd.executeAsync(CHECK_WRAPPER(c.afterReload)); } catch (e) { r = { ok: false, error: `the check could not run: ${e.message}` }; }
      if (!r?.ok) r = { ...r, error: `after a reload: ${r?.error}` };
      await collect();
    }
    results.push({ name: c.name, ok: !!r?.ok, ...(r?.ok ? {} : { error: String(r?.error ?? 'failed') }) });
  }
  return { checks: results, errors: [...new Set(errors)] };
}

/**
 * evaluate(code, checks, {round, task}) for codeLoop: serve, run the checks, then (with `chat`) let the agent test the
 * app. Each round's details (agent steps, verdict) go to onRound.
 */
export function webdriverEvaluator({ wd, server, chat, agent = true, maxSteps = 10, toolChoice = 'auto', roles = 'webdriver', onRound, onStep }) {
  return async (code, checks, { round, task }) => {
    const url = server.put(`${task?.id ?? 'app'}-r${round}.html`, code);
    const t0 = performance.now();
    const objective = await runChecks(wd, url, checks);
    const report = { ...objective, url, checksMs: performance.now() - t0 };
    if (agent && chat) {
      const goal = `You are testing a web app that is open in the browser. It was built for this request: "${task.prompt}"\n`
        + `Use the app like a person would to check these points: ${checks.map((c, i) => `(${i + 1}) ${c.name}`).join('; ')}. `
        + 'Then call done: success true if all of them work, otherwise false with what is wrong.';
      const t1 = performance.now();
      try {
        const ep = await runWebAgent({ wd, chat, goal, startUrl: url, maxSteps, toolChoice, roles, onStep });
        report.agent = { success: ep.success, message: ep.message, stopReason: ep.stopReason, steps: ep.steps.map(({ screenshot, ...s }) => s), totals: ep.totals, roles: ep.roles, ms: performance.now() - t1 };
        const objOk = !objective.errors.length && objective.checks.every((c) => c.ok);
        report.agent.agrees = ep.stopReason === 'done' ? ep.success === objOk : null;
        // the tester's findings are advisory: they go to the model only with an objective failure (a small tester can be wrong)
        if (!objOk && ep.stopReason === 'done' && !ep.success && ep.message) report.errors = [...report.errors, `A tester using the app reported: ${ep.message}`];
      } catch (e) {
        report.agent = { error: e.message, ms: performance.now() - t1 };
      }
      for (const e of await wd.executeSync('return window.__codeErrors || [];').catch(() => [])) if (!report.errors.includes(e)) report.errors.push(e);
    }
    onRound?.({ round, task: task?.id, report });
    return report;
  };
}

/** generate(messages) for codeLoop over an OpenAI-style chat endpoint (no streaming: one token event). */
export function endpointGenerator(chat, { maxTokens = 4096, enableThinking = false } = {}) {
  return async function* generate(messages) {
    const t0 = performance.now();
    const r = await chat({ messages, max_tokens: maxTokens, temperature: 0, chat_template_kwargs: { enable_thinking: enableThinking } });
    const m = r.choices?.[0]?.message ?? {};
    yield { type: 'token', text: (m.reasoning_content ? `<think>${m.reasoning_content}</think>` : '') + (m.content ?? '') };
    const x = r.x_timings ?? {};
    const genTokens = x.genTokens ?? r.usage?.completion_tokens ?? 0;
    yield {
      type: 'done',
      stats: {
        genTokens, promptTokens: x.promptTokens ?? r.usage?.prompt_tokens ?? 0, cachedTokens: x.cachedTokens ?? 0, prefillMs: x.prefillMs ?? 0, decodeMs: x.decodeMs ?? 0,
        ttftMs: x.ttftMs ?? null, wallMs: performance.now() - t0, decodeTokS: x.decodeMs ? genTokens / (x.decodeMs / 1000) : null,
        stopReason: x.stopReason ?? r.choices?.[0]?.finish_reason ?? null, spec: x.spec ?? null,
      },
    };
  };
}

export { sleep };
