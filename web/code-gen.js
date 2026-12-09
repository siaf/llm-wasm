// Code generation: the model writes a self-contained web app (one HTML file), the host renders and checks it, and the
// errors go back to the model for a fix, up to N rounds. Engine-agnostic: the host passes `generate` (an llm.wasm
// engine or session through engineGenerator(), or an OpenAI-style endpoint) and `evaluate` (the UI's sandboxed
// preview, web/code-sandbox.js, or a real browser over WebDriver, scripts/webdriver/).
//
// Used by the Code mode of the chat UI (web/code-ui.js), scripts/code-bench.mjs and scripts/webdriver-agent.mjs.

export const CODE_SYSTEM_PROMPT = 'You are an expert front-end developer. You write complete, self-contained web apps as ONE HTML file '
  + 'with inline <style> and <script>: no external files, libraries, CDNs, fonts, images or network requests (they are blocked). '
  + 'Use modern JavaScript, semantic HTML, accessible labels and a clean, responsive design. Use exactly the element ids, roles and '
  + 'attributes the request names. Answer with one short sentence about your approach, then the complete file in a single '
  + '```html code block. When asked to fix problems, answer with the complete corrected file again, never a partial diff.';

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

/** Drop a <think>…</think> block (thinking on, or a template's empty one). */
export function stripThinking(text) {
  const end = text.lastIndexOf('</think>');
  if (end >= 0) return text.slice(end + '</think>'.length);
  return /^\s*<think>/.test(text) ? '' : text;
}

/**
 * The app in a model's answer: the last ```html block (``` blocks of css / js after it are inlined into it), else a
 * bare document. Returns {code, explanation, complete}: complete false when the block was cut off (no closing fence).
 */
export function extractCode(raw) {
  const text = stripThinking(String(raw ?? ''));
  const blocks = fences(text);
  const isHtml = (b) => b.lang === 'html' || b.lang === 'htm' || (!b.lang && /<(?:!doctype|html|body|div|script|canvas|main)\b/i.test(b.body));
  const hi = blocks.findLastIndex(isHtml);
  if (hi < 0) {
    const d = /<!doctype html|<html[\s>]/i.exec(text);
    if (!d) return { code: '', explanation: text.trim(), complete: false };
    const code = text.slice(d.index).replace(/\n```\s*$/, '').trim();
    return { code, explanation: text.slice(0, d.index).trim(), complete: /<\/html>$/i.test(code) };
  }
  let code = blocks[hi].body;
  for (const b of blocks.slice(hi + 1)) {
    if (b.lang === 'css') code = /<\/head>/i.test(code) ? code.replace(/<\/head>/i, `<style>\n${b.body}\n</style>\n</head>`) : `<style>\n${b.body}\n</style>\n${code}`;
    else if (b.lang === 'js' || b.lang === 'javascript') code = /<\/body>/i.test(code) ? code.replace(/<\/body>(?![\s\S]*<\/body>)/i, `<script>\n${b.body}\n</script>\n</body>`) : `${code}\n<script>\n${b.body}\n</script>`;
  }
  return { code: code.trim(), explanation: text.slice(0, blocks[hi].start).trim(), complete: blocks[hi].closed };
}

/** Fenced blocks: [{lang, body, start, closed}] (an unclosed last block runs to the end of the text). */
function fences(text) {
  const out = [];
  let cur = null, pos = 0;
  for (const line of text.split('\n')) {
    const at = pos;
    pos += line.length + 1;
    if (!cur) {
      const m = /^\s{0,3}```\s*([\w-]*)/.exec(line);
      if (m) cur = { lang: m[1].toLowerCase(), lines: [], start: at, closed: false };
    } else if (/^\s{0,3}```\s*$/.test(line)) {
      out.push({ ...cur, body: cur.lines.join('\n'), closed: true });
      cur = null;
    } else cur.lines.push(line);
  }
  if (cur) out.push({ ...cur, body: cur.lines.join('\n') });
  return out.map(({ lines, ...b }) => b);
}

/** The code so far while it streams (the open ```html block), for a live editor. */
export function partialCode(raw) {
  const text = stripThinking(String(raw ?? ''));
  const i = text.search(/```(?:html?)?[^\n]*\n/i);
  if (i < 0) return '';
  const body = text.slice(text.indexOf('\n', i) + 1);
  const end = body.indexOf('\n```');
  return end >= 0 ? body.slice(0, end) : body;
}

/** One line per problem, for the model and the UI. */
export function problems(report) {
  const out = [];
  if (!report) return out;
  if (report.fatal) out.push(report.fatal);
  for (const e of report.errors ?? []) out.push(`Error in the page: ${e}`);
  for (const c of report.checks ?? []) if (!c.ok) out.push(`Check failed: ${c.name}: ${c.error}`);
  return out;
}

export const passed = (report) => !!report && problems(report).length === 0;

/** The follow-up message after a failed round. */
export function fixPrompt(report) {
  const list = problems(report).slice(0, 12).map((p) => `- ${p.length > 400 ? p.slice(0, 400) + '…' : p}`).join('\n');
  return `I ran your file in a browser and it has these problems:\n${list}\n\nFix them. Answer with one short sentence about the cause, then the complete corrected HTML file in one \`\`\`html block.`;
}

/**
 * generate(messages, {signal}) for an llm.wasm engine or engine.session(): async iterator of {type: 'token', text}
 * and a final {type: 'done', stats} (engine stats + ttftMs + wallMs).
 */
export function engineGenerator(eng, { maxTokens = 4096, temperature = 0, enableThinking = false, ...sampling } = {}) {
  return async function* generate(messages, { signal } = {}) {
    const t0 = now();
    let ttftMs = null;
    for await (const ev of eng.generate(messages, { maxTokens, temperature, topK: temperature > 0 ? 20 : 0, topP: temperature > 0 ? 0.8 : 1, minP: 0, repetitionPenalty: 1, ...sampling, enableThinking, signal })) {
      if (ev.type === 'token') {
        ttftMs ??= now() - t0;
        if (ev.text) yield { type: 'token', text: ev.text };
      } else if (ev.type === 'done') yield { type: 'done', stats: { ...ev.stats, ttftMs, wallMs: now() - t0 } };
    }
  };
}

/**
 * The generate → evaluate → fix loop. Async iterator of events:
 *   {type: 'round', round}                          a generation starts
 *   {type: 'token', round, text, raw}               streamed text (raw: the answer so far)
 *   {type: 'code', round, code, explanation, complete, raw, stats}
 *   {type: 'report', round, report, problems}       report: {errors: [string], checks: [{name, ok, error}], logs, fatal?}
 *   {type: 'done', passed, rounds: [{round, stats, problems, passed}], code, totals}
 * Each fix round sends [system, request, the previous answer, the problems]: older rounds are dropped, so the context
 * stays bounded and the system prompt + request stay a reusable prefix.
 *
 * @param {{generate: Function, evaluate: (code: string, checks: object[], o: {signal?: AbortSignal, round: number, task?: object}) => Promise<object>,
 *   prompt: string, checks?: object[], maxRounds?: number, signal?: AbortSignal, systemPrompt?: string, task?: object}} o
 */
export async function* codeLoop({ generate, evaluate, prompt, checks = [], maxRounds = 3, signal, systemPrompt = CODE_SYSTEM_PROMPT, task }) {
  const base = [{ role: 'system', content: systemPrompt }, { role: 'user', content: prompt }];
  let messages = base, code = '', ok = false;
  const rounds = [];
  for (let round = 1; round <= maxRounds; round++) {
    yield { type: 'round', round };
    let raw = '', stats = null;
    for await (const ev of generate(messages, { signal })) {
      if (ev.type === 'token') { raw += ev.text; yield { type: 'token', round, text: ev.text, raw }; }
      else if (ev.type === 'done') stats = ev.stats;
    }
    if (signal?.aborted || stats?.stopReason === 'abort') { rounds.push({ round, stats, problems: ['aborted'], passed: false }); break; }
    const x = extractCode(raw);
    if (x.code) code = x.code;
    yield { type: 'code', round, ...x, raw, stats };
    let report;
    if (!x.code) report = { errors: [], checks: [], fatal: 'The answer has no ```html code block with the app.' };
    else {
      report = await evaluate(x.code, checks, { signal, round, task });
      if (!x.complete && stats?.stopReason === 'length') report = { ...report, fatal: 'The file was cut off (the answer hit the token limit): write a shorter file.' };
    }
    const list = problems(report);
    ok = list.length === 0;
    rounds.push({ round, stats, problems: list, passed: ok, checks: report.checks?.map((c) => ({ name: c.name, ok: c.ok, ...(c.ok ? {} : { error: c.error }) })) ?? [] });
    yield { type: 'report', round, report, problems: list };
    if (ok || round === maxRounds || signal?.aborted) break;
    messages = [...base, { role: 'assistant', content: stripThinking(raw).trim() }, { role: 'user', content: fixPrompt(report) }];
  }
  yield { type: 'done', passed: ok, rounds, code, totals: totalsOf(rounds) };
}

/** Sums over rounds: tokens, time, generation tok/s (decode), first-round TTFT. */
export function totalsOf(rounds) {
  const st = rounds.map((r) => r.stats).filter(Boolean);
  const sum = (k) => st.reduce((a, s) => a + (s[k] ?? 0), 0);
  const genTokens = sum('genTokens'), decodeMs = sum('decodeMs');
  return {
    rounds: rounds.length, genTokens, promptTokens: sum('promptTokens'), cachedTokens: sum('cachedTokens'),
    prefillMs: sum('prefillMs'), decodeMs, wallMs: sum('wallMs'),
    decodeTokS: decodeMs > 0 ? genTokens / (decodeMs / 1000) : null,
    ttftMs: st[0]?.ttftMs ?? null,
  };
}

/**
 * Run a task set: one codeLoop per task. onEvent({task, ...event}) sees every loop event; or consume(task, loop) takes
 * each task's loop (an async iterator) and resolves to its 'done' event (the UI renders it). Returns
 * {results: [{id, title, passed, rounds, totals, checks, problems, perRound, code}], passed, total, passRate}.
 */
export async function runSuite({ tasks, generate, evaluate, maxRounds = 3, signal, onEvent, consume, systemPrompt, onResult }) {
  const results = [];
  for (const task of tasks) {
    if (signal?.aborted) break;
    const t0 = now();
    const loop = codeLoop({ generate, evaluate, prompt: task.prompt, checks: task.checks, maxRounds, signal, systemPrompt, task });
    let done = null;
    if (consume) done = await consume(task, loop);
    else {
      for await (const ev of loop) {
        onEvent?.({ task: task.id, ...ev });
        if (ev.type === 'done') done = ev;
      }
    }
    const last = done?.rounds.at(-1);
    results.push({
      id: task.id, title: task.title, passed: !!done?.passed, rounds: done?.rounds.length ?? 0, totals: { ...done?.totals, taskMs: now() - t0 },
      checks: last?.checks ?? [], problems: last?.problems ?? [], perRound: done?.rounds.map((r) => ({ round: r.round, passed: r.passed, problems: r.problems.length, genTokens: r.stats?.genTokens ?? 0, ttftMs: r.stats?.ttftMs ?? null, decodeTokS: r.stats?.decodeTokS ?? null })) ?? [],
      code: done?.code ?? '',
    });
    onResult?.(results.at(-1));
  }
  const n = results.filter((r) => r.passed).length;
  return { results, passed: n, total: results.length, passRate: results.length ? n / results.length : 0 };
}

/** A Markdown table of a suite run. */
export function suiteMarkdown(run, { title = 'Code-generation task set' } = {}) {
  const f = (x, d = 0) => (x == null || !isFinite(x) ? '–' : Number(x).toFixed(d));
  const rows = run.results.map((r) => `| ${r.id} | ${r.passed ? 'pass' : 'fail'} | ${r.rounds} | ${r.checks.filter((c) => c.ok).length} / ${r.checks.length} | ${f(r.totals.genTokens)} | ${f(r.totals.ttftMs / 1000, 2)} | ${f(r.totals.decodeTokS, 1)} | ${f(r.totals.taskMs / 1000, 1)} | ${(r.problems[0] ?? '').replace(/\|/g, '&#124;').slice(0, 120)} |`);
  return `### ${title}\n\nPassed ${run.passed} / ${run.total} (${f(run.passRate * 100)} %).\n\n| task | result | rounds | checks | gen tokens | TTFT s (round 1) | gen tok/s | time s | first problem |\n|---|---|---|---|---|---|---|---|---|\n${rows.join('\n')}\n`;
}
