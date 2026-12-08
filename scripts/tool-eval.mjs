// Tool-calling eval (bench/tool-eval.json), greedy, with and without schema-constrained decoding:
// - cases: N fixed prompts, first assistant turn only (tools are not executed): tool-selection accuracy,
//   argument accuracy, valid-call rate, latency;
// - arith_cases: "tool result + arithmetic" prompts run to the end (up to 5 steps; calculator, current_time,
//   date_math and run_js are executed with the clock pinned to 2026-12-07T15:00:00Z, America/New_York),
//   scored on the final answer.
//
//   node scripts/tool-eval.mjs [--model models/Qwen3-0.6B-Q8_0.gguf] [--n 24] [--configs unconstrained,constrained]
//        [--thinking] [--system none|default|v1|<text>] [--toolset v1|v2|v2js|js] [--subset all|orig|arith]
//        [--max-tokens 128] [--ctx 2048] [--threads N] [--backend wasm|webgpu] [--json results/tool-eval-....json]
//        [--dry-run]   (no model: a scripted engine emits the expected calls; checks the harness)
// toolsets: v1 = the 8 tools of the original eval (current_time with its old output); v2 = + date_math and the
// richer current_time; v2js = v2 + run_js; js = run_js instead of calculator / date_math. --system v1 = the old
// TOOL_SYSTEM_PROMPT (before the arithmetic / chaining rules).
import { readFileSync, writeFileSync, mkdirSync, openSync, readSync, closeSync } from 'node:fs';
import { basename } from 'node:path';
import { runAgent, TOOL_SYSTEM_PROMPT, TOOL_SYSTEM_PROMPT_V1 } from '../src/js/agent.js';
import { toJson, formatChat, toolSchema, renderToolCall35 } from '../src/js/tools-template.js';
import { templateFor } from '../src/js/chat-template.js';
import { evaluateExpression, calculator, currentTime, dateMath, createRunJs } from '../src/js/tools/builtin.js';

import { scrubbedJson } from './lib/scrub.mjs';
const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const flag = (k) => argv.includes(`--${k}`);
const MODEL = opt('model', 'models/Qwen3-0.6B-Q8_0.gguf');
const thinking = flag('thinking');
const maxTokens = Number(opt('max-tokens', thinking ? 768 : 128));
const configs = opt('configs', 'unconstrained,constrained').split(',');
const dryRun = flag('dry-run');
const systemOpt = opt('system', 'none'); // none | default (agent.js TOOL_SYSTEM_PROMPT) | any other text
const systemPrompt = systemOpt === 'none' ? undefined : systemOpt === 'default' ? TOOL_SYSTEM_PROMPT : systemOpt === 'v1' ? TOOL_SYSTEM_PROMPT_V1 : systemOpt;
const toolset = opt('toolset', 'v2');
const subset = opt('subset', 'all');
const NOW = new Date('2026-12-07T15:00:00Z'), ZONE = 'America/New_York';
const spec = JSON.parse(readFileSync(new URL('../bench/tool-eval.json', import.meta.url), 'utf8'));
const cases = subset === 'arith' ? [] : spec.cases.slice(0, Number(opt('n', spec.cases.length)));
const arithCases = subset === 'orig' ? [] : spec.arith_cases;
// tool definitions as the model sees them; calculator / current_time / date_math / run_js really run (arith cases)
const notRun = () => { throw new Error('not executed in the eval'); };
const legacyTime = { ...currentTime, call: (a, c) => { const r = currentTime.call(a, c); return { timezone: r.timezone, local: r.local, iso_utc: r.iso_utc }; } };
const run = { calculator, current_time: toolset === 'v1' ? legacyTime : currentTime, date_math: dateMath, run_js: createRunJs({ allowNodeBackend: true }) };
const def = (t) => ({ name: t.name, description: t.description, parameters: t.parameters });
const tools = [];
for (const t of spec.tools) {
  if (toolset === 'js' && t.name === 'calculator') continue;
  const d = t.name === 'current_time' && toolset !== 'v1' ? def(currentTime) : t;
  tools.push({ ...d, call: run[t.name]?.call ?? notRun });
  if (t.name === 'current_time' && (toolset === 'v2' || toolset === 'v2js')) tools.push({ ...def(dateMath), call: dateMath.call });
}
if (toolset === 'v2js' || toolset === 'js') tools.push({ ...def(run.run_js), call: run.run_js.call });

// ---- scoring ----
const norm = (s) => String(s).trim().toLowerCase().replace(/\s+/g, ' ');
function matchArg(m, v) {
  if (m && typeof m === 'object') {
    if ('absent' in m) return v === undefined;
    if (v === undefined) return false;
    if ('num' in m) return Number(v) === m.num;
    if ('contains' in m) return norm(v).includes(norm(m.contains));
    if ('oneOf' in m) return m.oneOf.some((x) => matchArg(x, v));
    if ('evalEq' in m) { try { return Math.abs(evaluateExpression(v) - m.evalEq) < 1e-6; } catch { return false; } }
  }
  if (v === undefined) return false;
  return typeof m === 'number' ? Number(v) === m : norm(v) === norm(m);
}
const argsOk = (want, got) => Object.entries(want ?? {}).every(([k, m]) => matchArg(m, got?.[k]));
// final answers (arith cases): every group must match one of its alternatives
function answerOk(groups, text) {
  const t = String(text).toLowerCase().replace(/(\d),(?=\d)/g, '$1').replace(/\s+/g, ' ');
  const nums = [...t.matchAll(/\d+(?:\.\d+)?/g)].map((m) => Number(m[0]));
  const alt = (a) => (typeof a === 'string' ? t.includes(a.toLowerCase()) : 'num' in a ? nums.some((n) => Math.abs(n - a.num) <= (a.tol ?? 0) + 1e-9) : new RegExp(a.regex, 'i').test(t));
  return groups.every((g) => g.some(alt));
}
const COMPUTE = new Set(['calculator', 'date_math', 'current_time', 'run_js']);

// ---- engine ----
async function loadEngine() {
  if (!dryRun) {
    if (opt('backend') === 'webgpu') {
      // the WebGPU backend in the installed Chrome, driven from here (models that need the GPU: Qwen4-35B-A3B)
      const { createRemoteGpuEngine } = await import('./lib/remote-gpu-engine.mjs');
      return createRemoteGpuEngine({ model: MODEL, ctx: Number(opt('ctx', 2048)) });
    }
    const { createEngine } = await import('../src/js/engine.js');
    const threads = opt('threads') ? Number(opt('threads')) : 'auto';
    return createEngine({ model: MODEL, threads, ctx: Number(opt('ctx', 2048)) });
  }
  const { parseGGUFHeader } = await import('../src/js/gguf.js');
  const { Tokenizer } = await import('../src/js/tokenizer.js');
  const buf = new Uint8Array(32 << 20);
  const fd = openSync(MODEL, 'r');
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  const md = parseGGUFHeader(buf).metadata;
  const tok = Tokenizer.fromGGUF(md);
  const arch = md.get?.('general.architecture') ?? md['general.architecture'];
  const example = (m) => (m && typeof m === 'object' ? ('num' in m ? m.num : 'contains' in m ? m.contains : 'oneOf' in m ? m.oneOf[0] : 'evalEq' in m ? String(m.evalEq) : undefined) : m);
  let kv = [];
  return {
    tokenizer: tok, info: { dryRun: true, config: { arch } }, current: null,
    async *generate(prompt, { logitsProcessor } = {}) {
      const c = this.current;
      const call = c.tool && { name: c.tool, arguments: Object.fromEntries(Object.entries(c.args ?? {}).map(([k, m]) => [k, example(m)]).filter(([, v]) => v !== undefined)) };
      const text = !call ? 'Here is my answer.' : arch === 'qwen35' || arch === 'qwen4exp' ? renderToolCall35(call) : `<tool_call>\n${toJson(call)}\n</tool_call>`;
      let p = 0;
      while (p < Math.min(kv.length, prompt.length - 1) && kv[p] === prompt[p]) p++;
      kv = [...prompt];
      const ids = tok.encode(text), dec = tok.createDecoder(), gen = [];
      for (const id of ids) {
        logitsProcessor?.(new Float32Array(tok.vocabSize), gen);
        gen.push(id);
        yield { type: 'token', id, text: dec.push(id) };
      }
      yield { type: 'done', stats: { promptTokens: prompt.length, cachedTokens: p, genTokens: ids.length, prefillMs: 0, decodeMs: 0, stopReason: 'eos' } };
    },
    async dispose() {},
  };
}

const engine = await loadEngine();
const template = templateFor(engine.info.config);
const modelName = dryRun ? 'dry-run' : basename(MODEL, '.gguf').replace(/-\d{5}-of-\d{5}$/, '');
console.log(`model ${modelName}  template ${template}  system ${systemOpt}  cases ${cases.length}  thinking ${thinking}  maxTokens ${maxTokens}  ${engine.info.threads ? `threads ${engine.info.threads}/${engine.info.prefillThreads} ctx ${engine.info.ctx}` : ''}`);

// Warm-up: prefill the shared system/tools block once (and JIT the decode path), so per-call
// latencies are the steady state of a chat session (only the user turn is new) rather than
// charging the first case with the cold ~900-token prefill.
let warmup = null;
if (!dryRun) {
  for await (const ev of engine.generate(engine.tokenizer.encode(formatChat([...(systemPrompt ? [{ role: 'system', content: systemPrompt }] : []), { role: 'user', content: 'Hello' }], { tools: tools.map(toolSchema), enableThinking: thinking, template })), { maxTokens: 2, temperature: 0 })) {
    if (ev.type === 'done') warmup = ev.stats;
  }
  console.log(`warm-up: prefilled ${warmup.promptTokens} tokens in ${warmup.prefillMs.toFixed(0)} ms (${(warmup.promptTokens / warmup.prefillMs * 1000).toFixed(0)} tok/s)`);
}

const results = {};
for (const cfg of configs) {
  const constrained = cfg === 'constrained';
  const rows = [];
  for (const c of cases) {
    engine.current = c;
    const t0 = performance.now();
    let call = null, stats = null, text = '';
    for await (const ev of runAgent(engine, [{ role: 'user', content: c.prompt }], {
      tools, maxSteps: 1, constrained, enableThinking: thinking, temperature: 0, maxTokens, systemPrompt,
    })) {
      if (ev.type === 'tool_call' && !call) call = ev;
      else if (ev.type === 'text' && !ev.thinking) text += ev.text;
      else if (ev.type === 'step') stats = ev.stats;
    }
    const ms = performance.now() - t0;
    const gotTool = call ? call.name ?? '(unparsed)' : null;
    const row = {
      id: c.id, want: c.tool, got: gotTool,
      selectionOk: gotTool === c.tool,
      argsOk: c.tool ? gotTool === c.tool && !call.error && argsOk(c.args, call.arguments) : null,
      validJson: call ? !call.error && !call.repaired : null,
      error: call?.error, raw: call?.raw, args: call?.arguments, text: call ? undefined : text.slice(0, 120),
      ms, promptTokens: stats.promptTokens, cachedTokens: stats.cachedTokens, genTokens: stats.genTokens,
      prefillMs: stats.prefillMs, decodeMs: stats.decodeMs, stopReason: stats.stopReason,
      constraint: stats.constraint && { ms: stats.constraint.ms, maxMs: stats.constraint.maxMs, steps: stats.constraint.steps, constrainedSteps: stats.constraint.constrainedSteps, masksBuilt: stats.constraint.masksBuilt },
    };
    rows.push(row);
    const mark = (b) => (b == null ? '-' : b ? 'ok' : 'XX');
    console.log(`[${cfg}] ${c.id.padEnd(10)} want ${String(c.tool).padEnd(16)} got ${String(gotTool).padEnd(16)} sel ${mark(row.selectionOk)} args ${mark(row.argsOk)} json ${mark(row.validJson)} ${ms.toFixed(0)} ms, ${row.genTokens} tok, prefill ${row.promptTokens - row.cachedTokens}${call?.error ? `  (${call.error})` : ''}${call ? `  ${call.raw?.trim().slice(0, 100)}` : ''}`);
  }
  const withTool = rows.filter((r) => r.want), calls = rows.filter((r) => r.got);
  const sum = (a, f) => a.reduce((s, r) => s + f(r), 0);
  const genTok = sum(rows, (r) => r.genTokens), decodeMs = sum(rows, (r) => r.decodeMs);
  const summary = {
    cases: rows.length,
    selectionAcc: sum(rows, (r) => +r.selectionOk) / rows.length,
    argsAcc: withTool.length ? sum(withTool, (r) => +r.argsOk) / withTool.length : null,
    argsAccGivenSelection: (() => { const s = withTool.filter((r) => r.selectionOk); return s.length ? sum(s, (r) => +r.argsOk) / s.length : null; })(),
    validJsonRate: calls.length ? sum(calls, (r) => +r.validJson) / calls.length : null,
    noToolAcc: (() => { const n = rows.filter((r) => !r.want); return n.length ? sum(n, (r) => +r.selectionOk) / n.length : null; })(),
    avgCallMs: calls.length ? sum(calls, (r) => r.ms) / calls.length : null,
    avgCallTokens: calls.length ? sum(calls, (r) => r.genTokens) / calls.length : null,
    decodeMsPerToken: genTok ? decodeMs / genTok : null,
    constraintMsPerToken: constrained && genTok ? sum(rows, (r) => r.constraint?.ms ?? 0) / genTok : null,
    constraintMsPerConstrainedToken: constrained ? sum(rows, (r) => r.constraint?.ms ?? 0) / Math.max(1, sum(rows, (r) => r.constraint?.constrainedSteps ?? 0)) : null,
    constraintMaxMs: constrained ? Math.max(0, ...rows.map((r) => r.constraint?.maxMs ?? 0)) : null,
    avgPrefilled: sum(rows, (r) => r.promptTokens - r.cachedTokens) / rows.length,
    avgPromptTokens: sum(rows, (r) => r.promptTokens) / rows.length,
  };
  results[cfg] = rows.length ? { summary, rows } : {};

  // tool result + arithmetic: full runs, scored on the final answer
  const arows = [];
  for (const c of arithCases) {
    engine.current = { tool: null };
    const t0 = performance.now();
    const used = [], failures = [];
    let final = '', steps = 0, stopReason = '', gen = 0, decode = 0;
    for await (const ev of runAgent(engine, [{ role: 'user', content: c.prompt }], {
      tools, maxSteps: 5, constrained, enableThinking: thinking, temperature: 0, maxTokens: Math.max(maxTokens, 384), systemPrompt,
      toolContext: { now: NOW, timeZone: ZONE },
    })) {
      if (ev.type === 'tool_call') used.push({ name: ev.name, args: ev.arguments, error: ev.error });
      else if (ev.type === 'tool_result' && !ev.ok) failures.push(`${ev.name}: ${ev.output.slice(0, 160)}`);
      else if (ev.type === 'step') { gen += ev.stats.genTokens; decode += ev.stats.decodeMs; }
      else if (ev.type === 'done') { final = ev.text; steps = ev.steps.length; stopReason = ev.stopReason; }
    }
    const row = {
      id: c.id, ok: answerOk(c.answer, final), usedTool: used.some((u) => COMPUTE.has(u.name) && !u.error),
      calls: used, failures, steps, stopReason, answer: final.slice(0, 400), ms: performance.now() - t0, genTokens: gen, decodeMs: decode,
    };
    arows.push(row);
    const callsText = used.map((u) => `${u.name}(${JSON.stringify(u.args ?? {}).slice(0, 90)})${u.error ? '!' : ''}`).join(' -> ') || '(no tool)';
    console.log(`[${cfg}] ${c.id.padEnd(12)} ${row.ok ? 'ok' : 'XX'} ${steps} steps, ${row.ms.toFixed(0)} ms  ${callsText}  => ${JSON.stringify(final.slice(0, 140))}${failures.length ? `  [${failures.join(' | ')}]` : ''}`);
  }
  if (arows.length) {
    const sumA = (f) => arows.reduce((s, r) => s + f(r), 0);
    results[cfg].arith = {
      summary: {
        cases: arows.length, answerAcc: sumA((r) => +r.ok) / arows.length, toolUseRate: sumA((r) => +r.usedTool) / arows.length,
        avgSteps: sumA((r) => r.steps) / arows.length, avgMs: sumA((r) => r.ms) / arows.length, toolFailures: sumA((r) => r.failures.length),
        decodeMsPerToken: sumA((r) => r.genTokens) ? sumA((r) => r.decodeMs) / sumA((r) => r.genTokens) : null,
      },
      rows: arows,
    };
  }
}

const pct = (x) => (x == null ? '—' : `${(100 * x).toFixed(0)}%`);
const f1 = (x, d = 1) => (x == null ? '—' : x.toFixed(d));
console.log(`\n| ${modelName}${thinking ? ' (thinking)' : ''}${systemPrompt ? ' + system prompt' : ''} | tool selection | args (all tool cases) | args given right tool | valid JSON | no-tool correct | avg call latency | ms/token decode | constraint ms/token |`);
console.log('|---|---|---|---|---|---|---|---|---|');
for (const [cfg, { summary: s }] of Object.entries(results)) {
  if (!s) continue;
  console.log(`| ${cfg} | ${pct(s.selectionAcc)} | ${pct(s.argsAcc)} | ${pct(s.argsAccGivenSelection)} | ${pct(s.validJsonRate)} | ${pct(s.noToolAcc)} | ${f1(s.avgCallMs, 0)} ms (${f1(s.avgCallTokens)} tok) | ${f1(s.decodeMsPerToken, 2)} | ${s.constraintMsPerToken == null ? '—' : `${f1(s.constraintMsPerToken, 3)} (${f1(s.constraintMsPerConstrainedToken, 3)} per constrained, max ${f1(s.constraintMaxMs)})`} |`);
}
const first = Object.values(results)[0];
if (first.summary) console.log(`\nprompt ${f1(first.summary.avgPromptTokens, 0)} tokens avg, prefilled ${f1(first.summary.avgPrefilled, 0)} avg (the shared tools/system block is reused from the KV cache)`);
if (arithCases.length) {
  console.log(`\n| ${modelName} arithmetic (toolset ${toolset}, system ${systemOpt}) | final answer correct | used a compute tool | avg steps | avg latency | tool errors |`);
  console.log('|---|---|---|---|---|---|');
  for (const [cfg, r] of Object.entries(results)) {
    if (!r.arith) continue;
    const a = r.arith.summary;
    console.log(`| ${cfg} | ${pct(a.answerAcc)} | ${pct(a.toolUseRate)} | ${f1(a.avgSteps)} | ${f1(a.avgMs / 1000)} s | ${a.toolFailures} |`);
  }
}
const sysTag = systemOpt === 'none' ? '' : systemOpt === 'default' ? '-sys' : systemOpt === 'v1' ? '-sysv1' : '-custom';
const out = opt('json', `results/tool-eval-${modelName}${thinking ? '-thinking' : ''}${sysTag}${toolset === 'v1' && subset === 'orig' ? '' : '-' + toolset}.json`);
mkdirSync('results', { recursive: true });
writeFileSync(out, scrubbedJson({ model: modelName, thinking, system: systemOpt, toolset, subset, now: NOW.toISOString(), timeZone: ZONE, maxTokens, info: dryRun ? null : { threads: engine.info.threads, prefillThreads: engine.info.prefillThreads, ctx: engine.info.ctx, build: engine.info.build }, date: new Date().toISOString(), warmup: warmup && { promptTokens: warmup.promptTokens, prefillMs: warmup.prefillMs }, results }, 1));
console.log(`wrote ${out}`);
await engine.dispose();
