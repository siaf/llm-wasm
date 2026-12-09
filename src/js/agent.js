// Tool-calling agent loop on top of engine.generate():
//   prompt (tools template of the model: Qwen3 JSON calls / Qwen3.5 XML calls) -> generate (optionally schema-constrained) -> parse <tool_call>s
//   -> run the tools -> append <tool_response>s -> generate again ... until the model answers
//   without calling a tool, or maxSteps generations have run.
//
// KV reuse: within a run the prompt of step k+1 is exactly [prompt of step k, the tokens the model
// generated, the tool-response turn], so the engine's prefix cache prefills only the new turn
// (Qwen3.5: the prompt extends everything cached, so the live recurrent state continues).
// (Re-rendering the chat template would differ slightly: Qwen3 drops the empty <think></think> of
// intermediate assistant turns, Qwen3.5 normalizes whitespace around content and calls. Pass
// `exactTemplate: true` to re-render each step instead.)
//
// This module and its dependencies are separate from the core engine; load them lazily:
//   const { runAgent } = await import('./agent.js');
import { formatChat, toolSchema, toJson } from './tools-template.js';
import { templateFor } from './chat-template.js';
import { createToolCallParser } from './tool-parser.js';
import { createToolCallConstraint } from './constrain/tool-constraint.js';
import { validate } from './constrain/validate.js';

export { prepareConstraint } from './constrain/tool-constraint.js';

const now = () => performance.now();

/**
 * A generic tool-use instruction for small models, which otherwise often answer from memory
 * ("The current time is 12:34") instead of calling a tool. Opt-in: `runAgent(…, {systemPrompt:
 * TOOL_SYSTEM_PROMPT})`; it is prepended only when the conversation has no system message.
 */
export const TOOL_SYSTEM_PROMPT = 'You are a helpful assistant with access to tools. Call a tool whenever one can answer the request: ' +
  'anything that depends on live or external data you cannot know (the current date or time, weather, web pages, records in other systems). ' +
  'Never guess or make up such values. Never do arithmetic in your head: use a calculator, date or code tool for every calculation, ' +
  'including percentages, totals, unit conversions and counting days or weekdays. You may call tools one after another, using one ' +
  'result in the next call; base the answer on the tool results and do not recompute them. When the answer depends on today\'s date ("this year", ' +
  '"until", "ago", "how old"), get the date with a tool first instead of assuming a year. If no tool fits the request, answer directly.';

/** The previous TOOL_SYSTEM_PROMPT (before the arithmetic / chaining rules), kept for before/after evals. */
export const TOOL_SYSTEM_PROMPT_V1 = 'You are a helpful assistant with access to tools. Call a tool whenever one can answer the request: ' +
  'anything that depends on live or external data you cannot know (the current date or time, weather, web pages, records in other systems) ' +
  'or that needs an exact calculation. Never guess or make up such values. If no tool fits the request, answer directly.';

/**
 * @typedef {{name: string, description?: string, parameters?: object,
 *   call(args: object, ctx: {signal?: AbortSignal}): any}} Tool  (call may be async; returns string | JSON value)
 */

/**
 * Run the agent loop. Async iterator of events (also passed to opts.onEvent):
 *   {type:'step_start', step, promptTokens}
 *   {type:'text', step, text, thinking}            visible text (thinking: inside <think>…</think>)
 *   {type:'tool_call_start', step, index}           a <tool_call> opened
 *   {type:'tool_call_delta', step, index, text}     raw JSON of the call as it streams
 *   {type:'tool_call', step, index, id, name, arguments, raw, repaired?, error?}   parsed call (raw: the JSON text;
 *     repaired: needed tolerant JSON repair; error: unparseable / unknown tool / schema violation — not executed)
 *   {type:'tool_result', step, id, name, ok, output, error?, durationMs}
 *   {type:'step', step, stats}                      per generation: engine stats + prefilledTokens + constraint stats
 *   {type:'done', stopReason, text, messages, steps, totals}
 *     stopReason: 'answer' | 'max_steps' | 'abort' | 'length' | 'ctx'
 *     text: final answer (thinking stripped); messages: input + assistant/tool messages of this run
 *
 * @param {{generate: Function, tokenizer: object}} engine
 * @param {string | {role: string, content: string}[]} messages
 * @param {object} [opts]
 * @param {Tool[]} [opts.tools]
 * @param {number} [opts.maxSteps=4]  max generations (tool rounds + final answer)
 * @param {boolean} [opts.constrained=true]  JSON-schema-constrained decoding inside <tool_call>
 * @param {'auto'|'required'|'none'|{name: string}} [opts.toolChoice='auto']  applies to the first step
 * @param {boolean} [opts.enableThinking=false]
 * @param {number} [opts.maxTokens=512]  per generation
 * @param {number} [opts.toolTimeoutMs=30000]
 * @param {boolean} [opts.exactTemplate=false]
 * @param {object} [opts.toolContext]  extra fields for every tool's call context (e.g. {now, timeZone}: a pinned clock for the built-in date tools)
 * @param {'qwen3'|'qwen35'} [opts.template]  chat / tool-call format; default from engine.info.config.arch (qwen35: XML calls)
 * @param {string} [opts.systemPrompt]  prepended as a system message if there is none (e.g. TOOL_SYSTEM_PROMPT)
 * @param {number} [opts.maxResultChars=8000]  longer tool results are truncated (with a note) before they go into the context; 0 = never
 * @param {'error'|'drop-oldest'|'truncate-middle'} [opts.overflow='error']  when the transcript + maxTokens outgrows the engine's ctx: re-render it
 *   without the oldest messages or with the middle of the newest tool result cut (src/js/overflow.js; reported in step_start / step stats)
 * @param {AbortSignal} [opts.signal]
 * @param {(ev: object) => void} [opts.onEvent]
 *   ...sampling options for engine.generate (temperature, topK, topP, minP, repetitionPenalty, seed)
 */
export async function* runAgent(engine, messages, {
  tools = [], maxSteps = 4, constrained = true, toolChoice = 'auto', enableThinking = false, maxTokens = 512,
  toolTimeoutMs = 30000, exactTemplate = false, systemPrompt, maxResultChars = 8000, signal, onEvent, template, toolContext, overflow = 'error', ...sampling
} = {}) {
  const tok = engine.tokenizer;
  template ??= templateFor(engine.info?.config);
  const q4 = template === 'qwen4', q35 = template === 'qwen35' || q4, format = q35 ? 'xml' : 'json'; // Qwen4: the Qwen3.5 XML calls
  const THINK = tok.tokenToId('<think>'), UNTHINK = tok.tokenToId('</think>');
  const byName = new Map();
  for (const t of tools) {
    if (byName.has(t.name)) throw new Error(`duplicate tool name "${t.name}"`);
    byName.set(t.name, t);
  }
  const schemas = tools.map(toolSchema);
  const transcript = typeof messages === 'string' ? [{ role: 'user', content: messages }] : [...messages];
  if (systemPrompt && tools.length && transcript[0]?.role !== 'system') transcript.unshift({ role: 'system', content: systemPrompt });
  const emit = (ev) => { onEvent?.(ev); return ev; };
  const render = () => tok.encode(formatChat(transcript, { tools: schemas, enableThinking, template }));

  let prompt = render();
  const steps = [];
  let stopReason = 'max_steps', finalText = '', callSeq = 0;
  for (let step = 1; step <= maxSteps; step++) {
    // the transcript outgrew the context (prompt + maxTokens): re-render it under the overflow policy (src/js/overflow.js)
    let overflowReport = null;
    const budget = (engine.info?.ctx ?? Infinity) - maxTokens;
    if (overflow !== 'error' && prompt.length > budget) {
      const { fitMessages } = await import('./overflow.js');
      const count = (ms) => tok.encode(formatChat(ms, { tools: schemas, enableThinking, template })).length;
      const fit = fitMessages(transcript, { policy: overflow, budget, tokenizer: tok, count });
      prompt = tok.encode(formatChat(fit.messages, { tools: schemas, enableThinking, template }));
      overflowReport = fit.report;
    }
    yield emit({ type: 'step_start', step, promptTokens: prompt.length, ...(overflowReport ? { overflow: overflowReport } : {}) });
    const choice = step === 1 ? toolChoice : toolChoice === 'none' ? 'none' : 'auto';
    const constraint = tools.length && (constrained || choice !== 'auto') ? createToolCallConstraint({ tokenizer: tok, tools, toolChoice: choice, format }) : null;
    const parser = createToolCallParser({ tools });
    const generated = [];
    // Qwen3.5's generation prompt already opens the think block when thinking is on
    let thinking = q35 && enableThinking, reasoning = '', content = '', stats, atContentStart = true;
    const calls = [];
    const route = (pevs) => pevs.map((e) => {
      if (e.type === 'text') {
        let text = e.text;
        if (atContentStart) { text = text.replace(/^\s+/, ''); if (text) atContentStart = false; }
        content += e.text;
        return text ? { type: 'text', step, text, thinking: false } : null;
      }
      if (e.type === 'call_start') return { type: 'tool_call_start', step, index: e.index };
      if (e.type === 'call_delta') return { type: 'tool_call_delta', step, index: e.index, text: e.text };
      const call = { type: 'tool_call', step, index: e.index, id: `call_${++callSeq}`, name: e.name, arguments: e.arguments ?? null, raw: e.raw };
      if (e.repaired) call.repaired = true;
      const tool = e.name != null ? byName.get(e.name) : null;
      const err = e.error ?? (!tool ? `unknown tool "${e.name}"` : validate(e.arguments, tool.parameters ?? {}).join('; ') || null);
      if (err) call.error = err;
      calls.push(call);
      return call;
    }).filter(Boolean);

    for await (const ev of engine.generate(prompt, { ...sampling, maxTokens, signal, constraint })) {
      if (ev.type === 'done') { stats = ev.stats; break; }
      if (ev.id >= 0) generated.push(ev.id);
      if (ev.id === THINK) { thinking = true; continue; }
      if (ev.id === UNTHINK) { thinking = false; continue; }
      if (thinking) {
        reasoning += ev.text;
        if (ev.text) yield emit({ type: 'text', step, text: ev.text, thinking: true });
        continue;
      }
      if (choice === 'none') {
        content += ev.text;
        const text = atContentStart ? ev.text.replace(/^\s+/, '') : ev.text;
        if (text) { atContentStart = false; yield emit({ type: 'text', step, text, thinking: false }); }
        continue;
      }
      for (const out of route(parser.push(ev.text))) yield emit(out);
    }
    for (const out of route(parser.end())) yield emit(out);

    const stepStats = { step, ...stats, prefilledTokens: stats.promptTokens - stats.cachedTokens, calls: calls.length, ...(overflowReport ? { overflow: overflowReport } : {}) };
    if (constraint) stepStats.constraint = { ...constraint.stats };
    steps.push(stepStats);
    yield emit({ type: 'step', step, stats: stepStats });

    const assistant = { role: 'assistant', content: content.trim() };
    if (reasoning.trim()) assistant.reasoning_content = reasoning.trim();
    if (calls.length) assistant.tool_calls = calls.map((c) => ({ type: 'function', id: c.id, function: { name: c.name ?? '', arguments: c.arguments ?? {} } }));
    transcript.push(assistant);
    finalText = assistant.content;

    if (stats.stopReason === 'abort' || stats.stopReason === 'ctx') { stopReason = stats.stopReason; break; }
    if (!calls.length) { stopReason = stats.stopReason === 'length' ? 'length' : 'answer'; break; }
    if (step === maxSteps) { stopReason = 'max_steps'; break; }

    // run the calls (sequentially, in order) and append their results as one tool-response turn
    const results = [];
    for (const c of calls) {
      const t0 = now();
      let ok = false, output, error;
      if (c.error) error = c.error;
      else {
        try {
          const tool = byName.get(c.name);
          output = await callWithTimeout(tool, c.arguments, signal, tool.callTimeoutMs ?? toolTimeoutMs, toolContext);
          ok = true;
        } catch (e) {
          if (signal?.aborted) { stopReason = 'abort'; break; }
          error = e?.message ?? String(e);
        }
      }
      let text = ok ? (typeof output === 'string' ? output : toJson(output ?? null)) : `Error: ${error}`;
      if (maxResultChars > 0 && text.length > maxResultChars) text = text.slice(0, maxResultChars) + `\n… [truncated: ${text.length - maxResultChars} more characters]`;
      results.push(text);
      transcript.push({ role: 'tool', tool_call_id: c.id, name: c.name, content: text });
      yield emit({ type: 'tool_result', step, id: c.id, name: c.name, ok, output: text, ...(ok ? {} : { error }), durationMs: now() - t0 });
    }
    if (stopReason === 'abort') break;
    if (exactTemplate) prompt = render();
    else {
      let suffix = '<|im_end|>\n<|im_start|>user';
      if (q4) {
        // Qwen4: each result is its own `tool` turn; the generation prompt reopens <think>
        suffix = '<|im_end|>\n';
        for (const r of results) suffix += '<|im_start|>tool\n' + r + '\n<|im_end|>\n';
        suffix += '<|im_start|>assistant\n<think>' + (enableThinking ? '' : '</think>');
      } else {
        for (const r of results) suffix += '\n<tool_response>\n' + (q35 ? r.trim() : r) + '\n</tool_response>';
        suffix += '<|im_end|>\n<|im_start|>assistant\n';
        if (q35) suffix += enableThinking ? '<think>\n' : '<think>\n\n</think>\n\n';
        else if (!enableThinking) suffix += '<think>\n\n</think>\n\n';
      }
      prompt = [...prompt, ...generated, ...tok.encode(suffix)];
    }
  }
  const sum = (k) => steps.reduce((a, s) => a + (s[k] ?? 0), 0);
  const totals = {
    steps: steps.length, promptTokens: steps.at(-1)?.promptTokens ?? 0, prefilledTokens: sum('prefilledTokens'), genTokens: sum('genTokens'),
    prefillMs: sum('prefillMs'), decodeMs: sum('decodeMs'), toolCalls: sum('calls'),
    constraintMs: steps.reduce((a, s) => a + (s.constraint?.ms ?? 0), 0),
  };
  yield emit({ type: 'done', stopReason, text: finalText, messages: transcript, steps, totals });
}

async function callWithTimeout(tool, args, signal, ms, context) {
  const ac = new AbortController();
  const onAbort = () => ac.abort(signal.reason);
  signal?.addEventListener('abort', onAbort, { once: true });
  let timer;
  try {
    return await Promise.race([
      Promise.resolve().then(() => tool.call(args ?? {}, { ...context, signal: ac.signal })),
      new Promise((_, rej) => {
        timer = setTimeout(() => { ac.abort(); rej(new Error(`tool timed out after ${ms} ms`)); }, ms);
        signal?.addEventListener('abort', () => rej(new DOMException('aborted', 'AbortError')), { once: true });
      }),
    ]);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', onAbort);
  }
}

/** Convenience: run to completion; returns the 'done' event plus all events. */
export async function runAgentToEnd(engine, messages, opts) {
  const events = [];
  let done;
  for await (const ev of runAgent(engine, messages, opts)) {
    events.push(ev);
    if (ev.type === 'done') done = ev;
  }
  return { ...done, events };
}
