// One browser-agent step as an OpenAI-style chat completion over an llm.wasm engine: chat template with the tool
// definitions, tokenize, prefix reuse, prefill, schema-constrained tool-call decoding (engine.generate({ constraint })),
// parsing, per-phase timings. Used by web/agent-host.js (in the page) and by tests in Node.
import { formatChat, toolSchema } from '../src/js/tools-template.js';
import { templateFor } from '../src/js/chat-template.js';
import { createToolCallConstraint } from '../src/js/constrain/tool-constraint.js';
import { createToolCallParser } from '../src/js/tool-parser.js';
import { validate } from '../src/js/constrain/validate.js';

const now = () => performance.now();
const textOf = (c) => (typeof c === 'string' ? c : Array.isArray(c) ? c.filter((p) => p?.type === 'text' || typeof p === 'string').map((p) => (typeof p === 'string' ? p : p.text)).join('') : c == null ? '' : String(c));

/** OpenAI messages -> engine chat messages (image_url data: URLs -> Blobs, in order) */
async function toMessages(messages) {
  const images = [];
  const out = [];
  for (const m of messages) {
    if (!Array.isArray(m.content)) { out.push({ ...m, content: m.content ?? '' }); continue; }
    const content = [];
    for (const p of m.content) {
      if (p?.type === 'image_url') {
        const url = String(p.image_url?.url ?? p.image_url);
        if (!url.startsWith('data:')) throw new Error('image_url: only data: URLs (no network fetches)');
        const blob = await (await fetch(url)).blob();
        images.push(blob);
        content.push({ type: 'image', image: blob });
      } else content.push({ type: 'text', text: typeof p === 'string' ? p : p.text ?? '' });
    }
    out.push({ ...m, content: m.role === 'user' ? content : textOf(m.content) });
  }
  return { messages: out, images };
}

const fnOf = (t) => (t.type === 'function' && t.function ? t.function : t);

/**
 * One agent step: OpenAI chat request -> response with tool_calls, llama-server-style `timings`, and `x_timings`
 * (tokenizeMs, cachedTokens, prefillMs, imageEncodeMs, ttftMs, decodeMs, processorMs, totalMs).
 * Extensions: `x_constraint_tools` (schemas for the grammar only, e.g. the current element ids as an enum; the prompt
 * renders `tools`), `parallel_tool_calls: false` (default here: stop after the first call, as the action space has
 * one action per step), `chat_template_kwargs.enable_thinking`, `x_mask_on_device: false` (constrained decoding's JS path:
 * logits read back and masked in JS), `x_forced` ('step' | 'batch' | false: grammar-forced tokens).
 */
export function createAgentChat(engine) {
  const template = templateFor(engine.info.config);
  return async function chat(body) {
  const t0 = now();
  const tools = (body.tools ?? []).map(fnOf);
  const gtools = (body.x_constraint_tools ?? body.tools ?? []).map(fnOf);
  const enableThinking = body.chat_template_kwargs?.enable_thinking ?? false;
  const { messages, images } = await toMessages(body.messages ?? []);
  const tTpl = now();
  const renderMsgs = (ms) => formatChat(ms, { tools: tools.map(toolSchema), enableThinking, template });
  let prompt = renderMsgs(messages), overflow = null;
  // x_overflow: 'drop-oldest' | 'truncate-middle' when the prompt + x_overflow_reserve (default max_tokens) exceeds ctx
  const budget = engine.info.ctx - Number(body.x_overflow_reserve ?? body.max_tokens ?? 256);
  if (body.x_overflow && body.x_overflow !== 'error' && !images.length && engine.tokenizer.encode(prompt).length > budget) {
    const { fitMessages } = await import('../src/js/overflow.js');
    const fit = fitMessages(messages, { policy: body.x_overflow, budget, tokenizer: engine.tokenizer, count: (ms) => engine.tokenizer.encode(renderMsgs(ms)).length });
    prompt = renderMsgs(fit.messages);
    overflow = fit.report;
  }
  const tTok = now();
  const ids = engine.tokenizer.encode(prompt);
  const tokenizeMs = now() - tTok, templateMs = tTok - tTpl;
  const choice = body.tool_choice === 'none' ? 'none' : body.tool_choice === 'required' ? 'required' : body.tool_choice?.function?.name ? { name: body.tool_choice.function.name } : 'auto';
  const format = template === 'qwen3' ? 'json' : 'xml';
  const constrained = body.x_constrained !== false;
  const constraint = gtools.length && (constrained || choice !== 'auto') ? createToolCallConstraint({ tokenizer: engine.tokenizer, tools: gtools, toolChoice: choice, format }) : null;
  const parser = createToolCallParser({ tools });
  const CLOSE = engine.tokenizer.tokenToId('</tool_call>');
  const single = body.parallel_tool_calls !== true;
  const temperature = Number(body.temperature ?? 0);
  const opts = {
    maxTokens: Number(body.max_completion_tokens ?? body.max_tokens ?? 256), temperature, topK: body.top_k ?? (temperature > 0 ? 20 : 0),
    topP: body.top_p ?? (temperature > 0 ? 0.8 : 1), minP: 0, repetitionPenalty: 1, seed: body.seed, enableThinking,
    constraint, ...(body.x_mask_on_device === false ? { maskOnDevice: false } : {}), ...(body.x_forced !== undefined ? { forced: body.x_forced } : {}), stopTokens: single && CLOSE != null ? [CLOSE] : [], ...(images.length ? { images, raw: true } : {}),
  };
  let text = '', stats = null, ttftMs = null, imageEncodeMs = 0, sawClose = false;
  const calls = [], content = [];
  const take = (evs) => {
    for (const e of evs) {
      if (e.type === 'text') content.push(e.text);
      else if (e.type === 'call') calls.push(e);
    }
  };
  const tGen = now();
  // images: generate() takes them with the raw prompt text (it expands <|image_pad|> per image); text-only: the ids
  for await (const ev of engine.generate(images.length ? prompt : ids, opts)) {
    if (ev.type === 'image' && ev.status === 'encoded') imageEncodeMs += ev.ms ?? 0;
    if (ev.type === 'done') { stats = ev.stats; break; }
    if (ev.type !== 'token') continue;
    if (ttftMs == null) ttftMs = now() - tGen;
    text += ev.text;
    take(parser.push(ev.text));
  }
  if (single && stats?.stopReason === 'eos' && parser.inCall) { take(parser.push('</tool_call>')); sawClose = true; }
  take(parser.end());
  const tool_calls = calls.map((c, i) => {
    const tool = tools.find((t) => t.name === c.name);
    const error = c.error ?? (!tool ? `unknown tool "${c.name}"` : validate(c.arguments, tool.parameters ?? {}).join('; ') || null);
    return { id: `call_${i}`, type: 'function', function: { name: c.name ?? '', arguments: JSON.stringify(c.arguments ?? {}) }, ...(error ? { x_error: error } : {}) };
  });
  let reasoning = '', visible = content.join('');
  const m = /^\s*(?:<think>)?([\s\S]*?)<\/think>\s*/.exec(visible);
  if (m) { reasoning = m[1].trim(); visible = visible.slice(m[0].length); }
  const totalMs = now() - t0;
  const finish = tool_calls.length ? 'tool_calls' : stats?.stopReason === 'length' ? 'length' : stats?.stopReason === 'ctx' ? 'ctx' : 'stop';
  return {
    id: `chatcmpl-${Date.now().toString(36)}`, object: 'chat.completion', created: Math.floor(Date.now() / 1000), model: 'llm.wasm',
    choices: [{ index: 0, message: { role: 'assistant', content: visible.trim(), ...(reasoning ? { reasoning_content: reasoning } : {}), ...(tool_calls.length ? { tool_calls } : {}) }, finish_reason: finish }],
    usage: { prompt_tokens: ids.length, completion_tokens: stats?.genTokens ?? 0, total_tokens: ids.length + (stats?.genTokens ?? 0) },
    timings: stats && { prompt_n: stats.promptTokens - stats.cachedTokens, cache_n: stats.cachedTokens, prompt_ms: stats.prefillMs, predicted_n: stats.genTokens, predicted_ms: stats.decodeMs },
    x_timings: {
      templateMs, tokenizeMs, promptTokens: stats?.promptTokens ?? ids.length, cachedTokens: stats?.cachedTokens ?? 0, prefilledTokens: (stats?.promptTokens ?? 0) - (stats?.cachedTokens ?? 0),
      prefillMs: stats?.prefillMs ?? 0, imageEncodeMs: stats?.imageEncodeMs ?? imageEncodeMs, imageTokens: stats?.imageTokens ?? 0, ttftMs, decodeMs: stats?.decodeMs ?? 0, genTokens: stats?.genTokens ?? 0,
      processorMs: stats?.processorMs ?? 0, forcedTokens: stats?.forcedTokens ?? 0, overflow, constraint: constraint ? { ...constraint.stats } : null, stopReason: stats?.stopReason ?? null, closeAdded: sawClose, spec: stats?.spec ?? null, totalMs,
      raw: text,
    },
  };
};
}
