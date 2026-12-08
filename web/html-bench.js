// Large-HTML browser use cases, shared by web/html-bench.html (llm.wasm in the browser) and scripts/html-bench.mjs
// (Node: extraction / token statistics; llama.cpp on the same prompts): prompts, schema-constrained JSON decoding
// (the engine's logitsProcessor with src/js/constrain), light objective scoring.
import { compileSchema, valueState, advBytes, K } from '../src/js/constrain/json-grammar.js';
import { createMasker, applyMask } from '../src/js/constrain/token-mask.js';

const now = () => performance.now();
export const MAX_TOKENS = { qa: 48, gist: 128, extract: 256 };

/** The page(s) go in the system turn, the request in the user turn: tasks on the same page reuse the prefilled page. */
export function messagesFor(pages, task) {
  const one = (p, i) => `${pages.length > 1 ? `--- tab ${i + 1} ---\n` : ''}Title: ${p.title}\nURL: ${p.url}\n\n${p.text}`;
  const system = `You are a browser assistant. The user is viewing ${pages.length > 1 ? 'these web pages (open tabs)' : 'this web page'}.\n\n${pages.map(one).join('\n\n')}\n\n--- end of page${pages.length > 1 ? 's' : ''} ---`;
  const user = task.kind === 'gist' ? 'Summarize this page in 2-3 sentences.'
    : task.kind === 'extract' ? `${task.q} Reply with JSON only.` : `${task.q} Answer briefly.`;
  return [{ role: 'system', content: system }, { role: 'user', content: user }];
}

const norm = (s) => String(s).toLowerCase().normalize('NFKC').replace(/(\d)[,\u202f\u00a0 ](?=\d{3}\b)/g, '$1');

/** score in [0, 1] and a pass flag (qa / gist: all groups found; extract: field share). */
export function scoreTask(task, answer) {
  const a = norm(answer);
  if (task.kind === 'extract') {
    let obj = null;
    try { obj = JSON.parse(answer); } catch { return { score: 0, pass: false, valid: false }; }
    const fields = Object.entries(task.expect);
    let ok = 0;
    const wrong = [];
    for (const [k, want] of fields) {
      const got = obj?.[k];
      const hit = typeof want === 'number' ? typeof got === 'number' && Math.abs(got - want) <= Math.abs(want) * 0.01 : got != null && norm(got).includes(norm(want));
      if (hit) ok++; else wrong.push(k);
    }
    return { score: +(ok / fields.length).toFixed(3), pass: ok === fields.length, valid: true, wrong };
  }
  const has = (alt) => (task.exactWord ? new RegExp(`(^|[^\\p{L}\\p{N}])${norm(alt).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}($|[^\\p{L}\\p{N}])`, 'u').test(a) : a.includes(norm(alt)));
  const groups = task.expect.map((g) => g.some(has));
  let pass = groups.every(Boolean);
  const r = { score: +(groups.filter(Boolean).length / groups.length).toFixed(3) };
  if (task.kind === 'gist') {
    r.sentences = answer.split(/(?<=[.!?。！？])\s*/).filter((s) => s.trim().length > 3).length;
    pass &&= r.sentences >= 1 && r.sentences <= 4;
  }
  return { ...r, pass };
}

const maskers = new WeakMap();
/** logitsProcessor that keeps the answer valid JSON for `schema`; afterwards only <|im_end|>. */
export function jsonProcessor(tok, schema) {
  let masker = maskers.get(tok);
  if (!masker) { masker = createMasker(tok); maskers.set(tok, masker); }
  const END = tok.tokenToId('<|im_end|>');
  const onlyEnd = { allow: Int32Array.of(END), size: 1 };
  let state = valueState(compileSchema(schema)), seen = 0;
  const stats = { steps: 0, ms: 0, invalid: 0 };
  return {
    stats,
    process(logits, generated) {
      const t0 = now();
      for (; seen < generated.length; seen++) {
        const next = state && state.k !== K.DONE ? advBytes(state, tok.tokenBytes(generated[seen])) : state;
        if (!next) stats.invalid++;
        state = next ?? state;
      }
      applyMask(logits, state.k === K.DONE ? onlyEnd : masker.maskFor(state));
      stats.steps++;
      stats.ms += now() - t0;
    },
  };
}

/** Cut text to at most `budget` tokens (on a token boundary). */
export function fitText(tok, text, budget) {
  const ids = tok.encode(text, { allowSpecial: false });
  if (ids.length <= budget) return { text, tokens: ids.length, truncated: false };
  const cut = tok.decode(ids.slice(0, budget));
  return { text: cut + '\n[… page truncated to fit the context]', tokens: budget, truncated: true, fullTokens: ids.length };
}

/**
 * One task through engine.generate (greedy): tokenize (cold, measured separately), TTFT = generate() call to the
 * first token (includes the engine's own tokenize + prefill), prefill / decode from the engine's stats.
 */
export async function runTask(engine, pages, task, { template, formatChat, maxTokens } = {}) {
  const tok = engine.tokenizer;
  const msgs = messagesFor(pages, task);
  tok.cache.clear();
  let t0 = now();
  const promptText = formatChat(msgs, { enableThinking: false, template });
  const ids = tok.encode(promptText);
  const tokenizeMs = now() - t0;
  tok.cache.clear();
  const proc = task.kind === 'extract' ? jsonProcessor(tok, task.schema) : null;
  let text = '', ttftMs = null, stats = null;
  t0 = now();
  for await (const ev of engine.generate(msgs, { maxTokens: maxTokens ?? MAX_TOKENS[task.kind], temperature: 0, enableThinking: false, logitsProcessor: proc?.process })) {
    if (ev.type === 'token') { if (ttftMs == null) ttftMs = now() - t0; text += ev.text; } else if (ev.type === 'done') stats = ev.stats;
  }
  const totalMs = now() - t0;
  const answer = text.trim();
  return {
    promptTokens: ids.length, cachedTokens: stats?.cachedTokens ?? null, tokenizeMs: +tokenizeMs.toFixed(2),
    ttftMs: ttftMs == null ? null : +ttftMs.toFixed(1), prefillMs: +(stats?.prefillMs ?? 0).toFixed(1), prefillTokS: Math.round(stats?.prefillTokS ?? 0),
    genTokens: stats?.genTokens ?? 0, decodeTokS: +(stats?.decodeTokS ?? 0).toFixed(1), totalMs: +totalMs.toFixed(1), stopReason: stats?.stopReason,
    ...(proc ? { constrainMs: +proc.stats.ms.toFixed(1), constrainInvalid: proc.stats.invalid } : {}),
    answer, ...scoreTask(task, answer),
  };
}
