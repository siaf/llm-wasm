// OpenAI-compatible API over an llm.wasm engine (createEngine / createRemoteGpuEngine result): the request handlers
// of scripts/eval-server.mjs, apart from HTTP so tests can drive them with a scripted engine. See eval-server.mjs for
// the endpoints.
import { formatChat } from '../../src/js/tools-template.js';
import { templateFor } from '../../src/js/chat-template.js';

const textOf = (c) => (typeof c === 'string' ? c : Array.isArray(c) ? c.map((p) => (typeof p === 'string' ? p : p?.text ?? '')).join('') : c == null ? '' : String(c));

/**
 * @param o.engine  llm.wasm engine (generate, tokenizer, raw.prefill / forward / logits, info)
 * @param o.name  served model name; o.info: extra fields for /health and /v1/models
 * @param o.meta  GGUF metadata getter (k) => value (chat template, add_bos_token for /tokenizer_info)
 * @param o.thinking  default of chat_template_kwargs.enable_thinking
 */
export function createOpenAiApi({ engine, name, info = {}, meta = () => undefined, thinking: thinkingDefault = false }) {
  const tok = engine.tokenizer, template = templateFor(engine.info.config);
  const metaGet = meta;
  /** Render chat messages; a final assistant message is continued (its end-of-turn cut, as HF continue_final_message). */
  function renderChat(messages, enableThinking) {
    const msgs = messages.map((m) => ({ ...m, content: textOf(m.content) }));
    const last = msgs.at(-1);
    if (last?.role !== 'assistant') return formatChat(msgs, { enableThinking, template });
    const full = formatChat(msgs, { enableThinking, template, addGenerationPrompt: false });
    const at = full.lastIndexOf(last.content);
    if (!last.content || at < 0) throw new Error('could not locate the final assistant message in the rendered prompt');
    return full.slice(0, at + last.content.length);
  }
  function logSoftmax(logits) {
    let max = -Infinity;
    for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
    let sum = 0;
    for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - max);
    const lse = max + Math.log(sum);
    return (id) => logits[id] - lse;
  }
  function topK(logits, k) {
    const lp = logSoftmax(logits), best = [];
    for (let i = 0; i < logits.length; i++) {
      if (best.length < k || logits[i] > logits[best.at(-1)]) {
        best.push(i);
        best.sort((x, y) => logits[y] - logits[x]);
        if (best.length > k) best.pop();
      }
    }
    return best.map((id) => ({ id, logprob: lp(id) }));
  }
  const piece = (id) => tok.decode([id]);

  /**
   * Greedy / sampled generation through engine.generate (prefix reuse, recurrent-state checkpoints); stop strings are
   * matched on the decoded text. withLogprobs: k (0 = only the chosen token's log-prob) or null.
   */
  async function generate(prompt, { maxTokens, temperature, topP, topKs, stop, seed, enableThinking, withLogprobs }) {
    let text = '', finish = 'length', stats = null, pending = null;
    const lps = [];
    const opts = { maxTokens, temperature, topP: topP ?? 1, topK: topKs ?? 0, minP: 0, repetitionPenalty: 1, seed, enableThinking };
    if (withLogprobs != null) opts.logitsProcessor = (logits) => { const lp = logSoftmax(logits); pending = { lp, top: withLogprobs ? topK(logits, withLogprobs) : [] }; };
    const stops = (stop ?? []).filter((s) => typeof s === 'string' && s.length);
    const maxStop = Math.max(0, ...stops.map((s) => s.length));
    const it = engine.generate(prompt, opts);
    for await (const ev of it) {
      if (ev.type === 'done') { stats = ev.stats; finish = ev.stats.stopReason === 'length' ? 'length' : 'stop'; break; }
      if (ev.type !== 'token') continue;
      if (pending && ev.id >= 0) lps.push({ id: ev.id, token: piece(ev.id), logprob: pending.lp(ev.id), top: pending.top.map((t) => ({ ...t, token: piece(t.id) })) });
      const from = Math.max(0, text.length - maxStop);
      text += ev.text;
      let cut = -1;
      for (const s of stops) { const i = text.indexOf(s, from); if (i >= 0 && (cut < 0 || i < cut)) cut = i; }
      if (cut >= 0) { text = text.slice(0, cut); finish = 'stop'; await it.return(); break; }
    }
    return { text, finish, stats, lps };
  }

  // Prompt scoring (echo): the log-prob of every prompt token given the ones before it. Positions are run one by one
  // (forward); the per-position results of the previous prompt are reused for its shared prefix (multiple-choice
  // requests share their context), the prefix itself is re-prefilled in one batch (the recurrent state of Qwen3.5 /
  // Qwen4 can't rewind).
  let scoreCache = { tokens: [], entries: [] };
  async function scorePrompt(tokens, k) {
    const n = tokens.length;
    let p = 0;
    while (p < Math.min(scoreCache.tokens.length, n) && scoreCache.tokens[p] === tokens[p]) p++;
    p = Math.max(1, Math.min(p, n - 1)); // the last token is always re-run: its logits score the next token
    if (n >= engine.info.ctx) throw new Error(`prompt of ${n} tokens >= ctx ${engine.info.ctx}`);
    const entries = scoreCache.entries.slice(0, p);
    entries[0] = null;
    await engine.raw.prefill(tokens.slice(0, p), 0);
    const entry = (logits, id) => { const lp = logSoftmax(logits); return { id, logprob: lp(id), top: k ? topK(logits, k) : [] }; };
    for (let i = p; i < n; i++) {
      entries[i] = entry(engine.raw.logits(), tokens[i]);
      await engine.raw.forward(tokens[i], i);
    }
    const last = engine.raw.logits(), next = topK(last, Math.max(1, k));
    scoreCache = { tokens: tokens.slice(), entries };
    engine.raw.invalidate?.();
    return { entries, next: next[0], nextTop: next };
  }

  // ---------------------------------------------------------------- handlers
  let seq = 0;
  const id = (p) => `${p}-${Date.now().toString(36)}-${(seq++).toString(36)}`;
  const greedy = (b) => !(Number(b.temperature) > 0);
  const sampling = (b) => ({
    temperature: greedy(b) ? 0 : Number(b.temperature), topP: b.top_p, topKs: b.top_k, seed: b.seed,
    stop: b.stop == null ? [] : Array.isArray(b.stop) ? b.stop : [b.stop],
  });

  async function chatCompletions(b) {
    const enableThinking = b.chat_template_kwargs?.enable_thinking ?? b.enable_thinking ?? thinkingDefault;
    const prompt = renderChat(b.messages ?? [], enableThinking);
    const ids = tok.encode(prompt);
    const maxTokens = Number(b.max_completion_tokens ?? b.max_tokens ?? 512);
    const r = await generate(ids, { ...sampling(b), maxTokens, enableThinking, withLogprobs: b.logprobs ? Number(b.top_logprobs ?? 0) : null });
    let content = r.text, reasoning;
    const m = /^\s*<think>([\s\S]*?)<\/think>\s*/.exec(content);
    if (m) { reasoning = m[1].trim(); content = content.slice(m[0].length); }
    const choice = { index: 0, message: { role: 'assistant', content, ...(reasoning ? { reasoning_content: reasoning } : {}) }, finish_reason: r.finish };
    if (b.logprobs) choice.logprobs = { content: r.lps.map((t) => ({ token: t.token, logprob: t.logprob, top_logprobs: t.top.map((x) => ({ token: x.token, logprob: x.logprob })) })) };
    return {
      id: id('chatcmpl'), object: 'chat.completion', created: Math.floor(Date.now() / 1000), model: name, choices: [choice],
      usage: { prompt_tokens: ids.length, completion_tokens: r.stats?.genTokens ?? r.lps.length, total_tokens: ids.length + (r.stats?.genTokens ?? 0) },
      timings: r.stats && { prompt_n: r.stats.promptTokens - r.stats.cachedTokens, cache_n: r.stats.cachedTokens, prompt_ms: r.stats.prefillMs, predicted_n: r.stats.genTokens, predicted_ms: r.stats.decodeMs },
    };
  }

  async function completions(b) {
    const p = b.prompt;
    const prompts = typeof p === 'string' ? [p] : Array.isArray(p) && p.length && typeof p[0] === 'number' ? [p] : Array.isArray(p) ? p : [''];
    const maxTokens = Number(b.max_tokens ?? 16), k = b.logprobs == null || b.logprobs === false ? null : Number(b.logprobs === true ? 0 : b.logprobs);
    const choices = [];
    let promptTokens = 0, genTokens = 0;
    for (const [index, pr] of prompts.entries()) {
      const ids = typeof pr === 'string' ? tok.encode(pr) : Array.from(pr);
      if (!ids.length) throw new Error('empty prompt');
      promptTokens += ids.length;
      const lp = { tokens: [], token_logprobs: [], top_logprobs: [], text_offset: [] };
      let off = 0;
      const add = (tid, logprob, top) => {
        const s = piece(tid);
        lp.tokens.push(s); lp.token_logprobs.push(logprob); lp.text_offset.push(off); off += s.length;
        lp.top_logprobs.push(top ? Object.fromEntries(top.map((t) => [piece(t.id), t.logprob])) : null);
      };
      let text = '', finish = 'length';
      if (b.echo) {
        const sc = await scorePrompt(ids, Math.max(1, k ?? 1));
        ids.forEach((tid, i) => (i === 0 ? add(tid, null, null) : add(tid, sc.entries[i].logprob, sc.entries[i].top)));
        text = tok.decode(ids);
        if (maxTokens === 1 && greedy(b)) {
          // lm-eval loglikelihood: echo + max_tokens 1; the greedy next token comes from the scoring pass
          add(sc.next.id, sc.next.logprob, sc.nextTop);
          text += piece(sc.next.id);
          genTokens++;
        } else if (maxTokens > 0) {
          const r = await generate(ids, { ...sampling(b), maxTokens, enableThinking: false, withLogprobs: k });
          for (const t of r.lps) add(t.id, t.logprob, t.top);
          text += r.text; finish = r.finish; genTokens += r.stats?.genTokens ?? 0;
        }
      } else {
        const r = await generate(ids, { ...sampling(b), maxTokens, enableThinking: false, withLogprobs: k });
        for (const t of r.lps) add(t.id, t.logprob, t.top);
        text = r.text; finish = r.finish; genTokens += r.stats?.genTokens ?? 0;
      }
      choices.push({ index, text, logprobs: k == null ? null : lp, finish_reason: finish });
    }
    return { id: id('cmpl'), object: 'text_completion', created: Math.floor(Date.now() / 1000), model: name, choices, usage: { prompt_tokens: promptTokens, completion_tokens: genTokens, total_tokens: promptTokens + genTokens } };
  }

  const eosToken = tok.idToToken(tok.tokenToId('<|im_end|>') ?? tok.eosId);
  return {
    renderChat, scorePrompt,
    routes: {
      'GET /health': async () => ({ status: 'ok', ...info }),
      'GET /v1/models': async () => ({ object: 'list', data: [{ id: name, object: 'model', owned_by: 'llm.wasm', meta: info }] }),
      'GET /tokenizer_info': async () => ({ eos_token: eosToken, bos_token: tok.bosId != null && metaGet('tokenizer.ggml.add_bos_token') ? tok.idToToken(tok.bosId) : null, pad_token: null, chat_template: metaGet('tokenizer.chat_template') ?? null, model_max_length: engine.info.ctx }),
      'POST /tokenize': async (b) => ({ tokens: tok.encode(String(b.prompt ?? b.content ?? '')) }),
      'POST /detokenize': async (b) => { const s = tok.decode(b.tokens ?? []); return { prompt: s, content: s }; },
      'POST /apply-template': async (b) => ({ prompt: renderChat(b.messages ?? [], b.chat_template_kwargs?.enable_thinking ?? thinkingDefault) }),
      'POST /v1/chat/completions': chatCompletions,
      'POST /v1/completions': completions,
    },
  };
}
