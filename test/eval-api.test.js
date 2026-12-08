// OpenAI-compatible eval API (scripts/lib/openai-api.mjs) over a scripted engine: assistant prefill, stop strings,
// echo log-probs (lm-eval loglikelihood) and their prefix cache.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createOpenAiApi } from '../scripts/lib/openai-api.mjs';

// one token per character (ids = char codes); vocabulary 128
const V = 128;
const tokenizer = {
  encode: (s) => [...s].map((c) => c.charCodeAt(0) % V), decode: (ids) => ids.map((i) => String.fromCharCode(i)).join(''),
  idToToken: (i) => String.fromCharCode(i), tokenToId: () => undefined, eosId: 0, bosId: null, vocabSize: V,
};
// logits at a position depend on the token there and the position
const logitsAt = (tok, pos) => Float32Array.from({ length: V }, (_, v) => ((tok * 31 + v * 7 + pos * 3) % 17) / 4);
function fakeEngine(script = 'Hello. World. Done') {
  let cur = null, forwards = 0;
  return {
    tokenizer, info: { config: { arch: 'qwen3' }, ctx: 4096 },
    get forwards() { return forwards; },
    async *generate(prompt, { maxTokens = 100, logitsProcessor } = {}) {
      let n = 0;
      for (const ch of script) {
        logitsProcessor?.(logitsAt(1, n), []);
        yield { type: 'token', id: ch.charCodeAt(0), text: ch };
        if (++n >= maxTokens) break;
      }
      yield { type: 'done', stats: { promptTokens: prompt.length, cachedTokens: 0, genTokens: n, prefillMs: 0, decodeMs: 0, stopReason: n >= maxTokens ? 'length' : 'eos' } };
    },
    raw: {
      async prefill(tokens, pos0) { cur = logitsAt(tokens.at(-1), pos0 + tokens.length - 1); return tokens.length; },
      async forward(tok, pos) { forwards++; cur = logitsAt(tok, pos); },
      logits: () => cur,
      invalidate() {},
    },
  };
}
const logProb = (l, id) => { const m = Math.max(...l); return l[id] - m - Math.log(l.reduce((s, x) => s + Math.exp(x - m), 0)); };

test('chat: a final assistant message is continued (prefill), stop strings cut the reply', async () => {
  const api = createOpenAiApi({ engine: fakeEngine(), name: 'm' });
  const p = api.renderChat([{ role: 'user', content: 'Q?' }, { role: 'assistant', content: 'The best answer is' }], false);
  assert.equal(p, '<|im_start|>user\nQ?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe best answer is');
  assert.equal(api.renderChat([{ role: 'user', content: [{ type: 'text', text: 'Q?' }] }], false), '<|im_start|>user\nQ?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n');
  const r = await api.routes['POST /v1/chat/completions']({ messages: [{ role: 'user', content: 'hi' }], temperature: 0, stop: ['.'], max_tokens: 50 });
  assert.equal(r.choices[0].message.content, 'Hello');
  assert.equal(r.choices[0].finish_reason, 'stop');
  const l = await api.routes['POST /v1/chat/completions']({ messages: [{ role: 'user', content: 'hi' }], max_tokens: 3, logprobs: true, top_logprobs: 2 });
  assert.equal(l.choices[0].message.content, 'Hel');
  assert.equal(l.choices[0].finish_reason, 'length');
  assert.equal(l.choices[0].logprobs.content.length, 3);
  assert.ok(Math.abs(l.choices[0].logprobs.content[1].logprob - logProb(logitsAt(1, 1), 'e'.charCodeAt(0))) < 1e-5);
});

test('completions echo: per-token prompt log-probs (lm-eval loglikelihood), equal with a warm prefix cache', async () => {
  const engine = fakeEngine();
  const api = createOpenAiApi({ engine, name: 'm' });
  const call = (prompt) => api.routes['POST /v1/completions']({ prompt, max_tokens: 1, logprobs: 1, echo: true, temperature: 0 });
  const ctx = tokenizer.encode('Question: which? Answer:'), ids = [...ctx, ...tokenizer.encode(' yes')];
  const fresh = (await call(ids)).choices[0].logprobs;
  assert.equal(fresh.token_logprobs.length, ids.length + 1);
  assert.equal(fresh.token_logprobs[0], null);
  for (let i = 1; i < ids.length; i++) assert.ok(Math.abs(fresh.token_logprobs[i] - logProb(logitsAt(ids[i - 1], i - 1), ids[i])) < 1e-5, `position ${i}`);
  // the appended greedy token is the argmax after the prompt, consistent with its top-1 entry
  const last = fresh.token_logprobs.at(-1), top = Object.values(fresh.top_logprobs.at(-1));
  assert.equal(last, Math.max(...top));
  // another continuation of the same context reuses the context's positions: only the new tail is run
  const before = engine.forwards;
  const other = (await call([...ctx, ...tokenizer.encode(' no')])).choices[0].logprobs;
  assert.equal(engine.forwards - before, 2); // the shared prefix runs as one prefill (it includes the space): 'n', 'o'
  assert.deepEqual(other.token_logprobs.slice(0, ctx.length), fresh.token_logprobs.slice(0, ctx.length));
  assert.deepEqual((await call(ids)).choices[0].logprobs.token_logprobs, fresh.token_logprobs);
  // batched prompts, string prompts
  const b = await api.routes['POST /v1/completions']({ prompt: [ids, ids], max_tokens: 1, logprobs: 1, echo: true });
  assert.equal(b.choices.length, 2);
  assert.equal((await api.routes['POST /v1/completions']({ prompt: 'ab', max_tokens: 4 })).choices[0].text, 'Hell');
});
