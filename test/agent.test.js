// Agent loop against a scripted mock engine (real Qwen3 tokenizer from the GGUF header, no inference).
import { test, before } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, openSync, readSync, closeSync } from 'node:fs';
import { parseGGUFHeader } from '../src/js/gguf.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { runAgent, runAgentToEnd } from '../src/js/agent.js';
import { formatChat, toolSchema } from '../src/js/tools-template.js';
import { calculator } from '../src/js/tools/builtin.js';

const MODEL = new URL('../models/Qwen3-0.6B-Q8_0.gguf', import.meta.url);
const skip = existsSync(MODEL) ? false : 'model not downloaded';
let tok;
const globalTok = () => tok;
before(() => {
  if (skip) return;
  const buf = new Uint8Array(8 << 20);
  const fd = openSync(MODEL, 'r');
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  tok = Tokenizer.fromGGUF(parseGGUFHeader(buf).metadata);
});

/**
 * Mock engine: each generate() "wants" to write the next scripted text. Every step it scores all
 * tokens (prefix of the remaining text, or a one-byte substitution of it), lets the logitsProcessor
 * mask them, and takes the argmax — so a constraint can override what the "model" wants.
 * Keeps a KV-token list to report cachedTokens like the real engine.
 */
function mockEngine(script, tok = globalTok(), info) {
  const IM_END = tok.tokenToId('<|im_end|>');
  const V = tok.vocabSize, bytes = Array.from({ length: V }, (_, i) => tok.tokenBytes(i));
  let kv = [], k = 0;
  const prompts = [];
  return {
    tokenizer: tok,
    info,
    prompts,
    async *generate(prompt, { logitsProcessor, maxTokens = 512, signal } = {}) {
      prompt = Array.from(prompt);
      prompts.push(prompt);
      let p = 0;
      while (p < Math.min(kv.length, prompt.length - 1) && kv[p] === prompt[p]) p++;
      kv = prompt.slice();
      // encode the special tags atomically, the rest as raw bytes to match against token bytes
      let R = tok.decode(tok.encode(script[k++] ?? ''));
      R = new TextEncoder().encode(R);
      const gen = [], dec = tok.createDecoder();
      let stopReason = 'length';
      const logits = new Float32Array(V);
      while (gen.length < maxTokens) {
        if (signal?.aborted) { stopReason = 'abort'; break; }
        logits.fill(0);
        if (!R.length) logits[IM_END] = 3000;
        for (let id = 0; id < V && R.length; id++) {
          const b = bytes[id];
          if (b.length > R.length || !b.length) continue;
          let j = 0, miss = 0;
          for (; j < b.length && miss < 2; j++) if (b[j] !== R[j]) miss++;
          if (miss === 0) logits[id] = 1000 + b.length;
          else if (miss === 1) logits[id] = 500 + b.length; // one substituted byte
        }
        logitsProcessor?.(logits, gen);
        let best = 0;
        for (let i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
        if (best === IM_END) { stopReason = 'eos'; break; }
        gen.push(best);
        kv.push(best);
        R = logits[best] > 0 ? R.subarray(Math.min(R.length, bytes[best].length)) : R; // a forced (unwanted) token is an insertion
        yield { type: 'token', text: dec.push(best), id: best };
      }
      yield { type: 'done', stats: { promptTokens: prompt.length, cachedTokens: p, genTokens: gen.length, prefillMs: 1, decodeMs: 1, stopReason } };
    },
  };
}

const add = {
  name: 'add', description: 'Add two numbers.',
  parameters: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] },
  call: ({ a, b }) => ({ sum: a + b }),
};
const boom = { name: 'boom', description: 'Always fails.', parameters: { type: 'object', properties: {} }, call: () => { throw new Error('kaboom'); } };
const TOOLS = [calculator, add, boom];
const user = [{ role: 'user', content: 'What is 2+2 and 3+4?' }];

test('two tool calls, results appended, final answer; prompts extend the previous ones', { skip }, async () => {
  const eng = mockEngine([
    '<tool_call>\n{"name": "calculator", "arguments": {"expression": "2+2"}}\n</tool_call>\n<tool_call>\n{"name": "add", "arguments": {"a": 3, "b": 4}}\n</tool_call>',
    '2+2 = 4 and 3+4 = 7.',
  ]);
  const seen = [];
  const r = await runAgentToEnd(eng, user, { tools: TOOLS, onEvent: (e) => seen.push(e.type) });
  assert.equal(r.stopReason, 'answer');
  assert.equal(r.text, '2+2 = 4 and 3+4 = 7.');
  const calls = r.events.filter((e) => e.type === 'tool_call');
  assert.deepEqual(calls.map((c) => [c.name, c.arguments, c.error]), [['calculator', { expression: '2+2' }, undefined], ['add', { a: 3, b: 4 }, undefined]]);
  const results = r.events.filter((e) => e.type === 'tool_result');
  assert.deepEqual(results.map((x) => [x.name, x.ok, x.output]), [['calculator', true, '4'], ['add', true, '{"sum": 7}']]);
  assert.deepEqual(seen, r.events.map((e) => e.type));
  // step 2's prompt = step 1's prompt + generated tokens + the tool-response turn
  const [p1, p2] = eng.prompts;
  assert.deepEqual(p2.slice(0, p1.length), p1);
  const s2 = r.steps[1];
  assert.equal(s2.cachedTokens, p1.length + r.steps[0].genTokens);
  assert.ok(s2.prefilledTokens < 40, `prefilled ${s2.prefilledTokens}`);
  assert.equal(tok.decode(p2.slice(p1.length + r.steps[0].genTokens)),
    '<|im_end|>\n<|im_start|>user\n<tool_response>\n4\n</tool_response>\n<tool_response>\n{"sum": 7}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n');
  // the transcript renders with the template exactly as the model saw it, up to the intermediate empty <think> block
  const rendered = formatChat(r.messages.slice(0, -1), { tools: TOOLS.map(toolSchema), enableThinking: false });
  assert.equal(tok.decode(p2), rendered.replace('<|im_start|>assistant\n<tool_call>', '<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>'));
  assert.equal(r.messages.at(-1).role, 'assistant');
  assert.equal(r.messages[1].tool_calls.length, 2);
  assert.equal(r.totals.toolCalls, 2);
});

test('constrained decoding repairs a malformed call; unconstrained reports it and lets the model retry', { skip }, async () => {
  const bad = "<tool_call>\n{'name': 'add', 'arguments': {'a': 2, 'b': 2}}\n</tool_call>";
  const c = await runAgentToEnd(mockEngine([bad, 'Four.']), user, { tools: TOOLS, constrained: true });
  const cc = c.events.find((e) => e.type === 'tool_call');
  assert.deepEqual([cc.name, cc.arguments, cc.error], ['add', { a: 2, b: 2 }, undefined]);
  assert.ok(c.steps[0].constraint.constrainedSteps > 5);
  const u = await runAgentToEnd(mockEngine([bad, 'Four.']), user, { tools: TOOLS, constrained: false });
  const uc = u.events.find((e) => e.type === 'tool_call');
  assert.match(uc.error, /invalid JSON/);
  const ur = u.events.find((e) => e.type === 'tool_result');
  assert.equal(ur.ok, false);
  assert.match(ur.output, /^Error: invalid JSON/);
  assert.equal(u.stopReason, 'answer');
});

test('unknown tool, schema violations and throwing tools become error results', { skip }, async () => {
  const eng = mockEngine([
    '<tool_call>\n{"name": "nope", "arguments": {}}\n</tool_call><tool_call>\n{"name": "add", "arguments": {"a": "x"}}\n</tool_call><tool_call>\n{"name": "boom", "arguments": {}}\n</tool_call>',
    'Sorry.',
  ]);
  const r = await runAgentToEnd(eng, user, { tools: TOOLS, constrained: false });
  const res = r.events.filter((e) => e.type === 'tool_result');
  assert.deepEqual(res.map((x) => x.ok), [false, false, false]);
  assert.match(res[0].error, /unknown tool/);
  assert.match(res[1].error, /expected number.*missing required "b"|missing required "b"/s);
  assert.equal(res[2].error, 'kaboom');
});

test('maxSteps caps the loop; toolChoice none / required', { skip }, async () => {
  const call = '<tool_call>\n{"name": "add", "arguments": {"a": 1, "b": 1}}\n</tool_call>';
  const r = await runAgentToEnd(mockEngine([call, call, call, call]), user, { tools: TOOLS, maxSteps: 2 });
  assert.equal(r.stopReason, 'max_steps');
  assert.equal(r.steps.length, 2);
  assert.equal(r.events.filter((e) => e.type === 'tool_result').length, 1);
  const n = await runAgentToEnd(mockEngine([call]), user, { tools: TOOLS, toolChoice: 'none' });
  assert.equal(n.events.filter((e) => e.type === 'tool_call').length, 0);
  // "required" / a tool name: the model would start without the tag; the first token is forced to <tool_call>
  const q = await runAgentToEnd(mockEngine(['\n{"name": "add", "arguments": {"a": 2, "b": 2}}\n</tool_call>', 'It is 4.']), user, { tools: TOOLS, toolChoice: { name: 'add' }, maxTokens: 40 });
  const qc = q.events.find((e) => e.type === 'tool_call');
  assert.equal(qc?.name, 'add');
  assert.equal(qc.error, undefined, JSON.stringify(qc));
});

test('systemPrompt is prepended once; long tool results are truncated with a note', { skip }, async () => {
  const big = { name: 'big', description: 'Long output.', parameters: { type: 'object', properties: {} }, call: () => 'x'.repeat(5000) };
  const eng = mockEngine(['<tool_call>\n{"name": "big", "arguments": {}}\n</tool_call>', 'Done.']);
  const r = await runAgentToEnd(eng, user, { tools: [big], systemPrompt: 'Use tools.', maxResultChars: 100 });
  assert.deepEqual(r.messages[0], { role: 'system', content: 'Use tools.' });
  assert.ok(tok.decode(eng.prompts[0]).startsWith('<|im_start|>system\nUse tools.\n\n# Tools'));
  const res = r.events.find((e) => e.type === 'tool_result');
  assert.equal(res.output, 'x'.repeat(100) + '\n… [truncated: 4900 more characters]');
  assert.ok(tok.decode(eng.prompts[1]).includes(res.output));
  // an existing system message wins
  const r2 = await runAgentToEnd(mockEngine(['Hi.']), [{ role: 'system', content: 'Mine.' }, ...user], { tools: [big], systemPrompt: 'Use tools.' });
  assert.deepEqual(r2.messages.filter((m) => m.role === 'system'), [{ role: 'system', content: 'Mine.' }]);
});

test('thinking text is tagged and kept out of the answer; abort stops the run', { skip }, async () => {
  const r = await runAgentToEnd(mockEngine(['<think>\nEasy.\n</think>\n\nIt is 4.']), user, { tools: TOOLS, enableThinking: true });
  const texts = r.events.filter((e) => e.type === 'text');
  assert.equal(texts.filter((e) => e.thinking).map((e) => e.text).join(''), '\nEasy.\n');
  assert.equal(texts.filter((e) => !e.thinking).map((e) => e.text).join(''), 'It is 4.');
  assert.equal(r.text, 'It is 4.');
  assert.equal(r.messages.at(-1).reasoning_content, 'Easy.');
  const ac = new AbortController();
  const evs = [];
  for await (const e of runAgent(mockEngine(['a long answer here']), user, { tools: TOOLS, signal: ac.signal })) {
    evs.push(e);
    if (e.type === 'text') ac.abort();
  }
  assert.equal(evs.at(-1).stopReason, 'abort');
});

// ---- Qwen3.5: XML calls, the Qwen3.5 template, recurrent-model prompt extension ----
const MODEL35 = new URL('../models/Qwen3.5-0.8B-Q8_0.gguf', import.meta.url);
const skip35 = existsSync(MODEL35) ? false : 'model not downloaded';
let tok35;
const eng35 = (script) => {
  if (!tok35) {
    const buf = new Uint8Array(32 << 20);
    const fd = openSync(MODEL35, 'r');
    readSync(fd, buf, 0, buf.length, 0);
    closeSync(fd);
    tok35 = Tokenizer.fromGGUF(parseGGUFHeader(buf).metadata);
  }
  return mockEngine(script, tok35, { config: { arch: 'qwen35' } });
};
const xcall = (name, args) => `<tool_call>\n<function=${name}>\n` + Object.entries(args).map(([k, v]) => `<parameter=${k}>\n${v}\n</parameter>\n`).join('') + '</function>\n</tool_call>';

test('Qwen3.5: XML calls with typed arguments; step prompts extend the previous ones and equal the template', { skip: skip35 }, async () => {
  const eng = eng35([xcall('calculator', { expression: '2+2' }) + '\n' + xcall('add', { a: 3, b: 4 }), '2+2 = 4 and 3+4 = 7.']);
  const r = await runAgentToEnd(eng, user, { tools: TOOLS });
  assert.equal(r.stopReason, 'answer');
  const calls = r.events.filter((e) => e.type === 'tool_call');
  assert.deepEqual(calls.map((c) => [c.name, c.arguments, c.error]), [['calculator', { expression: '2+2' }, undefined], ['add', { a: 3, b: 4 }, undefined]]);
  assert.deepEqual(r.events.filter((e) => e.type === 'tool_result').map((x) => x.output), ['4', '{"sum": 7}']);
  const [p1, p2] = eng.prompts;
  const t35 = (msgs, o = {}) => formatChat(msgs, { tools: TOOLS.map(toolSchema), enableThinking: false, template: 'qwen35', ...o });
  assert.equal(tok35.decode(p1), t35(user));
  assert.ok(tok35.decode(p1).includes('<parameter=example_parameter_1>'));
  assert.deepEqual(p2.slice(0, p1.length), p1);
  assert.equal(r.steps[1].cachedTokens, p1.length + r.steps[0].genTokens);
  assert.equal(tok35.decode(p2.slice(p1.length + r.steps[0].genTokens)),
    '<|im_end|>\n<|im_start|>user\n<tool_response>\n4\n</tool_response>\n<tool_response>\n{"sum": 7}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n');
  // the Qwen3.5 template renders the transcript exactly as the model saw it
  assert.equal(tok35.decode(p2), t35(r.messages.slice(0, -1)));
});

test('Qwen3.5: constrained decoding fixes a malformed XML call; unconstrained parses it tolerantly', { skip: skip35 }, async () => {
  // an unknown parameter name: under the constraint the 'model' must take the missing required one (b)
  const bad = '<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=c>\n10\n</parameter>\n</function>\n</tool_call>';
  const c = await runAgentToEnd(eng35([bad, 'Done.']), user, { tools: TOOLS, constrained: true, maxTokens: 60 });
  const cc = c.events.find((e) => e.type === 'tool_call');
  assert.equal(cc.name, 'add');
  assert.equal(cc.error, undefined, JSON.stringify(cc));
  assert.deepEqual(cc.arguments, { a: 2, b: 10 });
  assert.ok(c.steps[0].constraint.constrainedSteps > 5);
  const u = await runAgentToEnd(eng35([bad, 'Done.']), user, { tools: TOOLS, constrained: false });
  const uc = u.events.find((e) => e.type === 'tool_call');
  assert.deepEqual(uc.arguments, { a: 2, c: 10 });
  assert.match(uc.error, /\bb\b|c/);
});

test('Qwen3.5: thinking on (the prompt opens <think>), forced tool choice', { skip: skip35 }, async () => {
  const eng = eng35(['Easy.\n</think>\n\nIt is 4.']);
  const r = await runAgentToEnd(eng, user, { tools: TOOLS, enableThinking: true });
  assert.ok(tok35.decode(eng.prompts[0]).endsWith('<|im_start|>assistant\n<think>\n'));
  const texts = r.events.filter((e) => e.type === 'text');
  assert.equal(texts.filter((e) => e.thinking).map((e) => e.text).join(''), 'Easy.\n');
  assert.equal(r.text, 'It is 4.');
  const q = await runAgentToEnd(eng35(['\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>', 'It is 4.']), user,
    { tools: TOOLS, toolChoice: { name: 'add' }, maxTokens: 40 });
  const qc = q.events.find((e) => e.type === 'tool_call');
  assert.deepEqual([qc?.name, qc?.arguments, qc?.error], ['add', { a: 2, b: 2 }, undefined]);
});