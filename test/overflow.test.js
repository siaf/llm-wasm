// Context-overflow policies (src/js/overflow.js) and their use by engine.generate({ overflow }) on a mock backend.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, openSync, readSync, closeSync } from 'node:fs';
import { fitMessages } from '../src/js/overflow.js';
import { finishEngine } from '../src/js/engine.js';
import { parseGGUFHeader } from '../src/js/gguf.js';
import { Tokenizer } from '../src/js/tokenizer.js';

// a character "tokenizer": one token per character; a message costs its content + 4
const tk = { encode: (s) => Array.from(s, (c) => c.charCodeAt(0)), decode: (ids) => String.fromCharCode(...ids) };
const count = (ms) => ms.reduce((a, m) => a + 4 + (typeof m.content === 'string' ? m.content.length : 0), 0);
const call = (id) => ({ role: 'assistant', content: '', tool_calls: [{ id, function: { name: 'click', arguments: '{}' } }] });
const convo = [
  { role: 'system', content: 'S'.repeat(20) }, { role: 'user', content: 'goal' },
  call('a'), { role: 'tool', content: 'r'.repeat(100) }, call('b'), { role: 'tool', content: 'p'.repeat(100) },
  call('c'), { role: 'tool', content: 'x'.repeat(60) + 'MIDDLE' + 'y'.repeat(60) },
];

test("fitMessages 'error': unchanged, reports that it doesn't fit", () => {
  const r = fitMessages(convo, { policy: 'error', budget: 100, count, tokenizer: tk });
  assert.equal(r.messages, convo);
  assert.equal(r.fits, false);
});

test("fitMessages 'drop-oldest': drops whole assistant + tool units after the system and first user message, keeps the latest", () => {
  const r = fitMessages(convo, { policy: 'drop-oldest', budget: 200, count, tokenizer: tk });
  assert.ok(r.fits);
  assert.deepEqual(r.messages.map((m) => m.role), ['system', 'user', 'assistant', 'tool']);
  assert.equal(r.messages[3].content, convo[7].content, 'the latest observation is kept whole');
  assert.deepEqual(r.report.dropped.map((d) => d.indices), [[2, 3], [4, 5]]);
  assert.deepEqual(r.report.dropped[0].roles, ['assistant', 'tool']);
  assert.equal(r.report.before, count(convo));
  assert.equal(r.report.after, count(r.messages));
  assert.equal(r.report.truncated, null);
  // budget below what the kept messages need: the newest observation is cut too
  const t = fitMessages(convo, { policy: 'drop-oldest', budget: 120, count, tokenizer: tk });
  assert.ok(t.fits && t.report.truncated?.index === 7);
});

test("fitMessages 'truncate-middle': cuts the middle of the newest tool result, keeps head and tail", () => {
  const r = fitMessages(convo, { policy: 'truncate-middle', budget: count(convo) - 50, count, tokenizer: tk });
  assert.ok(r.fits);
  const c = r.messages[7].content;
  assert.ok(c.startsWith('xxxx') && c.endsWith('yyyy') && !c.includes('MIDDLE'), c);
  assert.match(c, /\[… \d+ tokens omitted …\]/);
  assert.equal(r.messages.length, convo.length);
  assert.equal(r.report.truncated.role, 'tool');
  assert.ok(r.report.truncated.removedTokens >= 50);
});

const MODEL = new URL('../models/Qwen3-0.6B-Q8_0.gguf', import.meta.url);
test('engine.generate({ overflow }): the prompt is fitted, stats.overflow reports it; default: stopReason ctx', { skip: existsSync(MODEL) ? false : 'model not downloaded (its tokenizer is used)' }, async () => {
  const buf = Buffer.alloc(16 << 20), fd = openSync(MODEL, 'r');
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  const tok = Tokenizer.fromGGUF(parseGGUFHeader(buf).metadata), V = tok.vocabSize, logits = new Float32Array(V);
  logits[tok.tokenToId('<|im_end|>')] = 1;
  let prefilled = 0;
  const be = { async forward() {}, async prefill(t) { prefilled = t.length; return t.length; }, logits: () => logits, close: async () => {} };
  const engine = finishEngine({ be, tokenizer: tok, ctxLen: 160, info: { config: { vocabSize: V } }, template: 'qwen3', stateSlots: 0 });
  const msgs = [{ role: 'system', content: 'You are terse.' }, { role: 'user', content: 'Summarize the page.' },
    { role: 'assistant', content: 'Reading.' }, { role: 'user', content: 'Page: ' + 'lorem ipsum dolor sit amet '.repeat(30) }];
  const run = async (o) => { let st; for await (const ev of engine.generate(msgs, { temperature: 0, maxTokens: 16, ...o })) if (ev.type === 'done') st = ev.stats; engine.reset(); return st; };
  assert.equal((await run()).stopReason, 'ctx');
  const t = await run({ overflow: 'truncate-middle' });
  assert.equal(t.stopReason, 'eos');
  assert.ok(t.promptTokens <= 160 - 16 && prefilled === t.promptTokens, `${t.promptTokens}`);
  assert.equal(t.overflow.policy, 'truncate-middle');
  assert.equal(t.overflow.truncated.index, 3);
  const d = await run({ overflow: 'drop-oldest' });
  assert.ok(d.overflow.dropped.length >= 1 || d.overflow.truncated);
  assert.ok(d.promptTokens <= 144);
});
