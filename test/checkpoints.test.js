// Recurrent-state checkpoint placement (engine.js finishEngine, hybrid models: Qwen3.5 / Qwen4) for agent prompt
// layouts, on a mock backend (no model; the tokenizer comes from a GGUF header). The next step of an agent must resume
// from the longest stable prefix: the end of the system turn when it rebuilds its messages around a new observation,
// the start of the replaced observation in a rolling conversation, or a host-chosen position (opts.checkpointAt).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, openSync, readSync, closeSync } from 'node:fs';
import { finishEngine } from '../src/js/engine.js';
import { parseGGUFHeader } from '../src/js/gguf.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { formatChat, toolSchema } from '../src/js/tools-template.js';

const MODEL = new URL('../models/Qwen3.5-0.8B-Q8_0.gguf', import.meta.url);
const skip = existsSync(MODEL) ? false : 'model not downloaded (its tokenizer is used)';

function setup(stateSlots = 4) {
  const buf = Buffer.alloc(24 << 20), fd = openSync(MODEL, 'r');
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  const tok = Tokenizer.fromGGUF(parseGGUFHeader(buf).metadata), V = tok.vocabSize, END = tok.tokenToId('<|im_end|>');
  const log = { snaps: [], loads: [] };
  const logits = new Float32Array(V);
  logits[END] = 10; // every generation stops at once
  const be = {
    snapshots: true,
    async forward() {},
    async prefill(tokens, pos0, signal, want, snaps = []) { log.snaps.push(...snaps.map((x) => x.pos)); return tokens.length; },
    logits: () => logits,
    async saveState() {},
    async loadState(slot, pos) { log.loads.push(pos); },
    close: async () => {},
  };
  const engine = finishEngine({ be, tokenizer: tok, ctxLen: 8192, info: { config: { vocabSize: V } }, template: 'qwen35', stateSlots });
  return { engine, tok, log };
}
const tools = [{ name: 'click', description: 'Click an element.', parameters: { type: 'object', properties: { bid: { type: 'string' } }, required: ['bid'] } },
  { name: 'read_page', description: 'Get the page.', parameters: { type: 'object', properties: {} } }];
const sys = { role: 'system', content: 'You operate a web browser for the user.' };
const call = (name, args, id) => ({ role: 'assistant', content: '', tool_calls: [{ type: 'function', id, function: { name, arguments: args } }] });
const page = (n) => `<page>\n[${n}] button 'ok'\n[${n + 1}] button 'cancel'\n</page>`;
const render = (tok, msgs) => tok.encode(formatChat(msgs, { tools: tools.map(toolSchema), enableThinking: false, template: 'qwen35' }));
const run = async (engine, ids, opts = {}) => { let st; for await (const ev of engine.generate(ids, { temperature: 0, maxTokens: 4, ...opts })) if (ev.type === 'done') st = ev.stats; return st; };
const sysEnd = (tok, ids) => ids.indexOf(tok.tokenToId('<|im_start|>'), 1);

test('rebuilt messages (the page as a tool result after the goal and history): the next step resumes at the end of the system turn', { skip }, async () => {
  const { engine, tok, log } = setup(3);
  const step = (hist, n) => render(tok, [sys, { role: 'user', content: `Goal: click ok.\nPrevious actions: ${hist}` }, call('read_page', {}, 'p'), { role: 'tool', tool_call_id: 'p', content: page(n) }]);
  const a = step('none', 10), b = step('1. click(10)', 20);
  await run(engine, a);
  assert.ok(log.snaps.includes(sysEnd(tok, a)), 'a checkpoint at the end of the system turn');
  const st = await run(engine, b);
  assert.equal(st.cachedTokens, sysEnd(tok, b), 'system + tools reused (was 0: only the last two message starts were checkpointed)');
});

test('rolling conversation (earlier observation elided): the next step resumes at the start of the replaced observation', { skip }, async () => {
  const { engine, tok, log } = setup(3);
  const base = [sys, { role: 'user', content: 'Goal: click ok, then cancel.' }, call('read_page', {}, 'p')];
  const a = render(tok, [...base, { role: 'tool', tool_call_id: 'p', content: page(10) }]);
  const b = render(tok, [...base, { role: 'tool', tool_call_id: 'p', content: '(earlier page omitted)' }, call('click', { bid: '10' }, 'c1'), { role: 'tool', tool_call_id: 'c1', content: 'OK\n' + page(20) }]);
  await run(engine, a);
  const st = await run(engine, b);
  let common = 0;
  while (a[common] === b[common]) common++;
  const ims = tok.tokenToId('<|im_start|>'), start = a.lastIndexOf(ims, common);
  assert.ok(start > sysEnd(tok, a));
  assert.equal(st.cachedTokens, start, 'resumed at the start of the observation message that changed');
  assert.ok(log.loads.includes(start));
});

test('opts.checkpointAt: a host-chosen position is checkpointed and resumed from', { skip }, async () => {
  const { engine, tok } = setup(3);
  const goal = (hist, n) => render(tok, [sys, { role: 'user', content: `Goal: click ok.\n\nHistory: ${hist}\n\nPage:\n${page(n)}` }]);
  const a = goal('none', 10), b = goal('none', 20);
  let common = 0;
  while (a[common] === b[common]) common++;
  await run(engine, a, { checkpointAt: [common - 2] });
  const st = await run(engine, b);
  assert.equal(st.cachedTokens, common - 2);
});
