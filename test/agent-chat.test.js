// web/agent-chat.js: one browser-agent step as an OpenAI-style chat completion over an engine. With tool_choice 'auto'
// the model may write text (e.g. a one-sentence rationale) and then a schema-constrained tool call in the same turn:
// the response carries both message.content and message.tool_calls. Small models (wasm, Node) need one example turn to
// do it; the Qwen4 case (zero-shot, only the system instruction) runs when models/Qwen4-35B-A3B/ exists.
import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../src/js/engine.js';
import { createAgentChat } from '../web/agent-chat.js';
import { acquireHeavyLock } from './heavy-lock.mjs';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
// wall-clock limit per subtest: generous, as the full suite runs test files in parallel on a loaded machine
const LOADED_TIMEOUT = 600e3;
const BID = { type: 'string', description: 'id of the element' };
const TOOLS = [
  { type: 'function', function: { name: 'click', description: 'Click an element.', parameters: { type: 'object', properties: { bid: BID }, required: ['bid'] } } },
  { type: 'function', function: { name: 'fill', description: 'Type into a text field.', parameters: { type: 'object', properties: { bid: BID, value: { type: 'string' } }, required: ['bid', 'value'] } } },
];
const SYSTEM = 'You operate a web browser for the user. Each turn: first write one short sentence saying which element you will act on and why, then call exactly one function.';
const page = (goal, tree) => `# Goal\n${goal}\n\n# Page\n${tree}`;
const EXAMPLE = [
  { role: 'user', content: page('Click on the "ok" button.', "[5] button 'ok'\n[7] button 'no'") },
  { role: 'assistant', content: 'The "ok" button is [5], so I click it.', tool_calls: [{ type: 'function', id: 'c1', function: { name: 'click', arguments: '{"bid": "5"}' } }] },
  { role: 'tool', tool_call_id: 'c1', content: 'OK' },
];
const ASK = { role: 'user', content: page('Click on the "cancel" button.', "[12] button 'submit'\n[16] textbox ''\n[18] button 'cancel'") };

function checkTextAndCall(r) {
  const ch = r.choices[0], m = ch.message;
  assert.equal(ch.finish_reason, 'tool_calls');
  assert.ok(m.content.trim().length > 5, `rationale text: ${JSON.stringify(m.content)}`);
  assert.equal(m.tool_calls.length, 1);
  assert.equal(m.tool_calls[0].function.name, 'click');
  assert.deepEqual(JSON.parse(m.tool_calls[0].function.arguments), { bid: '18' });
  assert.ok(!m.tool_calls[0].x_error);
  assert.ok(r.x_timings.constraint.constrainedSteps > 3, 'the call was decoded under the grammar');
  assert.ok(r.x_timings.constraint.steps > r.x_timings.constraint.constrainedSteps, 'the text before it was free');
}

for (const file of ['Qwen3-0.6B-Q8_0.gguf', 'Qwen3.5-0.8B-Q8_0.gguf']) {
  const path = join(root, 'models', file);
  describe(`agent chat: text + constrained call in one turn (${file}, wasm)`, { skip: existsSync(path) ? false : 'model not downloaded' }, () => {
    let engine, chat;
    before(async () => { engine = await createEngine({ model: path, backend: 'wasm', threads: 2, ctx: 2048, autotune: false }); chat = createAgentChat(engine); });
    after(async () => { await engine?.dispose(); });
    test('tool_choice auto: content + tool_calls; required: the call only', { timeout: LOADED_TIMEOUT }, async () => {
      const r = await chat({ messages: [{ role: 'system', content: SYSTEM }, ...EXAMPLE, ASK], tools: TOOLS, tool_choice: 'auto', temperature: 0, max_tokens: 96 });
      checkTextAndCall(r);
      const q = await chat({ messages: [{ role: 'system', content: SYSTEM }, ...EXAMPLE, ASK], tools: TOOLS, tool_choice: 'required', temperature: 0, max_tokens: 96 });
      assert.equal(q.choices[0].message.content, '');
      assert.equal(q.choices[0].message.tool_calls.length, 1);
      assert.ok(q.x_timings.forcedTokens >= 1, 'required: the opening <tool_call> is forced');
    });
  });
}

const Q4 = join(root, 'models', 'Qwen4-35B-A3B', 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
describe('agent chat: Qwen4-35B-A3B writes a rationale and a constrained call in one turn (zero-shot)', { skip: existsSync(Q4) ? false : 'models/Qwen4-35B-A3B not downloaded' }, () => {
  let engine, chat, release;
  before(async () => {
    release = await acquireHeavyLock();
    engine = await createEngine({ model: Q4, backend: 'wasm', ctx: 2048 });
    chat = createAgentChat(engine);
  });
  after(async () => { await engine?.dispose(); release?.(); });
  test('tool_choice auto', { timeout: 600e3 }, async () => {
    checkTextAndCall(await chat({ messages: [{ role: 'system', content: SYSTEM }, ASK], tools: TOOLS, tool_choice: 'auto', temperature: 0, max_tokens: 128 }));
  });
});
