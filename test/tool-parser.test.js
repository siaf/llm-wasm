import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createToolCallParser, parseToolCall } from '../src/js/tool-parser.js';

function run(chunks) {
  const p = createToolCallParser();
  const evs = [];
  for (const c of chunks) evs.push(...p.push(c));
  evs.push(...p.end());
  return evs;
}
const text = (evs) => evs.filter((e) => e.type === 'text').map((e) => e.text).join('');
const calls = (evs) => evs.filter((e) => e.type === 'call');

test('streams text and parses a call split across arbitrary chunks', () => {
  const full = 'Sure. <tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call> done';
  for (const size of [1, 2, 3, 7, 1000]) {
    const chunks = [];
    for (let i = 0; i < full.length; i += size) chunks.push(full.slice(i, i + size));
    const evs = run(chunks);
    assert.equal(text(evs), 'Sure.  done', `chunk ${size}`);
    assert.deepEqual(calls(evs).map(({ name, arguments: a, index }) => ({ name, a, index })), [{ name: 'get_weather', a: { city: 'Paris' }, index: 0 }]);
    assert.equal(evs.filter((e) => e.type === 'call_delta').map((e) => e.text).join(''), '\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n');
    // nothing that looks like a tag leaks into text
    assert.ok(!evs.some((e) => e.type === 'text' && e.text.includes('<')), `chunk ${size}`);
  }
});

test('special-token style pieces, multiple calls, text that only resembles a tag', () => {
  const evs = run(['<tool_call>', '\n{"name": "a", "arguments": {}}\n', '</tool_call>', '\n', '<tool_call>', '{"name":"b","arguments":{"x":1}}', '</tool_call>', ' a <tool and 1<2']);
  assert.deepEqual(calls(evs).map((c) => [c.index, c.name, c.arguments]), [[0, 'a', {}], [1, 'b', { x: 1 }]]);
  assert.equal(text(evs), '\n a <tool and 1<2');
});

test('unterminated call at end of stream is still parsed but flagged', () => {
  const evs = run(['<tool_call>\n{"name": "add", "arguments": {"a": 1, "b": 2}}\n']);
  const [c] = calls(evs);
  assert.equal(c.name, 'add');
  assert.deepEqual(c.arguments, { a: 1, b: 2 });
  assert.match(c.error, /unterminated/);
});

test('tolerant JSON parsing', () => {
  assert.deepEqual(parseToolCall('{"name": "f", "arguments": {"a": 1,}}'), { name: 'f', arguments: { a: 1 }, repaired: true });
  assert.deepEqual(parseToolCall('```json\n{"name": "f", "arguments": {"ok": True, "v": None}}\n```'), { name: 'f', arguments: { ok: true, v: null }, repaired: true });
  assert.deepEqual(parseToolCall('{"name": "f", "arguments": {"q": "abc'), { name: 'f', arguments: { q: 'abc' }, repaired: true });
  assert.deepEqual(parseToolCall('{"name": "f", "arguments": "{\\"a\\": 2}"}'), { name: 'f', arguments: { a: 2 } });
  assert.deepEqual(parseToolCall('{"function": {"name": "f", "parameters": {"a": 3}}}'), { name: 'f', arguments: { a: 3 } });
  assert.deepEqual(parseToolCall('{"name": "f"}'), { name: 'f', arguments: {} });
  assert.deepEqual(parseToolCall('{"name": "f", "arguments": {"s": "True }"}}'), { name: 'f', arguments: { s: 'True }' } });
  assert.match(parseToolCall('not json at all').error, /invalid JSON/);
  assert.match(parseToolCall('{"arguments": {}}').error, /name/);
  assert.match(parseToolCall('{"name": "f", "arguments": [1]}').error, /object/);
});
