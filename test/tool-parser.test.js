import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createToolCallParser, parseToolCall, parseXmlToolCall } from '../src/js/tool-parser.js';
import { renderToolCall35 } from '../src/js/tools-template.js';

function run(chunks, opts) {
  const p = createToolCallParser(opts);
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

// ---- Qwen3.5 XML calls ----
const XTOOLS = [
  { name: 'get_weather', parameters: { type: 'object', properties: { city: { type: 'string' }, unit: { type: 'string', enum: ['celsius', 'fahrenheit'] } }, required: ['city'] } },
  {
    name: 'order',
    parameters: {
      type: 'object',
      properties: {
        id: { type: 'string' }, n: { type: 'integer' }, x: { type: 'number' }, ok: { type: 'boolean' }, tags: { type: 'array', items: { type: 'string' } },
        where: { type: 'object', properties: { lat: { type: 'number' } } }, note: { type: ['string', 'null'] }, any: {},
      },
    },
  },
];

test('XML calls stream like JSON ones and parse to the same event shape', () => {
  const full = 'Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nSão Paulo\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>';
  for (const size of [1, 3, 1000]) {
    const chunks = [];
    for (let i = 0; i < full.length; i += size) chunks.push(full.slice(i, i + size));
    const evs = run(chunks, { tools: XTOOLS });
    assert.equal(text(evs), 'Let me check.\n\n');
    const [c] = calls(evs);
    assert.deepEqual([c.name, c.arguments, c.error], ['get_weather', { city: 'São Paulo', unit: 'celsius' }, undefined]);
    assert.equal(c.raw, '\n<function=get_weather>\n<parameter=city>\nSão Paulo\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n');
  }
});

test('XML parameter values are typed by the schema; the template rendering round-trips', () => {
  const args = { id: '007', n: 3, x: -1.5, ok: false, tags: ['a', 'b c'], where: { lat: 48.5 }, note: 'multi\nline\n', any: [1, { k: true }] };
  const xml = renderToolCall35({ name: 'order', arguments: args });
  assert.deepEqual(parseXmlToolCall(xml.slice('<tool_call>'.length, -'</tool_call>'.length), XTOOLS), { name: 'order', arguments: args });
  // strings stay strings ('007', 'true'), numbers / booleans / JSON per schema, Python literals repaired
  assert.deepEqual(parseXmlToolCall('<function=order>\n<parameter=id>\ntrue\n</parameter>\n<parameter=ok>\nTrue\n</parameter>\n<parameter=note>\nnull\n</parameter>\n</function>', XTOOLS),
    { name: 'order', arguments: { id: 'true', ok: true, note: null }, repaired: true });
  // a value of the wrong type stays text (the agent's schema check reports it)
  assert.deepEqual(parseXmlToolCall('<function=order>\n<parameter=n>\nthree\n</parameter>\n</function>', XTOOLS).arguments, { n: 'three' });
  // unknown tool: JSON-looking values are parsed, the rest is text
  assert.deepEqual(parseXmlToolCall('<function=f>\n<parameter=a>\n12\n</parameter>\n<parameter=b>\nhi\n</parameter>\n</function>').arguments, { a: 12, b: 'hi' });
  // tolerant: missing newlines, a bare </parameter> inside text, missing </function>, unterminated value
  assert.deepEqual(parseXmlToolCall('<function=get_weather><parameter=city>Paris</parameter></function>', XTOOLS).arguments, { city: 'Paris' });
  assert.deepEqual(parseXmlToolCall('<function=get_weather>\n<parameter=city>\na</parameter>b\n</parameter>\n', XTOOLS).arguments, { city: 'a</parameter>b' });
  assert.deepEqual(parseXmlToolCall('\n<function=get_weather>\n<parameter=city>\nRome', XTOOLS).arguments, { city: 'Rome' });
  assert.deepEqual(parseXmlToolCall('\n<function=get_weather>\n</function>\n', XTOOLS), { name: 'get_weather', arguments: {} });
  assert.match(parseXmlToolCall('<parameter=city>\nx\n</parameter>').error, /function/);
  // JSON bodies still parse in XML mode
  const evs = run(['<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>'], { tools: XTOOLS });
  assert.deepEqual(calls(evs)[0].arguments, { city: 'Oslo' });
});