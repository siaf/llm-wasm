import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync, openSync, readSync, closeSync } from 'node:fs';
import { parseGGUFHeader } from '../src/js/gguf.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { formatChat, toJson, toolSchema, renderToolCall, renderToolCall35 } from '../src/js/tools-template.js';
import { formatChat as formatPlain } from '../src/js/chat-template.js';

const MODEL = new URL('../models/Qwen3-0.6B-Q8_0.gguf', import.meta.url);
const fixture = JSON.parse(readFileSync(new URL('./fixtures/tools-template-cases.json', import.meta.url), 'utf8'));
const plainFixture = JSON.parse(readFileSync(new URL('./fixtures/tokenizer-cases.json', import.meta.url), 'utf8'));
const skip = existsSync(MODEL) ? false : 'model not downloaded (models/Qwen3-0.6B-Q8_0.gguf)';
const MODEL35 = new URL('../models/Qwen3.5-0.8B-Q8_0.gguf', import.meta.url);
const fixture35 = JSON.parse(readFileSync(new URL('./fixtures/tools-template-cases-qwen35.json', import.meta.url), 'utf8'));
const skip35 = existsSync(MODEL35) ? false : 'model not downloaded (models/Qwen3.5-0.8B-Q8_0.gguf)';

test('tools template matches HF apply_chat_template text', () => {
  for (const c of fixture.cases) {
    const text = formatChat(c.messages, { tools: c.tools, enableThinking: c.enable_thinking });
    assert.equal(text, c.text, c.name);
  }
});

test('tools template ids match HF tokenizer', { skip }, () => {
  const buf = new Uint8Array(8 << 20);
  const fd = openSync(MODEL, 'r');
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  const tok = Tokenizer.fromGGUF(parseGGUFHeader(buf).metadata);
  for (const c of fixture.cases) assert.deepEqual(tok.encode(c.text), c.ids, c.name);
});

test('without tools it agrees with the core chat template', () => {
  for (const c of plainFixture.chats) {
    assert.equal(formatChat(c.messages, { enableThinking: c.enable_thinking }), formatPlain(c.messages, { enableThinking: c.enable_thinking }));
    assert.equal(formatChat(c.messages, { enableThinking: c.enable_thinking }), c.text);
  }
});

test('registry / MCP tools are wrapped like OpenAI function definitions', () => {
  const params = { type: 'object', properties: { a: { type: 'number' } }, required: ['a'] };
  const wrapped = { type: 'function', function: { name: 'f', description: 'd', parameters: params } };
  assert.deepEqual(toolSchema({ name: 'f', description: 'd', parameters: params, call() {} }), wrapped);
  assert.deepEqual(toolSchema({ name: 'f', description: 'd', inputSchema: { $schema: 'x', ...params } }), wrapped);
  assert.deepEqual(toolSchema(wrapped), wrapped);
  assert.equal(toJson({ a: [1, 2.5, 'é'], b: { c: null }, u: undefined }), '{"a": [1, 2.5, "é"], "b": {"c": null}}');
  assert.equal(renderToolCall({ name: 'f', arguments: { a: 1 } }), '<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>');
});

test('Qwen3.5 tools template (XML calls) matches HF apply_chat_template text', () => {
  for (const c of fixture35.cases) {
    const text = formatChat(c.messages, { tools: c.tools, enableThinking: c.enable_thinking, template: 'qwen35' });
    assert.equal(text, c.text, c.name);
  }
  assert.equal(renderToolCall35({ name: 'f', arguments: { s: 'a\nb', n: 1.5, b: false, a: [1, 'x'], o: { k: null } } }),
    '<tool_call>\n<function=f>\n<parameter=s>\na\nb\n</parameter>\n<parameter=n>\n1.5\n</parameter>\n<parameter=b>\nfalse\n</parameter>\n' +
    '<parameter=a>\n[1, "x"]\n</parameter>\n<parameter=o>\n{"k": null}\n</parameter>\n</function>\n</tool_call>');
});

test('Qwen3.5 tools template ids match HF tokenizer', { skip: skip35 }, () => {
  const buf = new Uint8Array(32 << 20);
  const fd = openSync(MODEL35, 'r');
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  const tok = Tokenizer.fromGGUF(parseGGUFHeader(buf).metadata);
  for (const c of fixture35.cases) assert.deepEqual(tok.encode(c.text), c.ids, c.name);
});