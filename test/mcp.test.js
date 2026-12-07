// MCP client <-> scripts/mcp-test-server.mjs over real HTTP (JSON and SSE response modes).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, openSync, readSync, closeSync } from 'node:fs';
import { McpClient, McpError, connectMcp, contentToText, sseData } from '../src/js/mcp.js';
import { startMcpTestServer } from '../scripts/mcp-test-server.mjs';
import { runAgentToEnd } from '../src/js/agent.js';

for (const sse of [false, true]) {
  test(`client against the test server (${sse ? 'SSE' : 'JSON'} responses)`, async () => {
    const server = await startMcpTestServer({ sse, pageSize: 2 });
    const notes = [];
    try {
      const client = new McpClient(server.url, { onNotification: (m) => notes.push(m.method) });
      const init = await client.connect();
      assert.equal(init.protocolVersion, '2025-06-18');
      assert.equal(client.serverInfo.name, 'llm-wasm-test-server');
      assert.ok(client.sessionId && server.sessions.has(client.sessionId));
      const tools = await client.listTools();
      assert.deepEqual(tools.map((t) => t.name), ['get_weather', 'add', 'lookup_order']);
      assert.equal(server.log.filter(([m]) => m === 'tools/list').length, 2, 'two pages');
      assert.ok(server.log.some(([m]) => m === 'notifications/initialized'));

      const sum = await client.callTool('add', { a: 2, b: 40 });
      assert.deepEqual([sum.isError, sum.text], [false, '42']);
      const w = await client.callTool('get_weather', { city: 'tokyo', unit: 'fahrenheit' });
      assert.deepEqual(JSON.parse(w.text), { city: 'Tokyo', temp_f: 72, condition: 'sunny', humidity: 55 });
      assert.deepEqual(w.structuredContent.temp_f, 72);
      const miss = await client.callTool('lookup_order', { order_id: 'Z-9' });
      assert.equal(miss.isError, true);
      await assert.rejects(client.callTool('nope', {}), (e) => e instanceof McpError && e.code === -32602);

      // registry mapping: $schema dropped, isError -> throw
      const reg = client.toRegistry(tools, { prefix: 'shop_' });
      assert.equal(reg[2].name, 'shop_lookup_order');
      assert.equal(reg[0].parameters.$schema, undefined);
      assert.equal(reg[0].parameters.required[0], 'city');
      assert.equal(await reg[2].call({ order_id: 'a-1001' }), JSON.stringify({ order_id: 'A-1001', status: 'shipped', carrier: 'UPS', eta: '2026-12-09', items: ['USB-C cable', 'charger'] }));
      await assert.rejects(reg[2].call({ order_id: 'nope' }), /not found/);
      if (sse) assert.ok(notes.includes('notifications/message'), 'notifications delivered from the event stream');

      // session expiry -> transparent re-initialize
      const old = client.sessionId;
      server.sessions.clear();
      assert.equal((await client.callTool('add', { a: 1, b: 1 })).text, '2');
      assert.notEqual(client.sessionId, old);
      // DELETE ends the session
      const sid = client.sessionId;
      await client.close();
      assert.ok(!server.sessions.has(sid));
    } finally {
      await server.close();
    }
  });
}

test('connectMcp helper, abort, HTTP errors', async () => {
  const server = await startMcpTestServer();
  try {
    const { client, tools, serverInfo } = await connectMcp(server.url);
    assert.equal(serverInfo.version, '1.0.0');
    assert.equal(tools.length, 3);
    const ac = new AbortController();
    ac.abort();
    await assert.rejects(client.callTool('add', { a: 1, b: 2 }, { signal: ac.signal }), /abort/i);
    await client.close();
    await assert.rejects(new McpClient(server.url.replace('/mcp', '/nope')).connect(), (e) => e instanceof McpError && e.status === 404);
  } finally {
    await server.close();
  }
});

test('SSE parsing and content rendering', async () => {
  const chunks = ['data: {"a"', ':1}\r\n\r\nevent: x\ndata: line1\ndata: line2\n\n: comment\n\nda', 'ta:{"b":2}'];
  const body = new ReadableStream({ start(c) { for (const s of chunks) c.enqueue(new TextEncoder().encode(s)); c.close(); } });
  const got = [];
  for await (const d of sseData(body)) got.push(d);
  assert.deepEqual(got, ['{"a":1}', 'line1\nline2', '{"b":2}']);
  assert.equal(contentToText({ content: [{ type: 'text', text: 'a' }, { type: 'image', data: 'AAAA', mimeType: 'image/png' }, { type: 'resource', resource: { uri: 'x://y', text: 'res' } }, { type: 'resource_link', uri: 'x://z', name: 'z' }] }),
    'a\n[image image/png, 3 bytes]\nres\n[link z x://z]');
  assert.equal(contentToText({ content: [], structuredContent: { a: 1 } }), '{"a": 1}');
});

// the agent loop calling an MCP tool, with a scripted mock engine (no inference)
const MODEL = new URL('../models/Qwen3-0.6B-Q8_0.gguf', import.meta.url);
test('agent loop calls an MCP tool and feeds the result back', { skip: existsSync(MODEL) ? false : 'model not downloaded' }, async () => {
  const { parseGGUFHeader } = await import('../src/js/gguf.js');
  const { Tokenizer } = await import('../src/js/tokenizer.js');
  const buf = new Uint8Array(8 << 20);
  const fd = openSync(MODEL, 'r');
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  const tok = Tokenizer.fromGGUF(parseGGUFHeader(buf).metadata);
  const script = ['<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>', 'It is 18 °C with light rain in Paris.'];
  const prompts = [];
  const engine = {
    tokenizer: tok,
    async *generate(prompt, { logitsProcessor } = {}) {
      prompts.push(tok.decode(prompt));
      const ids = tok.encode(script[prompts.length - 1]), dec = tok.createDecoder(), gen = [];
      for (const id of ids) {
        logitsProcessor?.(new Float32Array(tok.vocabSize), gen);
        gen.push(id);
        yield { type: 'token', id, text: dec.push(id) };
      }
      yield { type: 'done', stats: { promptTokens: prompt.length, cachedTokens: 0, genTokens: ids.length, stopReason: 'eos' } };
    },
  };
  const server = await startMcpTestServer({ sse: true });
  try {
    const { client, tools } = await connectMcp(server.url);
    const r = await runAgentToEnd(engine, 'Weather in Paris?', { tools });
    assert.equal(r.stopReason, 'answer');
    const res = r.events.find((e) => e.type === 'tool_result');
    assert.equal(res.ok, true);
    assert.deepEqual(JSON.parse(res.output), { city: 'Paris', temp_c: 18, condition: 'light rain', humidity: 82 });
    assert.ok(prompts[0].includes('{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object"'));
    assert.ok(prompts[1].endsWith(`<tool_response>\n${res.output}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`));
    await client.close();
  } finally {
    await server.close();
  }
});
