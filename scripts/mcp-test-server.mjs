// Zero-dependency MCP test server (Streamable HTTP transport) with a few canned tools, for e2e
// tests and demos. Sends CORS headers so the browser chat UI can use it.
//
//   node scripts/mcp-test-server.mjs [--port 8765] [--sse] [--page-size 2]
//   -> endpoint http://127.0.0.1:8765/mcp
//
// Tools: get_weather(city, unit?), add(a, b), lookup_order(order_id). With --sse, POST responses
// are sent as text/event-stream (with a log notification before the result).
import { createServer } from 'node:http';
import { randomUUID } from 'node:crypto';
import { pathToFileURL } from 'node:url';

const VERSIONS = ['2025-06-18', '2025-03-26', '2024-11-05'];

const WEATHER = {
  paris: { city: 'Paris', temp_c: 18, condition: 'light rain', humidity: 82 },
  tokyo: { city: 'Tokyo', temp_c: 22, condition: 'sunny', humidity: 55 },
  'new york': { city: 'New York', temp_c: 9, condition: 'windy', humidity: 40 },
  london: { city: 'London', temp_c: 12, condition: 'overcast', humidity: 77 },
  cairo: { city: 'Cairo', temp_c: 31, condition: 'clear', humidity: 20 },
};
const ORDERS = {
  'A-1001': { order_id: 'A-1001', status: 'shipped', carrier: 'UPS', eta: '2026-12-09', items: ['USB-C cable', 'charger'] },
  'A-1002': { order_id: 'A-1002', status: 'processing', eta: '2026-12-12', items: ['mechanical keyboard'] },
  'B-2001': { order_id: 'B-2001', status: 'delivered', delivered: '2026-11-30', items: ['desk lamp'] },
};

export const TOOLS = [
  {
    name: 'get_weather',
    title: 'Weather',
    description: 'Get the current weather for a city.',
    inputSchema: {
      $schema: 'http://json-schema.org/draft-07/schema#',
      type: 'object',
      properties: { city: { type: 'string', description: 'City name' }, unit: { type: 'string', enum: ['celsius', 'fahrenheit'], description: 'Temperature unit (default celsius)' } },
      required: ['city'],
      additionalProperties: false,
    },
    run({ city, unit = 'celsius' }) {
      const w = WEATHER[String(city).trim().toLowerCase()];
      if (!w) return { isError: true, content: [{ type: 'text', text: `No weather data for "${city}". Known cities: Paris, Tokyo, New York, London, Cairo.` }] };
      const temp = unit === 'fahrenheit' ? { temp_f: Math.round((w.temp_c * 9) / 5 + 32) } : { temp_c: w.temp_c };
      const data = { city: w.city, ...temp, condition: w.condition, humidity: w.humidity };
      return { content: [{ type: 'text', text: JSON.stringify(data) }], structuredContent: data };
    },
  },
  {
    name: 'add',
    description: 'Add two numbers and return the sum.',
    inputSchema: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] },
    run: ({ a, b }) => ({ content: [{ type: 'text', text: String(Number(a) + Number(b)) }] }),
  },
  {
    name: 'lookup_order',
    description: 'Look up the status of a customer order by its id (e.g. "A-1001").',
    inputSchema: { type: 'object', properties: { order_id: { type: 'string' } }, required: ['order_id'] },
    run({ order_id: id }) {
      const o = ORDERS[String(id).trim().toUpperCase()];
      if (!o) return { isError: true, content: [{ type: 'text', text: `Order "${id}" not found.` }] };
      return { content: [{ type: 'text', text: JSON.stringify(o) }] };
    },
  },
];

const CORS = {
  'access-control-allow-origin': '*',
  'access-control-allow-methods': 'GET, POST, DELETE, OPTIONS',
  'access-control-allow-headers': 'content-type, accept, authorization, mcp-session-id, mcp-protocol-version, last-event-id',
  'access-control-expose-headers': 'mcp-session-id',
};

/**
 * Start the server. Returns {url, port, close(), sessions, log}. `log` records [method, sessionId] per request.
 * @param {{port?: number, host?: string, sse?: boolean, pageSize?: number}} [o]
 */
export function startMcpTestServer({ port = 0, host = '127.0.0.1', sse = false, pageSize = 2 } = {}) {
  const sessions = new Map(); // id -> {version}
  const log = [];
  const server = createServer(async (req, res) => {
    const u = new URL(req.url, 'http://x');
    if (req.method === 'OPTIONS') { res.writeHead(204, CORS); res.end(); return; }
    if (u.pathname !== '/mcp') { res.writeHead(404, CORS); res.end('not found'); return; }
    const sid = req.headers['mcp-session-id'];
    if (req.method === 'DELETE') {
      res.writeHead(sessions.delete(sid) ? 204 : 404, CORS);
      res.end();
      return;
    }
    if (req.method !== 'POST') { res.writeHead(405, { ...CORS, allow: 'POST, DELETE, OPTIONS' }); res.end(); return; }
    let body = '';
    for await (const chunk of req) body += chunk;
    let msg;
    try { msg = JSON.parse(body); } catch {
      return json(res, 400, { jsonrpc: '2.0', id: null, error: { code: -32700, message: 'parse error' } });
    }
    log.push([msg.method ?? (msg.result !== undefined ? 'result' : 'error'), sid ?? null]);
    if (msg.method === 'initialize') {
      const want = msg.params?.protocolVersion;
      const version = VERSIONS.includes(want) ? want : VERSIONS[0];
      const id = randomUUID();
      sessions.set(id, { version });
      return reply(res, msg.id, {
        protocolVersion: version,
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: 'llm-wasm-test-server', version: '1.0.0' },
        instructions: 'Test server with canned data.',
      }, { 'mcp-session-id': id });
    }
    if (!sid) return json(res, 400, { jsonrpc: '2.0', id: msg.id ?? null, error: { code: -32000, message: 'missing Mcp-Session-Id' } });
    const session = sessions.get(sid);
    if (!session) return json(res, 404, { jsonrpc: '2.0', id: msg.id ?? null, error: { code: -32001, message: 'session not found' } });
    const pv = req.headers['mcp-protocol-version'];
    if (pv && !VERSIONS.includes(pv)) return json(res, 400, { jsonrpc: '2.0', id: msg.id ?? null, error: { code: -32000, message: `unsupported protocol version ${pv}` } });
    if (msg.id === undefined || msg.method === undefined) { res.writeHead(202, CORS); res.end(); return; } // notifications, client responses
    switch (msg.method) {
      case 'ping': return reply(res, msg.id, {});
      case 'tools/list': {
        const start = msg.params?.cursor ? Number(Buffer.from(msg.params.cursor, 'base64url').toString()) : 0;
        if (!Number.isInteger(start) || start < 0) return reply(res, msg.id, null, {}, { code: -32602, message: 'invalid cursor' });
        const page = TOOLS.slice(start, start + pageSize).map(({ run, ...t }) => (void run, t));
        const next = start + pageSize < TOOLS.length ? Buffer.from(String(start + pageSize)).toString('base64url') : undefined;
        return reply(res, msg.id, { tools: page, ...(next ? { nextCursor: next } : {}) });
      }
      case 'tools/call': {
        const tool = TOOLS.find((t) => t.name === msg.params?.name);
        if (!tool) return reply(res, msg.id, null, {}, { code: -32602, message: `unknown tool: ${msg.params?.name}` });
        let result;
        try { result = await tool.run(msg.params.arguments ?? {}); } catch (e) { result = { isError: true, content: [{ type: 'text', text: e.message }] }; }
        return reply(res, msg.id, result);
      }
      default: return reply(res, msg.id, null, {}, { code: -32601, message: `method not found: ${msg.method}` });
    }
  });

  function json(res, status, obj, headers = {}) {
    res.writeHead(status, { ...CORS, 'content-type': 'application/json', ...headers });
    res.end(JSON.stringify(obj));
  }
  function reply(res, id, result, headers = {}, error) {
    const msg = error ? { jsonrpc: '2.0', id, error } : { jsonrpc: '2.0', id, result };
    if (!sse) return json(res, 200, msg, headers);
    res.writeHead(200, { ...CORS, 'content-type': 'text/event-stream', 'cache-control': 'no-cache', ...headers });
    // a server notification first, split over two writes, then the response
    const note = JSON.stringify({ jsonrpc: '2.0', method: 'notifications/message', params: { level: 'info', data: `handling request ${id}` } });
    res.write(`event: message\ndata: ${note.slice(0, 20)}`);
    res.write(`${note.slice(20)}\n\n`);
    res.end(`id: ${id}\nevent: message\ndata: ${JSON.stringify(msg)}\n\n`);
  }

  return new Promise((resolve) => {
    server.listen(port, host, () => {
      const p = server.address().port;
      resolve({ url: `http://${host}:${p}/mcp`, port: p, sessions, log, close: () => new Promise((r) => { server.closeAllConnections?.(); server.close(r); }) });
    });
  });
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
  const s = await startMcpTestServer({ port: Number(arg('--port', 8765)), sse: process.argv.includes('--sse'), pageSize: Number(arg('--page-size', 2)) });
  console.log(`MCP test server: ${s.url}${process.argv.includes('--sse') ? ' (SSE responses)' : ''}`);
}
