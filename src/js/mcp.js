// Minimal MCP client over the Streamable HTTP transport (spec 2025-06-18, compatible with
// 2025-03-26 servers): JSON-RPC 2.0 POSTs to one endpoint; each response is either
// application/json or a text/event-stream carrying the response (plus any server notifications /
// requests before it). Handles the initialize handshake, Mcp-Session-Id, MCP-Protocol-Version,
// session expiry (404 -> re-initialize once), tools/list pagination and tools/call.
//
// Not covered: stdio servers (a browser cannot spawn processes; run them behind a stdio <-> HTTP
// bridge such as `npx supergateway` or mcp-proxy), the legacy HTTP+SSE transport, OAuth (pass a
// bearer token via `headers` if needed), resources/prompts/sampling. In browsers the server must
// send CORS headers (Access-Control-Allow-Origin, Allow-Headers: content-type, mcp-session-id,
// mcp-protocol-version; Expose-Headers: mcp-session-id).
import { toJson } from './tools-template.js';

export const LATEST_PROTOCOL_VERSION = '2025-06-18';
const SUPPORTED = ['2025-06-18', '2025-03-26', '2024-11-05'];

export class McpError extends Error {
  constructor(message, { code, data, status } = {}) {
    super(message);
    this.name = 'McpError';
    this.code = code;
    this.data = data;
    this.status = status;
  }
}

export class McpClient {
  /**
   * @param {string|URL} url  the server's MCP endpoint, e.g. http://localhost:8765/mcp
   * @param {{headers?: Record<string,string>, fetch?: typeof fetch, clientInfo?: {name: string, version: string},
   *          protocolVersion?: string, onNotification?: (msg: object) => void}} [opts]
   */
  constructor(url, { headers = {}, fetch: f, clientInfo = { name: 'llm.wasm', version: '1.0.0' }, protocolVersion = LATEST_PROTOCOL_VERSION, onNotification } = {}) {
    this.url = String(url);
    this.headers = headers;
    this.fetch = f ?? ((...a) => globalThis.fetch(...a));
    this.clientInfo = clientInfo;
    this.requestedVersion = protocolVersion;
    this.onNotification = onNotification;
    this.sessionId = null;
    this.protocolVersion = null;
    this.serverInfo = null;
    this.capabilities = null;
    this.instructions = null;
    this.nextId = 1;
  }

  /** initialize + notifications/initialized. Returns the initialize result. */
  async connect({ signal } = {}) {
    this.sessionId = null;
    this.protocolVersion = null;
    const r = await this._request('initialize', {
      protocolVersion: this.requestedVersion, capabilities: {}, clientInfo: this.clientInfo,
    }, { signal, retry: false });
    if (!SUPPORTED.includes(r.protocolVersion)) throw new McpError(`unsupported MCP protocol version ${r.protocolVersion}`);
    this.protocolVersion = r.protocolVersion;
    this.serverInfo = r.serverInfo ?? null;
    this.capabilities = r.capabilities ?? {};
    this.instructions = r.instructions ?? null;
    await this._notify('notifications/initialized', undefined, { signal });
    return r;
  }

  /** All tools (follows nextCursor). */
  async listTools({ signal } = {}) {
    const tools = [];
    let cursor;
    for (let page = 0; page < 100; page++) {
      const r = await this._request('tools/list', cursor ? { cursor } : {}, { signal });
      tools.push(...(r.tools ?? []));
      cursor = r.nextCursor;
      if (!cursor) break;
    }
    return tools;
  }

  /** tools/call -> {content, isError, structuredContent?, text} (text: the content rendered as one string). */
  async callTool(name, args = {}, { signal } = {}) {
    const r = await this._request('tools/call', { name, arguments: args }, { signal });
    return { ...r, isError: !!r.isError, text: contentToText(r) };
  }

  async ping({ signal } = {}) { return this._request('ping', undefined, { signal }); }

  /** End the session (DELETE; servers may answer 405, which is fine). */
  async close() {
    if (!this.sessionId) return;
    try { await this.fetch(this.url, { method: 'DELETE', headers: this._headers() }); } catch { /* ignore */ }
    this.sessionId = null;
  }

  /**
   * Map MCP tools to agent registry tools ({name, description, parameters, call}). `prefix` avoids
   * name clashes between servers; a result with isError throws (the agent reports it to the model).
   */
  toRegistry(tools, { prefix = '' } = {}) {
    return tools.map((t) => ({
      name: prefix + t.name,
      description: t.description ?? t.title ?? '',
      parameters: cleanSchema(t.inputSchema),
      mcp: { server: this.serverInfo?.name ?? this.url, name: t.name, annotations: t.annotations },
      call: async (args, { signal } = {}) => {
        const r = await this.callTool(t.name, args, { signal });
        if (r.isError) throw new Error(r.text || 'tool error');
        return r.text;
      },
    }));
  }

  _headers(extra) {
    const h = { ...this.headers, ...extra };
    if (this.sessionId) h['mcp-session-id'] = this.sessionId;
    if (this.protocolVersion) h['mcp-protocol-version'] = this.protocolVersion;
    return h;
  }

  async _post(body, signal) {
    const res = await this.fetch(this.url, {
      method: 'POST',
      headers: this._headers({ 'content-type': 'application/json', accept: 'application/json, text/event-stream' }),
      body: JSON.stringify(body),
      signal,
    });
    const sid = res.headers.get('mcp-session-id');
    if (sid) this.sessionId = sid;
    return res;
  }

  async _notify(method, params, { signal } = {}) {
    const res = await this._post({ jsonrpc: '2.0', method, ...(params ? { params } : {}) }, signal);
    await res.body?.cancel?.();
    if (!res.ok && res.status !== 202) throw new McpError(`${method}: HTTP ${res.status}`, { status: res.status });
  }

  async _request(method, params, { signal, retry = true } = {}) {
    const id = this.nextId++;
    const msg = { jsonrpc: '2.0', id, method, ...(params !== undefined ? { params } : {}) };
    let res;
    const onAbort = () => { this._notify('notifications/cancelled', { requestId: id, reason: 'aborted' }).catch(() => {}); };
    signal?.addEventListener('abort', onAbort, { once: true });
    try {
      res = await this._post(msg, signal);
      if (res.status === 404 && this.sessionId && retry) {
        // session expired: start a new one and retry once
        await res.body?.cancel?.();
        await this.connect({ signal });
        return this._request(method, params, { signal, retry: false });
      }
      if (!res.ok) {
        let detail = '';
        try { detail = (await res.text()).slice(0, 300); } catch { /* ignore */ }
        throw new McpError(`${method}: HTTP ${res.status}${detail ? ` ${detail}` : ''}`, { status: res.status });
      }
      const type = res.headers.get('content-type') ?? '';
      let reply;
      if (type.includes('text/event-stream')) reply = await this._readSse(res, id, signal);
      else {
        const body = await res.json();
        const all = Array.isArray(body) ? body : [body];
        for (const m of all) if (m.id !== id) this._dispatch(m);
        reply = all.find((m) => m.id === id);
      }
      if (!reply) throw new McpError(`${method}: no response from server`);
      if (reply.error) throw new McpError(`${method}: ${reply.error.message} (${reply.error.code})`, reply.error);
      return reply.result;
    } finally {
      signal?.removeEventListener('abort', onAbort);
    }
  }

  async _readSse(res, id, signal) {
    for await (const data of sseData(res.body, signal)) {
      let m;
      try { m = JSON.parse(data); } catch { continue; }
      for (const x of Array.isArray(m) ? m : [m]) {
        if (x.id === id && (x.result !== undefined || x.error !== undefined)) return x;
        this._dispatch(x);
      }
    }
    return null;
  }

  // server -> client messages arriving on a response stream
  _dispatch(m) {
    if (m.method && m.id !== undefined) {
      // a request from the server: answer ping, refuse anything else (no sampling/roots/elicitation)
      const reply = m.method === 'ping' ? { jsonrpc: '2.0', id: m.id, result: {} }
        : { jsonrpc: '2.0', id: m.id, error: { code: -32601, message: `method not supported by client: ${m.method}` } };
      this._post(reply).then((r) => r.body?.cancel?.()).catch(() => {});
    } else if (m.method) this.onNotification?.(m);
  }
}

/** Yields the `data` payload of each server-sent event. */
export async function* sseData(body, signal) {
  const reader = body.getReader(), td = new TextDecoder();
  let buf = '';
  try {
    for (;;) {
      if (signal?.aborted) throw signal.reason ?? new DOMException('aborted', 'AbortError');
      const { value, done } = await reader.read();
      buf += done ? td.decode() : td.decode(value, { stream: true });
      buf = buf.replace(/\r\n?/g, '\n');
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, i);
        buf = buf.slice(i + 2);
        const data = block.split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(l[5] === ' ' ? 6 : 5));
        if (data.length) yield data.join('\n');
      }
      if (done) {
        const data = buf.split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(l[5] === ' ' ? 6 : 5));
        if (data.length) yield data.join('\n');
        return;
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

/** tools/call result -> one string for the model: text parts joined; other parts summarized. */
export function contentToText(result) {
  const parts = [];
  for (const c of result.content ?? []) {
    if (c.type === 'text') parts.push(c.text);
    else if (c.type === 'resource') parts.push(c.resource?.text ?? `[resource ${c.resource?.uri ?? ''}]`);
    else if (c.type === 'resource_link') parts.push(`[link ${c.name ? c.name + ' ' : ''}${c.uri}]`);
    else if (c.type === 'image' || c.type === 'audio') parts.push(`[${c.type} ${c.mimeType ?? ''}, ${Math.round(((c.data?.length ?? 0) * 3) / 4)} bytes]`);
  }
  if (!parts.length && result.structuredContent !== undefined) return toJson(result.structuredContent);
  return parts.join('\n');
}

function cleanSchema(s) {
  if (!s || typeof s !== 'object') return { type: 'object', properties: {} };
  const { $schema, ...rest } = s;
  void $schema;
  return rest;
}

/**
 * Connect to a Streamable HTTP MCP server and return its tools in agent registry form.
 * @returns {Promise<{client: McpClient, tools: object[], serverInfo: object}>}
 */
export async function connectMcp(url, { prefix = '', signal, ...opts } = {}) {
  const client = new McpClient(url, opts);
  await client.connect({ signal });
  const list = await client.listTools({ signal });
  return { client, tools: client.toRegistry(list, { prefix }), serverInfo: client.serverInfo };
}
