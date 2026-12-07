// Streaming parser for tool calls in generated text: Qwen3 / Hermes-style JSON
// `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>` and Qwen3.5's XML style
// `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`
// (the body decides; XML values are typed by the tool's JSON schema when the tools are given). Text outside the tags is passed through as it streams (a partial tag at the
// end of a chunk is held back until it can be decided); the JSON body is parsed tolerantly when the
// call closes (or when the stream ends inside a call).

const OPEN = '<tool_call>', CLOSE = '</tool_call>';

// length of the longest suffix of s that is a proper prefix of tag
function partialTagSuffix(s, tag) {
  for (let n = Math.min(tag.length - 1, s.length); n > 0; n--) if (tag.startsWith(s.slice(-n))) return n;
  return 0;
}

/**
 * @param {{tools?: {name: string, parameters?: object, inputSchema?: object}[]}} [opts]  schemas for typing XML parameter values
 * @param {{tools?: {name: string, parameters?: object, inputSchema?: object}[]}} [opts]  schemas for typing XML parameter values
 * @returns {{push(text: string): object[], end(): object[], readonly inCall: boolean, readonly calls: number}}
 * Events: {type:'text', text} | {type:'call_start', index} | {type:'call_delta', index, text} |
 *         {type:'call', index, name, arguments, raw, error?}  (error set when the body is not a valid call)
 */
export function createToolCallParser({ tools } = {}) {
  let buf = '', inCall = false, body = '', index = -1;
  const finish = (out, closed) => {
    const parsed = parseToolCallBody(body, tools);
    out.push({ type: 'call', index, raw: body, ...parsed, ...(closed ? {} : { error: parsed.error ?? 'unterminated <tool_call>' }) });
    inCall = false;
    body = '';
  };
  return {
    get inCall() { return inCall; },
    get calls() { return index + 1; },
    push(text) {
      const out = [];
      buf += text;
      for (;;) {
        const tag = inCall ? CLOSE : OPEN;
        const i = buf.indexOf(tag);
        if (i < 0) {
          const keep = partialTagSuffix(buf, tag);
          const emit = buf.slice(0, buf.length - keep);
          buf = buf.slice(buf.length - keep);
          if (emit) {
            if (inCall) { body += emit; out.push({ type: 'call_delta', index, text: emit }); }
            else out.push({ type: 'text', text: emit });
          }
          return out;
        }
        const before = buf.slice(0, i);
        buf = buf.slice(i + tag.length);
        if (inCall) {
          if (before) { body += before; out.push({ type: 'call_delta', index, text: before }); }
          finish(out, true);
        } else {
          if (before) out.push({ type: 'text', text: before });
          inCall = true;
          index++;
          out.push({ type: 'call_start', index });
        }
      }
    },
    end() {
      const out = [];
      if (inCall) {
        body += buf;
        finish(out, false);
      } else if (buf) out.push({ type: 'text', text: buf });
      buf = '';
      return out;
    },
  };
}

/** Parse a tool-call body of either format (XML when it has a `<function=` tag, else JSON). */
export function parseToolCallBody(raw, tools) {
  return /<function=/.test(raw) ? parseXmlToolCall(raw, tools) : parseToolCall(raw);
}

/**
 * Parse a Qwen3.5 XML tool-call body (`\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n...</function>\n`)
 * into {name, arguments} or {error}. One newline on each side of a value is the template's framing.
 * Values whose schema allows only strings stay raw text; others are parsed as JSON (`true`, `3`,
 * `[1, 2]`; Python `True` / `None` count as repaired) when that yields an allowed type, else they stay
 * text (the agent's schema check then reports them). Without a schema, JSON-looking values are parsed.
 * @param {string} raw
 * @param {{name: string, parameters?: object, inputSchema?: object, function?: object}[]} [tools]
 */
export function parseXmlToolCall(raw, tools) {
  const fm = /<function=([^>\n]*)>/.exec(raw);
  if (!fm || !fm[1].trim()) return { error: 'tool call has no <function=NAME>' };
  const name = fm[1].trim();
  const tool = tools?.find((t) => (t.name ?? t.function?.name) === name);
  const schema = tool && (tool.parameters ?? tool.inputSchema ?? tool.function?.parameters);
  const s = raw.slice(fm.index + fm[0].length);
  const args = {};
  let repaired = false, pos = 0;
  const re = /\s*<parameter=([^>\n]*)>/y;
  for (;;) {
    re.lastIndex = pos;
    const m = re.exec(s);
    if (!m) break;
    const from = m.index + m[0].length;
    // a value ends at the first `\n</parameter>\n` (as the grammar and llama.cpp read it), else at a
    // bare `</parameter>`, else (cut off) at the next tag
    let end = s.indexOf('\n</parameter>\n', from), next, trim = false;
    if (end >= 0) next = end + 14;
    else if ((end = s.indexOf('</parameter>', from)) >= 0) { next = end + 12; trim = true; } else {
      const t = /<parameter=|<\/function>/.exec(s.slice(from));
      end = t ? from + t.index : s.length;
      next = end;
      trim = true;
    }
    let text = s.slice(from, end).replace(/^\n/, '');
    if (trim) text = text.replace(/\n$/, '');
    const v = typeValue(text, schema?.properties?.[m[1].trim()], schema);
    if (v.repaired) repaired = true;
    args[m[1].trim()] = v.value;
    pos = next;
  }
  return repaired ? { name, arguments: args, repaired: true } : { name, arguments: args };
}

/** The JSON types a property schema allows (integer counts as number); null = unknown / any. */
function schemaTypes(s, root, depth = 0) {
  if (!s || typeof s !== 'object' || depth > 8) return null;
  if (s.$ref) {
    const m = /^#\/(\$defs|definitions)\/(.+)$/.exec(s.$ref);
    return schemaTypes(m && root?.[m[1]]?.[decodeURIComponent(m[2])], root, depth + 1);
  }
  const types = new Set();
  const add = (t) => types.add(t === 'integer' ? 'number' : t);
  const valueType = (v) => (v === null ? 'null' : Array.isArray(v) ? 'array' : typeof v);
  if ('const' in s) add(valueType(s.const));
  else if (Array.isArray(s.enum)) s.enum.forEach((v) => add(valueType(v)));
  else if (s.anyOf || s.oneOf) {
    for (const a of s.anyOf ?? s.oneOf) {
      const t = schemaTypes(a, root, depth + 1);
      if (!t) return null;
      t.forEach(add);
    }
  } else if (s.type) [].concat(s.type).forEach(add);
  else if (s.properties) add('object');
  else if (s.items) add('array');
  else return null;
  return types;
}

function typeValue(text, propSchema, root) {
  const types = schemaTypes(propSchema, root);
  if (types && types.size === 1 && types.has('string')) return { value: text };
  const t = text.trim();
  let v, repaired = false;
  try { v = JSON.parse(t); } catch {
    if (!/^(True|False|None)$|^[[{]/.test(t)) return { value: text };
    try { v = JSON.parse(repairJson(t)); repaired = true; } catch { return { value: text }; }
  }
  const vt = v === null ? 'null' : Array.isArray(v) ? 'array' : typeof v;
  if (types ? types.has(vt) : vt !== 'string') return { value: v, repaired };
  return { value: text };
}

/**
 * Parse a JSON tool-call body into {name, arguments} or {error}. Tolerates code fences, trailing commas,
 * Python literals (True/False/None), unbalanced closing brackets / an unterminated string, the
 * arguments given as a JSON string, and `parameters` / `function: {...}` variants.
 */
export function parseToolCall(raw) {
  let s = raw.trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  let v, repaired = false;
  try { v = JSON.parse(s); } catch (e) {
    try { v = JSON.parse(repairJson(s)); repaired = true; } catch { return { error: `invalid JSON: ${e.message}` }; }
  }
  if (v && typeof v === 'object' && !Array.isArray(v) && v.function && typeof v.function === 'object') v = v.function;
  if (!v || typeof v !== 'object' || Array.isArray(v)) return { error: 'tool call is not a JSON object' };
  if (typeof v.name !== 'string' || !v.name) return { error: 'tool call has no "name"' };
  let args = v.arguments ?? v.parameters ?? {};
  if (typeof args === 'string') {
    try { args = args.trim() ? JSON.parse(args) : {}; } catch { return { name: v.name, error: 'arguments is not valid JSON' }; }
  }
  if (!args || typeof args !== 'object' || Array.isArray(args)) return { name: v.name, error: 'arguments is not a JSON object' };
  return repaired ? { name: v.name, arguments: args, repaired: true } : { name: v.name, arguments: args };
}

/** Best-effort JSON repair (see parseToolCall). */
export function repairJson(s) {
  let out = '', inStr = false, esc = false;
  const stack = [];
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (inStr) {
      out += c;
      if (esc) esc = false;
      else if (c === '\\') esc = true;
      else if (c === '"') inStr = false;
      continue;
    }
    if (c === '"') { inStr = true; out += c; continue; }
    if (c === '{' || c === '[') { stack.push(c === '{' ? '}' : ']'); out += c; continue; }
    if (c === '}' || c === ']') {
      out = out.replace(/,\s*$/, '');
      if (stack.length && stack.at(-1) === c) stack.pop();
      else if (!stack.length) continue; // stray closer
      out += c;
      continue;
    }
    const word = /^(True|False|None)\b/.exec(s.slice(i, i + 5));
    if (word && !/[\w$]/.test(s[i - 1] ?? '')) {
      out += word[1] === 'True' ? 'true' : word[1] === 'False' ? 'false' : 'null';
      i += word[1].length - 1;
      continue;
    }
    out += c;
  }
  if (inStr) out += esc ? '\\"' : '"';
  out = out.replace(/,\s*$/, '');
  while (stack.length) out += stack.pop();
  return out;
}
