// Streaming parser for Qwen3 / Hermes-style tool calls: `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`
// in generated text. Text outside the tags is passed through as it streams (a partial tag at the
// end of a chunk is held back until it can be decided); the JSON body is parsed tolerantly when the
// call closes (or when the stream ends inside a call).

const OPEN = '<tool_call>', CLOSE = '</tool_call>';

// length of the longest suffix of s that is a proper prefix of tag
function partialTagSuffix(s, tag) {
  for (let n = Math.min(tag.length - 1, s.length); n > 0; n--) if (tag.startsWith(s.slice(-n))) return n;
  return 0;
}

/**
 * @returns {{push(text: string): object[], end(): object[], readonly inCall: boolean, readonly calls: number}}
 * Events: {type:'text', text} | {type:'call_start', index} | {type:'call_delta', index, text} |
 *         {type:'call', index, name, arguments, raw, error?}  (error set when the body is not a valid call)
 */
export function createToolCallParser() {
  let buf = '', inCall = false, body = '', index = -1;
  const finish = (out, closed) => {
    const parsed = parseToolCall(body);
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

/**
 * Parse a tool-call body into {name, arguments} or {error}. Tolerates code fences, trailing commas,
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
