// Qwen3 chat template with tool calling: an exact port of tokenizer.chat_template from the
// Qwen3 GGUFs (tools block in the system prompt, assistant tool_calls, role "tool" results).
// Separate from chat-template.js so the core engine does not load it; import it lazily.

/** JSON as the template's `tojson` filter renders it: `{"a": 1, "b": [1, 2]}` (key order kept, no ASCII escaping). */
export function toJson(v) {
  if (v === null || v === undefined) return 'null';
  if (Array.isArray(v)) return '[' + v.map(toJson).join(', ') + ']';
  if (typeof v === 'object') {
    return '{' + Object.entries(v).filter(([, x]) => x !== undefined).map(([k, x]) => JSON.stringify(k) + ': ' + toJson(x)).join(', ') + '}';
  }
  if (typeof v === 'number' && !Number.isFinite(v)) return 'null';
  return JSON.stringify(v);
}

/**
 * Tool definition as rendered inside <tools>: {type: 'function', function: {name, description, parameters}}.
 * Accepts registry tools ({name, description, parameters}), MCP tools ({name, description, inputSchema})
 * or already-wrapped OpenAI-style definitions.
 */
export function toolSchema(tool) {
  if (tool.type === 'function' && tool.function) return { type: 'function', function: tool.function };
  const fn = { name: tool.name };
  if (tool.description != null) fn.description = tool.description;
  let params = tool.parameters ?? tool.inputSchema ?? { type: 'object', properties: {} };
  if (params.$schema) {
    params = { ...params };
    delete params.$schema;
  }
  fn.parameters = params;
  return { type: 'function', function: fn };
}

const lstripNl = (s) => s.replace(/^\n+/, '');
const rstripNl = (s) => s.replace(/\n+$/, '');
const isToolResponse = (s) => s.includes('<tool_response>') && s.includes('</tool_response>');

/** The system block for a tool list (without the `<|im_start|>system\n` prefix and `<|im_end|>\n` suffix). */
export function toolsSystemText(tools, system) {
  let out = system != null ? system + '\n\n' : '';
  out += '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>';
  for (const t of tools) out += '\n' + toJson(toolSchema(t));
  out += '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>';
  return out;
}

/** `<tool_call>…</tool_call>` exactly as the template renders an assistant tool call. */
export function renderToolCall(call) {
  const fn = call.function ?? call;
  const args = typeof fn.arguments === 'string' ? fn.arguments : toJson(fn.arguments ?? {});
  return '<tool_call>\n{"name": "' + fn.name + '", "arguments": ' + args + '}\n</tool_call>';
}

/**
 * @param {{role: 'system'|'user'|'assistant'|'tool', content: string, reasoning_content?: string,
 *   tool_calls?: ({name, arguments}|{type: 'function', function: {name, arguments}})[]}[]} messages
 * @param {{tools?: object[], addGenerationPrompt?: boolean, enableThinking?: boolean}} [opts]
 */
export function formatChat(messages, { tools, addGenerationPrompt = true, enableThinking = true } = {}) {
  let out = '';
  const sys = messages.length && messages[0].role === 'system' ? messages[0].content : null;
  if (tools?.length) out += '<|im_start|>system\n' + toolsSystemText(tools, sys) + '<|im_end|>\n';
  else if (sys != null) out += '<|im_start|>system\n' + sys + '<|im_end|>\n';

  let lastQueryIndex = messages.length - 1;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m.role === 'user' && !isToolResponse(m.content)) { lastQueryIndex = i; break; }
  }
  messages.forEach((m, i) => {
    const content0 = m.content ?? '';
    if (m.role === 'user' || (m.role === 'system' && i !== 0)) {
      out += '<|im_start|>' + m.role + '\n' + content0 + '<|im_end|>\n';
    } else if (m.role === 'assistant') {
      let content = content0, reasoning = '';
      if (m.reasoning_content != null) reasoning = m.reasoning_content;
      else if (content.includes('</think>')) {
        const parts = content.split('</think>');
        content = lstripNl(parts.at(-1));
        reasoning = lstripNl(rstripNl(parts[0]).split('<think>').at(-1));
      }
      const isLast = i === messages.length - 1;
      if (i > lastQueryIndex && (isLast || reasoning)) {
        out += '<|im_start|>assistant\n<think>\n' + lstripNl(rstripNl(reasoning)) + '\n</think>\n\n' + lstripNl(content);
      } else {
        out += '<|im_start|>assistant\n' + content;
      }
      (m.tool_calls ?? []).forEach((c, j) => {
        if ((j === 0 && content) || j > 0) out += '\n';
        out += renderToolCall(c);
      });
      out += '<|im_end|>\n';
    } else if (m.role === 'tool') {
      if (i === 0 || messages[i - 1].role !== 'tool') out += '<|im_start|>user';
      out += '\n<tool_response>\n' + content0 + '\n</tool_response>';
      if (i === messages.length - 1 || messages[i + 1].role !== 'tool') out += '<|im_end|>\n';
    }
  });
  if (addGenerationPrompt) {
    out += '<|im_start|>assistant\n';
    if (!enableThinking) out += '<think>\n\n</think>\n\n';
  }
  return out;
}
