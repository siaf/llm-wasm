// Chat templates with tool calling, separate from chat-template.js so the core engine does not load
// them (import lazily):
// - Qwen3: an exact port of tokenizer.chat_template from the Qwen3 GGUFs (tools block in the system
//   prompt, `<tool_call>` JSON calls, role "tool" results).
// - Qwen3.5 (`template: 'qwen35'`): the Qwen3.5 GGUF template's tools header and XML-style calls
//   (`<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`);
//   the conversation itself is rendered by chat-template.js's Qwen3.5 port.
import { toJson, formatChat as formatPlain, formatChat4 } from './chat-template.js';

export { toJson };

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
 * @param {{tools?: object[], addGenerationPrompt?: boolean, enableThinking?: boolean, template?: 'qwen3'|'qwen35'}} [opts]
 *   template 'qwen35': the Qwen3.5 template (XML tool calls; thinking off unless enableThinking === true)
 */
export function formatChat(messages, { tools, addGenerationPrompt = true, enableThinking = true, template = 'qwen3' } = {}) {
  if (template === 'qwen35') return formatChat35(messages, { tools, addGenerationPrompt, enableThinking });
  if (template === 'qwen4') return formatChat4(messages, { tools: tools?.map(toolSchema), addGenerationPrompt, enableThinking: enableThinking === true });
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

// ---- Qwen3.5 ----

const sysText = (c) => (typeof c === 'string' ? c : Array.isArray(c) ? c.map((it) => {
  if (!('text' in it)) throw new Error('System message cannot contain images.');
  return it.text;
}).join('') : '');

/** The Qwen3.5 tools system block (without `<|im_start|>system\n` / `<|im_end|>\n`); `system`: the system message's content. */
export function toolsSystemText35(tools, system) {
  let out = '# Tools\n\nYou have access to the following functions:\n\n<tools>';
  for (const t of tools) out += '\n' + toJson(toolSchema(t));
  out += '\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n' +
    '<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n' +
    '</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n' +
    '- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n' +
    '- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>';
  const s = system != null ? sysText(system).trim() : '';
  if (s) out += '\n\n' + s;
  return out;
}

/** A parameter value as the Qwen3.5 template writes it: strings raw, objects / arrays as JSON, other scalars stringified. */
export const paramText35 = (v) => (v !== null && typeof v === 'object' ? toJson(v) : String(v));

/** `<tool_call>…</tool_call>` exactly as the Qwen3.5 template renders an assistant tool call. */
export function renderToolCall35(call) {
  const fn = call.function ?? call;
  const args = typeof fn.arguments === 'string' ? JSON.parse(fn.arguments || '{}') : fn.arguments ?? {};
  let out = '<tool_call>\n<function=' + fn.name + '>\n';
  for (const [k, v] of Object.entries(args)) out += '<parameter=' + k + '>\n' + paramText35(v) + '\n</parameter>\n';
  return out + '</function>\n</tool_call>';
}

// The template's tools header replaces the system turn; the rest (user / assistant with tool_calls /
// grouped tool responses / generation prompt) is the core Qwen3.5 port. Differences from the Jinja
// template: string `arguments` are parsed as JSON (the template would render no parameters), a null
// value renders as `null` (the HF renderer raises), and a tool message right after the system message
// does not open a user turn (not a valid conversation anyway).
function formatChat35(messages, { tools, addGenerationPrompt, enableThinking }) {
  if (!tools?.length) return formatPlain(messages, { addGenerationPrompt, enableThinking, template: 'qwen35' });
  if (!messages.length) throw new Error('No messages provided.');
  const hasSys = messages[0].role === 'system';
  if (messages.some((m, i) => m.role === 'system' && i > 0)) throw new Error('System message must be at the beginning.');
  return '<|im_start|>system\n' + toolsSystemText35(tools, hasSys ? messages[0].content : null) + '<|im_end|>\n' +
    formatPlain(hasSys ? messages.slice(1) : messages, { addGenerationPrompt, enableThinking, template: 'qwen35' });
}
