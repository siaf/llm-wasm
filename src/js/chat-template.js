// Qwen3 / Qwen3.5 ChatML prompt formatting, following tokenizer.chat_template from the
// GGUF for plain system/user/assistant conversations (no tools; Qwen3 tools: tools-template.js).

/**
 * @param {{role: 'system'|'user'|'assistant'|'tool', content: string, reasoning_content?: string}[]} messages
 * @param {{addGenerationPrompt?: boolean, enableThinking?: boolean, template?: 'qwen3'|'qwen35'}} [opts]
 *   template: 'qwen35' = the Qwen3.5 template (trimmed contents, every assistant turn after the last user
 *   query keeps a <think> block, thinking off unless enableThinking)
 */
export function formatChat(messages, { addGenerationPrompt = true, enableThinking = true, template = 'qwen3' } = {}) {
  if (template === 'qwen35') return formatChat35(messages, { addGenerationPrompt, enableThinking });
  let out = '';
  if (messages.length && messages[0].role === 'system') {
    out += '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n';
  }
  let lastQueryIndex = messages.length - 1;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m.role === 'user' && !(m.content.includes('<tool_response>') && m.content.includes('</tool_response>'))) {
      lastQueryIndex = i;
      break;
    }
  }
  messages.forEach((m, i) => {
    if (m.role === 'user' || (m.role === 'system' && i !== 0)) {
      out += '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n';
    } else if (m.role === 'assistant') {
      let content = m.content;
      let reasoning = '';
      if (m.reasoning_content != null) {
        reasoning = m.reasoning_content;
      } else if (content.includes('</think>')) {
        const parts = content.split('</think>');
        reasoning = lstripNl(rstripNl(parts[0]).split('<think>').at(-1));
        content = lstripNl(parts.at(-1));
      }
      const isLast = i === messages.length - 1;
      if (i > lastQueryIndex && (isLast || reasoning)) {
        out += '<|im_start|>assistant\n<think>\n' + lstripNl(rstripNl(reasoning)) + '\n</think>\n\n' + lstripNl(content);
      } else {
        out += '<|im_start|>assistant\n' + content;
      }
      out += '<|im_end|>\n';
    }
  });
  if (addGenerationPrompt) {
    out += '<|im_start|>assistant\n';
    if (!enableThinking) out += '<think>\n\n</think>\n\n';
  }
  return out;
}

const lstripNl = (s) => s.replace(/^\n+/, '');
const rstripNl = (s) => s.replace(/\n+$/, '');

// Qwen3.5 (GGUF tokenizer.chat_template of the unsloth / Qwen Qwen3.5 files). Content may be a string or
// a list of {type: 'text', text} / image items (an image renders as its vision placeholder tokens).
function formatChat35(messages, { addGenerationPrompt, enableThinking }) {
  const text = (c) => (typeof c === 'string' ? c : Array.isArray(c)
    ? c.map((it) => ('text' in it ? it.text : it.type === 'video' || 'video' in it ? '<|vision_start|><|video_pad|><|vision_end|>'
      : '<|vision_start|><|image_pad|><|vision_end|>')).join('') : '');
  if (!messages.length) throw new Error('No messages provided.');
  let out = '';
  if (messages[0].role === 'system') out += '<|im_start|>system\n' + text(messages[0].content).trim() + '<|im_end|>\n';
  let lastQuery = -1;
  for (let i = messages.length - 1; i >= 0; i--) {
    const c = text(messages[i].content).trim();
    if (messages[i].role === 'user' && !(c.startsWith('<tool_response>') && c.endsWith('</tool_response>'))) { lastQuery = i; break; }
  }
  if (lastQuery < 0) throw new Error('No user query found in messages.');
  messages.forEach((m, i) => {
    let content = text(m.content).trim();
    if (m.role === 'system') {
      if (i !== 0) throw new Error('System message must be at the beginning.');
    } else if (m.role === 'user') {
      out += '<|im_start|>user\n' + content + '<|im_end|>\n';
    } else if (m.role === 'assistant') {
      let reasoning = '';
      if (typeof m.reasoning_content === 'string') reasoning = m.reasoning_content;
      else if (content.includes('</think>')) {
        reasoning = lstripNl(rstripNl(content.split('</think>')[0]).split('<think>').at(-1));
        content = lstripNl(content.split('</think>').at(-1));
      }
      reasoning = reasoning.trim();
      out += i > lastQuery ? '<|im_start|>assistant\n<think>\n' + reasoning + '\n</think>\n\n' + content : '<|im_start|>assistant\n' + content;
      (m.tool_calls ?? []).forEach((tc, k) => {
        const f = tc.function ?? tc;
        out += (k ? '\n' : content.trim() ? '\n\n' : '') + '<tool_call>\n<function=' + f.name + '>\n';
        const args = typeof f.arguments === 'string' ? JSON.parse(f.arguments) : f.arguments ?? {};
        for (const [name, v] of Object.entries(args)) {
          out += '<parameter=' + name + '>\n' + (v !== null && typeof v === 'object' ? toJson(v) : String(v)) + '\n</parameter>\n';
        }
        out += '</function>\n</tool_call>';
      });
      out += '<|im_end|>\n';
    } else if (m.role === 'tool') {
      if (i > 0 && messages[i - 1].role !== 'tool') out += '<|im_start|>user';
      out += '\n<tool_response>\n' + content + '\n</tool_response>';
      if (i === messages.length - 1 || messages[i + 1].role !== 'tool') out += '<|im_end|>\n';
    } else throw new Error('Unexpected message role.');
  });
  if (addGenerationPrompt) out += '<|im_start|>assistant\n' + (enableThinking ? '<think>\n' : '<think>\n\n</think>\n\n');
  return out;
}

/** JSON as the templates' `tojson` filter renders it: `{"a": 1, "b": [1, 2]}` (key order kept, no ASCII escaping). */
export function toJson(v) {
  if (v === null || v === undefined) return 'null';
  if (Array.isArray(v)) return '[' + v.map(toJson).join(', ') + ']';
  if (typeof v === 'object') {
    return '{' + Object.entries(v).filter(([, x]) => x !== undefined).map(([k, x]) => JSON.stringify(k) + ': ' + toJson(x)).join(', ') + '}';
  }
  if (typeof v === 'number' && !Number.isFinite(v)) return 'null';
  return JSON.stringify(v);
}

/** Chat template variant of a model: 'qwen35' for Qwen3.5 GGUFs, else 'qwen3'. */
export const templateFor = (cfg) => (cfg?.arch === 'qwen35' ? 'qwen35' : 'qwen3');

/** Remove a leading <think>…</think> block from generated assistant text. */
export function stripThinking(text) {
  const i = text.indexOf('</think>');
  return i < 0 ? text : text.slice(i + '</think>'.length).replace(/^\s+/, '');
}
