// Qwen3 ChatML prompt formatting, following tokenizer.chat_template from the
// GGUF for plain system/user/assistant conversations (no tools).

/**
 * @param {{role: 'system'|'user'|'assistant', content: string, reasoning_content?: string}[]} messages
 * @param {{addGenerationPrompt?: boolean, enableThinking?: boolean}} [opts]
 */
export function formatChat(messages, { addGenerationPrompt = true, enableThinking = true } = {}) {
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

/** Remove a leading <think>…</think> block from generated assistant text. */
export function stripThinking(text) {
  const i = text.indexOf('</think>');
  return i < 0 ? text : text.slice(i + '</think>'.length).replace(/^\s+/, '');
}
