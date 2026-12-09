// In-page engine host for the browser-agent benchmark (scripts/agent-server.mjs drives this page with Playwright).
// The whole step runs in the page, as an embedding browser would run it (web/agent-chat.js). Node only forwards
// OpenAI-style requests and responses.
//
//   window.load({ backend, ctx, gpu, ... })   the model / projector come from the #file / #mmproj inputs
//   window.chat(body)                         OpenAI /v1/chat/completions body (tools, tool_choice, images as data: URLs)
import { createEngine } from '../src/js/engine.js';
import { templateFor } from '../src/js/chat-template.js';
import { prepareConstraint } from '../src/js/constrain/tool-constraint.js';
import { createAgentChat } from './agent-chat.js';

const now = () => performance.now();
let engine = null, template = 'qwen3', chat = null;

window.load = async (opts = {}) => {
  const files = [...document.getElementById('file').files];
  const mm = document.getElementById('mmproj').files[0];
  const t0 = now();
  engine = await createEngine({ model: files.length > 1 ? files : files[0], ...(mm ? { mmproj: mm } : {}), ...opts });
  template = templateFor(engine.info.config);
  chat = createAgentChat(engine);
  const tc = now();
  const trie = prepareConstraint(engine.tokenizer);
  const { config, features, ...info } = engine.info;
  return { ...info, arch: config.arch, template, loadMs: tc - t0, trieMs: now() - tc, trieTokens: trie.tokens, vision: !!engine.info.vision };
};
window.unload = async () => { await engine?.dispose(); engine = null; chat = null; };
window.reset = () => engine?.reset();

window.chat = (body) => { if (!chat) throw new Error('no model loaded'); return chat(body); };
window.ready = true;
