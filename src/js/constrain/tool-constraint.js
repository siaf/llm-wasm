// Schema-constrained tool calls as an engine logitsProcessor.
//
// Outside a call the model generates freely. When it emits the `<tool_call>` token, the call grammar
// takes over — JSON `{"name": <tool name>, "arguments": <that tool's schema>}` (Qwen3) or the XML
// `<function=…><parameter=…>` form (Qwen3.5, `format: 'xml'`, xml-tool-grammar.js): every step
// only tokens whose bytes keep the grammar valid are allowed (special tokens never), and once the
// JSON is complete only `</tool_call>` is. Afterwards the model is free again (another call or
// `<|im_end|>`). `toolChoice` can forbid calls ('none') or force one at the first generated token
// ('required' / a tool name; meant for thinking-off prompts).
import { compileToolCallGrammar, advBytes, K } from './json-grammar.js';
import { createMasker, applyMask, maskBits } from './token-mask.js';
import { compileXmlToolCallGrammar } from './xml-tool-grammar.js';

const now = () => performance.now();
const cache = new WeakMap(); // tokenizer -> masker (trie + per-state masks shared across calls)

/** Build the vocabulary trie ahead of time (~0.2–0.4 s for Qwen3's 151k tokens) so the first constrained call doesn't pay for it. */
export function prepareConstraint(tokenizer) {
  let masker = cache.get(tokenizer);
  if (!masker) { masker = createMasker(tokenizer); cache.set(tokenizer, masker); }
  return { trieMs: masker.trie.buildMs, tokens: masker.trie.tokens, nodes: masker.trie.nodes };
}

/**
 * @param {object} o
 * @param {import('../tokenizer.js').Tokenizer} o.tokenizer
 * @param {{name: string, parameters?: object}[]} o.tools
 * @param {'auto'|'required'|'none'|{name: string}} [o.toolChoice='auto']
 * @param {'json'|'xml'} [o.format='json']  call body: Qwen3 JSON or Qwen3.5 XML
 * @returns {{process(logits: Float32Array, generated: number[]): void, mask(generated: number[]): object|null,
 *   forced(generated: number[]): number, bits(generated: number[], V: number): Uint32Array|null, stats: object, readonly inCall: boolean}}
 *   The object is also the engine's `generate({ constraint })` protocol (engine.js): `forced` = the only allowed token
 *   (-1 if more or none are), `bits` = the allowed tokens as a bitset (null: unconstrained) for a masked argmax on the
 *   device, `process` = the JS path (mask the logits in place). All advance the grammar over `generated` idempotently.
 */
export function createToolCallConstraint({ tokenizer, tools, toolChoice = 'auto', format = 'json' }) {
  const OPEN = tokenizer.tokenToId('<tool_call>'), CLOSE = tokenizer.tokenToId('</tool_call>');
  if (OPEN == null || CLOSE == null) throw new Error('tokenizer has no <tool_call> / </tool_call> tokens');
  prepareConstraint(tokenizer);
  const masker = cache.get(tokenizer);
  const grammar = !tools.length ? null : format === 'xml' ? compileXmlToolCallGrammar(tools) : compileToolCallGrammar(tools);
  const only = toolChoice && typeof toolChoice === 'object' ? toolChoice.name : null;
  const forceFirst = toolChoice === 'required' || only != null;
  const stats = { steps: 0, constrainedSteps: 0, ms: 0, maxMs: 0, calls: 0, errors: 0, textTags: 0, masksBuilt: 0, cacheHits: 0, trieMs: masker.trie.buildMs };
  let state = null, seen = 0, tail = '';
  const TAG = '<tool_call>';
  const onlyOpen = { allow: Int32Array.of(OPEN), size: 1 }, onlyClose = { allow: Int32Array.of(CLOSE), size: 1 };
  const noOpen = { deny: Int32Array.of(OPEN), size: tokenizer.vocabSize - 1, vocabSize: Infinity };

  let memoN = -1, memo = null; // the mask for the current generated.length
  function mask(generated) {
    if (memoN === generated.length) return memo;
    const t0 = now();
    const h0 = masker.stats.hits, b0 = masker.stats.masks;
    for (; seen < generated.length; seen++) {
      const id = generated[seen];
      if (state) {
        if (id === CLOSE) { state = null; stats.calls++; continue; }
        state = advBytes(state, tokenizer.tokenBytes(id));
        if (!state) { stats.errors++; state = null; } // only possible if the mask was bypassed
      } else if (id === OPEN && grammar) { state = grammar.start(only); tail = ''; }
      else if (grammar && toolChoice !== 'none') {
        // the model may also spell the tag as plain text (`<`, `tool`, `_call`, `>`): the parser
        // accepts that, so constrain the body as well (from the bytes after the tag on)
        if (tokenizer.isSpecial(id)) { tail = ''; continue; }
        tail += String.fromCharCode.apply(null, tokenizer.tokenBytes(id));
        const i = tail.indexOf(TAG);
        if (i < 0) { tail = tail.slice(-(TAG.length - 1)); continue; }
        const rest = tail.slice(i + TAG.length);
        tail = '';
        const s = advBytes(grammar.start(only), Uint8Array.from(rest, (ch) => ch.charCodeAt(0)));
        if (s) { state = s; stats.textTags++; } else stats.errors++; // e.g. `<tool_call> {`: left to the tolerant parser
      }
    }
    stats.steps++;
    let m = null;
    if (state) {
      stats.constrainedSteps++;
      m = state.k === K.DONE ? onlyClose : masker.maskFor(state);
    } else if (!grammar || toolChoice === 'none') m = noOpen;
    else if (forceFirst && generated.length === 0) m = onlyOpen;
    stats.cacheHits += masker.stats.hits - h0;
    stats.masksBuilt += masker.stats.masks - b0;
    const dt = now() - t0;
    stats.ms += dt;
    if (dt > stats.maxMs) stats.maxMs = dt;
    memoN = generated.length;
    memo = m;
    return m;
  }
  function process(logits, generated) {
    const m = mask(generated);
    if (!m) return;
    const t0 = now();
    applyMask(logits, m);
    stats.ms += now() - t0;
  }
  const forced = (generated) => { const m = mask(generated); return m?.allow?.length === 1 ? m.allow[0] : -1; };
  const bits = (generated, V) => { const m = mask(generated); if (!m) return null; const t0 = now(); const w = maskBits(m, V); stats.ms += now() - t0; return w; };
  return { process, mask, forced, bits, stats, get inCall() { return state != null; } };
}
