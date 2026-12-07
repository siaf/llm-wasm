// Grammar for Qwen3.5's XML-style tool calls, on the byte-level automaton of json-grammar.js.
//
// The body between the <tool_call> and </tool_call> tokens, as the Qwen3.5 template renders it:
//   \n<function=NAME>\n  (<parameter=ARG>\nVALUE\n</parameter>\n)*  </function>\n
// NAME is one of the tools. Parameters come in any order (as llama.cpp's Qwen3-Coder / Qwen3.5
// grammar allows: the models do not always keep the schema order), each at most once; unknown names
// are not allowed and `</function>` only once every required parameter is given. A tool whose schema
// declares no properties (and allows additional ones) takes any `[A-Za-z0-9_.-]+` names.
// VALUE follows the property schema the way the template writes it:
//   - string-only (no enum), or a union that includes string, or no type: free text up to the first
//     `\n</parameter>\n` (multi-line allowed);
//   - enum / const: one of the values as text (strings raw, other values as JSON);
//   - number / integer / boolean / null / object / array (and unions of these): JSON in the template's
//     `tojson` formatting (`{"a": 1, "b": [1, 2]}`), via the JSON grammar.
import { K, DONE, literalBytes, compileSchema, valueState, textNode, textState, adv, nodeId } from './json-grammar.js';
import { paramText35 } from '../tools-template.js';

const enc = new TextEncoder();
const TERM = enc.encode('\n</parameter>\n');
// `\n</parameter>` must be followed by the final `\n` (else a model that writes `</parameter></function>`
// would stay inside the free-text value forever)
const VALUE_TEXT = textNode(TERM, { commitAt: TERM.length - 1 });
const isIdent = (b) => (b >= 0x30 && b <= 0x39) || (b >= 0x41 && b <= 0x5a) || (b >= 0x61 && b <= 0x7a) || b === 0x5f || b === 0x2d || b === 0x2e;

function valueKind(s, root) {
  if (s == null || s === true || typeof s !== 'object') return { text: true };
  if ('const' in s || Array.isArray(s.enum)) {
    const vals = 'const' in s ? [s.const] : s.enum;
    return { node: literalBytes(vals.map((v) => enc.encode(paramText35(v) + '\n</parameter>\n'))) };
  }
  const types = typesOf(s, root);
  if (!types || types.has('string')) return { text: true };
  return { json: compileSchema(s, root) };
}

function typesOf(s, root, depth = 0) {
  if (!s || typeof s !== 'object' || depth > 8) return null;
  if (s.$ref) {
    const m = /^#\/(\$defs|definitions)\/(.+)$/.exec(s.$ref);
    return typesOf(m && root?.[m[1]]?.[decodeURIComponent(m[2])], root, depth + 1);
  }
  if (s.allOf) return typesOf(Object.assign({}, ...s.allOf, { ...s, allOf: undefined }), root, depth + 1);
  const out = new Set();
  if (s.anyOf || s.oneOf) {
    for (const a of s.anyOf ?? s.oneOf) {
      const t = 'const' in a || Array.isArray(a.enum) ? new Set(['enum']) : typesOf(a, root, depth + 1);
      if (!t) return null;
      t.forEach((x) => out.add(x));
    }
    return out.has('enum') ? new Set(['string']) : out; // enum alternatives in a union: keep it free text
  }
  if (s.type) { [].concat(s.type).forEach((t) => out.add(t)); return out; }
  if (s.properties) return new Set(['object']);
  if (s.items) return new Set(['array']);
  return null;
}

/**
 * @param {{name?: string, parameters?: object, inputSchema?: object, function?: {name, parameters}}[]} tools
 * @returns {{start(only?: string): object}}  start: the state right after the <tool_call> token
 */
export function compileXmlToolCallGrammar(tools) {
  if (!tools.length) throw new Error('no tools');
  const names = tools.map((t) => t.name ?? t.function?.name);
  const call = {
    id: nodeId(), kind: 'xcall', names,
    prefix: literalBytes([enc.encode('\n<function=')]),
    nameNode: literalBytes(names.map((n) => enc.encode(n + '>\n'))),
    tools: tools.map((t) => {
      const schema = t.parameters ?? t.inputSchema ?? t.function?.parameters ?? { type: 'object', properties: {} };
      const entries = Object.entries(schema.properties ?? {});
      const req = new Set(schema.required ?? []);
      const params = entries.map(([key, s]) => ({ key, required: req.has(key), ...valueKind(s, schema) }));
      const free = !entries.length && schema.additionalProperties !== false;
      const cands = params.map((p) => enc.encode('<parameter=' + p.key + '>\n'));
      if (free) cands.push(enc.encode('<parameter='));
      cands.push(enc.encode('</function>\n'));
      return { params, free, choice: literalBytes(cands), close: cands.length - 1 };
    }),
    adv: advX, settle,
  };
  call.start = (only) => {
    const o = only == null ? -1 : names.indexOf(only);
    if (only != null && o < 0) throw new Error(`unknown tool ${only}`);
    const x = { k: K.EXT, n: call, up: DONE, p: 1, i: -1, only: o };
    return { k: K.LIT, n: call.prefix, up: x, p: 0, c: call.prefix.all, i: 0 };
  };
  return call;
}

// x: '0'/'1' per parameter (already given); t: tool index
// p: 1 expect name | 2 name chosen (settled) | 4 next parameter or </function> | 3 candidate chosen (settled)
//    7 / 9 free parameter name (none / some bytes yet) | 8 after its `>`
function advX(f, b) {
  const n = f.n;
  switch (f.p) {
    case 1:
      return adv({ k: K.LIT, n: n.nameNode, up: { ...f, p: 2 }, p: 0, c: f.only >= 0 ? [f.only] : n.nameNode.all, i: 0, map: n.nameNode.all }, b);
    case 4: {
      const tool = n.tools[f.t], c = [];
      let missing = false;
      tool.params.forEach((p, j) => {
        if (f.x[j] === '1') return;
        c.push(j);
        if (p.required) missing = true;
      });
      if (tool.free) c.push(tool.close - 1);
      if (!missing) c.push(tool.close);
      return adv({ k: K.LIT, n: tool.choice, up: { ...f, p: 3 }, p: 0, c, i: 0, map: tool.choice.all }, b);
    }
    case 7: case 9:
      if (isIdent(b)) return f.p === 9 ? f : { ...f, p: 9 };
      return f.p === 9 && b === 0x3e ? { ...f, p: 8 } : null;
    case 8:
      return b === 0x0a ? textState(VALUE_TEXT, { ...f, p: 4 }) : null;
  }
  return null;
}

function settle(f) {
  if (f.p === 2) return { ...f, p: 4, t: f.i, i: -1, x: '0'.repeat(f.n.tools[f.i].params.length) };
  if (f.p !== 3) return f;
  const tool = f.n.tools[f.t];
  if (f.i === tool.close) return DONE;
  if (tool.free && f.i === tool.close - 1) return { ...f, p: 7, i: -1 };
  const j = f.i, p = tool.params[j];
  const next = { ...f, p: 4, i: -1, x: f.x.slice(0, j) + '1' + f.x.slice(j + 1) };
  if (p.text) return textState(VALUE_TEXT, next);
  if (p.node) return { k: K.LIT, n: p.node, up: next, p: 0, c: p.node.all, i: 0 };
  return valueState(p.json, { k: K.LIT, n: TERM_NODE, up: next, p: 0, c: TERM_NODE.all, i: 0 });
}

const TERM_NODE = literalBytes([TERM]);
