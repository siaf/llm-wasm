// JSON-schema grammar as a byte-level pushdown automaton, for constrained decoding.
//
// The schema is compiled into nodes; a parse state is an immutable linked stack of small frames
// ({k: kind, n: node, p: phase, ..., up}); adv(frame, byte) returns the next state or null.
// Output is held to the canonical formatting the Qwen3 template uses for tool calls
// (`{"a": 1, "b": [1, 2]}`: ", " and ": " separators, no other whitespace), object properties in
// schema order (optional ones may be skipped, unknown ones are not allowed).
//
// Supported: type (string|number|integer|boolean|null|object|array, or a list of them), enum,
// const, properties/required, items/minItems/maxItems, anyOf/oneOf (the first alternative that
// accepts the first byte wins), allOf (shallow merge), $ref to #/$defs|definitions, and free-form
// JSON for {} / true / objects without properties. Ignored: string formats/patterns/lengths,
// numeric ranges.
import { toJson } from '../tools-template.js';

const enc = new TextEncoder();
export const K = { DONE: 0, LIT: 1, STR: 2, NUM: 3, OBJ: 4, AOBJ: 5, ARR: 6, VAL: 7, CALL: 8, TEXT: 9, EXT: 10 };
const Q = 0x22, BS = 0x5c, COMMA = 0x2c, COLON = 0x3a, SP = 0x20, LB = 0x7b, RB = 0x7d, LS = 0x5b, RS = 0x5d;
const isDigit = (b) => b >= 0x30 && b <= 0x39;
const isHex = (b) => isDigit(b) || (b >= 0x61 && b <= 0x66) || (b >= 0x41 && b <= 0x46);

let nextId = 1;
const mk = (kind, extra) => ({ id: nextId++, kind, ...extra });
/** A fresh node id (for grammar extensions whose nodes share state keys with these). */
export const nodeId = () => nextId++;
/** A literal node: one of the given byte strings. */
export const literalBytes = (list) => mk('literal', { cands: list, all: list.map((_, i) => i) });
const literal = (values) => literalBytes(values.map((v) => enc.encode(toJson(v))));

export const ANY = mk('any');
const ANY_STR = mk('string');
const ANY_NUM = mk('number', { integer: false });
const ANY_LIT = literal([true, false, null]);
const ANY_OBJ = mk('anyobject');
const ANY_ARR = mk('array', { items: ANY, min: 0, max: Infinity });
export const DONE = Object.freeze({ k: K.DONE });

function resolveRef(ref, root) {
  const m = /^#\/(\$defs|definitions)\/(.+)$/.exec(ref);
  const target = m && root?.[m[1]]?.[decodeURIComponent(m[2])];
  if (!target) throw new Error(`unsupported $ref ${ref}`);
  return target;
}

function mergeAllOf(schema) {
  const { allOf, ...rest } = schema;
  const out = { ...rest };
  for (const s of allOf) {
    for (const [k, v] of Object.entries(s)) {
      if (k === 'properties') out.properties = { ...out.properties, ...v };
      else if (k === 'required') out.required = [...(out.required ?? []), ...v];
      else out[k] = v;
    }
  }
  return out;
}

/** Compile a JSON schema into grammar nodes. */
export function compileSchema(schema, root = schema, refs = new Map()) {
  if (schema === true || schema == null) return ANY;
  if (schema === false) throw new Error('schema `false` accepts nothing');
  if (schema.$ref) {
    if (refs.has(schema.$ref)) return refs.get(schema.$ref);
    const ph = { id: nextId++ };
    refs.set(schema.$ref, ph);
    const n = compileSchema(resolveRef(schema.$ref, root), root, refs);
    return Object.assign(ph, n, { id: ph.id });
  }
  if (schema.allOf) return compileSchema(mergeAllOf(schema), root, refs);
  if ('const' in schema) return literal([schema.const]);
  if (Array.isArray(schema.enum)) return literal(schema.enum);
  const alts = schema.anyOf ?? schema.oneOf;
  if (alts) return mk('union', { alts: alts.map((s) => compileSchema(s, root, refs)) });
  let type = schema.type;
  if (Array.isArray(type)) return mk('union', { alts: type.map((t) => compileSchema({ ...schema, type: t }, root, refs)) });
  if (!type) type = schema.properties ? 'object' : schema.items ? 'array' : null;
  switch (type) {
    case 'string': return mk('string');
    case 'number': return mk('number', { integer: false });
    case 'integer': return mk('number', { integer: true });
    case 'boolean': return literal([true, false]);
    case 'null': return literal([null]);
    case 'array': return mk('array', { items: compileSchema(schema.items ?? true, root, refs), min: schema.minItems ?? 0, max: schema.maxItems ?? Infinity });
    case 'object': {
      const entries = Object.entries(schema.properties ?? {});
      if (!entries.length && schema.additionalProperties !== false) return ANY_OBJ;
      const req = new Set(schema.required ?? []);
      const props = entries.map(([key, s]) => ({ key, keyBytes: enc.encode(JSON.stringify(key).slice(1)), node: compileSchema(s, root, refs), required: req.has(key) }));
      // after property i (index i+1; i = -1: none yet): which properties may come next, may the object close?
      const keyNodes = [], keyMaps = [], closable = [];
      for (let i = -1; i < props.length; i++) {
        const next = [];
        let j = i + 1;
        for (; j < props.length; j++) { next.push(j); if (props[j].required) break; }
        closable.push(j >= props.length);
        keyMaps.push(next);
        keyNodes.push(literalBytes(next.map((k) => props[k].keyBytes)));
      }
      return mk('object', { props, keyNodes, keyMaps, closable });
    }
    default: return ANY;
  }
}

const frame = (k, n, up, p = 0, extra) => ({ k, n, up, p, ...extra });

/** State expecting a value of node n (its first byte not yet consumed), then continuing with up. */
export const valueState = (n, up = DONE) => frame(K.VAL, n, up);

function start(n, up, b) {
  switch (n.kind) {
    case 'string': return b === Q ? frame(K.STR, n, up, 1) : null;
    case 'number': return adv(frame(K.NUM, n, up, 0, { d: 0 }), b);
    case 'literal': return adv(frame(K.LIT, n, up, 0, { c: n.all, i: 0 }), b);
    case 'object': return b === LB ? frame(K.OBJ, n, up, 1, { i: -1 }) : null;
    case 'anyobject': return b === LB ? frame(K.AOBJ, n, up, 1) : null;
    case 'array': return b === LS ? frame(K.ARR, n, up, 1, { c: 0 }) : null;
    case 'union':
      for (const a of n.alts) { const r = start(a, up, b); if (r) return r; }
      return null;
    case 'any':
      if (b === Q) return start(ANY_STR, up, b);
      if (b === 0x2d || isDigit(b)) return start(ANY_NUM, up, b);
      if (b === LB) return start(ANY_OBJ, up, b);
      if (b === LS) return start(ANY_ARR, up, b);
      return start(ANY_LIT, up, b);
    default: throw new Error(`bad node kind ${n.kind}`);
  }
}

const keyLit = (n, at, up) => frame(K.LIT, n.keyNodes[at], up, 0, { c: n.keyNodes[at].all, i: 0, map: n.keyMaps[at] });
// a finished literal continues with its parent (with the chosen candidate in `i` when mapped); an
// extension frame (K.EXT) may normalize that state (e.g. into DONE, or into the next value)
const finishLit = (f, ci) => {
  const up = f.map ? { ...f.up, i: f.map[ci] } : f.up;
  return up.k === K.EXT && up.n.settle ? up.n.settle(up) : up;
};

/**
 * Free text ended by a terminator (`term`, bytes; its first byte must be a control byte such as
 * `\n`, so other bytes never start a match): any bytes, then the terminator, then `up` continues.
 * The first occurrence of the terminator ends the text. With `commitAt`, once that many bytes of the
 * terminator are matched the rest is required (the text cannot contain that prefix otherwise).
 */
export const textNode = (term, { commitAt = term.length } = {}) => mk('text', { term, free: term[0] < 0x20, commitAt });
export const textState = (n, up) => frame(K.TEXT, n, up, 0, { m: 0 });

function advText(f, b) {
  const t = f.n.term;
  if (b === t[f.m]) {
    if (f.m + 1 < t.length) return { ...f, m: f.m + 1 };
    const up = f.up;
    return up.k === K.EXT && up.n.settle ? up.n.settle(up) : up;
  }
  if (f.m >= f.n.commitAt) return null;
  // mismatch: longest suffix of (matched prefix + b) that is a prefix of the terminator
  for (let k = f.m; k > 0; k--) {
    let ok = t[k - 1] === b;
    for (let j = 0; ok && j < k - 1; j++) ok = t[j] === t[f.m - k + 1 + j];
    if (ok) return k === f.m ? f : { ...f, m: k };
  }
  return f.m ? { ...f, m: 0 } : f;
}

/** Advance state f by one byte; null if the byte is not allowed. */
export function adv(f, b) {
  switch (f.k) {
    case K.DONE: return null;
    case K.VAL: return start(f.n, f.up, b);
    case K.LIT: {
      const all = f.n.cands, i = f.i;
      const next = [];
      let complete = -1, allEnd = true;
      for (const ci of f.c) {
        const cb = all[ci];
        if (cb.length === i) { if (complete < 0) complete = ci; } else if (cb[i] === b) {
          next.push(ci);
          if (cb.length !== i + 1) allEnd = false;
        }
      }
      if (!next.length) return complete >= 0 ? adv(finishLit(f, complete), b) : null;
      if (allEnd) return finishLit(f, next[0]);
      return { ...f, c: next, i: i + 1 };
    }
    case K.STR:
      if (f.p === 1) {
        if (b === Q) return f.up;
        if (b === BS) return { ...f, p: 2 };
        return b < 0x20 ? null : f;
      }
      if (f.p === 2) {
        if (b === 0x75) return { ...f, p: 3 }; // \uXXXX
        return '"\\/bfnrt'.includes(String.fromCharCode(b)) ? { ...f, p: 1 } : null;
      }
      return isHex(b) ? { ...f, p: f.p === 6 ? 1 : f.p + 1 } : null;
    case K.NUM: {
      const int = f.n.integer, p = f.p, d = f.d;
      const go = (np, nd) => ({ ...f, p: np, d: nd });
      switch (p) {
        case 0: if (b === 0x2d) return go(1, 0); // fallthrough
        case 1: return b === 0x30 ? go(2, 0) : isDigit(b) ? go(3, 1) : null;
        case 2: case 3:
          if (p === 3 && isDigit(b)) return d < 15 ? go(3, d + 1) : null;
          if (!int && b === 0x2e) return go(4, 0);
          if (!int && (b === 0x65 || b === 0x45)) return go(6, 0);
          return adv(f.up, b);
        case 4: return isDigit(b) ? go(5, 1) : null;
        case 5:
          if (isDigit(b)) return d < 12 ? go(5, d + 1) : null;
          if (b === 0x65 || b === 0x45) return go(6, 0);
          return adv(f.up, b);
        case 6: if (b === 0x2b || b === 0x2d) return go(7, 0); // fallthrough
        case 7: return isDigit(b) ? go(8, 1) : null;
        case 8:
          if (isDigit(b)) return d < 3 ? go(8, d + 1) : null;
          return adv(f.up, b);
      }
      return null;
    }
    case K.OBJ: {
      const n = f.n, at = f.i + 1;
      switch (f.p) {
        case 1: // after `{`
          if (b === RB) return n.closable[at] ? f.up : null;
          return b === Q && n.keyMaps[at].length ? keyLit(n, at, { ...f, p: 2 }) : null;
        case 5: // after a value
          if (b === RB) return n.closable[at] ? f.up : null;
          return b === COMMA && n.keyMaps[at].length ? { ...f, p: 6 } : null;
        case 2: return b === COLON ? { ...f, p: 3 } : null;
        case 3: case 6: return b === SP ? { ...f, p: f.p + 1 } : null;
        case 4: return start(n.props[f.i].node, { ...f, p: 5 }, b);
        case 7: return b === Q ? keyLit(n, at, { ...f, p: 2 }) : null;
      }
      return null;
    }
    case K.AOBJ:
      switch (f.p) {
        case 1: if (b === RB) return f.up; // fallthrough
        case 7: return b === Q ? frame(K.STR, ANY_STR, { ...f, p: 2 }, 1) : null;
        case 2: return b === COLON ? { ...f, p: 3 } : null;
        case 3: case 6: return b === SP ? { ...f, p: f.p + 1 } : null;
        case 4: return start(ANY, { ...f, p: 5 }, b);
        case 5: return b === COMMA ? { ...f, p: 6 } : b === RB ? f.up : null;
      }
      return null;
    case K.ARR: {
      const n = f.n;
      switch (f.p) {
        case 1:
          if (b === RS) return n.min === 0 ? f.up : null;
          return n.max >= 1 ? start(n.items, { ...f, p: 2, c: 1 }, b) : null;
        case 2:
          if (b === COMMA) return f.c < n.max ? { ...f, p: 3 } : null;
          return b === RS && f.c >= n.min ? f.up : null;
        case 3: return b === SP ? { ...f, p: 4 } : null;
        case 4: return start(n.items, { ...f, p: 2, c: f.c + 1 }, b);
      }
      return null;
    }
    case K.CALL: return advCall(f, b);
    case K.TEXT: return advText(f, b);
    case K.EXT: return f.n.adv(f, b);
  }
  return null;
}

/** Feed a byte string; null if rejected anywhere. */
export function advBytes(f, bytes) {
  for (let i = 0; i < bytes.length && f; i++) f = adv(f, bytes[i]);
  return f;
}

/** True if the input may end here (a pending literal or number can be closed without more bytes). */
export function isComplete(f) {
  if (f.k === K.DONE) return true;
  if (f.k === K.LIT) {
    for (const ci of f.c) if (f.n.cands[ci].length === f.i) return isComplete(finishLit(f, ci));
    return false;
  }
  if (f.k === K.NUM && (f.p === 2 || f.p === 3 || f.p === 5 || f.p === 8)) return isComplete(f.up);
  return false;
}

/**
 * True inside free text where any byte but `"`, `\` and control bytes continues it unchanged: a
 * non-enum JSON string, or terminator-ended text (TEXT) with no partial terminator match.
 */
export const inFreeString = (f) => (f.k === K.STR && f.p === 1) || (f.k === K.TEXT && f.m === 0 && f.n.free);

/** Cache key of a state: equal keys accept exactly the same continuations. */
export function stateKey(f) {
  let s = '';
  for (; f; f = f.up) {
    s += f.k;
    if (f.n) s += '.' + f.n.id;
    s += '.' + f.p;
    if (f.i !== undefined) s += '.' + f.i;
    if (f.d !== undefined) s += 'd' + f.d;
    if (f.only !== undefined) s += 'o' + f.only;
    if (f.m !== undefined) s += 'm' + f.m;
    if (f.t !== undefined) s += 't' + f.t;
    if (f.x !== undefined) s += 'x' + f.x;
    if (f.k === K.ARR) s += 'c' + (f.c >= f.n.min && f.n.max === Infinity ? 'x' : f.c);
    if (f.k === K.LIT) s += ':' + f.c.join(',');
    s += '|';
  }
  return s;
}

// ---- tool calls: `\n{"name": "<tool>", "arguments": <args per that tool's schema>}\n` ----

/**
 * Grammar for the body of a Qwen3 tool call (between <tool_call> and </tool_call>), with the
 * arguments schema selected by the tool name.
 * @param {{name: string, parameters?: object}[]} tools
 */
export function compileToolCallGrammar(tools) {
  if (!tools.length) throw new Error('no tools');
  const argNodes = tools.map((t) => compileSchema(t.parameters ?? t.inputSchema ?? t.function?.parameters ?? { type: 'object', properties: {} }));
  const names = tools.map((t) => t.name ?? t.function?.name);
  const call = {
    id: nextId++, kind: 'call', argNodes, names,
    prefix: literalBytes([enc.encode('\n{"name": ')]),
    nameNode: literalBytes(names.map((n) => enc.encode(JSON.stringify(n).slice(1)))),
    sep: literalBytes([enc.encode(', "arguments": ')]),
    end: literalBytes([enc.encode('}\n')]),
  };
  /** Initial state (right after <tool_call>); `only` restricts the call to one tool name. */
  call.start = (only) => {
    const o = only == null ? -1 : names.indexOf(only);
    if (only != null && o < 0) throw new Error(`unknown tool ${only}`);
    const c = frame(K.CALL, call, DONE, 1, { i: -1, only: o });
    return frame(K.LIT, call.prefix, c, 0, { c: call.prefix.all, i: 0 });
  };
  return call;
}

function advCall(f, b) {
  const n = f.n;
  switch (f.p) {
    case 1:
      if (b !== Q) return null;
      return frame(K.LIT, n.nameNode, { ...f, p: 2 }, 0, { c: f.only >= 0 ? [f.only] : n.nameNode.all, i: 0, map: n.nameNode.all });
    case 2: return adv(frame(K.LIT, n.sep, { ...f, p: 3 }, 0, { c: n.sep.all, i: 0 }), b);
    case 3: return start(n.argNodes[f.i], { ...f, p: 4 }, b);
    case 4: return adv(frame(K.LIT, n.end, f.up, 0, { c: n.end.all, i: 0 }), b);
  }
  return null;
}
