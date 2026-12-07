import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, openSync, readSync, closeSync } from 'node:fs';
import { compileSchema, compileToolCallGrammar, valueState, advBytes, adv, isComplete, K } from '../src/js/constrain/json-grammar.js';
import { createMasker, applyMask, allowedTokens, getTokenTrie } from '../src/js/constrain/token-mask.js';
import { createToolCallConstraint } from '../src/js/constrain/tool-constraint.js';
import { validate } from '../src/js/constrain/validate.js';
import { toJson } from '../src/js/tools-template.js';
import { createRng } from '../src/js/sampler.js';

const enc = new TextEncoder(), dec = new TextDecoder();
const accepts = (node, s) => { const f = advBytes(valueState(node), enc.encode(s)); return f != null && isComplete(f); };
const prefixOk = (node, s) => advBytes(valueState(node), enc.encode(s)) != null;

const TOOLS = [
  { name: 'get_weather', parameters: { type: 'object', properties: { city: { type: 'string' }, unit: { type: 'string', enum: ['celsius', 'fahrenheit'] } }, required: ['city'] } },
  { name: 'calculator', parameters: { type: 'object', properties: { expression: { type: 'string' } }, required: ['expression'] } },
  {
    name: 'lookup_order',
    parameters: {
      type: 'object',
      properties: {
        order_id: { type: 'string' }, include_items: { type: 'boolean' }, limit: { type: 'integer' },
        tags: { type: 'array', items: { type: 'string' }, maxItems: 3 },
        price: { type: 'number' }, where: { type: 'object', properties: { lat: { type: 'number' }, lon: { type: 'number' } }, required: ['lat', 'lon'] },
        note: { type: ['string', 'null'] },
      },
      required: ['order_id'],
      additionalProperties: false,
    },
  },
  { name: 'current_time', parameters: { type: 'object', properties: {} } },
  { name: 'add', parameters: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] } },
];

test('grammar: canonical JSON per schema, rejects invalid / non-canonical text', () => {
  const s = compileSchema(TOOLS[2].parameters);
  for (const ok of [
    '{"order_id": "A-1"}',
    '{"order_id": "x\\"y\\u00e9\\n", "include_items": false, "limit": -12, "tags": [], "price": 1.5e-3}',
    '{"order_id": "é😀", "tags": ["a", "b", "c"], "where": {"lat": 0.5, "lon": -3}, "note": null}',
    '{"order_id": "1", "note": "n"}',
  ]) assert.ok(accepts(s, ok), ok);
  for (const bad of [
    '{}', // missing required
    '{"order_id":"A"}', // non-canonical separators
    '{"limit": 3, "order_id": "A"}', // schema order
    '{"order_id": "A", "extra": 1}',
    '{"order_id": "A", "limit": 1.5}', // integer
    '{"order_id": "A", "limit": 01}',
    '{"order_id": "A", "tags": ["a", "b", "c", "d"]}', // maxItems
    '{"order_id": "A", "include_items": "yes"}',
    '{"order_id": "A", "where": {"lat": 1}}',
    '{"order_id": "a\nb"}', // raw control char
    '{"order_id": "A"} ',
  ]) assert.ok(!accepts(s, bad), bad);
  const e = compileSchema({ type: 'string', enum: ['a', 'ab', 'b'] });
  assert.ok(accepts(e, '"a"') && accepts(e, '"ab"') && !accepts(e, '"abc"') && prefixOk(e, '"a'));
  const n = compileSchema({ enum: [1, 10, 'x', null, true] });
  assert.ok(['1', '10', '"x"', 'null', 'true'].every((v) => accepts(n, v)) && !accepts(n, '100'));
  const any = compileSchema({});
  assert.ok(accepts(any, '{"a": [1, {"b": null}], "c": "d"}') && accepts(any, '[]') && accepts(any, '-0.5'));
  const ref = compileSchema({ $defs: { P: { type: 'object', properties: { x: { type: 'integer' } }, required: ['x'] } }, type: 'array', items: { $ref: '#/$defs/P' } });
  assert.ok(accepts(ref, '[{"x": 1}, {"x": 2}]') && !accepts(ref, '[{"y": 1}]'));
  const opt = compileSchema({ type: 'object', properties: { a: { type: 'integer' }, b: { type: 'integer' } } });
  assert.ok(accepts(opt, '{}') && accepts(opt, '{"b": 2}') && accepts(opt, '{"a": 1, "b": 2}') && !accepts(opt, '{"b": 2, "a": 1}'));
});

test('grammar: tool call body selects the arguments schema by name', () => {
  const g = compileToolCallGrammar(TOOLS);
  const done = (s, only) => advBytes(g.start(only), enc.encode(s))?.k === K.DONE;
  assert.ok(done('\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}\n'));
  assert.ok(done('\n{"name": "current_time", "arguments": {}}\n'));
  assert.ok(done('\n{"name": "current_time", "arguments": {"timezone": "UTC"}}\n'));
  assert.ok(!done('\n{"name": "get_weather", "arguments": {"expression": "1"}}\n'));
  assert.ok(!done('\n{"name": "nope", "arguments": {}}\n'));
  assert.ok(!done('{"name": "add", "arguments": {"a": 1, "b": 2}}'));
  assert.ok(done('\n{"name": "add", "arguments": {"a": 1, "b": 2}}\n', 'add'));
  assert.ok(!done('\n{"name": "calculator", "arguments": {"expression": "1"}}\n', 'add'));
});

// ---- token masks on a tiny fake vocabulary ----

function fakeTokenizer() {
  const tokens = ['<tool_call>', '</tool_call>', '<|im_end|>'];
  for (let c = 0x20; c < 0x7f; c++) tokens.push(String.fromCharCode(c));
  tokens.push('\n', '\n{"', '{"', '":', '": "', '", "', '"}', '"}}', '}\n', '}}\n', '", ', ', "', 'name', '"name', 'arguments', 'get', '_weather',
    'Paris', 'cel', 'sius', 'calc', '12', '.5', 'true', 'false', 'null', ' 3', '["', '"]', 'é', '\\n', '\\"', '"\n', 'Paris"', 'x"}', '[]');
  const special = new Set([0, 1, 2]);
  const bytes = tokens.map((t) => enc.encode(t));
  return {
    vocabSize: tokens.length,
    isSpecial: (id) => special.has(id),
    tokenBytes: (id) => bytes[id],
    tokenToId: (s) => { const i = tokens.indexOf(s); return i < 0 ? undefined : i; },
    tokens,
  };
}

test('trie masks == brute force over the vocabulary', () => {
  const tok = fakeTokenizer();
  const trie = getTokenTrie(tok);
  const fm = createMasker(tok);
  const g = compileToolCallGrammar(TOOLS);
  const text = '\n{"name": "lookup_order", "arguments": {"order_id": "A\\"1", "tags": ["x"], "price": 12.5, "note": null}}\n';
  let f = g.start();
  for (let i = 0; i <= text.length && f.k !== K.DONE; i++) {
    const got = allowedTokens(trie, f).sort((a, b) => a - b);
    const brute = [];
    for (let id = 0; id < tok.vocabSize; id++) if (!tok.isSpecial(id) && advBytes(f, tok.tokenBytes(id))) brute.push(id);
    assert.deepEqual(got, brute, `at ${JSON.stringify(text.slice(0, i))}`);
    const l = new Float32Array(tok.vocabSize);
    applyMask(l, fm.maskFor(f));
    assert.deepEqual([...l].flatMap((x, id) => (x === 0 ? [id] : [])), brute, `maskFor at ${JSON.stringify(text.slice(0, i))}`);
    f = adv(f, text.charCodeAt(i));
  }
});

// random walks under the mask always end in a complete, canonical, schema-valid call
function randomWalks(tok, tools, { walks, seed = 1, maxSteps = 3000 }) {
  const rng = createRng(seed);
  const c = createToolCallConstraint({ tokenizer: tok, tools });
  const OPEN = tok.tokenToId('<tool_call>'), CLOSE = tok.tokenToId('</tool_call>');
  const out = [];
  const logits = new Float32Array(tok.vocabSize);
  const closers = /["}\],\n]/;
  for (let w = 0; w < walks; w++) {
    const c1 = createToolCallConstraint({ tokenizer: tok, tools });
    const gen = [OPEN];
    let body = '';
    for (let step = 0; step < maxSteps; step++) {
      for (let i = 0; i < logits.length; i++) logits[i] = rng();
      c1.process(logits, gen);
      const allowed = [];
      for (let i = 0; i < logits.length; i++) if (logits[i] > -Infinity) allowed.push(i);
      assert.ok(allowed.length > 0, 'mask allows nothing');
      // bias towards structure so strings / arrays terminate
      const pref = rng() < 0.4 ? allowed.filter((id) => !tok.isSpecial(id) && closers.test(dec.decode(tok.tokenBytes(id)))) : [];
      const pool = pref.length ? pref : allowed;
      const id = pool[Math.floor(rng() * pool.length)];
      gen.push(id);
      if (id === CLOSE) break;
      assert.ok(!tok.isSpecial(id), 'special token inside a call');
      body += dec.decode(tok.tokenBytes(id));
    }
    assert.equal(gen.at(-1), CLOSE, `walk ${w} did not finish`);
    assert.ok(body.startsWith('\n') && body.endsWith('\n'));
    const v = JSON.parse(body);
    const tool = tools.find((t) => t.name === v.name);
    assert.ok(tool, v.name);
    assert.deepEqual(validate(v.arguments, tool.parameters), [], body);
    // canonical separators / no extra whitespace (numbers may use another notation, e.g. 3e5)
    if (!/\d[eE]/.test(body)) assert.equal('\n' + toJson(v) + '\n', body, 'canonical formatting');
    c1.process(logits, gen); // after </tool_call> the model is free again
    assert.ok(!c1.inCall);
    out.push({ v, stats: c1.stats });
  }
  void c;
  return out;
}

test('random walks on a fake vocab produce valid calls', () => {
  const res = randomWalks(fakeTokenizer(), TOOLS, { walks: 60 });
  assert.ok(new Set(res.map((r) => r.v.name)).size >= 3);
});

test('toolChoice: none forbids <tool_call>, required forces it first', () => {
  const tok = fakeTokenizer();
  const logits = new Float32Array(tok.vocabSize).fill(1);
  createToolCallConstraint({ tokenizer: tok, tools: TOOLS, toolChoice: 'none' }).process(logits, []);
  assert.equal(logits[0], -Infinity);
  assert.equal(logits[5], 1);
  logits.fill(1);
  const r = createToolCallConstraint({ tokenizer: tok, tools: TOOLS, toolChoice: { name: 'add' } });
  r.process(logits, []);
  assert.deepEqual([...logits].map((x, i) => (x > -Infinity ? i : -1)).filter((i) => i >= 0), [0]);
  logits.fill(1);
  const ids = [0, ...['\n{"', 'name', '":', ' ', '"'].map((s) => tok.tokenToId(s))];
  for (let i = 1; i <= ids.length; i++) r.process(logits.fill(1), ids.slice(0, i));
  // only "add" may follow
  const allowed = [...logits].map((x, i) => (x > -Infinity ? tok.tokens[i] : null)).filter(Boolean);
  assert.deepEqual(allowed, ['a']);
});

test('a <tool_call> tag spelled as plain-text tokens also engages the constraint', () => {
  const tok = fakeTokenizer();
  const c = createToolCallConstraint({ tokenizer: tok, tools: TOOLS });
  const ids = ['O', 'k', ' ', '<', 't', 'o', 'o', 'l', '_', 'c', 'a', 'l', 'l', '>'].map((s) => tok.tokenToId(s));
  const logits = new Float32Array(tok.vocabSize).fill(1);
  for (let i = 1; i < ids.length; i++) { c.process(logits.fill(1), ids.slice(0, i)); assert.ok(!c.inCall); }
  c.process(logits.fill(1), ids);
  assert.ok(c.inCall);
  assert.equal(c.stats.textTags, 1);
  // only the newline that starts the body (the grammar's first byte) may follow
  const allowed = [...logits].map((x, i) => (x > -Infinity ? tok.tokens[i] : null)).filter(Boolean);
  assert.ok(allowed.length > 0 && allowed.every((t) => t.startsWith('\n')), JSON.stringify(allowed));
  // with toolChoice 'none' the text tag is ignored
  const n = createToolCallConstraint({ tokenizer: tok, tools: TOOLS, toolChoice: 'none' });
  n.process(logits.fill(1), ids);
  assert.ok(!n.inCall);
});

test('applyMask: allow and deny forms', () => {
  const l = Float32Array.from([1, 2, 3, 4, 5]);
  applyMask(l, { allow: Int32Array.of(1, 3) });
  assert.deepEqual([...l], [-Infinity, 2, -Infinity, 4, -Infinity]);
  const m = Float32Array.from([1, 2, 3, 4, 5]);
  applyMask(m, { deny: Int32Array.of(0), vocabSize: 4 });
  assert.deepEqual([...m], [-Infinity, 2, 3, 4, -Infinity]);
});

// ---- real Qwen3 vocabulary (GGUF header only, no inference) ----

const MODEL = new URL('../models/Qwen3-0.6B-Q8_0.gguf', import.meta.url);
const skip = existsSync(MODEL) ? false : 'model not downloaded';
let realTok;
async function qwenTokenizer() {
  if (realTok) return realTok;
  const { parseGGUFHeader } = await import('../src/js/gguf.js');
  const { Tokenizer } = await import('../src/js/tokenizer.js');
  const buf = new Uint8Array(8 << 20);
  const fd = openSync(MODEL, 'r');
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  return (realTok = Tokenizer.fromGGUF(parseGGUFHeader(buf).metadata));
}

test('Qwen3 vocab: canonical tokenization of calls passes the mask; cost per step', { skip }, async () => {
  const tok = await qwenTokenizer();
  const trie = getTokenTrie(tok);
  console.log(`trie: ${trie.tokens} tokens, ${trie.nodes} nodes, built in ${trie.buildMs.toFixed(0)} ms`);
  const calls = [
    { name: 'get_weather', arguments: { city: 'São Paulo', unit: 'fahrenheit' } },
    { name: 'calculator', arguments: { expression: '(17 * 23) + sqrt(144) / 2^3' } },
    { name: 'lookup_order', arguments: { order_id: 'ORD-48213', include_items: true, limit: 5, tags: ['gift', 'express'], price: 19.99, where: { lat: 48.8566, lon: 2.3522 }, note: 'Leave at the door, "back" entrance' } },
    { name: 'current_time', arguments: { timezone: 'Asia/Tokyo' } },
    { name: 'add', arguments: { a: -3.5, b: 1e3 } },
  ];
  const OPEN = tok.tokenToId('<tool_call>'), CLOSE = tok.tokenToId('</tool_call>');
  const logits = new Float32Array(tok.vocabSize);
  let steps = 0, ms = 0, worst = 0;
  for (const call of calls) {
    const c = createToolCallConstraint({ tokenizer: tok, tools: TOOLS });
    const ids = [OPEN, ...tok.encode('\n' + toJson(call) + '\n'), CLOSE];
    for (let i = 1; i < ids.length; i++) {
      logits.fill(0);
      const t0 = performance.now();
      c.process(logits, ids.slice(0, i));
      const dt = performance.now() - t0;
      ms += dt; steps++; worst = Math.max(worst, dt);
      assert.ok(logits[ids[i]] === 0, `${call.name}: token ${JSON.stringify(tok.decode([ids[i]]))} masked at step ${i}`);
    }
    // the whole grammar ends exactly at </tool_call>
    logits.fill(0);
    c.process(logits, ids.slice(0, ids.length - 1));
    assert.equal([...logits].filter((x) => x === 0).length, 1);
  }
  console.log(`canonical calls: ${steps} steps, ${(ms / steps).toFixed(3)} ms/step avg (cold caches), max ${worst.toFixed(1)} ms`);
  // spot-check the trie DFS against brute force over the whole vocab
  const g = compileToolCallGrammar(TOOLS);
  const masker = createMasker(tok);
  const text = '\n{"name": "lookup_order", "arguments": {"order_id": "A-1", "limit": 12, "tags": ["x"]}}\n';
  for (const cut of [0, 10, 13, 41, 52, 55, 64, 66, 75, 77, text.length - 2]) {
    const f = advBytes(g.start(), enc.encode(text.slice(0, cut)));
    const brute = [];
    for (let id = 0; id < tok.vocabSize; id++) if (!tok.isSpecial(id) && advBytes(f, tok.tokenBytes(id))) brute.push(id);
    assert.deepEqual(allowedTokens(getTokenTrie(tok), f).sort((a, b) => a - b), brute, `cut ${cut}: ${JSON.stringify(text.slice(0, cut))}`);
    const m = masker.maskFor(f), l = new Float32Array(tok.vocabSize);
    applyMask(l, m);
    const viaMask = [];
    for (let id = 0; id < l.length; id++) if (l[id] === 0) viaMask.push(id);
    assert.deepEqual(viaMask, brute, `maskFor, cut ${cut}`);
  }
});

test('Qwen3 vocab: random walks produce schema-valid calls; warm per-token cost', { skip }, async () => {
  const tok = await qwenTokenizer();
  const t0 = performance.now();
  const res = randomWalks(tok, TOOLS, { walks: 12, seed: 7 });
  const steps = res.reduce((a, r) => a + r.stats.steps, 0), ms = res.reduce((a, r) => a + r.stats.ms, 0);
  console.log(`random walks: ${res.length} calls, ${steps} steps, ${(ms / steps).toFixed(3)} ms/step in process() (wall incl. test harness ${(performance.now() - t0).toFixed(0)} ms)`);
});
