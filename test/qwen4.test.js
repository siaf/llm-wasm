// Qwen4 MoE (GGUF arch qwen4exp, unsloth/Qwen4-35B-A3B UD-Q4_K_M): IQ4_XS / IQ4_NL dequantization vs llama.cpp,
// split-GGUF sources, the model config. The model-file tests skip when models/Qwen4-35B-A3B/ is absent.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { dequantRow } from '../src/js/quants-ref.js';
import { modelConfig, splitName } from '../src/js/gguf.js';
import { openSource, readHeader } from '../src/js/model.js';
import { pleRows } from '../src/js/reference-qwen4.js';

const DIR = 'models/Qwen4-35B-A3B/';
const PART1 = DIR + 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';
const haveModel = existsSync(PART1);

test('IQ4_XS and IQ4_NL rows dequantize exactly as llama.cpp (gguf-py oracle)', () => {
  const fx = JSON.parse(readFileSync('test/fixtures/iq4-dequant-oracle.json', 'utf8'));
  assert.ok(fx.rows.some((r) => r.type === 23) && fx.rows.some((r) => r.type === 20));
  for (const r of fx.rows) {
    const bytes = Uint8Array.from(r.hex.match(/../g), (h) => parseInt(h, 16));
    const got = dequantRow(r.type, bytes, 0, r.values.length);
    assert.deepEqual(Array.from(got), r.values.map((v) => Math.fround(v)), `${r.tensor} row ${r.row}`);
  }
});

test('split GGUF names', () => {
  const s = splitName('Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
  assert.equal(s.index, 0);
  assert.equal(s.count, 2);
  assert.equal(s.name(1), 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf');
  assert.equal(splitName('Qwen3-0.6B-Q8_0.gguf'), null);
});

test('qwen4exp: split source + merged header + config', { skip: !haveModel && 'no Qwen4-35B-A3B model' }, async () => {
  const src = await openSource(PART1);
  try {
    assert.equal(src.parts.length, 2);
    const h = await readHeader(src);
    assert.equal(h.tensors.length, 912);
    const ple = h.tensorMap.get('per_layer_token_embd.weight');
    assert.equal(ple.shard, 1);
    assert.ok(ple.offset > src.bases[1] && ple.offset + ple.nbytes <= src.size);
    // a PLE row read through the virtual offsets equals the oracle's row
    const fx = JSON.parse(readFileSync('test/fixtures/iq4-dequant-oracle.json', 'utf8')).rows.find((r) => r.type === 20 && r.row > 1000);
    const row = new Uint8Array(72);
    await src.readInto(ple.offset + fx.row * 72, row);
    assert.equal(Buffer.from(row).toString('hex'), fx.hex);
    const cfg = modelConfig(h.metadata, h.tensors);
    assert.equal(cfg.arch, 'qwen4exp');
    assert.equal(cfg.nLayers, 40);
    assert.equal(cfg.layerTypes.filter((t) => t === 'attn').length, 10);
    assert.deepEqual(cfg.hc, { n: 4, rank: 256 });
    assert.deepEqual(cfg.moe, { nExpert: 256, nUsed: 8, ffExp: 512, ffShexp: 512 });
    assert.equal(cfg.ple.layer, 1);
    assert.equal(cfg.ple.heads, 16);
    assert.equal(cfg.ssm.nV, 32);
    assert.equal(cfg.ssm.nK, 16);
    assert.equal(cfg.ssm.convDim, 8192);
    assert.equal(cfg.tiedEmbeddings, false);
    // n-gram hash rows: in range of their head's vocabulary slice, EOS-cut predecessors
    const rows = pleRows(cfg.ple, 760, []);
    assert.equal(rows.length, 16);
    rows.forEach((r, i) => assert.ok(r >= Number(cfg.ple.offsets[i]) && r < Number(cfg.ple.offsets[i] + cfg.ple.vocabs[i])));
    assert.deepEqual(pleRows(cfg.ple, 760, [cfg.ple.eos, 5]), rows); // EOS 1 back: as if no predecessors
    assert.notDeepEqual(pleRows(cfg.ple, 760, [5, cfg.ple.eos]).slice(0, 8), rows.slice(0, 8)); // bigram sees 5
  } finally {
    await src.close();
  }
});

test('Qwen4 chat template (formatChat4) = the GGUF jinja template (HF @huggingface/jinja renderer)', async () => {
  const { Template } = await import('@huggingface/jinja');
  const { formatChat4 } = await import('../src/js/chat-template.js');
  // the {% generation %} tags (assistant-mask markers of HF's renderer) are not supported by the JS renderer: drop them
  const t = new Template(readFileSync('test/fixtures/qwen4-chat-template.jinja', 'utf8').replace(/\{%-?\s*(end)?generation\s*-?%\}/g, ''));
  const tools = [{ type: 'function', function: { name: 'get_weather', description: 'Weather', parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } } }];
  const cases = [
    [{ messages: [{ role: 'user', content: 'Hi' }], enable_thinking: false }, { enableThinking: false }],
    [{ messages: [{ role: 'user', content: 'Hi' }], enable_thinking: true }, { enableThinking: true }],
    [{ messages: [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hi' }, { role: 'assistant', content: ' Hello! ', reasoning_content: ' hmm ' }, { role: 'user', content: 'Again' }], enable_thinking: false }, { enableThinking: false }],
    [{ messages: [{ role: 'user', content: 'Weather in Paris?' }, { role: 'assistant', content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'get_weather', arguments: { city: 'Paris', n: 3, o: { a: [1, 2] } } } }] }, { role: 'tool', tool_call_id: 'c1', content: 'sunny' }], tools, enable_thinking: false }, { enableThinking: false, tools }],
  ];
  for (const [ctx, opts] of cases) assert.equal(formatChat4(ctx.messages, opts), t.render({ ...ctx, add_generation_prompt: true, bos_token: '' }));
});
