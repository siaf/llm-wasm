// Qwen4 MoE (GGUF arch qwen4exp, unsloth/Qwen4-35B-A3B UD-Q4_K_M): IQ4_XS / IQ4_NL dequantization vs llama.cpp,
// split-GGUF sources, the model config, the wasm (multi-memory) forward. The model-file tests skip when models/Qwen4-35B-A3B/ is absent.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { totalmem } from 'node:os';
import { dequantRow } from '../src/js/quants-ref.js';
import { modelConfig, splitName } from '../src/js/gguf.js';
import { openSource, readHeader } from '../src/js/model.js';
import { pleRows } from '../src/js/reference-qwen4.js';
import { acquireHeavyLock } from './heavy-lock.mjs';

const DIR = 'models/Qwen4-35B-A3B/';
const PART1 = DIR + 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';
const MMPROJ = DIR + 'mmproj-F16.gguf';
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

test('Q5_1 rows (UD-Q5_K_XL n-gram table) dequantize exactly as llama.cpp (gguf-py oracle)', () => {
  const fx = JSON.parse(readFileSync('test/fixtures/q51-dequant-oracle.json', 'utf8'));
  assert.ok(fx.rows.length >= 5 && fx.rows.every((r) => r.type === 7));
  for (const r of fx.rows) {
    const bytes = Uint8Array.from(r.hex.match(/../g), (h) => parseInt(h, 16));
    assert.deepEqual(Array.from(dequantRow(7, bytes, 0, r.values.length)), r.values.map((v) => Math.fround(v)), `row ${r.row}`);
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

test('wasm (multi-memory) Qwen4-35B-A3B: logits match the JS reference forward; greedy = llama.cpp', {
  skip: !haveModel ? 'no Qwen4-35B-A3B model' : totalmem() < 40 * 2 ** 30 && 'needs 40 GB+ of RAM (~23 GB of wasm memories)',
  timeout: 1800e3, // includes waiting for the heavy-model lock: the WebGPU Qwen4 tests (webgpu.test.js) hold it for up to ~15 min
}, async () => {
  const release = await acquireHeavyLock(); // not at the same time as the WebGPU Qwen4 test
  const { createEngine } = await import('../src/js/engine.js');
  let e;
  try {
    e = await createEngine({ model: PART1, backend: 'wasm', ctx: 512 });
    assert.equal(e.info.build.replace(/-st$/, ''), 'llm-qwen4exp-q4x');
    assert.ok(e.info.memories >= 6, `weights over ${e.info.memories} memories`);
    const fx = JSON.parse(readFileSync('test/fixtures/reference-logits-qwen4.json', 'utf8'));
    let worst = 0;
    for (let i = 0; i < fx.tokens.length; i++) {
      await e.raw.forward(fx.tokens[i], i);
      const l = e.raw.logits(), ref = fx.positions[i].top5;
      for (const x of ref) worst = Math.max(worst, Math.abs(l[x.id] - x.logit));
      // int8 activations: near-ties (top-2 gap < 0.5) may swap
      if (ref[0].logit - ref[1].logit > 0.5) assert.ok(ref.slice(1).every((x) => l[ref[0].id] > l[x.id]), `argmax at position ${i}`);
    }
    // int8 activations, K-quant matrices with one scale per 256 columns (quantize_k, llama.cpp's Q8_K): 1.41 (per 32: 0.87)
    assert.ok(worst < 2, `max |delta| top-5 logits ${worst}`);
    // batched prefill ($q4_batch: layer-major, MoE grouped by expert) == token-by-token decode, bit for bit
    const seq = e.raw.logits().slice();
    for (const [threads, split] of [[e.info.threads, fx.tokens.length], [3, 4], [e.info.prefillThreads ?? e.info.threads, 7]]) {
      e.raw.setThreads({ prefill: threads });
      await e.raw.forwardBatch(fx.tokens.slice(0, split), 0, split === fx.tokens.length);
      if (split < fx.tokens.length) await e.raw.forwardBatch(fx.tokens.slice(split), split, true);
      assert.deepEqual(e.raw.logits().slice(), seq, `batched prefill (threads ${threads}, split ${split}) == decode`);
    }
    let text = '';
    for await (const ev of e.generate('def fibonacci(n):', { raw: true, temperature: 0, maxTokens: 24 })) if (ev.type === 'token') text += ev.text;
    assert.equal(text, '\n    if n <= 1:\n        return n\n    else:\n        return fibonacci(n-1)'); // llama.cpp b13041, --temp 0
    console.log(`Qwen4 wasm: ${e.info.memories} memories, max |delta| top-5 logits vs reference ${worst.toFixed(3)}`);
    // MTP speculative decoding (default for Qwen4): the same greedy tokens as plain decoding; sampling (speculative
    // acceptance rule) runs
    assert.equal(e.info.speculative, 'mtp');
    const run = async (o) => {
      const ids = [];
      let st;
      e.reset();
      for await (const ev of e.generate('def fibonacci(n):', { raw: true, maxTokens: 48, ignoreEos: true, ...o })) { if (ev.type === 'token') ids.push(ev.id); else if (ev.type === 'done') st = ev.stats; }
      return { ids, spec: st.spec ?? null };
    };
    // 'always': draft every step (the default, adaptive, drafts only while it beats plain decoding)
    const plain = await run({ temperature: 0, speculative: false }), spec = await run({ temperature: 0, speculative: 'always' });
    const ad = await run({ temperature: 0 });
    assert.deepEqual(ad.ids, plain.ids, 'adaptive greedy == plain greedy');
    assert.ok(ad.spec.drafts > 0 && ['mtp', 'plain'].includes(ad.spec.mode), JSON.stringify(ad.spec));
    assert.equal((await run({ temperature: 0.8, seed: 1 })).ids.length, 48); // adaptive sampling (plain steps sample too)
    assert.equal(plain.spec, null);
    assert.deepEqual(spec.ids, plain.ids, 'speculative greedy == plain greedy');
    assert.ok(spec.spec.acceptRate > 0.5, `acceptance ${spec.spec.acceptRate}`);
    const s = await run({ temperature: 0.8, seed: 1, speculative: 'always' });
    assert.equal(s.ids.length, 48);
    assert.ok(s.spec.drafts > 0);
    console.log(`Qwen4 wasm MTP: acceptance greedy ${(100 * spec.spec.acceptRate).toFixed(0)}%, sampling ${(100 * s.spec.acceptRate).toFixed(0)}%`);
    // image input (mmproj-F16.gguf next to the model; test/fixtures/vision-qwen4.json: llama-server + libmtmd, see
    // scripts/vision-qwen4.mjs): encoder vs libmtmd, prompt tokens and greedy text as llama.cpp
    if (existsSync(MMPROJ)) {
      const { text } = await import('./fixtures/images.js');
      const fv = JSON.parse(readFileSync('test/fixtures/vision-qwen4.json', 'utf8')).images.text, img = text(['HELLO', 'WORLD 42']);
      await e.loadVision(MMPROJ);
      const r = await e.encodeImage(img), { dims, rows, first } = fv.embd, D = 2048;
      assert.deepEqual([r.nx, r.ny], [fv.nx, fv.ny]);
      const cos = (a, b) => { let ab = 0, aa = 0, bb = 0; a.forEach((x, i) => { ab += x * b[i]; aa += x * x; bb += b[i] * b[i]; }); return ab / Math.sqrt(aa * bb); };
      const cs = rows.map((row, t) => cos(dims.map((d) => r.embeddings[t * D + d]), row));
      const meanCos = cs.reduce((x, y) => x + y, 0) / cs.length, firstCos = cos(Array.from(r.embeddings.subarray(0, D)), first);
      assert.ok(meanCos > 0.99 && firstCos > 0.99, `encoder vs libmtmd: mean cos ${meanCos}, first row ${firstCos}`); // F16 projector there, Q8_0 + int8 here
      e.reset();
      const ids = [];
      let st;
      for await (const ev of e.generate([{ role: 'user', content: [{ type: 'image', image: img }, { type: 'text', text: fv.question }] }], { enableThinking: false, temperature: 0, maxTokens: 12 })) {
        if (ev.type === 'token' && ev.id >= 0) ids.push(ev.id); else if (ev.type === 'done') st = ev.stats;
      }
      assert.equal(st.promptTokens, fv.promptTokens);
      assert.equal(st.imageTokens, fv.nx * fv.ny);
      assert.deepEqual(ids, fv.greedy.slice(0, 12));
      console.log(`Qwen4 wasm image: encoder mean cos ${meanCos.toFixed(4)}, ${st.promptTokens} prompt tokens, greedy = llama.cpp`);
    }
    // QSA sparse attention (indexer top_k 16: past 19 keys a token attends to its 4 best blocks of 4 + its tail) vs llama.cpp
    await e.dispose();
    const q = JSON.parse(readFileSync('test/fixtures/qsa-k16-llama.json', 'utf8'));
    e = await createEngine({ model: PART1, backend: 'wasm', ctx: q.nCtx, qsa: { topK: q.topK } });
    const lp = (l, id) => { let mx = -Infinity, s = 0; for (const v of l) if (v > mx) mx = v; for (const v of l) s += Math.exp(v - mx); return l[id] - mx - Math.log(s); };
    await e.raw.forwardBatch(q.tokens.slice(0, 40), 0, true);
    const batched = e.raw.logits().slice();
    for (let p = 0; p < 40; p++) await e.raw.forward(q.tokens[p], p);
    assert.deepEqual(e.raw.logits().slice(), batched, 'sparse: batched prefill == decode');
    await e.raw.prefill(q.tokens.slice(0, q.first), 0);
    const got = [];
    for (let p = q.first; p < q.nCtx - 1; p++) { await e.raw.forward(q.tokens[p], p); got.push(lp(e.raw.logits(), q.tokens[p + 1])); }
    const mean = got.reduce((a, v, i) => a + Math.abs(v - q.logpNext[i]), 0) / got.length;
    const ppl = (a) => Math.exp(-a.reduce((x, y) => x + y, 0) / a.length);
    assert.ok(mean < 0.014, `QSA: mean |delta log p(next)| ${mean}`); // sparse 0.006, PPL within 0.003 (dense attention: 0.019, PPL off by 0.016)
    assert.ok(Math.abs(ppl(got) - ppl(q.logpNext)) < 0.005, `QSA: PPL ${ppl(got)} vs llama.cpp ${ppl(q.logpNext)}`);
    console.log(`Qwen4 wasm QSA (top_k 16): mean |delta log p| ${mean.toFixed(4)}, PPL ${ppl(got).toFixed(4)} (llama.cpp ${ppl(q.logpNext).toFixed(4)})`);
  } finally {
    await e?.dispose();
    release();
  }
});
