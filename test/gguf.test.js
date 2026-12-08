import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, openSync, readSync, closeSync, statSync } from 'node:fs';
import {
  parseGGUFHeader, NeedMoreDataError, qwen3Config, splitQ8_0RowMajor, dequantRowQ8_0, f16ToF32, f16ArrayToF32,
  readF32Tensor, ggufFileSize, GGML_TYPE,
} from '../src/js/gguf.js';
import { createRuntime } from '../src/js/runtime.js';
import { loadModel, openSource } from '../src/js/model.js';

// Minimal GGUF writer for synthetic test files.
function buildGGUF({ kv, tensors, alignment = 32 }) {
  const parts = [];
  const u32 = (v) => { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v, true); parts.push(b); };
  const u64 = (v) => { const b = new Uint8Array(8); new DataView(b.buffer).setBigUint64(0, BigInt(v), true); parts.push(b); };
  const str = (s) => { const e = new TextEncoder().encode(s); u64(e.length); parts.push(e); };
  const scalar = (t, v) => {
    const sizes = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
    const b = new Uint8Array(sizes[t]);
    const dv = new DataView(b.buffer);
    [() => dv.setUint8(0, v), () => dv.setInt8(0, v), () => dv.setUint16(0, v, true), () => dv.setInt16(0, v, true),
      () => dv.setUint32(0, v, true), () => dv.setInt32(0, v, true), () => dv.setFloat32(0, v, true), () => dv.setUint8(0, v ? 1 : 0),
      null, null, () => dv.setBigUint64(0, BigInt(v), true), () => dv.setBigInt64(0, BigInt(v), true), () => dv.setFloat64(0, v, true)][t]();
    parts.push(b);
  };
  u32(0x46554747); u32(3); u64(tensors.length); u64(kv.length);
  for (const [key, t, v, et] of kv) {
    str(key); u32(t);
    if (t === 8) str(v);
    else if (t === 9) { u32(et); u64(v.length); for (const x of v) (et === 8 ? str(x) : scalar(et, x)); }
    else scalar(t, v);
  }
  let off = 0;
  for (const t of tensors) {
    str(t.name); u32(t.dims.length); for (const d of t.dims) u64(d); u32(t.type); u64(off);
    off += Math.ceil(t.data.length / alignment) * alignment;
  }
  let len = parts.reduce((a, p) => a + p.length, 0);
  const dataOffset = Math.ceil(len / alignment) * alignment;
  const out = new Uint8Array(dataOffset + off);
  len = 0;
  for (const p of parts) { out.set(p, len); len += p.length; }
  off = dataOffset;
  for (const t of tensors) { out.set(t.data, off); off += Math.ceil(t.data.length / alignment) * alignment; }
  return { bytes: out, dataOffset };
}

function f32ToF16(v) {
  const f = new Float32Array([v]);
  const x = new Uint32Array(f.buffer)[0];
  const sign = (x >>> 16) & 0x8000;
  const e = ((x >>> 23) & 0xff) - 127 + 15;
  if (e <= 0) return sign;
  return sign | (e << 10) | ((x >>> 13) & 0x3ff);
}

function makeQ8_0(rows, cols, seed = 1) {
  const nb = (rows * cols) / 32;
  const data = new Uint8Array(nb * 34);
  const ref = new Float32Array(rows * cols);
  let s = seed;
  const rnd = () => ((s = (s * 1103515245 + 12345) >>> 0) >>> 8) / (1 << 24);
  for (let b = 0; b < nb; b++) {
    const h = f32ToF16(0.001 + rnd() * 0.05);
    data[b * 34] = h & 0xff;
    data[b * 34 + 1] = h >> 8;
    for (let j = 0; j < 32; j++) {
      const q = Math.round(rnd() * 254) - 127;
      data[b * 34 + 2 + j] = q & 0xff;
      ref[b * 32 + j] = f16ToF32(h) * q;
    }
  }
  return { data, ref };
}

test('model descriptor clears optional architecture fields when reusing scratch memory', async () => {
  const { bytes } = buildGGUF({
    kv: [
      ['general.architecture', 8, 'qwen3'],
      ['qwen3.block_count', 4, 0], ['qwen3.embedding_length', 4, 32],
      ['qwen3.attention.head_count', 4, 1], ['qwen3.feed_forward_length', 4, 64],
      ['qwen3.vocab_size', 4, 8],
    ],
    tensors: [
      { name: 'token_embd.weight', dims: [32, 8], type: GGML_TYPE.Q8_0, data: makeQ8_0(8, 32).data },
      { name: 'output_norm.weight', dims: [32], type: GGML_TYPE.F32, data: new Uint8Array(new Float32Array(32).fill(1).buffer) },
    ],
  });
  const rt = await createRuntime({ build: 'llm-simd-st', initialMB: 1, maxMB: 128 });
  const src = await openSource(bytes);
  try {
    const mark = rt.arena.mark();
    rt.arena.u8(rt.arena.alloc(256, 64), 256).fill(0xa5);
    rt.arena.reset(mark);
    const model = await loadModel(rt, src, parseGGUFHeader(bytes), { ctx: 16, tmax: 1 });
    const descriptor = rt.arena.i32(model.desc, 64);
    for (const field of [10, 11, 38, 39, 41, 42, 43, 55, 56, 57, 58, 59, 60, 61, 62, 63]) {
      assert.equal(descriptor[field], 0, `optional descriptor field ${field}`);
    }
    await rt.run('forward', [model.desc, 0, 0, '$tid', '$n', rt.ctl, 0]);
    assert.ok(rt.arena.f32(model.logits, 8).every(Number.isFinite));
  } finally {
    await src.close();
    await rt.close();
  }
});

test('layer records clear the slots of matrices a layer does not have when reusing scratch memory', async () => {
  const ones = (n) => new Uint8Array(new Float32Array(n).fill(1).buffer);
  const q8 = (name, cols, rows, seed) => ({ name, dims: [cols, rows], type: GGML_TYPE.Q8_0, data: makeQ8_0(rows, cols, seed).data });
  const { bytes } = buildGGUF({
    kv: [
      ['general.architecture', 8, 'qwen3'],
      ['qwen3.block_count', 4, 1], ['qwen3.embedding_length', 4, 32], ['qwen3.attention.head_count', 4, 1],
      ['qwen3.attention.head_count_kv', 4, 1], ['qwen3.feed_forward_length', 4, 64], ['qwen3.vocab_size', 4, 8],
    ],
    tensors: [
      q8('token_embd.weight', 32, 8, 1),
      { name: 'output_norm.weight', dims: [32], type: GGML_TYPE.F32, data: ones(32) },
      { name: 'blk.0.attn_norm.weight', dims: [32], type: GGML_TYPE.F32, data: ones(32) },
      { name: 'blk.0.attn_q_norm.weight', dims: [32], type: GGML_TYPE.F32, data: ones(32) },
      { name: 'blk.0.attn_k_norm.weight', dims: [32], type: GGML_TYPE.F32, data: ones(32) },
      { name: 'blk.0.ffn_norm.weight', dims: [32], type: GGML_TYPE.F32, data: ones(32) },
      q8('blk.0.attn_q.weight', 32, 32, 2), q8('blk.0.attn_k.weight', 32, 32, 3), q8('blk.0.attn_v.weight', 32, 32, 4),
      q8('blk.0.attn_output.weight', 32, 32, 5), q8('blk.0.ffn_gate.weight', 32, 64, 6), q8('blk.0.ffn_up.weight', 32, 64, 7),
      q8('blk.0.ffn_down.weight', 64, 32, 8),
    ],
  });
  const rt = await createRuntime({ build: 'llm-simd-st', initialMB: 1, maxMB: 128 });
  const src = await openSource(bytes);
  try {
    const mark = rt.arena.mark();
    rt.arena.u8(rt.arena.alloc(4096, 64), 4096).fill(0xa5);
    rt.arena.reset(mark);
    const model = await loadModel(rt, src, parseGGUFHeader(bytes), { ctx: 16, tmax: 1 });
    const rec = rt.arena.i32(model.plan.layerRecs, 128);
    // an attention layer has no Gated DeltaNet state (34..39), in-projection (40..55) or Qwen4 records (64..127)
    for (let i = 34; i < 128; i++) if (i < 56 || i >= 64) assert.equal(rec[i], 0, `layer record word ${i}`);
    await rt.run('forward', [model.desc, 0, 0, '$tid', '$n', rt.ctl, 0]);
    assert.ok(rt.arena.f32(model.logits, 8).every(Number.isFinite));
  } finally {
    await src.close();
    await rt.close();
  }
});

test('f16 conversion', () => {
  assert.equal(f16ToF32(0x3c00), 1);
  assert.equal(f16ToF32(0xc000), -2);
  assert.equal(f16ToF32(0x7bff), 65504);
  assert.equal(f16ToF32(0x0001), 2 ** -24);
  assert.equal(f16ToF32(0x7c00), Infinity);
  assert.ok(Number.isNaN(f16ToF32(0x7e00)));
  assert.deepEqual(Array.from(f16ArrayToF32(new Uint8Array([0x00, 0x3c, 0x00, 0xb8]))), [1, -0.5]);
});

test('parses synthetic GGUF with all value types, alignment and tensors', () => {
  const q = makeQ8_0(2, 64);
  const norm = new Float32Array([1, 2, 3, 4]);
  const { bytes, dataOffset } = buildGGUF({
    alignment: 64,
    kv: [
      ['general.architecture', 8, 'qwen3'],
      ['general.alignment', 4, 64],
      ['u8', 0, 200], ['i8', 1, -5], ['u16', 2, 60000], ['i16', 3, -300], ['i32', 5, -70000],
      ['f32', 6, 0.5], ['bool', 7, true], ['u64', 10, 2 ** 40], ['i64', 11, -(2 ** 40)], ['f64', 12, Math.PI],
      ['strs', 9, ['a', 'Ġb', '你好'], 8],
      ['ints', 9, [1, -2, 3], 5],
      ['qwen3.embedding_length', 4, 64], ['qwen3.attention.head_count', 4, 2],
    ],
    tensors: [
      { name: 'output_norm.weight', dims: [4], type: GGML_TYPE.F32, data: new Uint8Array(norm.buffer) },
      { name: 'token_embd.weight', dims: [64, 2], type: GGML_TYPE.Q8_0, data: q.data },
    ],
  });
  const h = parseGGUFHeader(bytes);
  const m = h.metadata;
  assert.equal(h.version, 3);
  assert.equal(h.dataOffset % 64, 0);
  assert.equal(h.dataOffset, dataOffset);
  assert.equal(m.get('u8'), 200); assert.equal(m.get('i8'), -5); assert.equal(m.get('u16'), 60000);
  assert.equal(m.get('i16'), -300); assert.equal(m.get('i32'), -70000); assert.equal(m.get('f32'), 0.5);
  assert.equal(m.get('bool'), true); assert.equal(m.get('u64'), 2 ** 40); assert.equal(m.get('i64'), -(2 ** 40));
  assert.equal(m.get('f64'), Math.PI);
  assert.deepEqual(m.get('strs'), ['a', 'Ġb', '你好']);
  assert.deepEqual(Array.from(m.get('ints')), [1, -2, 3]);
  assert.ok(m.get('ints') instanceof Int32Array);

  const [tn, te] = h.tensors;
  assert.equal(tn.typeName, 'F32');
  assert.equal(tn.offset, dataOffset);
  assert.equal(te.typeName, 'Q8_0');
  assert.equal(te.offset, dataOffset + 64);
  assert.equal(te.nbytes, 2 * 2 * 34);
  assert.equal(ggufFileSize(h), te.offset + te.nbytes);
  assert.deepEqual(Array.from(readF32Tensor(bytes, tn)), [1, 2, 3, 4]);
  assert.deepEqual(readF32Tensor(bytes, te), q.ref);

  const cfg = qwen3Config(m, h.tensors);
  assert.equal(cfg.headDim, 32);
  assert.equal(cfg.tiedEmbeddings, true);

  // Every strict prefix of the header must request more data.
  for (let n = 0; n < h.dataOffset - 63; n += 7) {
    assert.throws(() => parseGGUFHeader(bytes.subarray(0, n)), (e) => e instanceof NeedMoreDataError && e.needed > n);
  }
  assert.throws(() => parseGGUFHeader(new Uint8Array(16)), /bad magic/);
});

test('splitQ8_0RowMajor and dequantRowQ8_0 match reference dequantization', () => {
  const rows = 3, cols = 96;
  const { data, ref } = makeQ8_0(rows, cols, 7);
  const { q, s } = splitQ8_0RowMajor(data, rows, cols);
  assert.equal(q.length, rows * cols);
  assert.equal(s.length, rows * (cols / 32));
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) assert.equal(q[r * cols + c] * s[r * (cols / 32) + (c >> 5)], ref[r * cols + c]);
    const row = dequantRowQ8_0(data, r * (cols / 32) * 34, cols);
    assert.deepEqual(row, ref.subarray(r * cols, (r + 1) * cols));
  }
  // Works on an unaligned view and into caller-provided buffers.
  const shifted = new Uint8Array(data.length + 1);
  shifted.set(data, 1);
  const dq = new Int8Array(rows * cols), ds = new Float32Array(rows * 3);
  splitQ8_0RowMajor(shifted.subarray(1), rows, cols, dq, ds);
  assert.deepEqual(dq, q);
  assert.deepEqual(ds, s);
});

const MODEL = new URL('../models/Qwen3-0.6B-Q8_0.gguf', import.meta.url);
test('Qwen3-0.6B header parses from a streamed prefix', { skip: existsSync(MODEL) ? false : 'model not downloaded' }, () => {
  const fd = openSync(MODEL, 'r');
  const buf = new Uint8Array(8 << 20);
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  assert.throws(() => parseGGUFHeader(buf.subarray(0, 1 << 20)), NeedMoreDataError);
  const h = parseGGUFHeader(buf);
  assert.equal(h.version, 3);
  assert.equal(h.tensors.length, 2 + 28 * 11);
  assert.equal(ggufFileSize(h), statSync(MODEL).size);
  const cfg = qwen3Config(h.metadata, h.tensors);
  assert.deepEqual(
    { ...cfg, rmsEps: Math.fround(cfg.rmsEps) },
    {
      arch: 'qwen3', nLayers: 28, dim: 1024, nHeads: 16, nKvHeads: 8, headDim: 128, valueDim: 128, hiddenDim: 3072,
      vocabSize: 151936, ropeTheta: 1e6, rmsEps: Math.fround(1e-6), ctxLen: 40960,
      bosId: 151643, eosId: 151645, padId: 151643, tiedEmbeddings: true, fileType: 'Q8_0',
    },
  );
  const q = h.tensorMap.get('blk.0.attn_q.weight');
  assert.deepEqual(q.dims, [1024, 2048]);
  assert.equal(q.typeName, 'Q8_0');
  assert.equal(h.tensorMap.get('blk.0.attn_q_norm.weight').typeName, 'F32');
  assert.equal(h.tensorMap.get('token_embd.weight').typeName, 'Q8_0');
  assert.equal(h.metadata.get('tokenizer.ggml.tokens').length, 151936);
  assert.equal(h.metadata.get('tokenizer.ggml.pre'), 'qwen2');
});
