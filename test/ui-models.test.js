import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, openAsBlob } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ggufBytes } from './fixtures/gguf-writer.js';
import { quantFromName, quickVerdict, checkModel, readGGUFHeader, blobRangeReader, estimateMemory, CATALOG, sourceLabel, hfFileUrl } from '../web/models.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

test('quantization tag and quick verdicts from file names', () => {
  assert.equal(quantFromName('Qwen3-0.6B-Q8_0.gguf'), 'Q8_0');
  assert.equal(quantFromName('Llama-3.2-1B-Instruct-Q4_K_M.gguf'), 'Q4_K_M');
  assert.equal(quantFromName('model-IQ4_XS.gguf'), 'IQ4_XS');
  assert.equal(quantFromName('qwen3-1.7b-f16.gguf'), 'F16');
  assert.equal(quantFromName('my-model.gguf'), null);
  assert.equal(quickVerdict('Qwen3-0.6B-Q8_0.gguf').ok, null);
  assert.equal(quickVerdict('Qwen3-0.6B-Q4_K_M.gguf').ok, null);
  assert.equal(quickVerdict('Qwen3-0.6B-Q4_0.gguf').ok, null);
  assert.equal(quickVerdict('Qwen3-0.6B-Q6_K.gguf').ok, null);
  assert.match(quickVerdict('Qwen3-0.6B-IQ4_XS.gguf').reason, /IQ4_XS isn't supported yet/);
  assert.equal(quickVerdict('Qwen3-0.6B-Q4_K_S.gguf').ok, null); // Q4_K + Q5_K tensors (Q5_K kernels since M5)
  assert.match(quickVerdict('Qwen3-0.6B-UD-Q4_K_XL.gguf').reason, /Q4_K_XL isn't supported yet/);
  assert.equal(quickVerdict('x-Q8_0-00001-of-00002.gguf').ok, false);
  assert.equal(quickVerdict('mmproj-model-f16.gguf').ok, false);
  assert.match(quickVerdict('Qwen3.5-0.8B-mmproj-F16.gguf').reason, /Vision projector.*coming soon/);
});

test('header check: wrong architecture, unsupported weight types, not GGUF', async () => {
  const llama = new Blob([ggufBytes({ 'general.architecture': 'llama' })]);
  llama.name = 'Llama-Q8_0.gguf';
  const rl = await checkModel(llama);
  assert.match(rl.reason, /llama architecture isn't supported/);
  // a big llama header is rejected from the first 64 KB
  const bigLlama = new Blob([ggufBytes({ 'general.architecture': 'llama', pad: 'x'.repeat(5e6) })]);
  const rb = await checkModel(Object.assign(bigLlama, { name: 'big-Q8_0.gguf' }));
  assert.match(rb.reason, /llama architecture/);
  assert.equal(rb.bytesRead, 64 * 1024);
  const q5 = new Blob([ggufBytes(
    { 'general.architecture': 'qwen3', 'qwen3.block_count': 1, 'qwen3.embedding_length': 64, 'qwen3.attention.head_count': 2, 'qwen3.feed_forward_length': 128 },
    [{ name: 'token_embd.weight', dims: [256, 100], type: 11 }, { name: 'output_norm.weight', dims: [64], type: 0 }],
  )]);
  const r = await checkModel(q5);
  assert.equal(r.ok, false);
  assert.match(r.reason, /Q3_K weights aren't supported yet/);
  assert.match((await checkModel(new Blob([new Uint8Array(64)]))).reason, /Not a GGUF file/);
});

test('header reader asks for more bytes incrementally', async () => {
  const bytes = ggufBytes({ 'general.architecture': 'qwen3', big: 'x'.repeat(300000) });
  const calls = [];
  const read = async (s, e) => { calls.push([s, e]); return bytes.subarray(s, e); };
  const { header } = await readGGUFHeader(read, { size: bytes.length, first: 1000 });
  assert.equal(header.metadata.get('big').length, 300000);
  assert.ok(calls.length >= 2 && calls.every(([s], i) => i === 0 || s === calls[i - 1][1]), JSON.stringify(calls));
});

for (const entry of CATALOG) {
  const file = join(root, 'models', entry.file);
  test(`catalog ${entry.name}: header check matches the catalog entry`, { skip: !existsSync(file) && 'model not downloaded' }, async () => {
    const blob = await openAsBlob(file);
    const r = await checkModel(Object.assign(blob, { name: entry.file }));
    assert.equal(r.ok, true, r.reason);
    for (const k of Object.keys(entry.cfg)) assert.deepEqual(r.cfg[k], entry.cfg[k], k);
    const { header } = await readGGUFHeader(blobRangeReader(blob), { size: blob.size });
    assert.ok(header.dataOffset < 12 * 2 ** 20); // Qwen3.5: ~9 MB (248k-token vocabulary + merges)
  });
}

test('repo verdicts from search metadata: architecture, non-chat models, size', async () => {
  const { repoVerdict } = await import('../web/models.js');
  assert.match(repoVerdict({ id: 'a/Qwen4-35B-A3B-GGUF', arch: 'qwen4exp', tags: [] }).reason, /qwen4exp architecture/);
  assert.equal(repoVerdict({ id: 'unsloth/Qwen3.5-0.8B-GGUF', arch: 'qwen35', tags: [], params: 8e8 }).ok, null);
  assert.match(repoVerdict({ id: 'Qwen/Qwen3-Embedding-0.6B-GGUF', arch: 'qwen3', tags: [] }).reason, /Embedding \/ reranker model/);
  assert.match(repoVerdict({ id: 'x/Qwen3-TTS-12Hz-0.6B-GGUF', arch: 'qwen3', tags: [] }).reason, /Speech model/);
  assert.match(repoVerdict({ id: 'x/y', arch: 'qwen3', tags: [], pipeline: 'feature-extraction' }).reason, /not a chat model/);
  const big = repoVerdict({ id: 'x/Qwen3-8B-GGUF', arch: 'qwen3', tags: [], params: 8.19e9 });
  assert.equal(big.near, true);
  assert.deepEqual(repoVerdict({ id: 'Qwen/Qwen3-0.6B-GGUF', arch: 'qwen3', tags: [], params: 7.5e8 }), { ok: null, large: false });
});

test('memory estimates and labels', () => {
  const small = estimateMemory(CATALOG[0].cfg, 4096), big = estimateMemory(CATALOG[1].cfg);
  assert.ok(small.bytes > 1.0e9 && small.bytes < 1.3e9, String(small.bytes));
  assert.ok(big.ctx <= 4096 && big.bytes > 1.9e9, JSON.stringify(big));
  // 4-bit catalog entries: weights from the Q4_K_M type mix (Q4_K + Q6_K), 4096 ctx fits the 2 GiB target for 1.7B
  const q4 = CATALOG.filter((e) => e.quant === 'Q4_K_M').map((e) => estimateMemory(e.cfg, 4096));
  assert.ok(q4[0].bytes < small.bytes - 220e6, JSON.stringify(q4[0]));
  assert.ok(q4[1].ctx === 4096 && q4[1].bytes < 1.75e9, JSON.stringify(q4[1]));
  assert.equal(sourceLabel(hfFileUrl('Qwen/Qwen3-0.6B-GGUF', 'a.gguf'), 'http://localhost:1'), 'Qwen/Qwen3-0.6B-GGUF');
  assert.equal(sourceLabel('/models/a.gguf', 'http://localhost:1'), 'this server');
});
