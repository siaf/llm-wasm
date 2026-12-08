// Expert offload (src/js/webgpu-offload.js) parts that run without a GPU: the cache plan under a budget, the host-side
// GPU layout of expert weights, the GPU memory estimate. The offload forward itself is checked on the real model
// (scripts/offload-bench.mjs: greedy tokens = the all-resident run) and its host layout by the WebGPU self-test.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { planOffload, hostLayout } from '../src/js/webgpu-offload.js';
import { gpuLayout } from '../src/js/webgpu.js';
import { estimateGpuMemory, ASSUMED_DISCRETE } from '../src/js/gpu-memory.js';
import { KIND } from '../src/js/quants.js';
import { GGML_TYPE } from '../src/js/gguf.js';

const NE = 256, FF = 512, DIM = 2048, MiB = 2 ** 20, GiB = 2 ** 30;
const stacked = (kind, type, n, cols) => ({ cols, rows: NE * n, chunks: [{ kind }], parts: [{ t: { type, offset: 0 } }] });
const fakeLayers = (n) => Array.from({ length: n }, () => ({
  ge: stacked(KIND.Q4_K, GGML_TYPE.Q4_K, FF, DIM), ue: stacked(KIND.Q4_K, GGML_TYPE.Q4_K, FF, DIM), de: stacked(KIND.Q6_K, GGML_TYPE.Q6_K, DIM, FF),
}));
const perExpert = 2 * gpuLayout(KIND.Q4_K, FF, DIM).q + gpuLayout(KIND.Q6_K, DIM, FF).q + gpuLayout(KIND.Q6_K, DIM, FF).s;

test('planOffload: slots per layer under the budget, whole experts per buffer', () => {
  const layers = fakeLayers(4), fixed = 512 * MiB;
  const budget = fixed + 256 * MiB + 4 * 100 * perExpert + perExpert; // 100 slots each + one spare expert
  const p = planOffload({ layers, NE, ff: FF, dim: DIM, gpuLayout, maxChunk: 128 * MiB, budgetBytes: budget, fixedBytes: fixed });
  assert.equal(p.active, true);
  assert.deepEqual(p.slots, [101, 100, 100, 100]);
  assert.ok(p.poolBytes <= budget - fixed - 256 * MiB + 64 * 12, `pool ${p.poolBytes}`);
  for (const L of layers) {
    for (const M of [L.ge, L.ue, L.de]) {
      assert.ok(M.pool && M.chunks.every((c) => c.size <= 128 * MiB && c.rows % (M === L.de ? DIM : FF) === 0));
      assert.equal(M.chunks.at(-1).row0 + M.chunks.at(-1).rows, M.rows);
    }
    assert.equal(L.xe.length, 3); // the stacked tensors, for the host copies
  }
});

test('planOffload: inactive when everything fits; a clear memory error below the minimum', () => {
  const big = planOffload({ layers: fakeLayers(2), NE, ff: FF, dim: DIM, gpuLayout, maxChunk: GiB, budgetBytes: 64 * GiB, fixedBytes: GiB });
  assert.equal(big.active, false);
  const inf = planOffload({ layers: fakeLayers(2), NE, ff: FF, dim: DIM, gpuLayout, maxChunk: GiB, budgetBytes: Infinity, fixedBytes: GiB });
  assert.equal(inf.active, false);
  assert.throws(() => planOffload({ layers: fakeLayers(2), NE, ff: FF, dim: DIM, gpuLayout, maxChunk: GiB, budgetBytes: 1.3 * GiB, fixedBytes: GiB }),
    (e) => e.code === 'memory' && /too small/.test(e.message));
});

test('hostLayout: GGUF blocks -> the GPU layout (Q6_K, IQ4_XS, Q8_0)', () => {
  const rnd = (n) => Uint8Array.from({ length: n }, (_, i) => (i * 37 + 11) & 255);
  const q6 = rnd(2 * 210), q = new Uint8Array(2 * 208), s = new Uint8Array(4);
  hostLayout(KIND.Q6_K, q6, null, q, 0, s, 0);
  assert.deepEqual(q.subarray(0, 208), q6.subarray(0, 208));
  assert.deepEqual(q.subarray(208), q6.subarray(210, 418));
  assert.deepEqual([...s], [q6[208], q6[209], q6[418], q6[419]]);
  const x = rnd(136), qx = new Uint8Array(144);
  hostLayout(KIND.IQ4_XS, x, null, qx, 0);
  assert.deepEqual(qx.subarray(0, 8), x.subarray(0, 8));
  assert.deepEqual([...qx.subarray(8, 16)], [0, 0, 0, 0, 0, 0, 0, 0]);
  assert.deepEqual(qx.subarray(16), x.subarray(8));
  const q8 = rnd(34), c8 = new Uint8Array(32), d8 = new Uint8Array(2);
  hostLayout(KIND.Q8_0, q8, null, c8, 0, d8, 0);
  assert.deepEqual(c8, q8.subarray(2));
  assert.deepEqual(d8, q8.subarray(0, 2));
});

test('estimateGpuMemory: heaps, unified, assumed discrete, unknown', () => {
  assert.deepEqual(estimateGpuMemory({ vendor: 'nvidia', memoryHeaps: [{ size: 16 * GiB, properties: 1 }, { size: 32 * GiB, properties: 2 }] }).bytes, 16 * GiB);
  assert.equal(estimateGpuMemory({ vendor: 'amd', memoryHeaps: [{ size: 16 * GiB, properties: 3 }] }).unified, true);
  assert.equal(estimateGpuMemory({ vendor: 'apple', architecture: 'metal-3' }).bytes, null);
  assert.equal(estimateGpuMemory({ vendor: 'intel', architecture: 'gen-12lp' }).unified, true);
  assert.equal(estimateGpuMemory({ vendor: 'nvidia', architecture: 'ada' }).bytes, ASSUMED_DISCRETE);
  assert.equal(estimateGpuMemory({ vendor: 'intel', architecture: 'xe-hpg' }).source, 'assumed');
  assert.equal(estimateGpuMemory({ vendor: 'amd', architecture: 'rdna-3' }).bytes, null);
});
