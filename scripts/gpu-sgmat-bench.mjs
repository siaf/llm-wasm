// Measurement only: GEMM TFLOPS of WebGPU subgroup-matrix kernels (Chrome's `chromium-experimental-subgroup-matrix`,
// needs --enable-unsafe-webgpu) against a scalar register-tiled kernel, in the installed Chrome. C = A·B, all
// row-major; M = tokens, N = output rows, K = input size. Prints the adapter's subgroup-matrix configs, then TFLOPS and
// the max error vs a CPU reference (256 sampled outputs, relative to the largest |ref|) per variant and shape.
// Variants that the device rejects (e.g. mixed f16 -> f32 on Metal) are listed with their error.
// usage: node scripts/gpu-sgmat-bench.mjs [--shapes 128x4096x1024,128x1024x2048,...] [--runs 2] [--out name]
//   --out writes results/<name>.json. Default shapes: the Qwen3-0.6B and 1.7B projections at 128 tokens.
import { createRequire } from 'node:module';
import { writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const { chromium } = createRequire(join(root, 'package.json'))('playwright');
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const shapes = arg('shapes', '128x4096x1024,128x1024x2048,128x6144x1024,128x1024x3072,128x4096x2048,128x2048x2048,128x12288x2048,128x2048x6144')
  .split(',').map((s) => s.split('x').map(Number));
const runs = Number(arg('runs', 2)), out = arg('out', null);

const browser = await chromium.launch({ channel: 'chrome', headless: false, args: ['--enable-unsafe-webgpu'] });
const page = await browser.newPage();
await page.route('http://localhost:9/**', (r) => r.fulfill({ contentType: 'text/html', body: '<html></html>' }));
await page.goto('http://localhost:9/sgmat.html'); // localhost: a secure context for WebGPU, no server needed

const bench = async (shapes) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const info = adapter.info;
  const configs = [...(info.subgroupMatrixConfigs || [])].map((c) => ({ componentType: c.componentType, resultComponentType: c.resultComponentType, M: c.M, N: c.N, K: c.K }));
  const want = ['chromium-experimental-subgroup-matrix', 'shader-f16', 'subgroups'];
  const missing = want.filter((f) => !adapter.features.has(f));
  const meta = { vendor: info.vendor, architecture: info.architecture, subgroupMinSize: info.subgroupMinSize, subgroupMaxSize: info.subgroupMaxSize, configs, missing };
  if (missing.length) return { meta, rows: [] };
  const dev = await adapter.requestDevice({ requiredFeatures: want, requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });

  // One subgroup computes TM×TN 8×8 result blocks; a workgroup is SGM×SGN subgroups. Staged: A and B tiles of depth BK
  // go through workgroup memory (where a quantized kernel would dequantize); otherwise the matrices load from storage.
  // Load/store offsets must be subgroup-uniform, hence @builtin(subgroup_id).
  const sgmat = ({ T, R = T, TM, TN, SGM, SGN, staged = false, BK = 16 }) => {
    const BM = SGM * TM * 8, BN = SGN * TN * 8, nthr = SGM * SGN * 32, body = [];
    const ld = (kind, src, off, stride) => `subgroupMatrixLoad<subgroup_matrix_${kind}<${T},8,8>, row_major>(&${src}, ${off}, ${stride})`;
    for (let kk = 0; kk < BK; kk += 8) {
      for (let i = 0; i < TM; i++) body.push(`let a${i}_${kk} = ${staged ? ld('left', 'sA', `(sm + ${i * 8}u) * ${BK}u + ${kk}u`, `${BK}u`) : ld('left', 'A', `(row0 + ${i * 8}u) * K + k + ${kk}u`, 'K')};`);
      for (let j = 0; j < TN; j++) body.push(`let b${j}_${kk} = ${staged ? ld('right', 'sB', `${kk}u * ${BN}u + sn + ${j * 8}u`, `${BN}u`) : ld('right', 'B', `(k + ${kk}u) * N + col0 + ${j * 8}u`, 'N')};`);
      for (let i = 0; i < TM; i++) for (let j = 0; j < TN; j++) body.push(`c${i}_${j} = subgroupMatrixMultiplyAccumulate(a${i}_${kk}, b${j}_${kk}, c${i}_${j});`);
    }
    const blocks = [];
    for (let i = 0; i < TM; i++) for (let j = 0; j < TN; j++) blocks.push([i, j]);
    const stage = staged ? `
    workgroupBarrier();
    for (var t = lid * 4u; t < ${BM * BK}u; t += ${nthr * 4}u) { let g = (wr + t / ${BK}u) * K + k + t % ${BK}u; for (var q = 0u; q < 4u; q++) { sA[t + q] = A[g + q]; } }
    for (var t = lid * 4u; t < ${BK * BN}u; t += ${nthr * 4}u) { let g = (k + t / ${BN}u) * N + wc + t % ${BN}u; for (var q = 0u; q < 4u; q++) { sB[t + q] = B[g + q]; } }
    workgroupBarrier();` : '';
    return { name: `sgmat ${T}->${R} ${BM}x${BN}${staged ? ` staged bk${BK}` : ''} (${TM}x${TN} blocks, ${SGM}x${SGN} subgroups)`, T, R, BM, BN, code: `enable f16;
enable chromium_experimental_subgroup_matrix;
@group(0) @binding(0) var<storage, read> A: array<${T}>;
@group(0) @binding(1) var<storage, read> B: array<${T}>;
@group(0) @binding(2) var<storage, read_write> C: array<${R}>;
@group(0) @binding(3) var<uniform> dims: vec4u;
${staged ? `var<workgroup> sA: array<${T}, ${BM * BK}>;\nvar<workgroup> sB: array<${T}, ${BK * BN}>;` : ''}
@compute @workgroup_size(${nthr})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(subgroup_id) sg: u32) {
  let N = dims.y; let K = dims.z;
  let sm = (sg / ${SGN}u) * ${TM * 8}u; let sn = (sg % ${SGN}u) * ${TN * 8}u;
  let wr = wg.y * ${BM}u; let wc = wg.x * ${BN}u;
  let row0 = wr + sm; let col0 = wc + sn;
  ${blocks.map(([i, j]) => `var c${i}_${j} = subgroup_matrix_result<${R},8,8>();`).join('\n  ')}
  for (var k = 0u; k < K; k += ${BK}u) {${stage}
    ${body.join('\n    ')}
  }
  ${blocks.map(([i, j]) => `subgroupMatrixStore<row_major>(&C, (row0 + ${i * 8}u) * N + col0 + ${j * 8}u, c${i}_${j}, N);`).join('\n  ')}
}` };
  };
  // Scalar baseline: 64×64 tile, 256 threads, 4×4 outputs per thread, BK 16, f32 accumulation.
  const scalar = (T) => ({ name: `scalar ${T}-in f32-acc 64x64`, T, R: T, BM: 64, BN: 64, code: `enable f16;
@group(0) @binding(0) var<storage, read> A: array<${T}>;
@group(0) @binding(1) var<storage, read> B: array<${T}>;
@group(0) @binding(2) var<storage, read_write> C: array<${T}>;
@group(0) @binding(3) var<uniform> dims: vec4u;
var<workgroup> sA: array<f32, 1024>;
var<workgroup> sB: array<f32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let N = dims.y; let K = dims.z;
  let tr = (lid / 16u) * 4u; let tc = (lid % 16u) * 4u;
  let wr = wg.y * 64u; let wc = wg.x * 64u;
  var acc: array<array<f32, 4>, 4>;
  for (var k = 0u; k < K; k += 16u) {
    workgroupBarrier();
    for (var t = lid; t < 1024u; t += 256u) {
      sA[(t % 16u) * 64u + t / 16u] = f32(A[(wr + t / 16u) * K + k + t % 16u]);
      sB[t] = f32(B[(k + t / 64u) * N + wc + t % 64u]);
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      var av: array<f32, 4>; var bv: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { av[i] = sA[kk * 64u + tr + i]; bv[i] = sB[kk * 64u + tc + i]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i][j] = fma(av[i], bv[j], acc[i][j]); } }
    }
  }
  for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { C[(wr + tr + i) * N + wc + tc + j] = ${T}(acc[i][j]); } }
}` });
  const variants = [scalar('f32'), scalar('f16'),
    ...[[4, 4], [2, 2], [2, 4], [4, 2]].map(([TM, TN]) => sgmat({ T: 'f32', TM, TN, SGM: 2, SGN: 2 })),
    ...[[4, 4], [2, 2], [2, 4]].map(([TM, TN]) => sgmat({ T: 'f32', TM, TN, SGM: 2, SGN: 2, staged: true })),
    sgmat({ T: 'f16', TM: 4, TN: 4, SGM: 2, SGN: 2 }), sgmat({ T: 'f16', R: 'f32', TM: 4, TN: 4, SGM: 2, SGN: 2 })];

  const f2h = (() => { const f = new Float32Array(1), u = new Uint32Array(f.buffer); return (x) => { f[0] = x; const b = u[0], s = (b >>> 16) & 0x8000, e = ((b >>> 23) & 0xff) - 112; return e <= 0 ? s : s | (e << 10) | (((b & 0x7fffff) + 0x1000) >>> 13); }; })();
  const h2f = (h) => { const s = h & 0x8000 ? -1 : 1, e = (h >>> 10) & 31, m = h & 1023; return e === 0 ? s * m * 2 ** -24 : s * (1 + m / 1024) * 2 ** (e - 15); };
  const rnd = (n, seed) => { const x = new Float32Array(n); let s = seed; for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) >>> 0; x[i] = (s >>> 8) / 16777216 - 0.5; } return x; };
  const rows = [];
  for (const [M, N, K] of shapes) {
    const host = { f32: [rnd(M * K, 1), rnd(K * N, 2)] };
    host.f16 = host.f32.map((x) => Uint16Array.from(x, f2h));
    const ref = { f32: host.f32, f16: host.f16.map((x) => Float32Array.from(x, h2f)) };
    const buf = {};
    for (const T of ['f32', 'f16']) buf[T] = host[T].map((d) => { const b = dev.createBuffer({ size: d.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(b, 0, d); return b; });
    const dims = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(dims, 0, new Uint32Array([M, N, K, 0]));
    for (const v of variants) {
      const row = { shape: `${M}x${N}x${K}`, name: v.name };
      dev.pushErrorScope('validation');
      const mod = dev.createShaderModule({ code: v.code });
      const cerr = (await mod.getCompilationInfo()).messages.find((m) => m.type === 'error');
      let pipe;
      try { pipe = cerr ? null : await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } }); } catch (e) { row.error = e.message; }
      await dev.popErrorScope();
      if (!pipe) { row.error = (row.error || cerr?.message || 'pipeline failed').replace(/\s*- While[\s\S]*/, '').replace(/\s+/g, ' ').trim(); rows.push(row); continue; }
      const C = dev.createBuffer({ size: M * N * (v.R === 'f16' ? 2 : 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [...buf[v.T], C, dims].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      const run = async (n) => {
        const e = dev.createCommandEncoder(), p = e.beginComputePass();
        p.setPipeline(pipe); p.setBindGroup(0, bg);
        for (let i = 0; i < n; i++) p.dispatchWorkgroups(Math.ceil(N / v.BN), Math.ceil(M / v.BM));
        p.end(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone();
      };
      await run(5);
      // wall time of 100 back-to-back dispatches (coarse timers need the batch); median of 5
      const ts = [];
      for (let r = 0; r < 5; r++) { const t0 = performance.now(); await run(100); ts.push((performance.now() - t0) / 100); }
      ts.sort((a, b) => a - b);
      const rb = dev.createBuffer({ size: C.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const e = dev.createCommandEncoder(); e.copyBufferToBuffer(C, 0, rb, 0, C.size); dev.queue.submit([e.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const got = v.R === 'f16' ? Float32Array.from(new Uint16Array(rb.getMappedRange()), h2f) : new Float32Array(rb.getMappedRange().slice(0));
      rb.unmap(); rb.destroy(); C.destroy();
      const [Ar, Br] = ref[v.T];
      let maxErr = 0, refMax = 0;
      for (let s = 0; s < 256; s++) {
        const i = (s * 7919) % M, j = (s * 104729) % N;
        let r = 0; for (let q = 0; q < K; q++) r += Ar[i * K + q] * Br[q * N + j];
        maxErr = Math.max(maxErr, Math.abs(got[i * N + j] - r)); refMax = Math.max(refMax, Math.abs(r));
      }
      rows.push({ ...row, ms: +ts[2].toFixed(4), tflops: +(2 * M * N * K / ts[2] / 1e9).toFixed(2), relErr: +(maxErr / refMax).toExponential(2) });
    }
    for (const b of [...buf.f32, ...buf.f16, dims]) b.destroy();
  }
  dev.destroy();
  return { meta, rows };
};

const results = [];
try {
  for (let r = 0; r < runs; r++) results.push(await page.evaluate(bench, shapes));
} finally { await browser.close(); }
const { meta } = results[0];
console.log(JSON.stringify(meta));
if (meta.missing.length) { console.log(`missing features: ${meta.missing.join(', ')} (Chrome with --enable-unsafe-webgpu?)`); process.exit(1); }
// min TFLOPS over runs per (shape, variant): the conservative figure on a busy machine
const best = new Map();
for (const { rows } of results) for (const row of rows) {
  const k = `${row.shape}|${row.name}`, prev = best.get(k);
  if (!prev || (row.tflops ?? -1) < (prev.tflops ?? Infinity)) best.set(k, row);
}
const byShape = Map.groupBy([...best.values()], (r) => r.shape);
for (const [shape, rows] of byShape) {
  console.log(`\n${shape} (MxNxK)`);
  for (const r of rows) console.log(`  ${r.name.padEnd(56)} ${r.error ? `error: ${r.error}` : `${String(r.tflops).padStart(6)} TFLOPS  relErr ${r.relErr}`}`);
}
if (out) writeFileSync(join(root, 'results', `${out}.json`), JSON.stringify({ date: new Date().toISOString(), runs, meta, rows: [...best.values()] }, null, 1) + '\n');
