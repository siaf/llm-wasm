// One-stop setup: detect features, load the right wasm build, create the (shared) memory,
// a main-thread instance, the control block and the worker pool.
import { detectFeatures, wasmBuildName, pickVariant, qualifySignedKernel, VARIANTS } from './features.js';
import { buildFileName, parseBuildName } from './quants.js';
import { loadWasmBytes } from './loader.js';
import { Arena, createMemory } from './alloc.js';
import { Pool } from './pool.js';

export const CTL_BYTES = 2048; // see the control-block layout at the top of src/wat/llm.wat (incl. 24 steal counters)
export const CTL_SPIN = 256;
// Barrier spin budget (iterations of an atomic load, ~1-2 ms) before falling back to
// memory.atomic.wait32. Workers spin only inside a wasm call (e.g. one forward pass);
// waking a sleeper costs ~50 us, far more than a matvec on small matrices.

export async function createRuntime({ build, set, arch, auto = !build, threads, initialMB = 64, maxMB = 2048, spin = 1 << 22, features } = {}) {
  features ??= detectFeatures();
  // Compile the preferred build; if the engine rejects it (e.g. a SIMD/relaxed/threads opcode it
  // does not support despite the probes) or it is missing, fall back: per-model module -> the
  // all-quants module of the same tier -> the next tier (relaxed -> simd -> scalar).
  let buildName = build ?? wasmBuildName(features, { set, arch }), module, wasmBytes;
  const timings = {}, tick = (k, t0) => { timings[k] = performance.now() - t0; return performance.now(); };
  let t = performance.now();
  const want = parseBuildName(buildName);
  const tiers = ['relaxed', 'simd', 'scalar'];
  const chain = want.prof ? [buildName] : tiers.slice(tiers.indexOf(want.tier)).flatMap((tier) => [...new Set([want.set, 'all'])]
    .map((s) => buildFileName({ set: s, tier, st: want.st, arch: want.arch })));
  for (let i = 0; ; i++) {
    try {
      const bytes = await loadWasmBytes(buildName);
      module = await WebAssembly.compile(bytes);
      wasmBytes = bytes.byteLength;
      break;
    } catch (e) {
      if (!auto || i + 1 >= chain.length) throw e;
      console.warn(`llm.wasm: ${buildName}.wasm failed to load (${e.message}); trying ${chain[i + 1]}`);
      buildName = chain[i + 1];
    }
  }
  t = tick('compileMs', t); // fetch/read + compile
  const shared = !buildName.endsWith('-st');
  let memory = createMemory({ shared, initialMB, maxMB });
  t = tick('memoryMs', t);
  let instance = await WebAssembly.instantiate(module, { env: { mem: memory, now: () => performance.now() } });
  t = tick('instantiateMs', t);
  const arena = new Arena(memory);
  const ctl = arena.alloc(CTL_BYTES, 64);
  arena.u8(ctl, CTL_BYTES).fill(0);
  arena.i32(ctl + CTL_SPIN, 1)[0] = spin;
  const maxThreads = shared ? Math.max(1, threads ?? features.hardwareConcurrency) : 1;
  const pool = shared ? await Pool.create({ module, memory, size: maxThreads }) : null;
  tick('workersMs', t); // spawn + instantiate in every worker
  const rt = { features, buildName, shared, module, wasmBytes, memory, instance, exports: instance.exports, arena, ctl, pool, maxThreads, timings };
  rt.kinds = instance.exports.kinds?.() ?? 1; // bit mask of the matrix kinds (quants.js KIND) with kernels
  const { tier } = parseBuildName(buildName);
  // relaxed_signed only changes the Q8_0 kernels (the 4/6-bit ones need no sign trick)
  rt.signed = tier !== 'relaxed' ? { ok: false, reason: 'build has no relaxed SIMD' }
    : !(rt.kinds & 1) ? { ok: false, reason: 'build has no Q8_0 kernels' } : qualifySignedKernel(features, rt);
  rt.variant = pickVariant(buildName, { signedQualified: rt.signed.ok });
  // Run an export on n threads ('$tid'/'$n' placeholders); falls back to the main thread
  // for non-shared (-st) builds.
  // mod: name of a module added with rt.link (default: the main module).
  const linked = {};
  rt.run = (fn, args, n = pool?.threads ?? 1, mod) => pool
    ? pool.run(fn, args, n, mod)
    : Promise.resolve([(mod ? linked[mod] : instance).exports[fn](...args.map((a) => (a === '$tid' ? 0 : a === '$n' ? 1 : a)))]);
  // Instantiate an extra module (e.g. vision.wasm) on the main thread and in every worker: same memory, imports
  // the main module's exports as "llm" (each worker links to its own instance).
  rt.link = async (name, mod) => {
    linked[name] = await WebAssembly.instantiate(mod, { env: { mem: memory }, llm: instance.exports });
    if (pool) await pool.link(name, mod);
  };
  // Terminate the workers and drop every reference this runtime holds to the module, instance
  // and memory, so the (up to GBs of) wasm memory can be garbage-collected. Idempotent.
  rt.close = async () => {
    const p = pool?.terminate();
    for (const k of ['module', 'memory', 'instance', 'exports', 'pool']) rt[k] = null;
    module = memory = instance = null; // closures share this scope: release it too
    arena.memory = null;
    rt.run = () => Promise.reject(new Error('runtime closed'));
    await p;
  };
  return rt;
}

export { VARIANTS };
