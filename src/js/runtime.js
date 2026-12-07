// One-stop setup: detect features, load the right wasm build, create the (shared) memory,
// a main-thread instance, the control block and the worker pool.
import { detectFeatures, wasmBuildName, pickVariant, qualifySignedKernel, VARIANTS } from './features.js';
import { loadWasm } from './loader.js';
import { Arena, createMemory } from './alloc.js';
import { Pool } from './pool.js';

export const CTL_BYTES = 512; // see the control-block layout at the top of src/wat/llm.wat
export const CTL_SPIN = 256;
// Barrier spin budget (iterations of an atomic load, ~1-2 ms) before falling back to
// memory.atomic.wait32. Workers spin only inside a wasm call (e.g. one forward pass);
// waking a sleeper costs ~50 us, far more than a matvec on small matrices.

export async function createRuntime({ build, threads, initialMB = 64, maxMB = 2048, spin = 1 << 22, features } = {}) {
  features ??= detectFeatures();
  const buildName = build ?? wasmBuildName(features);
  const shared = !buildName.endsWith('-st');
  const module = await loadWasm(buildName);
  const memory = createMemory({ shared, initialMB, maxMB });
  const instance = await WebAssembly.instantiate(module, { env: { mem: memory, now: () => performance.now() } });
  const arena = new Arena(memory);
  const ctl = arena.alloc(CTL_BYTES, 64);
  arena.u8(ctl, CTL_BYTES).fill(0);
  arena.i32(ctl + CTL_SPIN, 1)[0] = spin;
  const maxThreads = shared ? Math.max(1, threads ?? features.hardwareConcurrency) : 1;
  const pool = shared ? await Pool.create({ module, memory, size: maxThreads }) : null;
  const rt = { features, buildName, shared, module, memory, instance, exports: instance.exports, arena, ctl, pool, maxThreads };
  rt.signed = buildName === 'llm' ? qualifySignedKernel(features, rt) : { ok: false, reason: 'build has no relaxed SIMD' };
  rt.variant = pickVariant(buildName, { signedQualified: rt.signed.ok });
  // Run an export on n threads ('$tid'/'$n' placeholders); falls back to the main thread
  // for non-shared (-st) builds.
  rt.run = (fn, args, n = pool?.threads ?? 1) => pool
    ? pool.run(fn, args, n)
    : Promise.resolve([instance.exports[fn](...args.map((a) => (a === '$tid' ? 0 : a === '$n' ? 1 : a)))]);
  rt.close = () => pool?.terminate();
  return rt;
}

export { VARIANTS };
