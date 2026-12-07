// Serializes tests that load very large models (Qwen4-35B-A3B: ~22 GB each on the wasm and WebGPU paths) across the
// test files node --test runs in parallel: a directory as an atomic lock, stale after 20 minutes.
import { mkdirSync, rmSync, statSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const LOCK = join(dirname(fileURLToPath(import.meta.url)), '..', 'results', '.heavy-model-lock');

/** Waits for the lock; returns its release function. */
export async function acquireHeavyLock() {
  mkdirSync(dirname(LOCK), { recursive: true });
  for (;;) {
    try {
      mkdirSync(LOCK);
      break;
    } catch (e) {
      if (e.code !== 'EEXIST') throw e;
      try { if (Date.now() - statSync(LOCK).mtimeMs > 20 * 60e3) rmSync(LOCK, { recursive: true, force: true }); } catch {}
      await new Promise((r) => setTimeout(r, 2000));
    }
  }
  return () => rmSync(LOCK, { recursive: true, force: true });
}
