// llm.asm (github.com/alesha-pro/llm.asm): hand-written x86-64 assembly, Linux only -> runs in WSL2.
//
// Pending: WSL2 is not installed on the benchmark machine yet. The adapter already has the shape
// the harness expects, so plugging it in later means filling in bench():
//   - probe(): WSL with a distro + the llm.asm binary (env LLMASM_DIR inside WSL, default ~/llm.asm)
//   - bench({model, threads, promptFile, gen, ctx}) must return
//       {prefillTokS, decodeTokS, ttftMs, loadMs, threadsUsed, text, ids?, idsSource, memory: {peakWs}}
//     (the model is reachable from WSL as /mnt/c/...; peak RSS e.g. via `/usr/bin/time -v`).
import { spawnSync } from 'node:child_process';

function wslDistros() {
  if (process.platform !== 'win32') return null;
  const r = spawnSync('wsl.exe', ['-l', '-q'], { encoding: 'utf16le', windowsHide: true, timeout: 15000 });
  if (r.error || r.status !== 0) return [];
  return r.stdout.split(/\r?\n/).map((s) => s.replace(/\0/g, '').trim()).filter(Boolean);
}

export function createLlmAsm() {
  return {
    name: 'llmasm', label: 'llm.asm (native x86-64 asm, WSL2)', kind: 'native',
    async probe() {
      if (process.platform === 'linux') return { available: false, reason: 'llm.asm adapter not implemented yet (see scripts/lib/engines/llmasm.mjs)' };
      const d = wslDistros();
      if (!d?.length) return { available: false, reason: 'pending WSL2 (no WSL distribution installed)' };
      return { available: false, reason: `WSL distro found (${d.join(', ')}), but the llm.asm adapter is not implemented yet (see scripts/lib/engines/llmasm.mjs)` };
    },
    sizes: () => null,
    async bench() { throw new Error('llm.asm adapter: not implemented (pending WSL2)'); },
  };
}
