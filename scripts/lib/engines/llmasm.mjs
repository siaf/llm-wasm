// llm.asm (github.com/alesha-pro/llm.asm, 01-qwen3-inference): hand-written x86-64 NASM, static
// zero-libc ELF, Linux only -> runs in WSL2 (a Hyper-V VM) on this Windows machine.
//
// Model: llm.asm reads its own .asmbin. scripts/gguf-to-asmbin.py converts OUR .gguf into
// .asmbin v2 bit for bit (same int8 weights and fp16 scales as every other engine); the adapter
// does it on demand into ~/models/<name>.asmbin (Linux filesystem: /mnt/c is a slower 9p mount).
//
// One measurement = one process: `asm-llm --tokens <prompt ids> -n <gen> -t <N> --temp 0 -c <ctx>
// --print-tokens` under /usr/bin/time -v. llm.asm prints
//   [asm-llm] prefill: P tok in X ms (..)   -> prefill tok/s and TTFT (prompt ids given: no tokenization)
//   [asm-llm] decode : G tok in Y ms (..)   -> the timer starts after the first token is sampled and
//                                              covers G-1 forward passes; we report (G-1)/Y, like ours
//   GEN_TOKENS:<ids>                        -> exact greedy ids
// load = process wall time (date +%s%N around the run) - prefill - decode: exec + mmap + init.
// Peak memory = "Maximum resident set size" (VmHWM; mmapped weight pages count once touched).
// llm.asm has no ignore-EOS flag: generation ends early if the model emits EOS (see genTokens).
import { spawn, spawnSync } from 'node:child_process';
import { basename } from 'node:path';
import { root } from '../common.mjs';

const DISTRO = process.env.LLMASM_DISTRO || 'Ubuntu';
const DIR = process.env.LLMASM_DIR || '/root/llm.asm';
const MODELS = process.env.LLMASM_MODELS || '/root/models';
const BIN = `${DIR}/build/asm-llm`;

export const winToWsl = (p) => {
  const m = /^([A-Za-z]):[\\/](.*)$/.exec(p);
  return m ? `/mnt/${m[1].toLowerCase()}/${m[2].replaceAll('\\', '/')}` : p;
};
const wslArgs = (cmd) => ['-d', DISTRO, '-u', 'root', '-e', 'sh', '-c', cmd];
export const wslSh = (cmd, timeout = 120000) => spawnSync('wsl.exe', wslArgs(cmd), { encoding: 'utf8', windowsHide: true, timeout, maxBuffer: 64 << 20 });
export function wslShAsync(cmd) {
  return new Promise((resolve, reject) => {
    const p = spawn('wsl.exe', wslArgs(cmd), { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    const out = [], err = [];
    p.stdout.on('data', (d) => out.push(d));
    p.stderr.on('data', (d) => err.push(d));
    p.on('error', reject);
    p.on('close', (code) => resolve({ code, stdout: Buffer.concat(out).toString('utf8'), stderr: Buffer.concat(err).toString('utf8') }));
  });
}
export function wslDistros() {
  if (process.platform !== 'win32') return null;
  const r = spawnSync('wsl.exe', ['-l', '-q'], { encoding: 'utf16le', windowsHide: true, timeout: 15000 });
  if (r.error || r.status !== 0) return [];
  return r.stdout.split(/\r?\n/).map((s) => s.replace(/\0/g, '').trim()).filter(Boolean);
}
/** /usr/bin/time -v + wall clock (ns) wrapper for a shell command. */
export const timed = (cmd) => `t0=$(date +%s%N); /usr/bin/time -v ${cmd}; t1=$(date +%s%N); echo WALLNS=$((t1-t0)) >&2`;
const num = (re, s) => { const m = re.exec(s); return m ? Number(m[1]) : null; };
export const parseTime = (stderr) => ({
  maxRssBytes: (num(/Maximum resident set size \(kbytes\): (\d+)/, stderr) ?? 0) * 1024 || null,
  wallMs: (num(/WALLNS=(\d+)/, stderr) ?? 0) / 1e6 || null,
  exit: num(/Exit status: (\d+)/, stderr),
});

export function parseLlmAsm(stdout, stderr) {
  const pre = /prefill:\s*(\d+) tok in ([\d.]+) ms/.exec(stderr);
  const dec = /decode\s*:\s*(\d+) tok in ([\d.]+) ms \([\d.]+ tok\/s, threads=(\d+)\)/.exec(stderr);
  const gen = /GEN_TOKENS:([\d,]*)/.exec(stderr);
  const r = {
    promptTokens: pre ? Number(pre[1]) : null, prefillMs: pre ? Number(pre[2]) : null,
    genTokens: dec ? Number(dec[1]) : null, decodeMs: dec ? Number(dec[2]) : null, threads: dec ? Number(dec[3]) : null,
    ...parseTime(stderr),
    ids: gen && gen[1] ? gen[1].split(',').map(Number) : [],
    text: stdout,
  };
  r.prefillTokS = r.prefillMs ? (r.promptTokens * 1000) / r.prefillMs : null;
  r.decodeTokS = r.decodeMs && r.genTokens > 1 ? ((r.genTokens - 1) * 1000) / r.decodeMs : null;
  r.loadMs = r.wallMs != null && r.prefillMs != null ? Math.max(0, r.wallMs - r.prefillMs - (r.decodeMs ?? 0)) : null;
  return r;
}

export function createLlmAsm() {
  let meta = null;
  const asmbinFor = (model) => `${MODELS}/${basename(model).replace(/\.gguf$/i, '')}.asmbin`;
  async function ensureModel(model) {
    const target = asmbinFor(model);
    if (wslSh(`test -s '${target}' && echo ok`).stdout.trim() === 'ok') return target;
    const conv = await wslShAsync(`mkdir -p '${MODELS}' && python3 '${winToWsl(root)}/scripts/gguf-to-asmbin.py' '${winToWsl(model)}' '${target}' --llmasm-dir '${DIR}'`);
    if (conv.code !== 0) throw new Error(`gguf-to-asmbin failed: ${conv.stderr.slice(-1500)}${conv.stdout.slice(-500)}`);
    return target;
  }
  const idsArg = (promptIds) => {
    if (!promptIds?.length || promptIds.some((x) => !Number.isInteger(x))) throw new Error('llm.asm adapter needs promptIds (integer token ids)');
    return promptIds.join(',');
  };
  async function runOnce({ asmbin, promptIds, gen, threads, ctx }) {
    const t = threads === 'auto' ? '' : `-t ${threads | 0}`;
    // WSL2 reclaims its page cache when idle (autoMemoryReclaim): read the file once, untimed, so llm.asm
    // starts from a warm cache like the Windows engines do (the Windows file cache keeps the .gguf)
    const r = await wslShAsync(`cat '${asmbin}' > /dev/null; ${timed(`'${BIN}' -m '${asmbin}' --tokens ${idsArg(promptIds)} -n ${gen | 0} ${t} --temp 0 -c ${ctx | 0} --print-tokens`)}`);
    const p = parseLlmAsm(r.stdout, r.stderr);
    if (r.code !== 0 || p.exit !== 0 || p.prefillMs == null) p.error = `asm-llm failed (code ${r.code}): ${r.stderr.slice(-1200)}`;
    return p;
  }

  return {
    name: 'llmasm', label: 'llm.asm (native asm, WSL2)', kind: 'native',
    async probe() {
      if (process.platform !== 'win32') return { available: false, reason: 'this adapter drives llm.asm through wsl.exe (Windows host)' };
      const d = wslDistros();
      if (!d?.length) return { available: false, reason: 'pending WSL2 (no WSL distribution installed)' };
      if (!d.includes(DISTRO)) return { available: false, reason: `WSL distro ${DISTRO} not found (have ${d.join(', ')}; set LLMASM_DISTRO)` };
      const r = wslSh(`cd '${DIR}' && test -x '${BIN}' && git log -1 --format='%h %cs' && ls build/.cfg_q8_* | head -1 && stat -c %s '${BIN}' `
        + `&& size -A '${BIN}' | awk '/^\\.(text|rodata|data|bss) /{printf "%s=%s ", $1, $2}' && echo && gzip -9 -c '${BIN}' | wc -c && uname -r && nproc && nasm -v`);
      if (r.status !== 0) return { available: false, reason: `llm.asm not built at ${BIN} (cd ${DIR} && make inference FAST_Q8=1): ${r.stderr.trim().slice(0, 200)}` };
      const [commit, stamp, size, sections, gz, kernel, nproc, nasm] = r.stdout.trim().split('\n');
      const cfg = /cfg_q8_(\d)_avx1_(\d)_sse2_(\d)/.exec(stamp ?? '');
      meta = {
        commit, build: cfg ? `FAST_Q8=${cfg[1]} AVX1=${cfg[2]} SSE2=${cfg[3]}` : stamp, binaryBytes: Number(size), binaryGzipBytes: Number(gz),
        sections: sections.trim(), kernel: `WSL2 ${kernel}`, vcpus: Number(nproc), nasm, distro: DISTRO,
      };
      return { available: true, version: `llm.asm ${commit} (${meta.build}, ${meta.nasm}), ${meta.kernel}`, ...meta };
    },
    sizes() {
      if (!meta) return null;
      return {
        files: [{ name: BIN, bytes: meta.binaryBytes, gzipBytes: meta.binaryGzipBytes }], bytes: meta.binaryBytes, gzipBytes: meta.binaryGzipBytes,
        note: `build/asm-llm, stripped static ELF, no libc (${meta.build}; ${meta.sections}): forward pass + int8 kernels, BPE tokenizer, Qwen3 chat template, greedy + temperature/top-p sampling, clone/futex thread pool, interactive chat loop`,
      };
    },
    /** One generation in a fresh process (weights mmapped from the WSL page cache). */
    async bench({ model, threads, promptIds, gen, ctx }) {
      const asmbin = await ensureModel(model);
      const p = await runOnce({ asmbin, promptIds, gen, threads, ctx });
      return {
        engine: 'llmasm', error: p.error, prefillTokS: p.prefillTokS, decodeTokS: p.decodeTokS, ttftMs: p.prefillMs, loadMs: p.loadMs,
        threadsUsed: p.threads, promptTokens: p.promptTokens, genTokens: p.genTokens,
        ids: p.ids, idsSource: 'exact', text: p.text,
        memory: { peakWs: p.maxRssBytes, peakPriv: null },
        raw: { prefillMs: p.prefillMs, decodeMs: p.decodeMs, wallMs: p.wallMs, asmbin },
      };
    },
    /** Lifecycle: -n 1 with a short prompt (process start + mmap + init, TTFT, peak RSS). */
    async load({ model, ctx, threads = 'auto', promptIds }) {
      const asmbin = await ensureModel(model);
      const p = await runOnce({ asmbin, promptIds, gen: 1, threads, ctx });
      const st = wslSh(`stat -c %s '${asmbin}'`).stdout.trim();
      return { code: p.error ? 1 : 0, error: p.error, wallMs: p.wallMs, loadMs: p.loadMs, ttftMs: p.prefillMs, threads: p.threads, peakWs: p.maxRssBytes, peakPriv: null, asmbinBytes: Number(st) || null };
    },
    info: () => ({ ...meta, models: MODELS }),
  };
}

/**
 * Native llama.cpp INSIDE WSL2 (Linux release build, same b13041 commit; GCC instead of the Windows
 * build's Clang), llama-bench only: quantifies the VM overhead the llm.asm numbers carry.
 * Model: ~/models/<file>.gguf (copied from Windows on first use).
 */
export function createLlamaCppWsl({ dir = process.env.LLAMACPP_WSL_DIR || '/root/llama.cpp/llama-b13041' } = {}) {
  let version = null, backend = null;
  async function ensureGguf(model) {
    const target = `${MODELS}/${basename(model)}`;
    if (wslSh(`test -s '${target}' && echo ok`).stdout.trim() === 'ok') return target;
    const r = await wslShAsync(`mkdir -p '${MODELS}' && cp '${winToWsl(model)}' '${target}'`);
    if (r.code !== 0) throw new Error(`copy to WSL failed: ${r.stderr}`);
    return target;
  }
  return {
    name: 'llamacppwsl', label: 'llama.cpp (native CPU, WSL2)', kind: 'native',
    async probe() {
      if (process.platform !== 'win32' || !wslDistros()?.includes(DISTRO)) return { available: false, reason: 'needs WSL2' };
      const r = wslSh(`cd '${dir}' && ./llama-cli --version 2>&1 | tail -2 && ./llama-bench --help 2>&1 | grep 'loaded CPU backend'`);
      if (r.status !== 0) return { available: false, reason: `llama.cpp Linux build not found in ${dir} (set LLAMACPP_WSL_DIR)` };
      version = `${(/version:\s*(.+)/.exec(r.stdout)?.[1] ?? '').trim()} ${(/built with (.+)/.exec(r.stdout)?.[1] ?? '').trim()}`.trim();
      backend = /([\w-]+\.so)/.exec(r.stdout)?.[1] ?? null;
      return { available: true, version: `${version}, WSL2`, backend };
    },
    sizes: () => null,
    async bench({ model, threads, gen, benchReps = 3, nPrompt = 128 }) {
      const gguf = await ensureGguf(model);
      const t = threads === 'auto' ? '' : `-t ${threads | 0}`;
      const r = await wslShAsync(`cat '${gguf}' > /dev/null; cd '${dir}' && ./llama-bench -m '${gguf}' -p ${nPrompt | 0} -n ${gen | 0} ${t} -r ${benchReps | 0} -o json`);
      try {
        const rows = JSON.parse(r.stdout.slice(r.stdout.indexOf('[')));
        const pp = rows.find((x) => x.n_prompt > 0 && x.n_gen === 0), tg = rows.find((x) => x.n_gen > 0 && x.n_prompt === 0);
        return {
          engine: 'llamacppwsl', prefillTokS: pp.avg_ts, decodeTokS: tg.avg_ts, threadsUsed: pp.n_threads,
          bench: { pp: { avg: pp.avg_ts, samples: pp.samples_ts }, tg: { avg: tg.avg_ts, samples: tg.samples_ts }, reps: benchReps, backend },
        };
      } catch (e) {
        return { engine: 'llamacppwsl', error: `llama-bench (WSL) output not parsed: ${e.message}\n${r.stderr.slice(-1500)}` };
      }
    },
    info: () => ({ dir, version, backend }),
  };
}
