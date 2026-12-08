// Native llama.cpp adapter (CPU build, or a GPU build with `ngl` layers offloaded, e.g. the Vulkan
// build with -ngl 99): llama-bench for pp/tg throughput, llama-completion for the greedy text, TTFT,
// load time and peak memory of one real generation.
import { spawn } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { root, fileInfo, sumFiles } from '../common.mjs';
import { startMonitor } from '../procmon.mjs';

const exe = (dir, name) => join(dir, process.platform === 'win32' ? `${name}.exe` : name);

function run(cmd, args) {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, args, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    const out = [], err = [];
    p.stdout.on('data', (d) => out.push(d));
    p.stderr.on('data', (d) => err.push(d));
    p.on('error', reject);
    const t0 = performance.now();
    p.on('close', (code) => resolve({ code, wallMs: performance.now() - t0, stdout: Buffer.concat(out).toString('utf8'), stderr: Buffer.concat(err).toString('utf8') }));
  });
}

const num = (re, s) => { const m = re.exec(s); return m ? Number(m[1]) : null; };
/** common_perf_print lines of llama-completion's log. */
function perf(log) {
  const lines = log.split(/\r?\n/);
  const line = (re) => lines.find((l) => re.test(l)) ?? '';
  const pe = line(/prompt eval time =/), ev = line(/[^t] eval time =/), ld = line(/load time =/);
  return {
    loadMs: num(/load time =\s*([\d.]+) ms/, ld),
    promptMs: num(/time =\s*([\d.]+) ms/, pe), promptTokS: num(/([\d.]+) tokens per second/, pe),
    evalMs: num(/time =\s*([\d.]+) ms/, ev), evalTokS: num(/([\d.]+) tokens per second/, ev), evalRuns: num(/\/\s*(\d+) runs/, ev),
    threads: num(/system_info: n_threads = (\d+)/, log),
  };
}
// started before the process is spawned (PowerShell takes ~0.5 s to start), so no sample is missed
const watchNative = () => startMonitor({ names: ['llama-completion'], intervalMs: 100 });
const backendOf = (log) => /loaded CPU backend from .*?([\w-]+\.(?:dll|so|dylib))/.exec(log)?.[1] ?? null;
const gpuOf = (log) => /ggml_vulkan: 0 = (.+)/.exec(log)?.[1]?.trim() ?? /ggml_metal_device_init: GPU name:\s*(.+)/.exec(log)?.[1]?.trim() ?? /Device 0: (.+)/.exec(log)?.[1]?.trim() ?? null;

export function createLlamaCpp({ dir = process.env.LLAMA_CPP_DIR || join(root, 'tools', 'llama.cpp'), name = 'llamacpp', label = 'llama.cpp (native CPU)', ngl = null } = {}) {
  let backend = null, cpuFeatures = null, gpu = null;
  const gArgs = ngl != null ? ['-ngl', String(ngl)] : [];
  return {
    name, label, kind: 'native', gpu: ngl != null && ngl > 0,

    async probe() {
      if (!existsSync(exe(dir, 'llama-bench')) || !existsSync(exe(dir, 'llama-completion'))) {
        return { available: false, reason: `llama-bench / llama-completion not found in ${dir} (set LLAMA_CPP_DIR)` };
      }
      const v = await run(exe(dir, 'llama-cli'), ['--version']).catch(() => null);
      const text = (v?.stdout ?? '') + (v?.stderr ?? '');
      const h = await run(exe(dir, 'llama-bench'), ['--help']).catch(() => null);
      backend = backendOf((h?.stdout ?? '') + (h?.stderr ?? ''));
      const version = `${(/version:\s*(.+)/.exec(text)?.[1] ?? '').trim()} ${(/built with (.+)/.exec(text)?.[1] ?? '').trim()}`.trim();
      return { available: true, version, build: /build (\d+)/.exec(text)?.[1] ?? null, backend };
    },

    sizes() {
      const all = readdirSync(dir).filter((f) => /\.(exe|dll|so|dylib)$/i.test(f));
      const want = ['llama-completion.exe', 'llama-completion-impl.dll', 'llama-common.dll', 'llama.dll', 'ggml.dll', 'ggml-base.dll', 'libomp.dll'];
      if (backend) want.push(backend);
      if (ngl) want.push('ggml-vulkan.dll');
      const minimal = sumFiles(want.filter((f) => existsSync(join(dir, f))).map((f) => fileInfo(join(dir, f))));
      const total = all.reduce((a, f) => a + fileInfo(join(dir, f)).bytes, 0);
      return { ...minimal, folderBytes: total, note: `llama-completion + the DLLs it loads incl. the selected CPU backend (${backend}); the whole prebuilt folder is ${(total / 2 ** 20).toFixed(1)} MiB (all CPU backends + tools)` };
    },

    /** llama-bench pp/tg (its own -r repetitions, averaged) + one monitored llama-completion run. */
    async bench({ model, threads, promptFile, gen, ctx, benchReps = 3, nPrompt = 128 }) {
      const tArgs = threads === 'auto' ? [] : ['-t', String(threads)];
      const res = { engine: name };
      const lb = await run(exe(dir, 'llama-bench'), ['-m', model, '-p', String(nPrompt), '-n', String(gen), ...tArgs, ...gArgs, '-r', String(benchReps), '-o', 'json']);
      try {
        const rows = JSON.parse(lb.stdout.slice(lb.stdout.indexOf('[')));
        const pp = rows.find((r) => r.n_prompt > 0 && r.n_gen === 0), tg = rows.find((r) => r.n_gen > 0 && r.n_prompt === 0);
        res.bench = {
          pp: { avg: pp.avg_ts, samples: pp.samples_ts }, tg: { avg: tg.avg_ts, samples: tg.samples_ts }, reps: benchReps,
          threads: pp.n_threads, flashAttn: pp.flash_attn, typeK: pp.type_k, typeV: pp.type_v, nBatch: pp.n_batch, nUbatch: pp.n_ubatch, buildCommit: pp.build_commit,
        };
        res.prefillTokS = pp.avg_ts;
        res.decodeTokS = tg.avg_ts;
        res.threadsUsed = pp.n_threads;
      } catch (e) {
        res.error = `llama-bench output not parsed: ${e.message}\n${lb.stderr.slice(-2000)}`;
        return res;
      }
      backend ??= backendOf(lb.stderr);
      gpu ??= gpuOf(lb.stderr);

      const mon = await watchNative();
      const lc = await run(exe(dir, 'llama-completion'), [
        '-m', model, '-f', promptFile, '-n', String(gen), '--temp', '0', '--top-k', '1', '-no-cnv', '--ignore-eos',
        '--no-display-prompt', '-c', String(ctx), '--seed', '1', ...tArgs, ...gArgs,
      ]);
      const memSummary = await mon.stop();
      const log = lc.stderr;
      cpuFeatures = /system_info: (.*)/.exec(log)?.[1]?.trim() ?? cpuFeatures;
      res.completion = { code: lc.code, wallMs: lc.wallMs, ...perf(log) };
      res.loadMs = res.completion.loadMs;
      // prompt eval of all prompt tokens incl. the first token's logits; tokenization (<1 ms) excluded
      res.ttftMs = res.completion.promptMs;
      res.completionPrefillTokS = res.completion.promptTokS;
      res.completionDecodeTokS = res.completion.evalTokS;
      res.text = lc.stdout.replace(/\r\n/g, '\n'); // Windows console text mode turns \n into \r\n
      res.idsSource = 'retokenized'; // llama-completion prints text only: ids = our tokenizer on that text
      res.memory = { peakWs: memSummary.topPeakWs, peakPriv: memSummary.topPeakPriv, samples: memSummary.samples };
      if (lc.code !== 0) res.error = `llama-completion exit ${lc.code}: ${log.slice(-1500)}`;
      return res;
    },

    /** Lifecycle: llama-completion with 1 generated token -> load time, TTFT, peak memory. */
    async load({ model, ctx, threads = 'auto', promptFile }) {
      const tArgs = threads === 'auto' ? [] : ['-t', String(threads)];
      const args = ['-m', model, '-f', promptFile, '-n', '1', '--temp', '0', '--top-k', '1', '-no-cnv', '--no-display-prompt', '-c', String(ctx), ...tArgs, ...gArgs];
      // macOS: the run lasts ~1 s, too short to sample with footprint(1); /usr/bin/time -l reports the exact peaks at exit
      if (process.platform === 'darwin') {
        const lc = await run('/usr/bin/time', ['-l', exe(dir, 'llama-completion'), ...args]);
        const p = perf(lc.stderr);
        return {
          code: lc.code, wallMs: lc.wallMs, loadMs: p.loadMs, ttftMs: p.promptMs, threads: p.threads,
          peakWs: num(/(\d+)\s+peak memory footprint/, lc.stderr), peakPriv: num(/(\d+)\s+peak memory footprint/, lc.stderr), peakRssSampled: num(/(\d+)\s+maximum resident set size/, lc.stderr),
          memorySource: '/usr/bin/time -l: peak memory footprint (incl. Metal buffers), maximum resident set size',
          buffers: lc.stderr.split(/\r?\n/).filter((l) => /buffer size\s*=/.test(l)).map((l) => l.replace(/^[\d.]+ \w /, '').trim()),
        };
      }
      const mon = await watchNative();
      const lc = await run(exe(dir, 'llama-completion'), args);
      const m = await mon.stop();
      const p = perf(lc.stderr);
      return {
        code: lc.code, wallMs: lc.wallMs, loadMs: p.loadMs, ttftMs: p.promptMs, threads: p.threads, peakWs: m.topPeakWs, peakPriv: m.topPeakPriv, peakRssSampled: m.topSampledPeakWs, samples: m.samples,
        buffers: lc.stderr.split(/\r?\n/).filter((l) => /buffer size\s*=/.test(l)).map((l) => l.replace(/^[\d.]+ \w /, '').trim()),
      };
    },
    info: () => ({ dir, backend, cpuFeatures, gpu, ngl }),
  };
}
