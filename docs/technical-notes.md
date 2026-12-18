# llm.wasm — technical notes

The full engineering log: architecture, every milestone, design decisions, measurements and limits. For an overview see the [README](../README.md).

A WebAssembly port of the [llm.asm](https://github.com/alesha-pro/llm.asm) design: WAT written
directly (no compiler) for quantized LLM inference (Qwen3-0.6B / 1.7B, Qwen3.5-0.8B; Q8_0, Q6_K, Q5_K, Q4_K_M, Q4_0, IQ4, Q3_K and Q2_K weights) in the
browser. No C, no Rust, no Emscripten: `src/wat/llm.wat` is the whole compute module — kernels
**and** the complete forward pass. A page loads one per-model module: **24.0 KB** of wasm for
Qwen3 Q8_0 files, **34.6 KB** for Q4_K_M, up to **75.1 KB** for Qwen4 (11 KB before the v2 optimization pass, Q8_0 only).

- Milestone 1: the go/no-go gate — Q8_0 matvec kernels, threading primitives, honest numbers.
- Milestone 2: full Qwen3-0.6B Q8_0 inference: WAT forward pass (decode + batched prefill)
  running on all workers in lockstep over one shared memory, streaming model loader with OPFS
  cache, a generation engine (`src/js/engine.js`), a streaming chat UI, end-to-end benchmarks.
- Milestone 3: honest comparison with wllama, native llama.cpp and llm.asm on the same GGUF
  (decode, prefill, TTFT, load/lifecycle, memory, code size, long context, kernels) —
  [docs/benchmark-report-v1.md](benchmark-report-v1.md) — and a portable benchmark kit.
- Optimization pass (v2): Q8_0x8 weight layout + 8×4 prefill kernel, work-stealing decode split,
  faster load path with cached thread tuning, query-tiled prefill attention, fused decode
  q/k/v + attention — [docs/benchmark-report-v2.md](benchmark-report-v2.md) (before/after).
- M3.5: tool calling + MCP (schema-constrained decoding, agent loop, eval).
- Step 2: **4-bit weights** (Q4_K_M = Q4_K + Q6_K, Q4_0 = Q4_0 + Q4_1 + Q6_K, Q6_K) with their own
  WAT kernels, per-tensor quant dispatch, per-model wasm modules and a quantization comparison
  harness — see [Low-bit weights](#low-bit-weights).
- Step 3: **WebGPU backend** — the whole forward pass in WGSL compute shaders (all four quant
  files, f16 KV cache, int8 `dot4I8Packed` / f16 / f32 prefill tiles chosen by a load-time autotune),
  `createEngine({ backend: 'auto' | 'wasm' | 'webgpu' })`, loaded only when used — see
  [WebGPU backend](#webgpu-backend).
- M5 step 1: **Qwen3.5-0.8B text** (arch `qwen35`: Gated DeltaNet linear-attention layers + gated
  full attention) on both backends — DeltaNet kernels in WAT and WGSL, Q5_K, recurrent-state
  checkpoints for multi-turn reuse; 12 KiB of KV cache per token instead of 112 KiB — see
  [Qwen3.5 (M5)](#qwen35-m5).
- M5: **Qwen3.5 tool calling** (the XML-style `<function=…><parameter=…>` calls: template, streaming
  parser, schema-constrained decoding) and **Qwen3.5-2B / 4B** (Q4_K_M) — Qwen3.5-4B calls the right
  tool with the right arguments on all 24 eval prompts — see [Qwen3.5 tool calls](#qwen35-xml-tool-calls).
- Step 5: **multi-memory** — models over one 4 GiB wasm memory (Qwen3.5-4B Q8_0) run on the wasm
  backend with their weights spread over several memories, kernels unchanged — see
  [Multi-memory](#multi-memory-models--4-gib).
- M6: **Qwen4-35B-A3B** (unsloth UD-Q4_K_M, arch `qwen4exp`: 256-expert MoE with 8 active, hyper-connections,
  n-gram embeddings, IQ4_XS / IQ4_NL weights, a 2-part 35 GB split GGUF) on **WebGPU** (GPU first) and on the
  **wasm CPU path with its 22 GiB of weights in 6 memories**; decode on par with native llama.cpp on this laptop,
  24/24 tool calls — see [Qwen4-35B-A3B (M6)](#qwen4-35b-a3b-m6).
- Low-bit step: **Q2_K, Q3_K and IQ4_NL** kernels on every wasm tier and WebGPU, and the IQ4 / Q3_K / Q2_K / UD-Q4_K_XL
  files of Qwen3 and Qwen3.5 on their own per-model modules — 10 more unsloth files checked (PPL within 1 % of
  llama-perplexity, Q2_K −2 % vs its CPU build and = its Vulkan build; greedy = llama.cpp); UD-Q2_K_XL / UD-Q3_K_XL still need the IQ2 / IQ3 codebook quants (parked) —
  see [Low-bit weights](#low-bit-weights).

Parked ideas for later (not implemented): [docs/future-ideas.md](future-ideas.md).

## Quick start

Needs Node 18+ (no npm dependencies are required to *run*; devDependencies are for build/test).

```
curl -L -C - -o models/Qwen3-0.6B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
npm install && npm run build       # dist/*.wasm
npm run serve                      # http://localhost:8080/  -> chat UI (web/index.html)
npm run bench:e2e                  # Chromium + Node: prefill/decode tok/s, TTFT, greedy ids/text
npm run bench                      # matvec kernel bench (web/bench.html)
npm test                           # kernels, threads, forward vs reference, engine, OPFS cache, UI, browser smoke
npm run pack                       # results/llm-wasm-*.zip: self-contained copy for another machine
```
The chat page starts with **Qwen3.5-0.8B Q8_0** (`models/Qwen3.5-0.8B-Q8_0.gguf`, else downloaded from
`unsloth/Qwen3.5-0.8B-GGUF`): it takes images, picks tools most reliably of the ~1 GB models and keeps
long chats in ~1.2 GiB (see the Qwen3.5 sections below). The tests and benchmarks use
`models/Qwen3-0.6B-Q8_0.gguf` (gitignored; served as `/models/Qwen3-0.6B-Q8_0.gguf`). 4-bit files work
the same way, e.g.
`curl -L -C - -o models/Qwen3-0.6B-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf`.
The model picker opens with a *Start here* card (the default), then the catalog grouped as
*Qwen3.5 (text + images)* and *Qwen3 (text)* — one row per model with Q8_0 ("better quality") and
Q4_K_M ("smaller, faster"), each marked *Runs here*, *Tight fit* (over ~2 GB, or the context had to be
capped) or *Not supported* — followed by the other `.gguf` files in `models/`, downloads in this
browser, a Hugging Face search and a URL / local-file option (picker / drag and drop). The
download is cached in the browser (OPFS) so it happens once.

Cross-origin isolation (COOP/COEP headers, sent by `scripts/serve.mjs`) is required for threads;
without it the engine falls back to a single thread (`-st` builds), and the UI says so.

## Benchmarking on other machines (Intel + NVIDIA laptop, Apple Silicon Mac, …)

**Results so far:** Apple M4 Max (Chrome 158 / Safari 27.2 / Firefox 161, native llama.cpp CPU + Metal, all 7 kit
models incl. Qwen4-35B-A3B): [summary](../results/kit-2026-12-08-m4-summary.md) ·
[full tables](../results/kit-2026-12-08-m4.md). On ARM the `relaxed_signed` (SDOT) kernel qualified and ran in Chrome and
Firefox; Safari has no relaxed SIMD / multi-memory (SIMD128 tier, models > 4 GiB skipped).

The same `.wasm` modules run everywhere; the differences are detected at load and shown in the chat UI's
**System** panel and on `/web/bench.html`:
- **Relaxed SIMD dot semantics.** x86 lowers `i32x4.relaxed_dot_i8x16_i7x16_add_s` to
  `pmaddubsw` (unsigned × signed), ARM to `SDOT` (signed × signed). The portable sign-trick kernel
  is correct on both. A probe classifies the engine (`relaxedDot`: `unsigned-b` on x86, expected
  `signed` on ARM); only then is the faster no-sign-trick `relaxed_signed` kernel considered, and
  only if it validates and benches faster at startup.
- **P/E cores.** `hardwareConcurrency` counts both kinds; prefill tiles are handed out in dynamic
  chunks (atomic work counter) and decode threads steal the tails of slower threads' row ranges, so
  performance cores don't wait for efficiency cores at each barrier; the thread count is auto-tuned
  at load and the result cached per device (override in Settings).
- **Fallbacks.** relaxed SIMD → SIMD128 → scalar builds; no cross-origin isolation → single thread.

**Benchmark kit** (`npm run pack:bench`): a self-contained zip (≈ 5 MB, no models, no `node_modules`, no
Playwright) with the current build (every wasm module: Qwen3 / Qwen3.5 / Qwen4 (qwen4exp) × quant sets incl. the
low-bit ones, multi-memory `wmem`, vision; the WebGPU backend incl. expert offload), a vendored copy of wllama 4.0.0
(wasm + JS, MIT), the COOP/COEP server (`scripts/serve.mjs`: brotli wasm, `/api/models`, `--models-dir`), the kit
page with machine profiles, a model downloader, the native llama.cpp script, the report merger, `RUNS.md` (the run
list below) and `bench/kit-reference.json` (this machine's results, the report's reference column). Needs only
Node 18+ on the target machine. The model set and settings live in one place, `web/bench-kit-profiles.js`.

From a clone, `npm run bench:kit -- --label <name> [--machine <profile>]` (`scripts/bench-kit.mjs`) runs all of it and writes one archive:
[independent benchmarks](independent-benchmarks.md). CPU baselines use `-ngl 0 -dev none`: with `-ngl 0` alone a GPU build of llama.cpp still
runs large prompt batches on the GPU.

1. Here: `npm run pack:bench` → copy `results/llm-wasm-bench-<version>-<sha>.zip` to the machine.
2. There: unzip; **models**: `node scripts/get-models.mjs --machine minimal|4090|m4 [--dry-run]` prints the files, sizes,
   total and free disk space, then downloads them from Hugging Face (resumable: `.part` files continued with HTTP Range
   requests; size + GGUF magic checked, `--sha256` also the hash; `--curl` prints curl commands instead;
   `--models-dir` puts them elsewhere). Sets:

   | profile | files (Hugging Face repo) | total |
   |---|---|---:|
   | `minimal` (any machine) | `Qwen3-0.6B-Q8_0.gguf` (Qwen/Qwen3-0.6B-GGUF), `Qwen3.5-0.8B-Q8_0.gguf` + `mmproj-F16.gguf` → `Qwen3.5-0.8B-mmproj-F16.gguf` (unsloth/Qwen3.5-0.8B-GGUF) | 1.66 GB |
   | `4090` / `m4` | minimal + `Qwen3-1.7B-Q4_K_M`, `Qwen3.5-2B-Q4_K_M`, `Qwen3.5-4B-Q4_K_M`, `Qwen3.5-4B-Q8_0` (unsloth/*-GGUF), `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` (unsloth/Qwen4-35B-A3B-GGUF, 35.2 GB → `models/Qwen4-35B-A3B/`; needs ≥ 32 GB RAM) | 46.45 GB |
3. **Browser engines:** `start-bench.cmd` (Windows) or `./start-bench.sh` (`[port] [--models-dir dir]`), open
   <http://localhost:8080/web/bench-kit.html?profile=4090> (or `m4`, `minimal`, `custom`), press **Start**, keep the tab
   in the foreground. The **machine profile** preselects the models, engines and the GPU memory budget and runs the
   models one after the other with a progress table: per model llm.wasm on the **wasm CPU** engine (threads auto) and
   **WebGPU** (skipped without a hardware adapter), wllama on the small models; 3 interleaved runs (Qwen4: 2) of the
   128-token prompt + 128 greedy tokens (decode, prefill, TTFT, load). Qwen3-0.6B Q8_0 is the cross-machine baseline
   (all engines, threads 1/4/8/auto, prefill sweep 32–2048, decode at depth 2K/8K, in-cache kernels); Qwen3.5-0.8B adds
   an image-encode step (768×768, 576 tokens); models over 4 GiB skip the wasm engine in browsers without multi-memory
   (Safari); Qwen4 needs ≥ 30 / 36 GB of RAM (WebGPU / wasm) and runs at ctx 2048. Profile `4090` sets the **GPU memory
   budget to 15 GB** (WebGPU reports no memory size and Auto assumes 8 GB for NVIDIA), so Qwen4 runs with
   [expert offload](#expert-offload-moe-on-smaller-gpus); `m4` sets No limit (unified memory). Results:
   `results/kit-browser-<label>-<model>-<id>.json`, one per model and run label (`<machine>-<browser>`), rewritten after
   every step: after a crash or reload press Start again and it **resumes** (an engine whose step was running when the
   page died is skipped for that model and recorded). Recorded: browser UA, cores, `deviceMemory`, multi-memory,
   WebGPU adapter (+ memory heaps when exposed), the GPU budget used, the machine (`/api/machine`: CPU, RAM, GPUs, OS,
   power; named by the kit's machine label, never the host name), per run the engine info and, for Qwen4 under a budget, the offload plan and decode-only cache stats (hit rate,
   expert uploads / MB / stops per token). URL parameters: `profile`, `machine`, `label`, `budget`, `models`, `runs`,
   `threads`, `regimes=0`, `vision=0`, `resume=0`, `auto=1`. **Windows laptops with two GPUs** (Intel + RTX 4090):
   Chrome ignores `powerPreference` on Windows and may hand WebGPU the integrated GPU; set Chrome and Edge to "High
   performance" in Windows Settings → System → Display → Graphics, restart them (the kit page warns when the `4090`
   profile doesn't get the NVIDIA adapter).
4. **Native llama.cpp:** `node scripts/native-bench.mjs --machine 4090|m4|minimal --label <machine>` downloads the
   matching prebuilt llama.cpp b13041 release into `tools/` (Windows x64: `win-cpu-x64`, `--backend cuda`:
   `win-cuda-12.4-x64` + `cudart-llama-bin-win-cuda-12.4-x64` (~770 MB), `cuda13`, `vulkan`; macOS arm64:
   `macos-arm64` (Metal); the profile picks cuda / metal) and runs llama-bench pp128 / tg128 (3 reps) per model on the CPU
   (`-ngl 0`) and with all layers on the GPU (`-ngl 99`); the baseline model also threads 1/4/8/auto, prefill sweep,
   depth 2K/8K/16K and llama-batched-bench. MoE models run once per `--n-cpu-moe` value (llama.cpp `-ncmoe`: the
   experts of the first n layers in RAM), each in its own process: profile `4090` 16 / 20 / 30 (Qwen4 needs ~23 GB with
   every layer on a 16 GB GPU; 16 layers' experts in RAM → ~15.4 GB, 20 → ~13.4 GB, 30 → ~8.5 GB), `m4` 0 (all on the
   GPU). Output: `results/kit-native-<label>-<backend>-<time>.json` (machine info + every row), rewritten after each
   model. `--quick`: 1 rep, no depth / batched runs; `--models <ids>`; `--dir` an existing build.
5. Send back the `results/kit-*.json` files. Here, `npm run report:kit` merges any number of machines into
   `results/kit-report.md` + one SVG per model (decode and prefill tok/s per backend · browser × machine, plus this
   machine's own results as the reference column: `results/compare-*.json`, Qwen4 offload from `results/offload-*.json`),
   tables for expert offload, the `--n-cpu-moe` sweep, vision, and per-machine details.

**Run list** (`RUNS.md` in the zip, `bench/RUNS.md` here; exact steps there):

| machine | browsers | page | native | time |
|---|---|---|---|---|
| Intel + RTX 4090 laptop (16 GB VRAM, Windows) | Chrome, Edge (both "High performance" in Windows graphics settings) | `?profile=4090`: 7 models × wasm + WebGPU (+ wllama on 3), GPU budget 15 GB → Qwen4 with expert offload | `--machine 4090`: CUDA, CPU + GPU per model, Qwen4 `--n-cpu-moe` 16 / 20 / 30 | download 46.45 GB; ~40–50 min per browser; native ~20–30 min |
| Apple M4, ~128 GB (macOS) | Safari 26, Chrome, Firefox | `?profile=m4`: same models, budget No limit (Qwen4 resident) | `--machine m4`: Metal, CPU + GPU per model | download 46.45 GB; ~30–50 min per browser; native ~15–25 min |
| anything else | any | `?profile=minimal` | `--machine minimal` | 1.66 GB; ~10–15 min per browser |

- llm.asm (Linux x86-64 only): N/A on the Mac; on the Intel laptop it can run under WSL2 with the
  full harness (`npm run bench:compare` in a repo checkout, see "Results (M3)").
- The plain `npm run pack` zip (chat UI only) still works as before: `./start.sh`, open
  <http://localhost:8080/>.

## Engine API (`src/js/engine.js`)

```js
import { createEngine } from './src/js/engine.js';
const engine = await createEngine({
  model,            // URL (browser: fetchModel -> OPFS cache), Blob/File, or a file path (Node)
  backend: 'auto',  // 'auto' (default): WebGPU when a hardware adapter passes the self-test, else wasm;
                    // 'wasm' | 'webgpu' force one (see "WebGPU backend"); gpu: { batch, tune, ... }
  threads: 'auto',  // or a number; 'auto' = hardwareConcurrency workers + ~0.5–1 s autotune of the
                    // decode / prefill thread counts (override: decodeThreads, prefillThreads);
                    // the result is cached in localStorage and reused by later loads
  autotune: 'cache', // 'cache' (default) | 'always' | false
  ctx,              // default: 4096 if the memory plan stays < 2 GiB (else 2048, ...), capped by the model;
                    // Qwen4: 16384 (sparse attention)
  qsa,              // Qwen4: { topK } overrides the indexer's top_k (tests vs llama.cpp --override-kv); false = dense
                    // attention at every length (equals llama.cpp only up to 2,051 keys)
  speculative,      // Qwen4: 'mtp' (default) loads the MTP draft block (+0.6 GB) for speculative decoding; false = off
  onProgress,       // ({phase: 'download'|'compile'|'load'|'tune', loaded, total, cached, elapsedMs})
  // advanced: batch (prefill tokens per call, 128), chunk (decode split, 0 = static),
  //           prefillChunk (1 = dynamic), build (force a module: 'llm' | 'llm-simd' | 'llm-scalar' | '*-st' | 'llm-prof'
  //           | 'llm-qwen3-<q8|q4km|q40|q6k>[-simd|-scalar][-st]'; default: chosen from the file's tensor types), signal,
  //           memories ('auto': several wasm memories only for models over 4 GiB, see "Multi-memory"; n: force n)
});
engine.info  // {backend: 'wasm' | 'webgpu', features, build, variant, threads, prefillThreads, poolSize, ctx, batch, chunk, prefillChunk,
             //  config, memoryBytes, memories, memorySizes, weightBytes, kvBytes, scratchBytes, wasmBytes, tuning, gpuFallback (auto: why not WebGPU),
             //  gpu (WebGPU: adapter, deviceFeatures, kernels, tuning, chunks, timings), gpuBytes,
             //  timings: {downloadMs, headerMs, compileMs, memoryMs, instantiateMs, workersMs, loadMs,
             //            readMs, repackMs (overlapping sums), tensorsMs, ropeMs, tuneMs, totalMs}}
const stream = engine.generate(messagesOrPrompt, {
  maxTokens: 1024, temperature: 0.7, topK: 20, topP: 0.8, minP: 0, repetitionPenalty: 1,
  seed, enableThinking: false, signal, raw: false,   // raw: the string is the exact prompt (no chat template)
  stopTokens: [], ignoreEos: false,
  logitsProcessor,   // optional (logits: Float32Array, generatedIds: number[]) => void, edits logits in place
                     // before each sample; its time is in stats.processorMs
  constraint,        // optional grammar (createToolCallConstraint, constrained tool calls): greedy on WebGPU the
                     // allowed tokens go to a masked argmax on the GPU (no logits readback); time in stats.processorMs
  maskOnDevice: true,// false: the constraint's JS path (all logits read back and masked in JS, as before)
  forced: 'step',    // a token the grammar allows alone is taken without its logits: 'step' (a forward each, no
                     // readback; same arithmetic as plain decoding), 'batch' (a run in one prefill), false; stats.forcedTokens
  speculative: true, // with a draft block loaded (Qwen4 MTP): adaptive speculative decoding (drafts while it beats plain
                     // decoding), 'always', or false (off with a logitsProcessor, repetition penalty or images);
                     // stats.spec {drafts, accepted, acceptRate, draftMs, verifyMs, mode, msPerToken, switches}
});
// several conversations on one engine (browser-agent tabs): see docs/agent-readiness.md#one-engine-several-tabs
const tab = await engine.session({ priority: 0, partition: 'site-a', onEvent });   // tab.generate(...), tab.close()
for await (const ev of stream) {
  // {type: 'token', text, id} ... then {type: 'done', stats: {promptTokens, cachedTokens, genTokens,
  //   prefillMs, decodeMs, prefillTokS, decodeTokS, stopReason: 'eos'|'length'|'ctx'|'abort'}}
}
engine.reset();          // forget the KV cache
await engine.dispose();  // terminate workers, drop every reference to the wasm Memory (idempotent)
```
- A string without `raw` is one user message; an array is a chat (`formatChat`, Qwen3 ChatML); an
  array of numbers (or an Int32Array) is used as the prompt token ids directly.
  Greedy when `temperature <= 0`; otherwise repetition penalty (last 64 tokens) → temperature →
  top-k → min-p → top-p → seeded draw (`sampler.js`, mulberry32).
- **Multi-turn**: the KV cache is kept across calls; the new prompt is compared with the cached
  tokens and only the differing suffix is prefilled (`stats.cachedTokens`). Note Qwen3's template
  drops the `<think>` block of earlier assistant turns, so in chat mode reuse ends at the previous
  assistant turn (as in llama.cpp); raw continuations reuse everything.
- **Context overflow**: a prompt that does not fit yields `done` with `stopReason: 'ctx'` and no
  tokens; generation stops with `'ctx'` when the cache is full.
- Calls are serialized; the main thread only posts messages and reads logits from shared memory
  (WebGPU: records one command buffer per forward and reads back the logits, or only the argmax).
- `engine.raw` exposes `forward`, `forwardBatch`, `prefill`, `logits`, `setThreads`, `setChunk` and
  `profile()` (with `build: 'llm-prof'`) for tests and benchmarks; on WebGPU also
  `gpuProfile(fn)` (per-kernel GPU ms via timestamp queries) and `gpuCounters()`.
- Model-agnostic: all dimensions come from GGUF metadata (tied or separate `output.weight`); the
  memory plan is computed before allocating, `ctx` auto-shrinks if the allocation fails, and a
  clear `RangeError` (`code: 'memory'`) is thrown if nothing fits.

## Tool calling + MCP (M3.5)

Everything here lives in separate ES modules that the core engine never imports; a page loads them
with `import()` only when tools are enabled. The only engine changes are two generic options:
prompts as token ids, and `logitsProcessor`.

**Template** (`src/js/tools-template.js`): an exact port of the Qwen3 GGUF `tokenizer.chat_template`
— tools go into the system turn as `# Tools … <tools>\n{json per tool}\n</tools> …`, assistant
`tool_calls` render as `<tool_call>\n{"name": …, "arguments": …}\n</tool_call>`, and consecutive
`role: 'tool'` messages are grouped into one user turn of `<tool_response>` blocks. The output
matches HF `apply_chat_template` byte for byte, and the token ids match too (fixtures in
`test/fixtures/tools-template-cases.json`). `formatChat(messages, {tools, enableThinking,
addGenerationPrompt, template})`. Tools may be registry tools, MCP tools (`inputSchema`) or OpenAI-style
definitions. `<tool_call>` (151657) and `</tool_call>` (151658) are single tokens in Qwen3's
vocabulary. Qwen3.5 models use their own format (`template: 'qwen35'`, picked automatically by the
agent): see [Qwen3.5 tool calls](#qwen35-xml-tool-calls).

**Agent loop** (`src/js/agent.js`):
```js
const { runAgent, runAgentToEnd, prepareConstraint, TOOL_SYSTEM_PROMPT } = await import('./src/js/agent.js');
const { builtinTools } = await import('./src/js/tools/builtin.js');      // calculator, current_time, fetch_page_text
const { connectMcp } = await import('./src/js/mcp.js');
const mcp = await connectMcp('http://127.0.0.1:8765/mcp', { prefix: '' }); // -> {client, tools, serverInfo}
for await (const ev of runAgent(engine, messagesOrString, {
  tools: [...builtinTools, ...mcp.tools], // {name, description, parameters (JSON schema), call(args, {signal}) -> string | JSON}
  maxSteps: 4,           // generations per run (tool rounds + final answer)
  constrained: true,     // schema-constrained decoding inside <tool_call>
  toolChoice: 'auto',    // 'auto' | 'none' | 'required' | {name} (first step; forcing assumes thinking off)
  template,              // 'qwen3' (JSON calls) | 'qwen35' (XML calls); default from engine.info.config.arch
  enableThinking: false, maxTokens: 512, toolTimeoutMs: 30000, signal, onEvent,
  toolContext,           // extra fields for every tool.call(args, ctx), e.g. {now, timeZone}: a pinned clock for the date tools
  systemPrompt: TOOL_SYSTEM_PROMPT, // optional; prepended only if there is no system message
  maxResultChars: 8000,  // longer tool results are cut (with a "[truncated: N more characters]" note)
  temperature, topK, topP, minP, repetitionPenalty, seed,   // passed to engine.generate
})) {
  // {type:'step_start', step, promptTokens}
  // {type:'text', step, text, thinking}                     visible text; thinking = inside <think>
  // {type:'tool_call_start', step, index} / {type:'tool_call_delta', step, index, text}   streaming JSON
  // {type:'tool_call', step, index, id, name, arguments, raw, repaired?, error?}
  // {type:'tool_result', step, id, name, ok, output, error?, durationMs}
  // {type:'step', step, stats}   engine stats + prefilledTokens, calls, constraint {ms, maxMs, steps, constrainedSteps, ...}
  // {type:'done', stopReason: 'answer'|'max_steps'|'abort'|'length'|'ctx', text, messages, steps, totals}
}
```
Each step streams text while a parser (`tool-parser.js`) holds back anything that could start a
`<tool_call>` tag. Once generation stops, the parsed calls (tolerant JSON: code fences, trailing
commas, Python literals, unterminated strings, stringified arguments) are checked against their
tool's schema. Valid calls run in order, with a timeout and the abort signal. A failed call (bad
JSON, unknown tool, schema error, exception, MCP `isError`) still produces a result, sent back to
the model as `Error: …` so it can retry. Results are appended as `<tool_response>` turns and
generation resumes, up to `maxSteps` generations. `done.messages` is the full OpenAI-style
transcript (`assistant.tool_calls`, `role: 'tool'`), so it can be passed straight back in for the
next user turn.

`TOOL_SYSTEM_PROMPT` is a short, generic instruction: call a tool for live / external data instead of
guessing; never do arithmetic in your head but use a calculator, date or code tool for every
calculation (percentages, totals, unit conversions, counting days or weekdays); tools may be chained,
one result feeding the next call; base the answer on the results; answer directly when no tool fits.
Without it, small models often answer "The current time is 12:34" from memory. It is opt-in in the
library; the chat UI uses it when the user has not set a system prompt. Its effect is measured in the
eval below (`TOOL_SYSTEM_PROMPT_V1` is the earlier version without the arithmetic / chaining rules).
A tool may set `callTimeoutMs` to override `toolTimeoutMs` (run_js does while it waits for the user's
confirmation).

**Prefix reuse**: within a run, the prompt for step k+1 is the step-k prompt, plus the tokens the
model actually generated, plus the tool-response turn. So the engine's prefix cache prefills only
that last turn (`stats.prefilledTokens`, `stats.cachedTokens`). Across runs, the system/tools block
is identical, so a new question prefills only its own user turn. Re-rendering with the template
instead would drop the empty `<think></think>` of intermediate assistant turns, which is the only
difference (`exactTemplate: true` re-renders). Measured with the real Qwen3-0.6B
(`test/agent-real.test.js`, MCP tools + calculator, 474-token tools prompt, 8 threads):

| run | step | prompt | cached | prefilled | |
|---|---|---|---|---|---|
| "What is the weather in Tokyo right now?" (cold) | 1 | 474 | 0 | 474 (2.7 s) | → `get_weather {"city": "Tokyo"}` |
| | 2 | 533 | 494 = 474 + 20 generated | **39** (0.24 s) | the `<tool_response>` turn only |
| follow-up "And in Paris?" on `done.messages` | 1 | 559 | 470 | 89 | previous exchange + new question |
| | 2 | 616 | 578 | 38 | |
| new conversation, another question | 1 | 483 | 456 (system + tools) | 27 (0.18 s) | |
| | 2 | 535 | 513 | 22 | |

In a follow-up turn the cache is reused up to the previous assistant turn (where the re-rendered
transcript lacks the empty think block), so the previous exchange is prefilled once more. In the
eval (24 prompts, ~900-token tools prompt), each question prefills 17–21 tokens on average.

**Constrained decoding** (`src/js/constrain/`): once the model emits `<tool_call>`, a
constraint (`generate({ constraint })`) allows only tokens that keep `\n{"name": <tool enum>, "arguments": <that
tool's schema>}\n` valid. After the closing brace only `</tool_call>` is allowed, and special
tokens are never allowed inside the call. Outside a call the model is free (it decides whether to
call a tool). If the model spells the tag as plain-text tokens (`<`, `tool`, `_call`, `>`), which
the parser also accepts, the constraint engages from the bytes after the tag as well.
- `json-grammar.js` compiles the schema to a byte-level pushdown automaton. A state is an
  immutable stack of small frames, so states can be shared and hashed. Supported: object
  properties/required (in schema order; optional ones can be skipped; unknown keys rejected),
  string, `enum`/`const`, number/integer, boolean, null, arrays (`items`, `minItems`/`maxItems`),
  nested objects, `anyOf`/`oneOf`/`type: [...]`, `allOf` (merged), local `$ref`, and free-form
  JSON for `{}`. Formatting is fixed to the template's canonical `{"a": 1, "b": [1, 2]}`
  (`", "` and `": "`), which keeps the automaton small and the call in-distribution. Not enforced:
  `pattern`, `format`, lengths, and numeric ranges.
- `token-mask.js`: every non-special token (151,643) is sorted by its bytes into a byte trie
  (333k nodes, typed arrays, built once in 0.2–0.4 s; call `prepareConstraint(engine.tokenizer)`
  ahead of time). A mask is a DFS that advances the automaton per trie edge and prunes rejected
  prefixes, so structural states touch only a few nodes. Inside a free string, the subtree is
  scanned linearly and only tokens containing `"`, `\` or a control byte are simulated. Masks are
  cached per automaton state (allow list, or deny list when most tokens pass). In a free string
  the mask needs only the 4,744 tokens (3%) that contain `"`, `\` or a control byte: plain tokens
  always continue the string.
- **On the device** (WebGPU, greedy): the mask goes to the GPU as a bitset over the V logits (`maskBits`, cached on
  the mask object, so once per grammar state; 31 KB for Qwen4's 248K vocabulary, uploaded only when the state's
  mask changes). `argmax1` has a masked variant (one bit test per logit), so a constrained step reads back 4 bytes
  instead of all logits (~1 MB on Qwen4). The backend's speculative next step and multi-step decode stay off while a
  mask is set (the next mask depends on this step's token); MTP is off under a constraint. `maskOnDevice: false`
  keeps the JS path for A/B. Tests (`test/constrained-decode.test.js`, `test/webgpu.test.js`): identical tokens on
  the JS path, the masked GPU argmax, forced tokens and the multi-step backend (Qwen3-0.6B JSON calls, Qwen3.5-0.8B
  XML calls).
- **Forced tokens**: the grammar is byte-level, so a fixed literal (`\n<parameter=`) can still be spelled by several
  tokens; exactly one token is allowed in 3 of 19 steps of a Qwen3 JSON call and 9 of 28 of a Qwen3.5 XML call
  (the first `<tool_call>` under `toolChoice: 'required'`, newlines after names, the closing `</tool_call>`). Such a
  token is taken without its logits (`forced: 'step'`, default: its forward runs without a readback; a forced stop
  token, e.g. `</tool_call>`, ends the call without the forward before it; a forced first token skips the prompt's
  logits); `'batch'` prefills a run of forced tokens in one forward (prefill kernels: numerically like a prompt
  prefill; identical tokens in the tests).
- Measured without a model, on Qwen3's vocabulary, while other benchmarks loaded the machine: mask +
  bookkeeping costs **0.06 ms/token warm** (random walks over the 5 test schemas) and 0.12
  ms/token cold (canonical calls, empty cache). The worst single step is about 8 ms, a cold
  structural mask near the trie root. A Qwen3-0.6B decode step takes about 13–20 ms here
  (67–74 tok/s), so the warm overhead is under 0.5%.
- **In-model** (`npm run eval:tools`, Qwen3-0.6B, 8 threads): **0.22–0.30 ms per constrained
  token** (cold and warm masks mixed; worst single step 3–6.5 ms), against a 20–23 ms decode step:
  about 1% while inside a call, and 0.03–0.2 ms averaged over all generated tokens (tokens
  outside a call cost nothing). For Qwen3-1.7B (48–50 ms/token) it is about 0.5%. End-to-end
  latency per call is the same with and without the constraint within run-to-run noise.
- Tests: grammar accept/reject suites; trie masks identical to brute force (fake vocabulary and
  spot checks on the real one); masked random walks always end in a complete, schema-valid,
  canonical call; the canonical tokenization of calls is never masked.

**MCP** (`src/js/mcp.js`): `McpClient` speaks the Streamable HTTP transport (2025-06-18, also
accepts 2025-03-26 and 2024-11-05): JSON-RPC POSTs; `application/json` or `text/event-stream`
replies (server notifications go to `onNotification`, server pings are answered); the
`initialize` → `notifications/initialized` handshake; `Mcp-Session-Id` and `MCP-Protocol-Version`
headers; re-initialize once on 404 (expired session); `tools/list` with `nextCursor` pagination;
`tools/call` → `{content, isError, structuredContent, text}` (text parts joined, other parts
summarized); cancellation notifications on abort; DELETE on `close()`. `client.toRegistry(tools,
{prefix})` maps MCP tools to the agent's registry format (`inputSchema` → `parameters`; `isError`
throws). Limits:
- **stdio servers need a bridge** (out of scope): a page cannot spawn processes, so run them
  behind a stdio ↔ Streamable HTTP proxy (e.g. `npx supergateway --stdio "…"`).
- In browsers the server must send CORS headers: `Access-Control-Allow-Origin`; allow headers
  `content-type, mcp-session-id, mcp-protocol-version`; expose `mcp-session-id`.
- No OAuth flow (pass `headers: {authorization: 'Bearer …'}`), and no resources, prompts,
  sampling or legacy HTTP+SSE.

`scripts/mcp-test-server.mjs` (`npm run mcp:test-server -- --port 8765 [--sse]`) is a zero-dependency
server with CORS and tools `get_weather(city, unit?)`, `add(a, b)` and `lookup_order(order_id)`,
backed by canned data. Its page size is 2, to exercise pagination. `test/mcp.test.js` runs the
client against it in both response modes and drives the agent loop through it.

**Built-in tools** (`src/js/tools/builtin.js`; in the chat's Tools panel calculator, current_time and
date_math are on by default, fetch_page_text and run_js off):
- `calculator`: a recursive-descent parser, never `eval`.
- `current_time`: IANA time zones via `Intl`. Returns the formatted local time plus the fields a model
  would otherwise compute (and get wrong): `date` (YYYY-MM-DD), `time`, `weekday`, `day_of_year`,
  `days_left_in_year` (including today, i.e. the days until January 1), `iso_utc`, `unix`.
- `date_math`: exact calendar arithmetic on civil dates (no time of day, so DST never shifts a count):
  `days_between` (date → end_date), `add` (amount days / weeks / months / years, negative to subtract;
  Jan 31 + 1 month = Feb 28/29), `weekday` (+ day of the year). Dates: `YYYY-MM-DD`, `"today"` /
  `"tomorrow"` / `"yesterday"` in the given (or local) time zone, or English month names. Each result
  includes a sentence the model can repeat (`"Friday, 2027-01-01 is 25 days after Monday,
  2026-12-07."`). Errors say what to send instead. Tests cover leap years (2000, 2024, 2100), month
  ends, DST weekends in two zones and "today" across zones near midnight.
- `fetch_page_text`: fetch → readable text, truncated. In browsers this is subject to CORS: most
  sites block cross-origin reads, so it only works on CORS-enabled pages or through a proxy. In
  Node it works for any URL.
- `run_js`: runs JavaScript the model writes, in a sandbox. See [run_js](#run_js-sandboxed-javascript).

The real-world trigger for date_math: asked "how many days till new year?" on December 7, 2026, a model
correctly called current_time and then answered "27 days" (the answer is 25) — its own date arithmetic.

#### run_js (sandboxed JavaScript)

`run_js({code})` returns the value of the code's last expression (or of a `return`; top-level `await`
works), JSON-formatted when possible, plus captured `console.log` output. Errors come back readable:
`SyntaxError: Unexpected end of input`, `TypeError: Cannot read properties of null (reading 'x') (line 2)`,
`timed out after 2 s (the code was stopped)`. The description tells small models to use it for any
calculation, date arithmetic, counting or sorting, with a days-until-New-Year snippet.

**Threat model.** The code is untrusted: a model wrote it, possibly steered by a malicious web page or
tool result. It must not reach the chat page (DOM, cookies, localStorage / IndexedDB / OPFS / caches,
the model's memory, other tools), the network, or the host's objects, and it must not hang the app.

**Browser** (`src/js/tools/run-js.js`), per run:
1. A fresh `<iframe sandbox="allow-scripts">` (no `allow-same-origin`: an **opaque origin** — no access
   to the app's cookies, storage or DOM, and the parent's objects are unreachable). Its `srcdoc`
   carries a CSP: `default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:; worker-src blob:;
   connect-src 'none'`, so no request can leave (fetch, XHR, WebSocket, EventSource, `import()` of a URL
   or `data:`, `importScripts`, images). It works under the app's COOP / COEP `require-corp` (srcdoc
   needs no network load). The frame is **not cross-origin isolated** (the permissions policy keeps that
   to same-origin frames), so there is no `SharedArrayBuffer` constructor. The worker also deletes
   `WebAssembly`, whose `Memory({shared: true})` would still return a shared buffer (harmless without
   a second thread to share it with, but removed). No memory is ever shared with the page.
2. The iframe starts a dedicated **Worker** from a blob URL (it inherits the CSP); the code runs in
   that worker, off the page's main thread. Before the code runs, the worker deletes (and pins to
   `undefined`, on the global and its prototypes) `fetch`, `XMLHttpRequest`, `WebSocket`,
   `EventSource`, `WebTransport`, `importScripts`, `indexedDB`, `caches`, `BroadcastChannel`, `Worker`,
   `SharedWorker`, `postMessage`, `close`, `WebAssembly` and `navigator.storage` / `locks` — defense in
   depth on top of the origin and the CSP. The code cannot forge a result: it has no `postMessage`; the
   worker's reporter is a closure it cannot reach; the iframe forwards only the first message.
3. Results travel worker → iframe → page as **strings only** (structured clone of plain strings and
   booleans), capped at 4,000 characters each. The page accepts messages only from that iframe's
   window, and only for the run it started.
4. The page **removes the iframe** after every run, which also kills the worker: on a result, on the
   timeout (default 2 s, measured from when the code is sent), or on abort. Nothing survives between
   runs.

**Node** (`run-js-node.js`, tests and the eval only: `runSandboxed` / `createRunJs` refuse it unless the
caller passes `allowNodeBackend: true`). Node's `vm` is not a security boundary. A security review
showed this concretely: the first version ran the code in a `vm` context inside a worker thread, and
its host-side helpers ran after the code. The code overrode `Array.prototype.join` & co. and walked
`Function.caller` / `Error.prepareStackTrace` frames to the (sloppy-mode) worker script. From there it
took the host's `Function` constructor, reached `process`, and executed commands. So `vm` is now only
the inner layer:
1. **Process**: each run is a fresh `node --permission` child with no `--allow-*` flags: no file-system
   reads or writes, no child processes, no worker threads, no native addons. Its environment is
   emptied (`env: {}`, and the variables libuv still passes on Windows are deleted first). It has a
   64 MB V8 heap, takes the code on stdin and writes one size-capped JSON line to stdout, and is
   SIGKILLed on timeout. The time limit counts from when the child reports that it starts the code
   (the vm timeout inside, plus a 2 s host-side kill as a backstop), and the process start has its own
   30 s deadline ("the sandbox did not start within 30 s"), so a slow start on a loaded machine no
   longer eats the code's 2 s, as the iframe sandbox already did with its `ready` message.
   **Not covered**: Node 22's permission model does not restrict network
   sockets, so code that escaped layer 2 could still open connections — one reason this backend is
   opt-in and for the app's own tests and evals, not for hostile input.
2. **Context**: a bare `vm` context (JavaScript built-ins only; WebAssembly deleted, wasm code
   generation off). A strict-mode runner is evaluated in the context before the code. It captures the
   intrinsics it needs, runs the code (indirect eval), settles its promise, and formats the result,
   the error and the console output into primitive strings with those captured functions. The child's
   own script is strict too, so there are no sloppy host frames to walk. The host never calls code the
   untrusted code could have changed, and never reads properties of values it threw: any throw out of
   the runner is the timeout. `import()` rejects with an error created inside the context (Node's own
   error object was another path to the host `Function`).

Regression test: the reviewer's technique — overridden `Array.prototype.join` / `push` / `map`,
`String.prototype.slice`, `RegExp.prototype.exec`, `JSON.stringify`, `Promise.prototype.then`,
`Object.prototype` getters, a hostile `Error.prepareStackTrace` and `caller` walks, from thrown
values, results, rejections and errors — must not write a file on the host. Against the previous
backend it does (verified); against this one it doesn't. A second test checks that the child process
itself is denied file reads, writes, `child_process` and workers, and has an empty environment.

**Limits and guarantees**:
- Time: 2 s by default (worker terminated / iframe removed). Synchronous loops and microtask loops
  are both stopped.
- Output: result and console output are each cut at 4,000 characters (`[output truncated]`).
- Memory: Node enforces a 64 MB heap (`out of memory (limit 64 MB)`). Browsers have no per-worker
  memory API, so in the browser this is **best-effort**. In installed Chrome a memory bomb (an array
  growing by 8 MB per step) is contained — sandboxed iframes get their own renderer process, the page
  stays responsive, and the run times out after 1.5–2 s (tested). In the Playwright headless shell (and
  presumably browsers that keep sandboxed frames in the page's process) it can freeze the tab. This is
  one reason run_js is off by default and asks first.
- Fidelity: full JavaScript (Date, Intl, BigInt, …) in browsers. In Node the context has no timers,
  so a promise that waits on one never settles: "the code returned a promise that never settled".
- Not protected against: the code spending its 2 s of CPU, and the user approving harmful-looking
  code (it still cannot reach anything).
- Not run_js-specific — **exfiltration through other tools**: a model steered by injected content
  (a fetched page, an MCP result) can put chat content into the arguments of tools that do reach the
  network, e.g. a `fetch_page_text` URL (`https://attacker.example/?q=<your data>`) or any MCP tool's
  arguments. The sandbox does not help there; the tool-call cards show every call's arguments, and
  network tools should only be enabled when the content they process is trusted. (A "confirm before
  the first fetch to a new domain" option would narrow this; not implemented.)

**UI**: run_js is **off by default**. The Tools panel enables it, with "Ask before running code" (on by
default): the tool-call card then shows the code as written (monospace) with **Run** / **Don't run**
buttons, and "Don't run" sends `Error: the user declined to run this code` back to the model. Run
starts disabled and ignores activation for 500 ms, and focus goes to the prompt group rather than to
Run, so a key typed into the composer at the moment the prompt appears cannot approve the code. Cards
show the result and the console output.

**Tests**: `test/run-js.test.js` (Node: results, errors with line numbers, timeout, output cap, 32 MB
memory bomb, escapes via `this.constructor.constructor`, `Function`, `import()`'s rejection, a hostile
`then` / `toJSON`, WebAssembly, prototype pollution, state between runs, the review's regression test,
the child's permissions, the opt-in). `test/ui.test.js` (headless
Chromium, the app page with COOP / COEP: the globals the code sees, fetch / `import()` / `importScripts` /
XHR / WebSocket / nested worker / `Atomics.wait` all fail and no request reaches the network, forged
`postMessage` results, timeout, huge output, host prototype pollution, no iframe left behind; the
Run / Don't run flow in a chat; and the memory bomb in installed Chrome).

Model-quality task benchmarks (GSM8K, MMLU, ARC, IFEval via lm-evaluation-harness) and KL / top-1 fidelity vs llama.cpp: [evals.md](evals.md).

**Eval** (`npm run eval:tools -- [--n 24] [--model …] [--thinking] [--system none|default|v1|<text>] [--toolset v1|v2|v2js|js] [--subset all|orig|arith] [--threads N] [--ctx N] [--configs unconstrained,constrained] [--dry-run]`; the arithmetic prompts are described [below](#arithmetic-and-dates-date_math-the-tool-prompt-and-run_js-eval); the table here is the original run: toolset v1, the v1 prompt):
`bench/tool-eval.json` has 24 fixed prompts over 8 tools: calculator, time zones, weather with a
unit enum, order ids, currency (number + 2 enums), timer (integer + optional label), email (3
string arguments), fetch, plus 3 prompts that need no tool. Each run scores the first assistant
turn with greedy decoding (tools are not executed, so final answers are not scored here; the
real-model test and the browser check below verify that answers use the results) and reports:
- tool-selection accuracy over all 24 (including "no tool");
- argument accuracy, with normalized matchers (case and whitespace insensitive, numeric equality,
  substring, and calculator expressions compared by their evaluated value);
- the valid-JSON rate (parsed without repair and schema-valid);
- latency and tokens per call, decode ms/token, and constraint ms/token.

The shared system/tools prompt (~900 tokens) is prefilled once in a warm-up, so latencies are
the steady state of a chat (each question prefills ~20 tokens). 8 threads, ctx 2048, greedy;
`results/tool-eval-<model>[-thinking][-sys].json`. "sys" = with `TOOL_SYSTEM_PROMPT`.

| Qwen3 | thinking | sys | decoding | tool selection | args (all 21 tool cases) | args, right tool | valid JSON | no-tool correct | avg call latency | constraint ms / constrained token |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.6B | off | – | unconstrained | 75% | 57% | 80% | 93% | 100% | 818 ms (28 tok) | — |
| 0.6B | off | – | constrained | 75% | 57% | 80% | **100%** | 100% | 748 ms | 0.22 (max 3.1) |
| 0.6B | off | ✓ | unconstrained | 79% | 62% | 81% | 94% | 100% | 725 ms | — |
| 0.6B | off | ✓ | constrained | 79% | 62% | 81% | **100%** | 100% | 831 ms | 0.24 (max 3.4) |
| 0.6B | on | – | unconstrained | 92% | 90% | 95% | 95% | 67% | 3.6 s (177 tok) | — |
| 0.6B | on | – | constrained | 92% | 90% | 95% | **100%** | 67% | 3.6 s | 0.28 (max 3.1) |
| 0.6B | on | ✓ | unconstrained | 92% | 90% | 95% | 100% | 67% | 3.7 s (174 tok) | — |
| 0.6B | on | ✓ | constrained | 92% | 90% | 95% | 100% | 67% | 3.7 s | 0.30 (max 4.0) |
| 1.7B | off | – | unconstrained | 79% | 76% | 100% | 100% | 100% | 2.0 s (29 tok) | — |
| 1.7B | off | – | constrained | 79% | 76% | 100% | 100% | 100% | 1.9 s | 0.22 (max 3.3) |
| 1.7B | off | ✓ | unconstrained | **92%** | **90%** | 100% | 100% | 100% | 1.8 s | — |
| 1.7B | off | ✓ | constrained | **92%** | **90%** | 100% | 100% | 100% | 1.9 s | 0.24 (max 6.5) |

What the failures look like:
- **Constrained decoding never changes which tool is called, or whether one is.** It engages only
  after `<tool_call>`; the decision is the model's. What it fixes is validity: for "an hour and a
  half" the unconstrained 0.6B writes `{"minutes": 1.5}` for an `integer` (schema error, the call
  is rejected), while the constrained one must write an integer — valid, but still wrong (`1`,
  `10`). Every constrained call in every run was schema-valid. 1.7B never produced invalid JSON.
- **Most misses are "no call"**: the model answers from memory ("The current time in Tokyo is
  12:34.", "I don't have access to real-time weather data…") for `What's the time?`, `Is it
  raining in London?`, `Where is my order A-1001?` — or with a made-up value ("The current
  temperature in Cairo is 38 degrees Fahrenheit."). The generic system prompt fixes one such case
  for 0.6B and three for 1.7B. Thinking fixes most of them for 0.6B (92%), but it also
  over-calls: it sent the haiku request to the calculator. Thinking costs 6× the tokens per call.
- **Argument errors** are semantic, not syntactic: 0.6B writes `"15% of 240"` as a calculator
  expression (the calculator has no `of`; 1.7B with the system prompt writes `240 * 0.15`, and
  without it computes the answer in its head), 0.6B omits the explicitly requested `unit`, and
  the 90-minute timer above. When 1.7B picks the right tool, its arguments are always right.
- Recommendation: 1.7B with the system prompt (92% / 90%, ~1.9 s per call) when the device can
  hold it; 0.6B with thinking for similar accuracy at ~2× the latency; plain 0.6B for speed.

**Real-model tests**: `test/agent-real.test.js` (part of `npm test`, skipped without the model,
~5–10 s) runs Qwen3-0.6B against the MCP test server: it calls `get_weather`, answers with the
canned 22 °C / sunny, handles a follow-up turn and a second conversation, and checks the prefix
reuse shown above.

**Browser check** (`node test/ui-tools-real.e2e.mjs [--model …] [--headed]`): starts the static
server and the MCP test server on free ports, loads Qwen3-0.6B in headless Chromium, turns Tools
on, adds the MCP server through the Tools panel (a cross-origin call from the page, with
`Mcp-Session-Id` exposed via CORS), and asks three questions. Result: all checks pass.
- "What is 1234 * 5678?" → `calculator {"expression": "1234 * 5678"}` → "…is 7006652." (2 steps, ~57 tok/s)
- "What time is it right now in Tokyo?" → `current_time {"timezone": "Asia/Tokyo"}` → "…6:18:36 PM UTC+9."
- "What is the weather in Tokyo right now?" → MCP `get_weather {"city": "Tokyo"}` → "…sunny with a
  temperature of 22°C. The humidity is 55%."
- One MCP session for the whole chat (`initialize`, `tools/list` ×2 pages, `tools/call`).

![Tool calls in the chat UI](img/m35-tools-chat.png)

**Limitations**:
- Small models decide poorly *whether* to call a tool (see the eval); constrained decoding only
  guarantees *well-formed* calls. Forcing a call (`toolChoice: 'required'` or a name) helps when
  the app knows a tool is needed.
- The grammar fixes the canonical formatting and does not enforce `pattern`, `format`, string
  lengths or numeric ranges. A body that does not start with the template's `\n{` after a
  text-spelled tag is left to the tolerant parser.
- Follow-up turns re-prefill the previous exchange once (template re-rendering, see above).
- Tool results longer than `maxResultChars` (8,000) are truncated; the UI shows at most 4,000
  characters per result card.
- MCP: no stdio (needs a bridge), no OAuth, CORS required in browsers (see above).

#### Arithmetic and dates: date_math, the tool prompt and run_js (eval)

`bench/tool-eval.json` also has 11 **"tool result + arithmetic"** prompts. They run to the end (up to 5
steps, ctx 4096), with calculator, current_time, date_math and run_js really executed and the clock
pinned to Monday, 2026-12-07 10:00 in New York (`toolContext: {now, timeZone}`). They are scored on the
**final answer** (e.g. "How many days are left until New Year?" must answer 25), not on the call: days
until New Year, days between two dates, weekday of a past date, age in days, today + 100 days, days to
Christmas and its weekday, price × quantity + tax, °F → °C, compound interest, an average, a sort.
`npm run eval:tools -- --model … --configs constrained --subset arith --system v1|default --toolset
v1|v2|v2js|js --ctx 4096` (`results/tool-eval-<model>-<sys>-<toolset>-arith.json`; the original 24:
`--subset all`, `results/tool-eval-<model>-sysv1-v1.json` / `-sys-v2.json`). Constrained, thinking off,
greedy, wasm with 8 threads; latencies are noisy (a 33 GB download was running).

- **before**: the old `TOOL_SYSTEM_PROMPT_V1`, the 8 original tools, and current_time with its old output
  (formatted time only);
- **after**: the new prompt (no mental arithmetic; chain tools; get today's date first), date_math, and
  the richer current_time;
- **+ run_js**: after, plus run_js;
- **run_js only**: run_js instead of calculator and date_math.

| model | original 24: selection / args, before → after | arithmetic: before | after | after + run_js | run_js only |
|---|---|---|---|---|---|
| Qwen3.5-0.8B Q8_0 | 96% / 95% → 96% / 95% | 36% | **82%** | 82% | 27% |
| Qwen3.5-2B Q4_K_M | 96% / 100% → 96% / 100% | 55% | **100%** | 73% | 55% |
| Qwen3.5-4B Q4_K_M | 100% / 100% → 100% / 100% | 82% | 91% | **100%** | 91% |
| Qwen3-1.7B Q4_K_M (JSON calls) | 92% / 90% → **100% / 100%** | 27% | **64%** | 64% | 55% |

Per case (before / after / + run_js / run_js only):

| case | Qwen3.5-0.8B | Qwen3.5-2B | Qwen3.5-4B | Qwen3-1.7B |
|---|---|---|---|---|
| days until New Year | ✗ ✓ ✓ ✓ | ✗ ✓ ✓ ✓ | ✗ ✓ ✓ ✓ | ✗ ✓ ✓ ✓ |
| days between two dates | ✓ ✓ ✓ ✗ | ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ | ✗ ✓ ✓ ✓ |
| weekday of 1976-07-04 | ✗ ✓ ✓ ✗ | ✗ ✓ ✓ ✗ | ✓ ✓ ✓ ✓ | ✗ ✗ ✓ ✗ |
| age in days | ✗ ✓ ✓ ✗ | ✗ ✓ ✓ ✗ | ✗ ✓ ✓ ✓ | ✗ ✗ ✗ ✗ |
| today + 100 days | ✗ ✓ ✓ ✗ | ✗ ✓ ✓ ✗ | ✓ ✓ ✓ ✓ | ✗ ✓ ✓ ✗ |
| days to Christmas + weekday | ✗ ✗ ✗ ✗ | ✓ ✓ ✗ ✗ | ✓ ✓ ✓ ✗ | ✗ ✓ ✗ ✗ |
| 3 × $849.99 + 8.25% tax | ✗ ✗ ✓ ✗ | ✗ ✓ ✗ ✓ | ✓ ✓ ✓ ✓ | ✗ ✓ ✓ ✓ |
| 72 °F → °C | ✗ ✓ ✓ ✗ | ✓ ✓ ✓ ✗ | ✓ ✓ ✓ ✓ | ✓ ✗ ✗ ✗ |
| compound interest | ✓ ✓ ✓ ✗ | ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ |
| average of 4 numbers | ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ | ✗ ✗ ✗ ✓ |
| sort 6 numbers | ✓ ✓ ✗ ✓ | ✓ ✓ ✗ ✓ | ✓ ✗ ✓ ✓ | ✓ ✓ ✓ ✓ |

- **The reported bug is fixed for all four models.** Before, "How many days are left until New Year?"
  was wrong everywhere: Qwen3.5-4B called current_time and answered 24, 2B answered 35, and 0.8B and
  Qwen3-1.7B said they could not know the date. After, every model calls `date_math {"operation":
  "days_between", "date": "today", "end_date": "2027-01-01"}` and answers 25.
- **date_math + the new prompt more than double arithmetic accuracy for the small models** (0.8B 36% →
  82%, Qwen3-1.7B 27% → 64%, 2B 55% → 100%) and never hurt the original 24. Qwen3-1.7B even gains 8 / 10
  points there: the prompt fixes its "answer from memory" misses.
- Two cheap changes came from reading the failures: date_math results carry today's date (with a note
  when a target date is already past), and the prompt says to get today's date before "this year" /
  "until" questions. Small models otherwise pass dates from their training years ("2024-12-25"). An earlier
  round without them (and at ctx 2048, where some runs overflowed) gave 0.8B 55% and 2B 73%.
- **run_js** works as a general fallback for the strongest model (4B: 100% with it), but small models
  write buggy code: `[42, 7, 19, 88, 3, 56].sort()` (lexicographic), `new Date.getFullYear()`,
  `import … from "https://deno.land/…"` (blocked), and dates in the wrong year. As the only compute tool
  it is never better than calculator + date_math (4B: equal; the others: 9–55 points worse). Added next to them, it helps 4B, is neutral
  for 0.8B and Qwen3-1.7B, and costs 2B 27 points (it reaches for code where date_math was right). So
  **date_math stays on by default and run_js stays opt-in**.
- Remaining misses: "this year" without calling current_time first (Christmas), arithmetic set up wrong
  (`72 * 5/9`; adding instead of averaging), and 4B "sorting" with five `min()` calculator calls until it
  ran out of steps — the "never do arithmetic in your head" rule pushes some models to over-use tools.

### Qwen3.5 XML tool calls

Qwen3.5's GGUF template (the Qwen3-Coder format; llama.cpp parses it with its `qwen3-coder` parser)
lists the tools with different instructions and has the model write XML-style calls:

```
<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "get_weather", "description": …, "parameters": {…}}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:
… (example call, then an <IMPORTANT> reminder: required parameters, reasoning only BEFORE the call)

<the system prompt, if any><|im_end|>
<|im_start|>user
What is the weather in Tokyo?<|im_end|>
<|im_start|>assistant
<think>

</think>

<tool_call>
<function=get_weather>
<parameter=city>
Tokyo
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{"city": "Tokyo", "temp_c": 22}
</tool_response><|im_end|>
```

- **Template**: `formatChat(messages, {tools, template: 'qwen35'})` writes the tools header (the
  system prompt goes after it) and leaves the conversation to the core Qwen3.5 port (assistant turns
  after the last user query keep a `<think>` block; contents and tool responses are trimmed; thinking
  is off unless enabled). Parameter values: strings raw, objects / arrays as `tojson` (`[1, "a"]`),
  numbers / booleans as text (`3`, `true`). It matches HF `apply_chat_template` (transformers.js,
  `Qwen/Qwen3.5-0.8B`) on 8 cases — single and parallel calls, two tool rounds, multi-line and typed
  values, thinking on and off, system prompts — in text and token ids
  (`test/fixtures/tools-template-cases-qwen35.json`, `node scripts/tools-template-oracle.mjs qwen35`).
  This also fixed the core template, which wrote array / object values without the spaces. Outside
  the oracle: a `null` value renders as `null` (HF's Jinja raises), and string `arguments` are parsed
  as JSON (the Jinja template would render no parameters).
- **Parser** (`tool-parser.js`: the same streaming parser and events; the call body decides the
  format): `<function=NAME>`, then `<parameter=K>` blocks. A value ends at the first `\n</parameter>\n`
  (as llama.cpp reads it). Missing newlines, a missing `</function>` and a cut-off value are tolerated.
  Values are typed by the tool's schema, as llama.cpp does: string-only properties stay text (`007`
  stays `"007"`). Other values are parsed as JSON when that yields an allowed type (`3`, `true`,
  `[1, 2]`; Python `True` / `None` count as repaired); otherwise they stay text and fail the schema
  check. `tool_call` events carry the arguments object; `raw` is the XML body. The UI card shows
  `key: value` lines while a call streams.
- **Constrained decoding** (`constrain/xml-tool-grammar.js`, on the same byte automaton, trie and mask
  cache): after `<tool_call>` comes `\n<function=` + a tool name + `>\n`, then the parameters **in any
  order**, as llama.cpp's grammar allows (the models do not always keep schema order). Each comes at
  most once and unknown names are rejected; `</function>\n` is allowed only when every required
  parameter is there, and then only `</tool_call>`. Values follow the property schema:
  - strings: free text up to `\n</parameter>\n` (multi-line allowed). Once `\n</parameter>` is
    written, the closing newline is forced; before that rule, Qwen3.5-2B (thinking) once wrote
    `</parameter></function>` and looped inside the value;
  - `enum` / `const`: one of the values;
  - number / integer / boolean / null / array / object: canonical JSON (`tojson` formatting);
  - unions that include string: free text;
  - tools without declared properties take any `[A-Za-z0-9_.-]+` names.

  Free text reuses the free-string fast path: only the 2,774 tokens (1.1%) that contain a control
  byte, `"` or `\` are simulated. Tests: accept / reject suites; trie masks equal brute force on a fake
  and the real vocabulary; steered random walks always end in a schema-valid call that renders back
  to exactly the generated text; the template's tokenization of 5 calls is never masked.
- **Cost** (Qwen3.5 vocabulary: 248,044 tokens, a 591k-node trie built in 0.3–0.45 s): 0.31 ms/token
  cold (template calls) and 0.21 ms warm (random walks) in the unit tests. In the eval it is 0.5–0.75
  ms per constrained token, with a worst single step of 9–16 ms (a cold mask after a partial
  `\n</par…` match scans the vocabulary once). That is 2–3% of a 0.8B decode step while inside a call,
  under 1% for 4B, and 0.15–0.2 ms averaged over all tokens with thinking on. Call latency is the same
  with and without the constraint, within noise. Per token this is about 2× Qwen3's cost: the
  vocabulary is 1.6× larger and the structural tokens are finer (`<`, `function`, `=get`, …).
- **Agent**: `runAgent` picks the format from `engine.info.config.arch` (or `template`). With thinking
  on, the generation prompt opens the `<think>` block (as Qwen3.5's template does), so the reasoning
  streams as thinking text. **Prefix reuse with a recurrent state** (`test/agent-real.test.js`,
  Qwen3.5-0.8B Q8_0, MCP `get_weather` + calculator, 8 threads):

| run | step | prompt | cached | prefilled | |
|---|---|---|---|---|---|
| "What is the weather in Tokyo right now?" (cold) | 1 | 593 | 0 | 593 | → `get_weather {"city": "Tokyo", "unit": "celsius"}` |
| | 2 | 672 | 632 = 593 + 39 generated | **40** | the `<tool_response>` turn only: the live state continues |
| follow-up "And in Paris?" on `done.messages` | 1 | 698 | 586 (before: 0) | 112 (before: 698) | from the checkpoint at the previous assistant turn |
| | 2 | 775 | 736 | 39 | |
| new conversation, another question | 1 | 602 | 572 (before: 0) | 30 (before: 602) | from the checkpoint at the end of the system / tools turn |

Within a run, each prompt extends everything cached, so the live recurrent state simply continues.
Across turns the template re-renders the history (earlier assistant turns lose their `<think>`
blocks), so the state has to come from a checkpoint. With 4 LRU slots and 3 checkpoints per prefill, a
2-step run evicted exactly the two that matter (cached 0, "before" above). The engine now pins both
for the current prompt: the end of the system turn, and the start of the first assistant turn after
the last user query.

**Eval across models** (`npm run eval:tools -- --model … [--system default] [--thinking]`, the 24
prompts above, greedy, wasm engine in Node with 8 threads, ctx 2048). Qwen3.5 uses the XML format and
Qwen3 the JSON one. "valid" = parsed without repair and schema-valid, unconstrained → constrained.
Selection and arguments were identical with and without the constraint in every run, so they are
listed once. Latency and tok/s are unconstrained / constrained; they are noisy because another agent
was benchmarking on the machine (the 0.8B Q8_0 decode measured 22.5 ms/token in a quieter re-run).
`results/tool-eval-<model>[-thinking][-sys].json`:

| model | thinking | sys | tool selection | args (all 21 tool cases) | args, right tool | valid calls | no-tool correct | avg call latency (tokens) | decode tok/s | constraint ms / constrained token |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B Q8_0 | off | ✓ | 96% | 95% | 95% | 100% → 100% | 67% | 1.3 s / 1.3 s (40) | 36 / 36 | 0.75 (max 11) |
| Qwen3.5-0.8B Q4_K_M | off | ✓ | 88% | 86% | 95% | 100% → 100% | 67% | 0.8 s / 0.9 s (40) | 59 / 56 | 0.65 (max 9) |
| Qwen3.5-2B Q4_K_M | off | ✓ | 96% | **100%** | 100% | 100% → 100% | 67% | 2.0 s / 2.0 s (43) | 26 / 27 | 0.71 (max 14) |
| **Qwen3.5-4B Q4_K_M** | off | ✓ | **100%** | **100%** | 100% | 100% → 100% | 100% | 3.7 s / 3.3 s (37) | 13 / 14 | 0.63 (max 11) |
| Qwen3-1.7B Q4_K_M (baseline, JSON calls) | off | ✓ | 92% | 90% | 100% | 100% → 100% | 100% | 1.4 s / 1.6 s (28) | 26 / 23 | 0.34 (max 7) |
| Qwen3.5-0.8B Q8_0 | off | – | 96% | 90% | 95% | 100% → 100% | 100% | 1.1 s / 1.1 s (39) | 43 / 41 | 0.64 (max 9) |
| Qwen3.5-2B Q4_K_M | off | – | 96% | 90% | 95% | 95% → 95% | 100% | 1.9 s / 2.0 s (43) | 26 / 26 | 0.72 (max 13) |
| Qwen3.5-4B Q4_K_M | off | – | 96% | 95% | 100% | 100% → 100% | 100% | 3.5 s / 3.8 s (37) | 13 / 13 | 0.74 (max 14) |
| Qwen3-1.7B Q4_K_M | off | – | 79% | 76% | 100% | 100% → 100% | 100% | 1.3 s / 1.5 s (29) | 28 / 26 | 0.35 (max 4) |
| Qwen3.5-0.8B Q8_0 | on | ✓ | 92% | 95% | 95% | 96% → **100%** | 33% | 2.8 s / 2.9 s (110) | 43 / 40 | 0.66 (max 14) |
| Qwen3.5-2B Q4_K_M | on | ✓ | **100%** | **100%** | 100% | 100% → 100% | 100% | 4.9 s / 4.8 s (120) | 26 / 26 | 0.65 (max 14) |
| Qwen3.5-4B Q4_K_M | on | ✓ | **100%** | **100%** | 100% | — → 100% | 100% | — / 11.8 s (115) | — / 11 | 0.76 (max 28) |

- **Qwen3.5 decides much better whether to call a tool.** Qwen3.5-0.8B Q8_0 (96% / 95%) beats
  Qwen3-1.7B Q4_K_M (92% / 90%) with fewer weight bytes (812 vs 1,107 MB), and Qwen3.5-2B gets every
  argument right. Qwen3's typical miss — answering "Is it raining in London?" from memory — shows up
  once (0.8B without the system prompt says it "cannot access external websites" instead of calling
  `fetch_page_text`). Qwen3.5's misses mostly go the other way: it **over-calls** on the no-tool
  prompts with the tool system prompt (a haiku request sent to `fetch_page_text` on Wikipedia,
  "Thank you" in Spanish sent to the calculator). Without the system prompt, no-tool accuracy is 100%
  and selection is unchanged for 0.8B, so Qwen3.5 does not need `TOOL_SYSTEM_PROMPT` the way Qwen3
  does (Qwen3-1.7B: 79% without it). Qwen3.5-4B makes no mistakes with it.
- Argument errors: "15% of 240" becomes `15 * 240` (0.8B); 0.8B Q4_K_M sent two weather questions to
  `fetch_page_text`. Q4_K_M costs the 0.8B model 8 points of selection, for ~1.4× faster decode.
- Thinking: about 3× the tokens per call. It brings 2B and 4B to 100% everywhere, but makes the 0.8B
  over-call more (no-tool 33%). Unconstrained, 0.8B wrote `{"minutes": 1.5}` for an integer; the
  constraint makes it `1`.
- Every constrained call was schema-valid. The unconstrained Qwen3.5 calls were valid too (apart from
  the 1.5-minute timer), so here the constraint is a guarantee rather than a fix. The 95% for 2B
  without the system prompt is a call cut by the eval's 128-token cap after a long preamble.
- Recommendation: Qwen3.5-2B Q4_K_M (100% args, ~2 s per call on wasm) or 4B when the device can hold
  it (2.9 GiB of wasm memory at ctx 2048); Qwen3.5-0.8B for speed. All three beat Qwen3-1.7B.

**Real-model tests**: `test/agent-real.test.js` runs both Qwen3-0.6B and Qwen3.5-0.8B (each skipped
when not downloaded) through the MCP and add-tool runs and the prefix-reuse checks above.

**Browser check, Qwen3.5-0.8B** (`node test/ui-tools-real.e2e.mjs --model Qwen3.5-0.8B-Q8_0.gguf`,
headless Chromium, wasm, 4 threads; the MCP test server added through the Tools panel). All checks pass:
- "What is 1234 * 5678?" → `calculator {"expression": "1234 * 5678"}` → "The result of 1234 * 5678 is
  7,006,652." (2 steps, 60 tokens, 49 tok/s; step 2 prompt 824, 799 cached)
- "What time is it right now in Tokyo?" → `current_time {"timezone": "Asia/Tokyo"}` → "…Tuesday, December
  8, 2026 at 12:19:24 AM GMT+9."
- "What is the weather in Tokyo right now?" → MCP `get_weather {"city": "Tokyo", "unit": "celsius"}` →
  "…sunny with a temperature of 22°C and a humidity of 55%." (step 2: 1,067 of 1,107 tokens cached)
- One MCP session for the whole chat. The tool-call cards stream `key: value` lines from the XML.

![Qwen3.5-0.8B tool calls in the chat UI](img/m5-qwen35-tools-chat.png)

## Low-bit weights

Q8_0 down to Q2_K: every K-quant (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K), Q4_0 / Q4_1 and IQ4_XS / IQ4_NL run on both backends;
the IQ1 / IQ2 / IQ3 codebook quants don't (parked in [docs/future-ideas.md](future-ideas.md)). Step 2 added the 4-bit
kinds below; Q5_K came with Qwen3.5 (M5), IQ4_XS with Qwen4 (M6), Q2_K / Q3_K / IQ4_NL with the low-bit step —
see [Q2_K, Q3_K and IQ4_NL](#q2_k-q3_k-and-iq4_nl-low-bit-step).

### 4-bit weights (Q4_K_M, Q4_0, Q6_K)

Step 2 of the roadmap: 4-bit (and 6-bit) GGUF files run with their own WAT kernels, chosen per
tensor. GGUF quantizations mix types; the unsloth Qwen3 files contain:

| file | weight matrices |
|---|---|
| Q4_K_M | Q4_K (q, k, o, gate, up; attn_v / ffn_down in 14 of 28 layers) + Q6_K (token_embd = the tied lm_head; attn_v / ffn_down in llama.cpp's "more bits" layers 0–2, 5, 8, …, 23–27) |
| Q4_0 | Q4_0 + Q4_1 (ffn_down of layers 0–2) + Q6_K (token_embd) |
| Q6_K | Q6_K |

So Q4_K_M needs Q4_K **and** Q6_K kernels and Q4_0 needs Q4_0, Q4_1 and Q6_K: four new kinds.

**Repacked layouts** (spec in `src/js/quants.js`; WAT `repack_*` at load, checked byte for byte
against the JS versions in `src/js/quants-ref.js`). Same geometry as Q8_0x8 — 8-row groups, 32-column
blocks, 16-byte vectors of 4 rows × 4 columns — but the codes stay packed: nothing is expanded to
int8 at load, so a token streams ~4.6 (Q4_K) / 6.6 (Q6_K) bits per weight, which is where decode
gets its speed. A `v128` load plus and/shift (and an or with the 2-bit plane for Q6_K) yields 16
lanes ready for the dot.

| kind | weights per group-block (8 rows × 32 columns) | scales | bits / weight in memory (GGUF) |
|---|---|---|---:|
| Q4_0x8 | 128 B: byte *i* of vector *k* = rows 0–3 (low nibble) / rows 4–7 (high nibble) of column quad *k* | f16 *d* per row and block | 4.5 (4.5) |
| Q4_1x8 | same | f16 *d*, *m* | 5.0 (5.0) |
| Q4_Kx8 | same | per 8 rows × 256 columns: f16 *d*, *dmin*; per block u8 scale + u8 min (the 6-bit values, widened) | 4.625 (4.5) |
| Q6_Kx8 | 128 B low nibbles + 64 B of 2-bit planes (one vector holds the high bits of 4 weight vectors) | f16 *d* per row and 256 columns; int8 scale per 16-column half | 6.5625 (6.5625) |

**Kernels — no sign trick needed.** The codes are unsigned (0..15, 0..63), i.e. valid `i7`
operands, so `i32x4.relaxed_dot_i8x16_i7x16_add_s(x, codes)` with the signed int8 activation as the
`i8` operand is exact on x86 (`pmaddubsw` / `vpdpbusd` read that operand as unsigned) and on ARM
(`sdot`) alike — these kernels are portable by construction and need no `|x|` / sign-mask copy. The
offsets and mins are applied with per-block sums of the int8 activations, which `quantize_q8` now
writes next to them (i16 sums of both 16-column halves and f32 `xs·sum` per 32-block):
- Q4_0: Σ *d*(*q*−8)*x* = *d*·(dot − 8·S₃₂)  ·  Q4_1: *d*·dot + *m*·(xs·S₃₂)  ·  Q4_K: *d*·sc·dot − *dmin*·*m*·(xs·S₃₂)
- Q6_K: *d*·(sc₀·(dot₀ − 32·S₁₆ₐ) + sc₁·(dot₁ − 32·S₁₆ᵦ)) — both halves combined in integers (< 2²⁴, exact in f32).

Activations stay the per-32-block int8 of the Q8_0 path (finer than llama.cpp's per-256 Q8_K for
K-quants). Each (row, 32-block) contributes one i32 → f32 multiply-add (Q4_1 / Q4_K: + the min term),
in the same order in the decode kernel (8 rows per pass) and the 8 rows × 4 tokens prefill kernel, so
batched prefill stays bit-identical to token-by-token decode. Tiers as for Q8_0: relaxed (decode +
4-token prefill, unrolled by `scripts/gen-kernels.mjs`), SIMD128 (i16 dots on codes widened as
unsigned) and scalar. Two details mattered for speed (Chromium, 1 thread): keeping `v128` constants
in locals (V8 re-materializes a `v128.const` at every use: Q4_0 decode in cache 51 → 67 Gweights/s),
and converting the Q4_K / Q6_K super-scales exactly instead of with the `(bits << 13) · 2¹¹²` trick
of the Q8_0 path: Q6_K's *d* is often an f16 subnormal (~1e-5), which that trick turns into an f32
denormal, and x86 multiplies with denormal operands are ~10× slower (lm_head took 12.9 instead of
4.5 ms per token at 1 thread).

Kernel bench (`npm run bench:quants-kernels`, Chromium, 1 thread, random blocks):

| kind | bits / weight | decode from DRAM, GB/s (Gweights/s) | decode in cache, Gweights/s | prefill GEMM (64 tokens), GMAC/s |
|---|---:|---:|---:|---:|
| Q8_0 | 8.5 | 45.4 (42.7) | 59.6 | 73.9 |
| Q4_0 | 4.5 | 33.8 (60.1) | 66.6 | 106.4 |
| Q4_1 | 5.0 | 33.0 (52.8) | 57.1 | 89.8 |
| Q4_K | 4.625 | 27.5 (47.6) | 53.8 | 90.2 |
| Q6_K | 6.5625 | 28.2 (34.3) | 36.9 | 71.7 |

4-bit prefill GEMMs beat Q8_0's (no sign trick, one unpack per 4 tokens). One decoding thread is
compute-bound on unpacking (24–34 GB/s), so the 4-bit gain needs ≥ 2 threads to reach the DRAM
ceiling (~57–60 GB/s, which the profile shows every 4-bit matrix reaching at 4 threads).

**Per-tensor dispatch.** A weight matrix is a list of `{kind, q, s, end row}` segments: the fused
`[Wq; Wk; Wv]` of a Q4_K_M layer whose `attn_v` is Q6_K is two segments, and the row ranges of a
matvec / prefill tile are split at segment boundaries (`$range` / `$mm_tile` in `llm.wat`). The loader
takes every tensor's type from the header, plans memory from the real types (`guessTypes()` predicts
them for header-less estimates — catalog, cached picker checks — exactly for these files) and repacks
each piece with `repack_<type>`; the embedding row of token *t* is dequantized exactly as llama.cpp's
`dequantize_row_*`.

**Per-model wasm modules.** `scripts/build.mjs` composes `llm.wat` with `;;#if q8 / q40 / q4k / q6k`
sections into one module per quant set × SIMD tier × threads; the engine reads the GGUF header
(architecture + tensor types) and the feature probes, then fetches only the matching module
(`llm-<arch>-<set>[-simd|-scalar][-st].wasm`, arch `qwen3` or `qwen35` (`;;#if qwen35` adds the DeltaNet code); `llm.wasm` with every type and arch is the fallback). Sizes
(`npm run size`, KB = 1024 B; the `-st` twins are ~0.2 KB smaller; `serve.mjs` sends the `.wasm.br`):

| module | weight types | raw | gzip | brotli | `-simd` raw | `-scalar` raw |
|---|---|---:|---:|---:|---:|---:|
| `llm-qwen3-q8` | Q8_0 | 22.9 | 7.1 | 6.0 | 16.7 | 7.4 |
| `llm-qwen3-q4km` | Q4_K, Q6_K | 31.7 | 8.3 | 7.1 | 22.2 | 9.8 |
| `llm-qwen3-q40` | Q4_0, Q4_1, Q6_K | 34.6 | 8.5 | 7.2 | 23.3 | 10.2 |
| `llm-qwen3-q6k` | Q6_K | 23.3 | 7.6 | 6.5 | 18.7 | 8.4 |
| `llm-qwen35-q8` | Q8_0 + DeltaNet | 25.4 | 8.1 | 6.9 | 19.2 | 9.4 |
| `llm-qwen35-q4km5` | Q4_K, Q5_K, Q6_K, Q8_0 + DeltaNet | 51.7 | 11.9 | 9.6 | 30.7 | 14.0 |
| `llm` (fallback) | all six, both archs | 63.0 | 12.5 | 10.1 | 35.4 | 15.8 |

### Quantization comparison

`npm run bench:quant -- --models a.gguf,b.gguf,...` (`scripts/quant-bench.mjs`;
`results/quant-2026-12-07.md|json`, measured at 6fb0e8a — the later 3baa70d only made the Q4_K
prefill kernel ~4 % faster and left every logit bit-identical). Speed: Chromium, a fresh browser per
run, model from a local `File`, the 128-token raw prompt, 128 greedy tokens, ctx 4096, median of 3
runs interleaved across models (min–max in the .md), threads 4 / auto. Peak = the Chromium
renderer's peak working set, wasm = the engine's wasm memory at ctx 4096. PPL: Alice in Wonderland
ch. I–II (`bench/ppl/alice-ch1-2.txt`, Project Gutenberg #11, public domain; 5,741 tokens),
llama-perplexity's method (11 chunks of 512, second half scored) — ours, and llama.cpp's
`llama-perplexity` on the same file. Tools: the 24-prompt eval, constrained, thinking off, tool system
prompt (selection / argument accuracy).

| model | quant | file MiB | module | weights in memory MiB | wasm MiB | renderer peak MiB | prefill tok/s 4t / auto | decode tok/s 4t / auto | PPL (ours) | PPL (llama.cpp) | tools sel. / args |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | Q8_0 | 610 | q8 | 604 | 1066 | 1574 | 502 / 690 | 72.1 / 69.2 | 23.07 ± 1.27 | 23.00 | 79% / 62% |
| Qwen3-0.6B | Q6_K | 472 | q6k | 466 | 929 | 1298 | 477 / 630 | 81.1 / 79.4 | 22.83 ± 1.26 | 23.09 | 79% / 62% |
| Qwen3-0.6B | Q4_K_M | 378 | q4km | 378 | 841 | 1114 | 549 / 713 | **97.5 / 93.3** | 24.60 ± 1.37 | 24.74 | 79% / 57% |
| Qwen3-0.6B | Q4_0 | 364 | q40 | 359 | 821 | 1080 | 683 / 774 | **102.0 / 98.7** | 25.11 ± 1.38 | 25.11 | 58% / 38% |
| Qwen3-1.7B | Q8_0 | 1749 | q8 | 1744 | 2212 | 3250 | 162 / 226 | 25.0 / 25.0 | 15.28 ± 0.92 | 15.37 | 92% / 90% |
| Qwen3-1.7B | Q4_K_M | 1056 | q4km | 1068 | 1536 | 2494 | 181 / 261 | **38.5 / 38.4** | 15.31 ± 0.89 | 15.32 | **92% / 90%** |

Relative to the same model's Q8_0 file:

| model | quant | file size | decode 4t / auto | prefill 4t / auto | PPL |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | Q6_K | 0.77× | 1.12× / 1.15× | 0.95× / 0.91× | −1.0 % |
| Qwen3-0.6B | Q4_K_M | 0.62× | **1.35× / 1.35×** | 1.09× / 1.03× | +6.6 % |
| Qwen3-0.6B | Q4_0 | 0.60× | 1.41× / 1.43× | 1.36× / 1.12× | +8.8 % |
| Qwen3-1.7B | Q4_K_M | 0.60× | **1.54× / 1.53×** | 1.11× / 1.16× | +0.2 % |

**Our perplexity matches llama.cpp's** within 1.1 % on every file (the error bars are ±5–6 %), which
validates the 4-bit paths end to end; the small differences come from per-32 vs per-256 (Q8_K)
activation quantization and the bf16 vs f16 KV cache.

**vs native llama.cpp** (`npm run bench:compare -- --models … --engines llmwasm,llamacpp --threads 4
--runs 3`, `results/compare-2026-12-07-q4km.md`, same session; llama.cpp b13041, AVX-512 VNNI):

| model | decode tok/s llm.wasm / llama.cpp | prefill tok/s llm.wasm / llama.cpp |
|---|---:|---:|
| Qwen3-0.6B Q4_K_M | 92.1 / 98.8 (**0.93×**) | 538 / 988 (0.54×) |
| Qwen3-1.7B Q4_K_M | 36.8 / 39.4 (**0.93×**) | 172 / 322 (0.53×) |
| Qwen3-0.6B Q8_0 (reference) | 64.9 / 67.5 (0.96×) | 477 / 552 (0.86×) |

**Against the ~1.7× expectation.** Weight bytes per token drop 1.60× (0.6B: 633 → 396 MB incl.
scales) and 1.63× (1.7B: 1.83 → 1.12 GB), so ~1.6× is the ceiling for the bandwidth-bound part.
Measured decode: **1.35× for 0.6B Q4_K_M, 1.54× for 1.7B Q4_K_M**, 1.41–1.43× for Q4_0 (fewest
bytes, cheapest unpack), 1.12–1.15× for Q6_K. The matrices themselves run at the wasm read ceiling
(4 threads, llm-prof profile of 0.6B Q4_K_M: ~6.9 of 8.6 ms of wasm time per token, at ~57 GB/s); what does not shrink with
the weights — attention, barriers, norms / quantization, the per-token JS round trip, ~1.7 ms — is a
larger share of a 0.6B token than of a 1.7B one, hence 1.35× vs 1.54×. Prefill is compute-bound: the
4-bit kernels are faster per MAC than Q8_0's (+3–36 %; Q6_K −5–9 %), but llama.cpp's repacked
AVX-512 Q4_K GEMM is 1.8× ours, while for Q8_0 we are at 0.86×. Decode stays at 0.93× native. Quality:
1.7B Q4_K_M keeps the 1.7B Q8_0 perplexity (+0.2 %) and tool accuracy (92 % / 90 %) at 0.6× the
download, 1.54× the decode speed and 0.77× the peak memory — the best default where 2.5 GB fit; 0.6B
Q4_K_M costs +6.6 % PPL and some argument accuracy; Q4_0 hurts the 0.6B model (PPL +8.8 %, tool
selection 79 → 58 %).

**Tests** (`npm test`): `test/quants.test.js` — WAT repack == JS spec on random blocks and on real
tensors of each file; every kernel (relaxed / SIMD128 / scalar) against a reference built from
llama.cpp's dequantization (row ranges, edge shapes); prefill kernels == decode kernels bit for bit;
embedding rows exactly equal to `dequantize_row_*`; activation block sums; module choice and
`kinds()` of all 31 modules; `guessTypes` vs the files. `test/forward-quants.test.js` — per file
(0.6B Q4_K_M / Q4_0 / Q6_K): logits vs the JS reference forward on the same GGUF (top-5 within 0.21 /
0.22 / 0.20 at positions 1–9, argmax equal unless the reference gap is < 0.25), bit-identical logits
for 1–8 threads and static / dynamic splits and batched vs token-by-token, greedy " Paris" + chat,
SIMD128 and scalar builds, the per-model module; 1.7B Q4_K_M answers " Paris". Q8_0 logits are
bit-identical to before step 2.

**Limitations / known issues**
- Supported (now): every K-quant, Q4_0 / Q4_1, IQ4_XS / IQ4_NL and Q8_0 matrices (F32 / F16 / BF16 matrices are
  re-quantized to Q8_0 on wasm); IQ1 / IQ2 / IQ3 codebook quants and Q5_0 / Q5_1 are rejected by the header check with
  the reason, F16 / BF16 files by their name (at step 2: Q8_0, Q6_K, Q4_K_M, Q4_0 only). Qwen4's n-gram table
  (`per_layer_token_embd`, read row by row on the CPU, `src/js/ple.js`) also accepts Q5_1 (UD-Q5_K_XL); an unsupported
  table type is rejected while the header is read (`checkPleTable`).
- Greedy text of 4-bit files diverges from llama.cpp's earlier than for Q8_0 (0.6B Q4_K_M: at the
  first generated token of the compare prompt; 1.7B: token 17; Q8_0: identical for 64 tokens). Both
  are within int8-activation noise of the f32 reference (llama.cpp quantizes K-quant activations per
  256, we per 32 — since the K-quant prefill step also per 256, see below).
- Prefill is 0.53–0.54× native llama.cpp for Q4_K_M (128-bit SIMD vs AVX-512). Update: per-256 activation scales for
  K-quants (integer accumulation across a super-block) took it to 0.66–0.80×, see
  [K-quant prefill](#k-quant-prefill-integer-superblock-accumulation-k-format-activations).
- One decoding thread is compute-bound on 4-bit (58 vs 56 tok/s for Q8_0); ≥ 2 threads needed.
- Q4_K's 6-bit scales are widened to bytes in memory (+2.8 % weight bytes vs the file).
- `scripts/serve.mjs` now serves `.wasm.br`: an already running dev server needs a restart to use it.

### Q2_K, Q3_K and IQ4_NL (low-bit step)

Goal: more of unsloth's files load, in particular the dynamic "UD" quants. Three new kinds — **Q2_K**, **Q3_K**,
**IQ4_NL** — on every wasm tier and on WebGPU; IQ4_XS (M6) now also serves Qwen3 / Qwen3.5 files through their own
per-model modules. Weight types per backend after this step:

| GGUF type | bits / weight (file → wasm memory) | wasm relaxed SIMD (decode + 4-token prefill) | wasm SIMD128 | wasm scalar | multi-memory (`wmem`) | WebGPU (matvec, f32 / f16 / int8 matmul) |
|---|---|---|---|---|---|---|
| Q8_0 | 8.5 → 8.5 | ✓ | ✓ | ✓ | ✓ | ✓ |
| Q6_K | 6.5625 → 6.5625 | ✓ | ✓ | ✓ | ✓ | ✓ |
| Q5_K | 5.5 → 5.625 | ✓ (M5) | ✓ | ✓ | ✓ | ✓ |
| Q4_K, Q4_0, Q4_1 | 4.5 → 4.625, 4.5, 5.0 | ✓ (step 2) | ✓ | ✓ | ✓ | ✓ |
| IQ4_XS | 4.25 → 4.3125 | ✓ (M6; Qwen3 / Qwen3.5 modules **new**) | ✓ | ✓ | ✓ | ✓ |
| **IQ4_NL** | 4.5 → 4.5 | **new** | **new** | **new** | **new** | **new** |
| **Q3_K** | 3.4375 → 3.5625 | **new** | **new** | **new** | **new** | **new** |
| **Q2_K** | 2.625 → 2.625 | **new** | **new** | **new** | **new** | **new** |
| F32 / F16 / BF16 matrices | | re-quantized to Q8_0 at load | | | | f32 rows |
| IQ1_S/M, IQ2_XXS/XS/S/M, IQ3_XXS/S | | ✗ codebook quants, parked ([future ideas](future-ideas.md)) | | | | ✗ |

Before: IQ4_NL existed only as a JS row dequantizer (Qwen4's n-gram table); Qwen3 / Qwen3.5 IQ4_XS files fell back to
`llm.wasm` and the picker rejected them by name; Qwen3.5 UD files failed the header check on their two F16 matrices.

**Layouts** (spec in `src/js/quants.js`, JS repack in `quants-ref.js`, WAT `repack_*` checked byte for byte). Codes stay
packed, as for the 4-bit kinds: one `v128` load + shift / and yields 16 lanes for the dot.
- **Q2_Kx8**: per 8 rows × 32 columns, four 16-byte 2-bit planes (vector *k2* holds V[0][2k2] in bits 0–1, V[1][2k2]
  2–3, V[0][2k2+1] 4–5, V[1][2k2+1] 6–7, as Q6_K's high planes); per 8 rows × 256 columns f16 *d*, *dmin*, then per
  32-block the 4-bit scale / min pairs of its two 16-column halves **kept packed** (one byte per row each): 2.625 bits
  per weight, exactly the file's.
- **Q3_Kx8**: the same 2-bit planes + two 16-byte planes of the third bit (vector *k4*: bit 2i + h = V[h][4k4 + i], as
  Q5_K's fifth bit), codes biased to 0..7 (llama.cpp's `q − (hmask ? 0 : 4)` = `(q | hbit << 2) − 4`); the 6-bit scales
  widened to int8 per 16-column half (as Q6_K): 3.5625 bits per weight (+3.6 % vs the file).
- **IQ4_NLx8**: Q4_0's layout (f16 *d* per 32-block), the codes index `kvalues_iq4nl`.

**Kernels — no sign trick for Q2_K / Q3_K.** Q2_K codes (0..3) and biased Q3_K codes (0..7) are unsigned, so
`i32x4.relaxed_dot_i8x16_i7x16_add_s(x, codes)` is exact on every engine. Per (row, 32-block), in integers:
- Q2_K: *d*·*xs*·(sc₀·dot₀ + sc₁·dot₁) − *dmin*·*xs*·(m₀·S₁₆ₐ + m₁·S₁₆ᵦ) — the min term is one `i32x4.dot_i16x8_s` of the
  rows' (m₀, m₁) pairs (an `i8x16.shuffle` of the unpacked nibbles) against the activation half sums splatted as an
  (S₁₆ₐ, S₁₆ᵦ) pair (one `v128.load32_splat`).
- Q3_K: *d*·*xs*·(sc₀·(dot₀ − 4·S₁₆ₐ) + sc₁·(dot₁ − 4·S₁₆ᵦ)), Q6_K's epilogue with the bias 4 instead of 32.
- IQ4_NL: IQ4_XS's path (`i8x16.swizzle` through the 16-entry table, sign trick on |x|) with Q4_0's per-block scales.

Same structure as the other kinds: unrolled decode (8 rows) and 4-token prefill kernels with the same per-token
arithmetic (batched prefill bit-identical to decode), SIMD128 (i16 dots) and scalar tiers, embedding rows exactly as
`dequantize_row_*`, and `wmem` copies for multi-memory. **WebGPU**: Q2_K super-blocks repacked to 80 B (qs + scales)
+ a `d | dmin` word, Q3_K to 112 B (hmask, qs, scales + 4 B padding) + f16 *d* pairs, IQ4_NL as Q4_0; `deq16` /
`dot16` (decode matvec, f32 / f16 prefill tiles, embedding) and the int8 codes of the `dot4I8Packed` prefill path
(Q3_K's bias as its min term, 4·scale).

Kernel bench (`npm run bench:quants-kernels`, Chromium, 1 thread, random blocks; all kinds, this run):

| kind | bits / weight | decode from DRAM, GB/s (Gweights/s) | decode in cache, Gweights/s | prefill GEMM (64 tokens), GMAC/s |
|---|---:|---:|---:|---:|
| Q8_0 | 8.5 | 42.3 (39.8) | 54.2 | 74.9 |
| Q6_K | 6.5625 | 28.1 (34.2) | 36.6 | 70.6 |
| Q5_K | 5.625 | 23.8 (33.8) | 36.2 | 79.7 |
| Q4_K | 4.625 | 29.4 (50.9) | 54.4 | 89.6 |
| Q4_0 | 4.5 | 33.2 (59.1) | 65.8 | 105.3 |
| IQ4_NL | 4.5 | 18.7 (33.3) | 34.1 | 53.8 |
| IQ4_XS | 4.3125 | 16.9 (31.3) | 33.0 | 52.4 |
| Q3_K | 3.5625 | 15.4 (34.5) | 35.2 | 70.9 |
| Q2_K | 2.625 | 15.3 (46.7) | 47.8 | 75.5 |

One thread is compute-bound on unpacking (Q2_K 47 Gweights/s, Q3_K 35); at 4 threads every kind reaches the
DRAM ceiling, so decode speed follows the bytes. The IQ4 kinds pay for the table lookup and the sign trick in prefill
(~0.75× Q8_0's prefill on wasm; the GPU doesn't care).

**Modules** (new per-model sets; the existing ones are unchanged; own budget `wasmLowRaw` in `npm run size`):

| module | weight types | raw KB | brotli KB | `-simd` raw | `-scalar` raw |
|---|---|---:|---:|---:|---:|
| `llm-qwen3-q2k` | Q2_K, Q3_K, Q6_K (Q2_K, Q2_K_L, Q3_K_S files) | 42.2 | 8.3 | 27.4 | 12.4 |
| `llm-qwen3-q3km` | Q3_K, Q4_K, Q5_K, Q6_K (Q3_K_M, Q3_K_L) | 50.3 | 8.5 | 30.8 | 13.6 |
| `llm-qwen3-iq4` | IQ4_XS, Q4_K, Q5_K, Q6_K (IQ4_XS, UD-Q4_K_XL) | 49.4 | 8.5 | 29.6 | 12.8 |
| `llm-qwen3-iq4nl` | IQ4_NL, Q6_K | 30.3 | 7.3 | 21.2 | 9.5 |
| `llm-qwen35-q3km5` | Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 + DeltaNet | 61.5 | 10.6 | 35.6 | 16.6 |
| `llm-qwen35-iq45` | IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0 + DeltaNet (IQ4_XS, UD-Q4_K_XL) | 60.5 | 10.5 | 34.4 | 15.8 |
| `llm-qwen35-iq4nl5` | IQ4_NL, Q5_K, Q6_K, Q8_0 + DeltaNet | 50.7 | 10.2 | 30.1 | 14.1 |
| `llm` (fallback) | all nine kinds, every arch | 100.8 | 14.1 | 53.4 | 25.8 |
| `wmem` (multi-memory) | all nine kinds' kernels + repack | 78.6 | 6.9 | 30.3 | 11.1 |

**Files that load now** (unsloth repos; checked: header check, both backends, greedy, PPL): Qwen3-0.6B **Q2_K**,
**Q3_K_M**, **IQ4_XS**, **IQ4_NL**, **UD-Q4_K_XL**; Qwen3.5-0.8B **Q3_K_M**, **IQ4_XS**, **IQ4_NL**, **UD-Q4_K_XL**;
Qwen3.5-4B **Q3_K_M**. Same type recipes (from their headers): Q2_K_L, Q3_K_S, Q3_K_L and the IQ4 / Q3_K / Q2_K /
UD-Q4_K_XL files of the 1.7B / 2B / 4B sizes. **Still rejected**: UD-Q2_K_XL and UD-Q3_K_XL (their attn_q / attn_k /
ffn_gate / ffn_up in a few layers are IQ3_XXS / IQ3_S / IQ2_S / IQ2_XS) and UD-IQ1 / IQ2 / IQ3 files — the picker
names the types and says codebook quants aren't supported yet.

**Validation.**
- Dequantization: llama.cpp's `dequantize_row_q2_K` / `q3_K` ported to `quants-ref.js`, bit-exact vs gguf-py on rows of
  real Q2_K / Q3_K / IQ4_NL tensors (`scripts/oracle/dequant-oracle.py` → `test/fixtures/k23-dequant-oracle.json`).
- Kernels (`test/quants.test.js`): every tier vs a reference from that dequantization on random and real tensors,
  prefill == decode bit for bit, embeddings exact, `kinds()` of every module, module choice per file.
- Forward (`test/forward-lowbit.test.js`, 9 files): top-5 logits vs the f32 JS reference within 0.13–0.44 at positions
  1–9 (int8 activations), bit-identical logits across 1–8 threads, static / dynamic splits and batched prefill,
  **24 greedy tokens = llama.cpp** (b13041 Vulkan build) on all 9 files; SIMD128 / scalar builds; multi-memory
  bit-identity (Q2_K, IQ4_NL, UD-Q4_K_XL). WebGPU (`test/webgpu.test.js`, installed Chrome): top-5 logits within
  **0.009** of the reference, greedy = llama.cpp.
- Perplexity (Alice ch. I–II, n_ctx 512, 11 chunks; ours = wasm in Node):

| model | quant | PPL ours | llama-perplexity CPU | Δ | llama-perplexity Vulkan | Δ |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | UD-Q4_K_XL | 23.573 | 23.775 | −0.85 % | 23.628 | −0.23 % |
| Qwen3-0.6B | IQ4_XS | 25.226 | 25.442 | −0.85 % | 25.246 | −0.08 % |
| Qwen3-0.6B | IQ4_NL | 25.511 | 25.523 | −0.05 % | 25.517 | −0.02 % |
| Qwen3-0.6B | Q3_K_M | 27.094 | 27.196 | −0.38 % | 27.079 | +0.06 % |
| Qwen3-0.6B | Q2_K | 42.729 | 43.634 | −2.07 % | 42.727 | +0.01 % |
| Qwen3.5-0.8B | UD-Q4_K_XL | 15.254 | 15.261 | −0.05 % | 15.255 | −0.01 % |
| Qwen3.5-0.8B | IQ4_XS | 15.850 | 15.912 | −0.39 % | 15.836 | +0.09 % |
| Qwen3.5-0.8B | IQ4_NL | 15.827 | 15.840 | −0.08 % | 15.845 | −0.11 % |
| Qwen3.5-0.8B | Q3_K_M | 17.473 | 17.585 | −0.64 % | 17.490 | −0.10 % |
| Qwen3.5-4B | Q3_K_M | 2.947 | 2.974 | −0.89 % | 2.938 | +0.31 % |

All within ~1 % of llama-perplexity except Q2_K (−2.1 %, lower = better): llama.cpp's CPU build quantizes the
activations of K-quant matmuls per 256 (Q8_K), we per 32 — on the noisiest file that costs llama.cpp 2 %; its Vulkan
build keeps f16 / f32 activations and lands within 0.01 % of ours (all files within 0.31 %). The same effect flips the
CPU build's second greedy token on Q2_K (" the most" instead of " the city", a 0.9-logit gap in the f32 reference);
the Vulkan build, the reference and both our backends agree.

**Speed and memory** (`npm run bench:quant`, `results/quant-2026-12-07-lowbit.md|json`; Chromium for wasm, the
installed Chrome for WebGPU (Radeon 860M), fresh browser per run, 128-token prompt, 128 greedy tokens, ctx 4096,
median of 3 runs; Q8_0 / Q4_K_M rows re-measured in the same session):

| model | quant | file MiB | renderer peak MiB (wasm) | decode tok/s wasm 4t / auto / WebGPU | prefill tok/s wasm 4t / auto / WebGPU | PPL (vs Q8_0) |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | Q8_0 | 610 | 1577 | 65.4 / 65.0 / 107.3 | 453 / 630 / 1760 | 23.07 |
| Qwen3-0.6B | Q4_K_M | 378 | 1117 | 95.5 / 91.1 / 133.2 | 519 / 728 / 1730 | 24.60 (+6.6 %) |
| Qwen3-0.6B | UD-Q4_K_XL | 387 | 1132 | 92.3 / 91.2 / 125.5 | 481 / 713 / 1789 | **23.57 (+2.2 %)** |
| Qwen3-0.6B | IQ4_XS | 351 | 1062 | 94.0 / 94.1 / 133.4 | 339 / 490 / 1687 | 25.23 (+9.3 %) |
| Qwen3-0.6B | IQ4_NL | 364 | 1082 | 94.6 / 91.4 / 128.3 | 349 / 516 / 1598 | 25.51 (+10.6 %) |
| Qwen3-0.6B | Q3_K_M | 331 | 1023 | 99.6 / 99.8 / 121.8 | 476 / 650 / 1789 | 27.09 (+17.4 %) |
| Qwen3-0.6B | Q2_K | 283 | 922 | **110.5 / 108.8 / 136.9** | 455 / 619 / 1792 | 42.73 (+85 %) |
| Qwen3.5-0.8B | Q8_0 | 774 | 1918 | 52.4 / 55.2 / 84.8 | 357 / 531 / 1291 | 14.88 |
| Qwen3.5-0.8B | Q4_K_M | 508 | 1392 | 75.5 / 74.6 / 95.4 | 409 / 562 / 1377 | 15.47 (+4.0 %) |
| Qwen3.5-0.8B | UD-Q4_K_XL | 533 | 1445 | 70.3 / 71.6 / 95.6 | 374 / 530 / 1368 | **15.25 (+2.5 %)** |
| Qwen3.5-0.8B | IQ4_XS | 470 | 1315 | 75.0 / 74.7 / 102.4 | 282 / 395 / 1270 | 15.85 (+6.5 %) |
| Qwen3.5-0.8B | IQ4_NL | 483 | 1339 | 73.7 / 72.8 / 97.7 | 279 / 390 / 1278 | 15.83 (+6.4 %) |
| Qwen3.5-0.8B | Q3_K_M | 448 | 1274 | 78.6 / 78.2 / 102.8 | 398 / 517 / 1318 | 17.47 (+17.4 %) |

Qwen3.5-4B (`results/quant-2026-12-07-qwen35-4b-q3km.md`, ctx 2048, 3 runs, wasm 4 threads / WebGPU): **Q4_K_M** 2614 MiB,
wasm memory 2945 MiB, decode 16.0 / 22.8 tok/s, prefill 72 / 258 tok/s, PPL 1.932; **Q3_K_M** 2187 MiB, 2524 MiB, decode
18.0 / 23.6, prefill 67 / 256, PPL 2.947 (+53 %). Q3_K unpacking (third-bit plane) is compute-bound per thread (35 vs
51 Gweights/s for Q4_K, kernel bench above), so at 4 threads the 16 % fewer bytes buy only 1.03–1.12× decode.

Takeaways: decode follows the bytes on both backends (0.6B Q2_K: 1.69× Q8_0 on wasm, 1.28× on the GPU, where
fixed per-token costs weigh more); prefill is flat (compute-bound; IQ4 0.75× on wasm). Quality per byte: **UD-Q4_K_XL
is the best 4-bit file** (+2.2 % / +2.5 % PPL vs Q8_0 for 0.63× / 0.69× the size, better than Q4_K_M); IQ4_XS / IQ4_NL
trade ~2–4 % PPL vs Q4_K_M for 4–8 % fewer bytes; Q3_K_M costs +17 %, Q2_K +85 % on the 0.6B model.

**Picker.** File names: Q3_K_S / M / L, Q2_K, Q2_K_L, IQ4_XS, IQ4_NL are accepted; unsloth's `UD-…_XL` names go to the
header check (which now accepts F32 / F16 / BF16 matrices, re-quantized); IQ1 / IQ2 / IQ3 names and headers get "codebook
quants aren't supported yet". `guessTypes()` predicts the tensor types of Q2_K / Q3_K_M / IQ4_XS / IQ4_NL files exactly
(tested on the 0.6B / 0.8B files) for header-less memory estimates. No new catalog entries:
the candidate was Qwen3.5-4B Q3_K_M (the best tool-calling model, closer to the ~2 GB
target), but it costs +53 % PPL on the bench text for 0.84× the file and 0.86× the wasm memory at about the same speed
(the 4B model has largely memorized the text, which magnifies the loss); UD-Q4_K_XL beats Q4_K_M per byte only by
1–4 % PPL at +2–5 % size. Both load from Hugging Face search or a local file.

### K-quant prefill: integer superblock accumulation (K-format activations)

Goal: faster CPU (wasm) prefill for 4-bit K-quant files, 0.53–0.6× native llama.cpp (AVX-512 VNNI) before.

**Where prefill time went** (llm-prof build, Qwen3-0.6B Q4_K_M, 128 tokens, Chromium): 1 thread 740 ms = matmuls 658 ms
(**89 %**: qkv 180, o 83, gate|up 252, down 143) + attention 48 + norms / quantize / RoPE 29; 8 threads 162 ms = matmuls
136 + attention 10 + serial 6 + barrier waits 6. The matmuls ran at the in-cache kernel speed (~86 GMAC/s per thread), so
the 8 rows × 4 tokens kernel itself was the target. llama.cpp does 264 tok/s at 1 thread vs our 174 (0.66×): its
AVX-512 dot instruction does 2× the MACs of a 128-bit one.

**What limits the kernel.** Per 32-column block and 4 tokens the Q4_K kernel issues 64 int8 dots (`relaxed_dot` → one
`vpdpbusd` on this CPU) plus a per-(row, token, block) float epilogue: `i32 dot·sc` → f32 → multiply-add with `d·xs`, plus
the min term, i.e. ~40 FMA / multiply µops competing with the dots for the same two vector pipes. Measured by stripping
the epilogue (1 thread, in cache, GMAC/s): full 89 → without the min term 104 → without `·sc` 114 → only `cvt + madd` 126
→ only an integer add 140. The dots alone run near their issue limit; the per-block float work cost ~35 %.

**The fix: K format.** K-quant matrices (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS: 256-column superblocks) now take
activations quantized with **one int8 scale per 256 columns** (`quantize_k`, the same granularity as llama.cpp's Q8_K;
the scale is written to `xs` for each of the 8 blocks, the per-16 sums keep their layout, plus a contiguous row of i16
32-block sums). Within a superblock every block term is then an exact integer:
- Q4_K / Q5_K: `I = Σ sc_b·dot_b` (one `i32x4.mul` + add per row quad, token and block); the mins `M = Σ m_b·S32_b` once
  per superblock as 4 `i32x4.dot_i16x8_s` of (m_2j, m_2j+1) row pairs against the token's (S32_2j, S32_2j+1);
- Q6_K / Q3_K: `I = Σ sc0·(dot0 − o·S16a) + sc1·(dot1 − o·S16b)` (o = 32 / 4); Q2_K: `I = Σ sc0·dot0 + sc1·dot1`, mins as
  before; IQ4_XS: `I = Σ (ls − 32)·dot_b`;

and the float math runs once per superblock: `y += I·(d·x) + M·(dmin·(−x))`. Decode (8 rows × 1 token) and prefill
(8 rows × 4 tokens) kernels share that per-(row, token) code, so **batched prefill stays bit-identical to token-by-token
decode** (tested as before). The SIMD128 / scalar tiers and the non-K kinds (Q8_0, Q4_0/1, IQ4_NL) read K-format input
unchanged (per-block math with the replicated scale). Which format a call site produces is decided by its consumer matrix
records (`$qz` / `$kf` in `llm.wat`: K format when any segment is a K kind; the batched attention / DeltaNet outputs that
feed a K-quant o projection are quantized in a token pass after their units).

In-cache kernel bench (`npm run bench:quants-kernels`, Chromium 159, 1 thread, GMAC/s for the 64-token prefill GEMM;
decode in cache, Gweights/s):

| kind | prefill before | prefill after | decode in cache before → after |
|---|---:|---:|---:|
| Q4_K | 89.5 | **105.6** (+18 %) | 54.5 → 64.2 |
| Q5_K | 80.0 | **94.5** (+18 %) | 36.3 → 39.6 |
| Q6_K | 71.2 | **77.0** (+8 %) | 36.7 → 37.8 |
| Q3_K | 70.7 | 76.4 (+8 %) | 35.5 → 36.1 |
| Q2_K | 75.2 | 87.2 (+16 %) | 47.7 → 54.3 |
| IQ4_XS | 52.5 | 55.0 (+5 %) | 33.3 → 34.5 |
| Q8_0, Q4_0, Q4_1, IQ4_NL | 74.6, 105.4, 96.3, 53.7 | unchanged | unchanged |

**End to end** (`node scripts/prefill-bench.mjs`, `results/prefill-2026-12-08-kquant.md|json`: prefill of 128 / 512 token
ids from an empty cache, Chromium, best of 2 per run, median of 3 interleaved runs of before (`.ab/base` worktree at
4da8442) / after / native llama.cpp b13041 `llama-bench` in the same session; tok/s):

| model | threads | prefill 128: before → **after** / llama.cpp | prefill 512: before → **after** / llama.cpp | after / llama.cpp (128 / 512) |
|---|---|---:|---:|---:|
| Qwen3-0.6B Q4_K_M | 4 | 561 → **638** / 971 | 495 → **558** / 799 | 0.66× / 0.70× (before 0.58× / 0.62×) |
| | 8 | 686 → **797** / 1198 | 632 → **706** / 938 | 0.67× / 0.75× (0.57× / 0.67×) |
| | auto | 717 → **821** / 1231 | 635 → **709** / 988 | 0.67× / 0.72× (0.58× / 0.64×) |
| Qwen3.5-0.8B Q4_K_M | 4 | 433 → **487** / 705 | 432 → **490** / 634 | 0.69× / 0.77× (0.61× / 0.68×) |
| | 8 | 541 → **592** / 822 | 544 → **613** / 768 | 0.72× / 0.80× (0.66× / 0.71×) |
| | auto | 573 → **615** / 934 | 574 → **613** / 791 | 0.66× / 0.78× (0.61× / 0.73×) |
| Qwen3-1.7B Q4_K_M | 4 | 187 → **214** / 309 | 178 → **207** / 297 | 0.69× / 0.70× (0.61× / 0.60×) |
| | 8 | 238 → **277** / 374 | 232 → **273** / 382 | 0.74× / 0.72× (0.64× / 0.61×) |
| | auto | 257 → **296** / 391 | 248 → **297** / 372 | 0.76× / 0.80× (0.66× / 0.67×) |

+7…+20 % (typically +13–17 %); **0.66–0.80× llama.cpp** (before 0.57–0.73×). Decode is unchanged (64 steps after a
128-token prefill, same runs: 0.6B 99 / 89 / 92 vs 98 / 89 / 95 tok/s before at 4 / 8 / auto; 0.8B 77 / 71 / 77 vs
74 / 69 / 75; 1.7B 37 / 35 / 38 vs 37 / 35 / 38). The remaining gap is the 2× wider native dot.

**Accuracy.** Per-256 activation scales are coarser than per 32 (an outlier now flattens 256 instead of 32 values), but
they are what llama.cpp uses for K-quants, and perplexity (Alice ch. I–II, n_ctx 512, `npm run bench:quant -- --skip
speed,tools`) moved **toward llama-perplexity** on every file:

| model | PPL before | **after** | llama-perplexity |
|---|---:|---:|---:|
| Qwen3-0.6B Q4_K_M | 24.601 | **24.786** | 24.741 |
| Qwen3-0.6B Q6_K | 22.832 | **22.993** | 23.088 |
| Qwen3-0.6B Q3_K_M | 27.094 | **27.139** | 27.196 |
| Qwen3-0.6B Q2_K | 42.729 | **43.219** | 43.634 |
| Qwen3-0.6B IQ4_XS | 25.226 | **25.440** | 25.442 |
| Qwen3-0.6B UD-Q4_K_XL | 23.573 | **23.762** | 23.775 |
| Qwen3-0.6B Q4_0 (Q6_K lm_head) | 25.109 | 25.134 | 25.109 |
| Qwen3-1.7B Q4_K_M | 15.31 | **15.295** | 15.32 |
| Qwen3.5-0.8B Q4_K_M | 15.473 | **15.508** | 15.557 |
| Qwen3.5-0.8B Q3_K_M | 17.473 | **17.603** | 17.585 |
| Qwen3.5-0.8B IQ4_XS | 15.850 | **15.895** | 15.912 |
| Qwen3.5-0.8B IQ4_NL | 15.827 | 15.855 | 15.840 |

All within the ±0.7–2.4 error bars. Logits move further from the f32 JS reference (max top-5 |Δ| at positions 1–9:
0.6B Q4_K_M 0.21 → 0.32, Qwen3.5-0.8B Q3_K_M 0.13 → 0.31; Qwen4 wasm incl. position 0 0.87 → 1.41), so the test
tolerances were raised (positions 1–9: 0.5 → 0.75 on the low-bit files; position 0, the attention sink: → 7; SIMD128 /
scalar vs relaxed builds: → 0.8 / 1.25; Qwen4: 1.2 → 2), and the 24-token greedy test accepts a divergence from
llama.cpp only at a near-tie (llama.cpp's every token within 0.25 of our top logit when fed: 0.19 / 0.04 / 0.02 on the
three files that now diverge; Qwen3.5-0.8B Q3_K_M now equals llama.cpp's CPU build token for token). Batched == decode
and thread-count bit-identity tests are unchanged and pass.

**Tried and dropped** (same bench): i16 accumulation (`i16x8.relaxed_dot` + `i16x8.add` per quad, one `i32x4.dot_i16x8_s`
with the block scales per block, exact for 4-bit codes) — 80 vs 89.5 GMAC/s, because the i32 relaxed dot is already a
single `vpdpbusd` here (2 µops per dot instead of 1); per-block mins via `i32x4.dot_i16x8_s` in the block loop — 100 vs
107 (8 more live accumulators); the Q6_K offset as a superblock-end bias term — 72 vs 77; unpacking a tile's 4-bit codes
to an int8 scratch for a Q8_0-style microkernel — not built: the unpack is ~15 % of the kernel's ops and the dots already
run near their issue limit, the cost was the epilogue.

**Size**: per-model modules +2.8 KB (q4km) to +4.7 KB (q3km5) raw, llm.wasm +5.7 KB, wmem.wasm +4.7 KB (K-mode decode
and prefill kernels, superblock epilogues, `quantize_k`, the per-site format choice); all within budget.

## WebGPU backend

Step 3 of the roadmap: the **whole forward pass on the GPU** in WGSL compute shaders
(`src/js/webgpu.js` + `src/js/webgpu-kernels.js`, ~58 KB raw / **17.7 KB brotli**, fetched with a
dynamic `import()` only when the GPU is used). Tokenizer, sampler, chat template, multi-turn prefix
reuse and `logitsProcessor` (constrained tool calls) are the same JS as on the wasm path; no wasm
module and no wasm memory are allocated on the GPU path.

```js
createEngine({ model, backend: 'auto' })      // default: WebGPU if a hardware adapter passes the self-test, else wasm
createEngine({ model, backend: 'webgpu' })    // force (throws instead of falling back; also accepts a software adapter)
createEngine({ model, backend: 'wasm' })      // force the CPU engine
createEngine({ model, gpu: { tune: false, matmul: { bm: 64, bn: 64, bk: 32 } } })   // pin kernel configs (see below)
createEngine({ model, gpu: { budgetBytes: 15 * 2 ** 30 } })  // GPU memory budget: MoE models over it offload experts (see "Expert offload")
```
`engine.info.backend` is `'webgpu'` or `'wasm'` (`info.gpuFallback` says why Auto did not use the
GPU), `info.gpu` has the adapter (vendor / architecture / features / limits), the device features in
use, the kernel variants, the autotune result and the GPU memory. The chat UI has **Settings → Engine
→ Compute: Auto / CPU (WebAssembly) / GPU (WebGPU)**, the header chip reads "Qwen3-0.6B · GPU", and the
System panel lists the adapter, its features and the kernels. The comparison page takes
`web/compare-llmwasm.html?backend=webgpu`.

**Design.** One command buffer per forward (~250 dispatches per decoded token for Qwen3-0.6B), all
bind groups created at load (only dispatch sizes vary: tokens, attention splits); a small uniform
holds the position / token count. Per layer: RMSNorm → q/k/v matvec (one dispatch per quant
segment: Q4_K_M's Q6_K `attn_v` layers are two) → QK-norm + RoPE + K/V store → attention → output
matvec with the residual add fused → RMSNorm → fused gate·up SwiGLU matvec → down matvec + residual.
Only the logits are read back (600 KB) — or, for greedy decoding without a processor / repetition
penalty, only the **argmax computed on the GPU** (two-stage reduction, 4 bytes), whose kernel also
writes the next step's input token: the engine then **submits step n + 1 before reading step n**
(speculative greedy pipelining; a mismatch — a stop, sampling — just discards it, the next real step
overwrites its K/V entry), so the GPU never waits for JavaScript. Sampled decoding reads back the
logits every step (iGPU: 81 vs 109 tok/s greedy for 0.6B Q8_0).

**Weights on the GPU** (per matrix chunk = one `GPUBuffer`; layouts in the header of `webgpu-kernels.js`):
Q4_K super-blocks are uploaded unchanged (144 B, 16-byte aligned); Q8_0 (34 B blocks), Q4_0 (18 B),
Q4_1 (20 B) and Q6_K (210 B) are not word-aligned, so they are split into a code region and an f16
scale region by GPU repack kernels at load (one thread per output word) — 4.5 / 4.5 / 5 / 6.56 /
8.5 bits per weight as in the file. The file is streamed in 32 MB slabs read straight into mappable
upload buffers (4 in flight; no copy of the model in JS memory). A matrix whose bytes exceed
`maxStorageBufferBindingSize` / `maxBufferSize` (e.g. a 128 MiB binding limit vs the 165 MB / 330 MB
embedding of 0.6B / 1.7B Q8_0) is split by rows into several buffers (tested at a 16 MiB limit:
bit-identical logits). The KV cache is f16 (packed pairs, core WGSL `pack2x16float`), one buffer per
layer for K and V.

**Kernels** (core WGSL only; optional features add *candidates*, see the matrix below):

| kernel | what |
|---|---|
| decode matvec | `dot16(row, 16-column group, x)` per weight kind (in-shader dequantization, scales factored out, f32 math), *T* threads per row, workgroup-memory tree reduction; modes set / += residual / SwiGLU (gate and up rows in one pass) |
| prefill matmul, f32 / f16 | tiles of BM rows × BN tokens × BK columns: `deq16` dequantizes 16 weights per call into workgroup memory (f32, or f16 with `shader-f16`), 4×4–8×8 outputs per thread, f32 accumulation |
| prefill matmul, int8 | activations quantized per 32 values to int8 (`quantx`, like the wasm kernels), weight codes as int8 (Q8_0 values, Q4 nibbles, Q6_K 6-bit codes) multiplied with `dot4I8Packed`, exact i32 sums per 16 columns, f32 block scales and offset / min terms |
| attention, decode | one workgroup per (q-head group sharing a kv head, key chunk ≤ 256): scores in workgroup memory, one max + one sum reduction, f16 K/V read once per group; flash-decoding partials + a combine pass when the context has more than one chunk |
| attention, prefill | one workgroup per (q head, 16 queries): each K/V tile is read once for 16 queries, causal online softmax |
| other | embedding rows (`deq16`), RMSNorm, QK-norm + NeoX RoPE (table) + K/V store, SwiGLU, two-stage argmax, repack |

**Autotune at load** (`gpu.tune: 'cache'` default | `'always'` | `false`): the decode matvec shape
(workgroup size × threads per row) and the prefill tile (f32 64×64×32 / 64×128×32, f16 tiles, int8
tiles) are timed on a real gate + down matrix of the loaded model (GPU timestamps when
`timestamp-query` exists, else wall clock; candidates round-robin 3×, per-candidate best, the default
is kept unless a candidate is > 3 % faster — GPU clocks ramp and share power with the CPU on
integrated GPUs) and every candidate's output is compared with the self-tested default kernel
(1e-4; f16 / int8 3e-2 of max |y|). The winner is cached in `localStorage` per adapter, features,
weight kinds and model shape: first load +0.9–1.3 s here, later loads ~3 ms. Picks on the Radeon
860M: 0.6B Q8_0 matvec 256 threads × 64 per row + int8 64×128 tiles; 1.7B Q4_K_M 64 × 64 + int8
64×128 (f16 tiles beat f32 by ~10–60 %, int8 beat f16 by ~2×). Prefill batches of ≤ 32 tokens use a
32-token tile of the same kernel (pp32 616 → 952 tok/s).

**Feature detection / fallback matrix** (nothing beyond core WebGPU is required):

| capability | used for | without it |
|---|---|---|
| WebGPU hardware adapter | the whole backend | Auto → wasm; software adapters (`isFallbackAdapter`) are skipped by Auto |
| kernel self-test | Auto: random blocks of every weight kind in the file through repack + matvec + matmul vs llama.cpp's dequantization in JS (~15 ms) | Auto → wasm (`gpuFallback: 'WebGPU self-test failed …'`) |
| `shader-f16` | f16 prefill tiles (autotune candidate) | f32 tiles |
| WGSL `packed_4x8_integer_dot_product` | int8 `dot4I8Packed` prefill tiles (autotune candidate; on GPUs that emulate it, it loses the timing and is not used) | f16 / f32 tiles |
| `timestamp-query` | autotune timing, `engine.raw.gpuProfile()` | wall-clock timing, no profile |
| `subgroups` | — not used (shared-memory reductions are portable; Safari / Firefox / older Chrome lack subgroups) | — |
| `maxStorageBufferBindingSize`, `maxBufferSize` | weight chunk size (rows split per buffer) | more, smaller buffers |
| `maxComputeWorkgroupStorageSize` < 18 KiB | — | 64×32 matmul tiles |
| out of GPU memory / any load error | — | Auto → wasm; `backend: 'webgpu'` throws (`code: 'memory'` on OOM) |

Not used, on purpose: subgroups, cooperative matrices (not in WebGPU), `immediate` data, Chrome-only
flags. The WGSL avoids pointer parameters and uses `unpack2x16float` / shifts instead of f16 /
`unpack4xI8` types, so it should compile on Safari 26 (Metal), Chrome on macOS / Windows (Metal /
D3D12 / Vulkan) and Firefox — only Chrome and Edge on an AMD iGPU were available here.

**Correctness.** The GPU decode path keeps activations in f32 (the wasm kernels quantize them to
int8 per 32): against the pure-JS f32 reference forward (`test/webgpu.test.js`, positions 0–9 of the
fixtures) the top-5 logits are within **0.006 / 0.009 / 0.005 / 0.005** for Q8_0 / Q4_K_M / Q4_0 /
Q6_K (wasm path: ~0.2, and 2.7 at position 0) — not bit-identical to either the reference (f16 KV
cache, summation order) or the wasm path. The prefill path with the int8 tiles chosen here is at the
wasm path's level: **0.05 / 0.12 / 0.11 / 0.22** (f16 tiles: 0.02 / 0.03 / 0.01 / 0.01); argmax may
flip only at reference near-ties (gap < 0.25, as in the wasm tests). Greedy text (128-token compare
prompt, first 64 tokens): identical to llama.cpp Vulkan for 0.6B Q8_0, 0.6B Q4_K_M and 1.7B Q4_K_M
(and to every engine for 0.6B Q8_0); 1.7B Q8_0 differs from all CPU engines at token 1, a four-way
tie (" first" 19.719 vs " evolution" 19.718 after the int8-prefilled KV cache; f32 prefill picks
" evolution" by 0.03; the wasm path by 0.35). Also tested: batched prefill vs token-by-token, an
~1000-token context (split-K attention) against the wasm engine (24/24 greedy tokens), on-device
argmax == read-back logits + sampler, `logitsProcessor`, Auto, the autotune cache, the 1.7B models.

### Results (WebGPU, AMD Radeon 860M iGPU)

`npm run bench:compare -- --models … --engines llmwasm,llmwasm-webgpu,wllama,llamacpp,llamacpp-vulkan
--threads auto --runs 3` (`results/compare-2026-12-07-webgpu.md|json`): Ryzen AI 7 PRO 350 (RDNA3
Radeon 860M, 8 CUs, shared DDR5-5600 ~89.6 GB/s), Chrome 158 (WebGPU, D3D12) / Chromium 159 (CPU
engines), llama.cpp b13041 (CPU and Vulkan builds, `-ngl 99`), 128-token prompt, 128 greedy tokens,
median of 3 interleaved runs. wllama is CPU-only (wasm). Load = a fresh browser each run from a local
File, so the WebGPU column includes its first-load autotune (cached loads: next table).

| model | engine | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| 0.6B Q8_0 | **llm.wasm WebGPU** | **108.1** | **1594** | **81** | 2558 |
| | llm.wasm (CPU, wasm) | 66.0 | 620 | 207 | 1519 |
| | llama.cpp Vulkan (native) | 101.7 | 2737 | 57 | 474 |
| | llama.cpp CPU (native) | 62.8 | 605 | 210 | 269 |
| | wllama (CPU) | 47.3 | 266 | 504 | 1927 |
| 0.6B Q4_K_M | **llm.wasm WebGPU** | **132.6** | **1842** | **70** | 2572 |
| | llm.wasm (CPU, wasm) | 93.3 | 712 | 180 | 1624 |
| | llama.cpp Vulkan | 142.7 | 2582 | 60 | 420 |
| | llama.cpp CPU | 93.9 | 1292 | 114 | 368 |
| | wllama | 63.9 | 207 | 637 | 1667 |
| 1.7B Q8_0 | **llm.wasm WebGPU** | **39.3** | **611** | **210** | 5141 |
| | llm.wasm (CPU, wasm) | 24.2 | 218 | 588 | 2874 |
| | llama.cpp Vulkan | 38.3 | 872 | 158 | 794 |
| | llama.cpp CPU | 23.6 | 186 | 673 | 402 |
| | wllama | 20.1 | 88 | 1506 | 3243 |
| 1.7B Q4_K_M | **llm.wasm WebGPU** | **53.4** | **628** | **204** | 4525 |
| | llm.wasm (CPU, wasm) | 37.2 | 254 | 505 | 2548 |
| | llama.cpp Vulkan | 59.9 | 831 | 189 | 663 |
| | llama.cpp CPU | 37.5 | 412 | 312 | 755 |
| | wllama | 29.6 | 68 | 1908 | 2546 |

WebGPU vs our wasm CPU engine: **decode 1.42–1.64×, prefill 2.5–2.8×, TTFT 2.5–2.9× shorter**; vs
native llama.cpp Vulkan on the same iGPU: decode **1.06× / 0.93× / 1.03× / 0.89×** (Q8_0 at or above
it, Q4_K_M ~10 % behind), prefill 0.58–0.76× (llama.cpp uses `KHR_cooperative_matrix` (WMMA) on this
GPU, which WebGPU does not expose). Decode streams the weights at ~70 GB/s effective (0.6B Q8_0:
633 MB × 108/s; theoretical 89.6 GB/s). The renderer's peak RSS drops to ~550–630 MiB (vs 1.1–3.4 GB
for wasm) because weights and KV cache are GPU allocations — on an iGPU they still occupy system RAM,
in the GPU process / driver.

Regimes (one run each, a page calling `engine.raw.prefill` / greedy `generate`; Chrome, auto threads for wasm):

| | prefill pp32 / pp128 / pp512 / pp2048 tok/s | decode at depth 0 / 2048 / 4096 tok/s |
|---|---|---|
| 0.6B Q8_0 WebGPU | 932 / 1827 / 1646 / 1022 | 113.6 / 73.4 / 56.0 |
| 0.6B Q8_0 wasm | 575 / 611 / 554 / 401 | 70.3 / 46.4 / 34.5 |
| 1.7B Q4_K_M WebGPU | 493 / 698 / 654 / 547 | 57.2 / 45.9 / 37.9 |
| 1.7B Q4_K_M wasm | 244 / 240 / 246 / 208 | 39.6 / 30.4 / 25.0 |

Load from a local File in a warm page (first load incl. autotune / later loads with the cached
tuning) and time to first token of a short chat message:

| model | WebGPU load first / cached | wasm load first / cached | chat TTFT WebGPU / wasm |
|---|---:|---:|---:|
| 0.6B Q8_0 | 1.90 s / 0.70 s | 1.46 s / 0.47 s | ~60 / ~56 ms |
| 0.6B Q4_K_M | 1.90 s / 0.58 s | 1.39 s / 0.54 s | ~55 / ~55 ms |
| 1.7B Q8_0 | 2.97 s / 1.52 s | 2.84 s / 0.95 s | ~120 / ~130 ms |
| 1.7B Q4_K_M | 2.81 s / 1.01 s | 2.61 s / 1.00 s | ~110 / ~105 ms |

Optimization log (0.6B Q8_0 on this iGPU, decode / pp128 tok/s): first working version 70 / 690 →
64 threads per row in the matvec (bandwidth 41–57 → 69–83 GB/s per matrix) 86 → on-device argmax +
speculative greedy 109 → 64×64×32 matmul tiles 905 → GQA decode attention + query-tiled prefill
attention (pp2048 363 → 747, decode at depth 2048 56 → 76) → autotune incl. f16 tiles 1150 → int8
`dot4I8Packed` tiles ~1950. Load: coalesced repack + mapped upload buffers 1.25 → 0.7 s. Tried and
dropped: RMSNorm fused into the matvec (each workgroup re-reducing x cost +0.9 ms per token).

**What to expect on the RTX 4090 laptop and the M4 Mac** (estimates — not measured here; run the kit):
- *RTX 4090 Laptop* (~576 GB/s GDDR6): the weights stream 6–7× faster than on this iGPU, so decode
  becomes bound by the ~250 dispatches per token and the per-step overhead rather than bandwidth —
  expect a few hundred tok/s for 0.6B and ~100–200 for 1.7B with greedy pipelining, less with
  sampling (600 KB logits over PCIe + `mapAsync` latency per token); prefill should reach many
  thousands of tok/s with the int8 tiles (`dp4a`). llama.cpp CUDA will stay ahead (graph replay,
  tensor cores). **Make sure Chrome uses the NVIDIA GPU** (Windows Settings → Display → Graphics →
  Chrome / Edge → High performance; check the System panel's adapter): Chrome on Windows ignores
  `powerPreference`.
- *M4* (unified memory, 120 GB/s base / 273 Pro / 546 Max): decode ~1.3× (base) to 5× (Max) this
  iGPU's numbers, typically well above the CPU wasm path; Apple GPUs have no native int8 dot product,
  so the autotune should pick f16 tiles there. Safari 26 and Chrome both run it (Safari's timestamp
  queries may be unavailable → wall-clock autotune).
- What to run there: `npm run pack:bench` here → on each machine `start-bench`, open
  `/web/bench-kit.html` in Chrome (+ Safari on the Mac, Edge on Windows) with engines
  `llmwasm,llmwasm-webgpu,wllama` (default) for `/models/Qwen3-0.6B-Q8_0.gguf` and
  `/models/Qwen3-1.7B-Q4_K_M.gguf`, then `node scripts/native-bench.mjs --backend cuda` (4090) or
  `--backend metal` (M4) `--label <machine>`; send back `results/kit-*.json` (`npm run report:kit`
  merges them, with WebGPU columns).

**Known issues / limitations**
- Prefill is 0.6–0.76× llama.cpp Vulkan on this iGPU (no cooperative matrices in WebGPU); the
  int8 tiles trade prefill accuracy for 2× speed (pin `gpu: { matmul: { bm: 64, bn: 128, bk: 32, f16: true } }`
  or `{ bm: 64, bn: 64, bk: 32 }` for f16 / f32 tiles).
- Sampled (temperature > 0) decoding reads back all logits per token; GPU-side top-k / top-p sampling
  is not implemented.
- The first load per device and model shape spends ~1 s on the autotune (`gpu.tune: false` skips it).
- Chrome quantizes timestamp queries (~0.1 ms): `gpuProfile()` per-kernel numbers are approximate
  for short kernels (chrome://flags `enable-webgpu-developer-features` removes the quantization).
- A lost device (driver reset, GPU switch) makes the engine throw; reload the model. No CPU fallback
  mid-session.
- Measured only on an AMD RDNA3 iGPU with Chrome / Edge on Windows (D3D12); NVIDIA, Apple, Intel,
  Safari and Firefox are untested — the kit records adapter, features and limits for that.

### Readbacks: polled devices (Firefox) and multi-step decode

The M4 Max kit run showed Firefox 161's WebGPU decode at exactly 20.2 tok/s on every model from 0.6B to 4B (10.0 for
Qwen4 and at depth) and TTFTs of exactly 200 / 400 ms. Firefox 160 (Playwright's build, headed: its headless mode has no
adapter) on the Radeon 860M here reproduces it: `mapAsync` resolves only when wgpu polls the device, every **100 ms**
unless another WebGPU call comes in. With the speculative next step in flight that is 2 tokens per poll = 20 tok/s.

Wait patterns tried (median of 8 round trips of an empty copy + `mapAsync`):

| while the map is pending | round trip |
|---|---:|
| nothing (plain `await`) | 100.3 ms |
| `queue.onSubmittedWorkDone()` raced with a timer | 100.4 ms |
| `queue.writeBuffer` / `createBuffer` every 1 ms | 100.5–102 ms |
| `requestAnimationFrame` + a canvas present | 33.4 ms |
| `queue.submit([])` every 1 ms (`setTimeout`, clamped to ~4 ms) | 9.1 ms |
| **`queue.submit([])` on MessageChannel ticks** | **1.2 ms** |

An empty submit polls the device. **`mapPoller`** (`src/js/webgpu.js`): every `mapAsync` of the backend (readbacks,
weight-upload staging buffers, autotune timestamps, the expert-offload readbacks / staging ring) goes through it; while a
map is pending it calls `queue.submit([])` at most every 0.25 ms on MessageChannel ticks. `gpu.mapPoll: 'auto'`
(default) turns it on when an empty round trip at load takes over 15 ms (up to 3 tries: Firefox answered the first in
18–20 ms, then 100 ms each; Chrome 3–8 ms, so Chrome is unchanged), `true` / `false` force it.
`engine.info.gpu.mapPoll` = `{ enabled, probeMs, pokedMs }`.

**Multi-step decode** (`gpu.steps`, inside the backend's greedy step: `engine.js`'s generation loop is unchanged): a
greedy forward runs n forwards, each fed the previous one's on-device argmax (the kernel already writes the next input
token), collects their ids in a small buffer and reads them back once; the next n - 1 forwards the engine asks for are
served from it. A batch dropped early (a stop token, a new prompt, sampling) leaves forwards past the last accepted
token: K / V past the position are overwritten before they're read, but Qwen3.5's double-buffered recurrent state is
clobbered by the second extra forward, so the state at the batch start is copied to a spare checkpoint slot first
(allocated only when steps > 1) and, on such a drop, restored and the accepted tokens re-run with the decode kernels
(same state as token by token; `test/webgpu.test.js` checks a stop inside a batch + the next turn, and fails without the
restore). Not for Qwen4 (its
n-gram embedding rows are read on the CPU per token), expert offload or MTP. Measured, it loses to one step + the
speculative step in flight once readbacks are fast (the GPU idles between batches), so `steps: 'auto'` = 8 only when a
poked round trip still takes over 15 ms, else 1 (unchanged behavior).

`node scripts/readback-bench.mjs --browser firefox|chrome --variants …` (3 interleaved runs per variant, 128-token raw
prompt, 128 greedy tokens, `results/readback-2026-12-08-*.md|json`), decode tok/s (engine; the wall clock agrees within
1 %):

| | Qwen3-0.6B Q8_0 | Qwen3.5-0.8B Q8_0 |
|---|---:|---:|
| Firefox 160, before (no poll, 1 step + 1 in flight) | 20.0 | 20.0 |
| Firefox, poll, 1 step + 1 in flight (**new default**) | **107.3** | **82.3** |
| Firefox, poll, 4 / 8 / 16 steps per readback | 93.2 / 97.0 / 98.7 | 75.9 / 77.7 / 77.7 |
| Firefox, no poll, 8 steps per readback | 79.0 | 66.5 |
| Chrome 158, before | 106.8 | 85.3 |
| Chrome, new default (poll off: probe 3–7 ms) | 107.5 | 85.8 |
| Chrome, 4 / 8 / 16 steps per readback | 95.2 / 100.1 / 103.6 | 80.0 / 81.8 / 82.5 |
| Chrome, poll forced on | 84.5 | 68.6 |

Greedy ids identical in every variant. Firefox prefill pp128 693 → 1381 and TTFT 187 → 94 ms (0.6B), a cold load
35.7 → 23.0 s (of which 16 s are Firefox's first-load autotune with its slow pipeline compiles; cached later: 6 s).
Firefox's WebGPU now matches Chrome here. On the M4 Max (the Mac's gate check, Firefox 161,
`results/kit-2026-12-08-m4-firefox-checks.md`): 0.6B 20.2 → 315–318 tok/s, 0.8B 20.2 → 281–310, Qwen4 10.0 → 56–61 (Chrome:
308 / 350–364 / 48–50), no run flagged timer-bound; the kit's d clean-up let the `m4` profile's six OPFS models finish in a
fresh Firefox profile with `persist()` denied. Qwen4 couldn't be loaded in Firefox on this iGPU (`Mapping WebGPU buffer
failed: Invalid buffer` while loading); its before / after is on the Mac to-do list.

**Benchmark kit:** `web/compare-common.js` flags a run `timerBound` when its tokens arrive in bursts on a fixed interval
(≥ 8 gaps over 5 ms, median ≥ 40 ms, 90 % within ±5 %; Firefox without the poller: bursts every 100.1 ms → flagged; with
it: 9.5 ms → not); the kit logs the wall-clock rate and the flag per run and in the summary (`decodeTokSWall`,
`timerBound`), `kit-report.mjs` marks such rows "(timer-bound)", and the runs record `info.gpu.mapPoll`.

Not done: a GPU sampler (temperature / top-k / top-p on the device) — sampled decoding still reads the logits back every
token (now ~1 ms per readback in Firefox too).

## Qwen3.5 (M5)

M5 step 1: **Qwen3.5-0.8B text inference** (GGUF arch `qwen35`, unsloth/Qwen3.5-0.8B-GGUF Q8_0 and
Q4_K_M) on both backends. Qwen3.5 is a hybrid: of its 24 layers every 4th is full attention (6 layers,
gated, 8 q / 2 kv heads of 256 dims, partial RoPE), the other 18 are **Gated DeltaNet** layers —
linear attention with a fixed-size recurrent state instead of a KV cache. Qwen3.5-2B and 4B (Q4_K_M) run
on the same code ([below](#qwen35-2b-and-4b)), and image input (the mmproj file) is step 2
([Qwen3.5 vision](#qwen35-vision-image-input)); the design below is built to carry M6.

```js
const engine = await createEngine({ model: 'models/Qwen3.5-0.8B-Q8_0.gguf' });  // same API; arch from the GGUF
engine.generate([{ role: 'user', content: 'Hi' }]);  // Qwen3.5 chat template (thinking off unless enableThinking)
createEngine({ model, stateCheckpoints: 4 });  // recurrent-state checkpoints kept for multi-turn reuse (default 4, 3 for big states)
```

**The layer program** (verified against llama.cpp b13041 `src/models/qwen35.cpp`, `delta-net-base.cpp`
and the ggml CPU ops; the JS reference `src/js/reference.js` follows it line by line):
- *Gated DeltaNet layer*: x → RMSNorm → in-proj `[Wqkv (6144); Wz (2048); Wbeta (16); Walpha (16)]`
  → causal depthwise conv (kernel 4, a rolling state of the last 3 inputs per channel) over the 6144
  q|k|v channels + SiLU → L2-normalize q and k per head (16 key heads × 128) → per value head h
  (key head h % 16, as llama.cpp): β = sigmoid(beta), decay = exp(ssm_a · softplus(alpha + dt_bias))
  (the GGUF's `ssm_a` is already −exp(A_log)), and on its 128 × 128 state S (row j = value dim j):
  `S_j *= decay; δ = (v_j − S_j·k)·β; S_j += δ·k; o_j = S_j·q / √128` → gated RMSNorm
  `norm(o)·ssm_norm·silu(z)` → `ssm_out` → residual.
- *Attention layer*: the q projection yields `[q | gate]` per head (Qwen3-Next style); QK-norm, NeoX
  RoPE on the first 64 of 256 dims (M-RoPE `[11, 11, 10]` with t = h = w = position for text, which
  is exactly plain RoPE), GQA 4:1, then `out *= sigmoid(gate)` before `attn_output`.
- FFN as Qwen3 (`post_attention_norm` is the FFN norm); all norms are plain RMSNorm × weight (the
  converter already stored 1 + w); tied embeddings, vocab 248,320.

**wasm** (`;;#if qwen35` in `llm.wat`, compiled only into `llm-qwen35-*` modules and the all-in-one
`llm.wasm`; the qwen3 modules grew by 0.16 KB): layer records carry a type, so `forward` /
`forward_batch` run the attention or the DeltaNet program per layer. A DeltaNet layer is the in-proj
matvec / matmul (one fused matrix, one segment per quant type) and then **units** — one key head and
its value heads — taken from the shared counter; a unit runs its tokens in order (conv, L2 norm, gates,
the delta rule with each 512-byte state row in L1 — two passes per row — gated norm) and quantizes its
output heads for the `ssm_out` matmul. Batched prefill is therefore a sequential scan per head inside
one batched call: logits stay **bit-identical across thread counts and between batched and
token-by-token prefill** (tested), and the recurrence is < 1 ms of a 17 ms token (decode is DRAM-bound
on 800 MB of weights; lm_head alone, 248k × 1024, is 5 ms). States reset at position 0; they live in
one contiguous region (19.3 MiB: 18 layers × (3 × 6144 conv + 16 × 128 × 128) f32) so a checkpoint is
one copy. The 6 attention layers keep a bf16 KV cache of **12 KiB per token** (Qwen3-0.6B: 112 KiB).

**WebGPU** (`webgpu.js`, `webgpu-kernels.js`): conv + SiLU (one thread per channel over the batch),
L2 norm (one workgroup per head and token), the delta rule (one workgroup per value head × 32 state
rows; each row lives in registers of 4 threads for the whole batch, 4 barriers per token), gated
RMSNorm; QK-norm + partial RoPE in the generalized rope kernel and a sigmoid gate kernel. The states
sit in **two slots** (state after an even / odd number of tokens): a forward of T tokens at `pos0` reads
slot `pos0 & 1` and writes `(pos0 + T) & 1`, so the speculative greedy step (submitted before the
previous result is read) can be discarded without corrupting the state it started from.

**Multi-turn with a recurrent state.** The KV-prefix trick alone cannot rewind a recurrent state, so
the engine keeps up to `stateCheckpoints` (default 4, LRU; 3 when one state exceeds 32 MiB) copies of the
state, taken while prefilling a prompt at its last two `<|im_start|>` tokens and right before its last
token. The prompt stays one prefill: the DeltaNet units (wasm `$dn_snap`, WebGPU conv / delta-rule
kernels) copy their part of the state into the claimed slot when they pass a checkpoint position. A new prompt continues from the live state when it extends everything cached
(append-only chats, the agent loop's token transcript, raw continuations); otherwise from the latest
checkpoint inside the shared prefix — regenerate (n − 1), an edited last message (its `<|im_start|>`),
the next turn (the Qwen3.5 template re-renders the previous answer without its `<think>` block, so the
shared prefix ends at that turn's assistant header) — else from scratch. The attention layers' KV cache
is valid for every position of the shared prefix, so a checkpoint at or before it is all that is
needed. The slots are planned memory (wasm memory, counted in the memory plan; WebGPU: one buffer laid
out per layer, counted in `info.gpuBytes`): 19.3 MiB each for 0.8B. Tested: regenerate / next turn / edited message (and abort, wasm) produce exactly the fresh
run's tokens on both backends.

**Weights.** The unsloth Q4_K_M file mixes **Q5_K** (`attn_qkv`, `ssm_out`), Q4_K, Q6_K (embedding,
some `attn_v` / `ffn_down`) and Q8_0 (`ssm_alpha` / `ssm_beta`), so Q5_K became a new kind: Q4_Kx8 plus
two 16-byte vectors of fifth bits per group-block (bit `2i + h` of vector `k / 4` → bit 4 of the code,
i16 shifts that never cross bytes); codes 0..31 are still unsigned `i7` operands, same epilogue as Q4_K
(`d·sc·dot − dmin·m·S32`); relaxed / SIMD128 / scalar, 4-token prefill, embedding, repack — checked
byte for byte against the JS layout spec. WebGPU uploads Q5_K super-blocks unchanged (176 B). Modules:
`llm-qwen35-q8` (25.4 KB, 6.9 KB brotli) and `llm-qwen35-q4km5` (Q4_K + Q5_K + Q6_K + Q8_0, 51.7 KB,
9.6 KB brotli).

**Tokenizer / template.** Pre-tokenizer `qwen35` (letters + combining marks: `[\p{L}\p{M}]+`), 248k
vocabulary, special token ids from the GGUF; the Qwen3.5 chat template (contents trimmed, every
assistant turn after the last user query keeps a `<think>` block, `<think>\n\n</think>\n\n` unless
thinking is on). Both match the HF oracle (transformers.js, `Qwen/Qwen3.5-0.8B`) on 42 texts and 6
chats (`test/fixtures/tokenizer-cases-qwen35.json`). Tool calling uses Qwen3.5's own XML-style format
(template, parser, constrained decoding): see [Qwen3.5 tool calls](#qwen35-xml-tool-calls).

**Correctness vs llama.cpp** (b13041, the same commit as the reference source):

| check | Q8_0 | Q4_K_M |
|---|---|---|
| JS reference greedy vs `llama-completion --temp 0`, 32 tokens × 3 prompts | 32 / 32 / 32 identical | 32 / 11 / 17 (both divergences at reference near-ties: gaps 0.078 / 0.12) |
| perplexity, Alice ch. I–II, n_ctx 512 (11 chunks): llm.wasm vs `llama-perplexity` | 14.877 vs 14.859 (+0.1 %) | 15.473 vs 15.557 (−0.5 %) |
| wasm engine vs JS reference, top-5 logits, 10 positions | max 0.157 | max 0.193 |
| WebGPU vs JS reference, top-5 logits | max 0.004 | max 0.002 |
| greedy "The capital of France is" | " Paris.\nThe capital of France is Paris." (= llama.cpp) | " the capital of the country." (= llama.cpp) |
| 1000-token prompt, 24 greedy tokens, WebGPU vs wasm | 24 / 24 | — |

### Results (Qwen3.5-0.8B, Ryzen AI 7 PRO 350 + Radeon 860M)

`npm run bench:compare -- --models models/Qwen3.5-0.8B-Q8_0.gguf,models/Qwen3.5-0.8B-Q4_K_M.gguf
--engines llmwasm,llmwasm-webgpu,wllama,llamacpp,llamacpp-vulkan --threads 4,auto --runs 3`
(`results/compare-2026-12-07-qwen35.md|json`; 128-token prompt, 128 greedy tokens, median (min–max) of
3 interleaved runs; same machine and browsers as above; wllama 4.0.0 = llama.cpp b12637):

| model | engine | decode tok/s | prefill tok/s | TTFT ms | peak RSS MiB |
|---|---|---:|---:|---:|---:|
| 0.8B Q8_0 | **llm.wasm WebGPU** | **86.5** (86.5–86.6) | 1204 | 107 | 681 |
| | llama.cpp Vulkan (native, `-ngl 99`) | 75.7 (75.4–75.8) | 1884 | 79 | 433 |
| | **llm.wasm (CPU), 4 threads** | **53.8** (51.2–64.7) | 366 | 350 | 1920 |
| | llm.wasm (CPU), auto | 54.9 (53.3–64.3) | 451 | 285 | 1956 |
| | llama.cpp CPU (native), 4 threads | 53.9 (49.7–59.7) | 458 | 294 | 962 |
| | llama.cpp CPU, auto (8) | 47.6 (46.5–50.3) | 461 | 274 | 963 |
| | wllama, 4 threads | 41.5 (41.2–43.4) | 177 | 728 | 1187 |
| 0.8B Q4_K_M | **llm.wasm WebGPU** | **96.2** (92.5–98.5) | 1214 | 106 | 663 |
| | llama.cpp Vulkan | 97.1 (96.7–97.9) | 1841 | 79 | 376 |
| | **llm.wasm (CPU), 4 threads** | **72.9** (72.2–73.4) | 415 | 309 | 1392 |
| | llm.wasm (CPU), auto | 75.1 (74.8–75.8) | 504 | 255 | 1429 |
| | llama.cpp CPU, 4 threads | 69.7 (69.4–70.2) | 736 | 175 | 858 |
| | llama.cpp CPU, auto (8) | 66.6 (65.9–67.1) | 926 | 147 | 860 |
| | wllama, 4 threads | 49.3 (47.8–50.3) | 120 | 1070 | 988 |

Decode: the wasm engine matches native llama.cpp CPU (Q8_0 1.0×, Q4_K_M 1.05–1.13×) and is 1.3–1.5×
wllama; WebGPU is 1.14× llama.cpp Vulkan for Q8_0 and on par for Q4_K_M. Prefill: 0.6–1.0× llama.cpp CPU
(Q4_K_M's Q5_K / Q6_K matrices prefill slower than llama.cpp's K-quant GEMMs), WebGPU 0.64× Vulkan (no
cooperative matrices in WebGPU). Greedy text over 64 tokens: wasm and WebGPU identical (Q8_0);
divergences between engines start at near-ties (different int8 / f16 / f32 activation paths), e.g. the
Vulkan build already differs from llama.cpp CPU at token 1 for Q8_0. The Chromium renderer peaks at
~1.9 GB while loading the Q8_0 file (wasm memory 912 MiB + the File reads / GC lag; Node: 989 MB RSS).

**Long context and prefill** (`scripts/regimes.mjs --sections prefill,depth --threads 4 --runs 1`,
Q8_0, `results/regimes-2026-12-07-qwen35.md` vs `results/regimes-2026-12-07-qwen3-depth.md`; Qwen3.5
prompts re-tokenized from the same text, `bench/prompts/long-qwen35.ids`). Decode tok/s, 32 tokens after
a prefilled context of the given depth, and prefill tok/s from an empty cache:

| engine | model | decode @ 2048 | decode @ 8192 | 8192 / 2048 | prefill 128 | prefill 512 | prefill 2048 |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm (CPU) | Qwen3.5-0.8B | 48.3 | **37.0** | 0.77 | 383 | 378 | 364 |
| | Qwen3-0.6B | 48.2 | 24.0 | 0.50 | 473 | 415 | 304 |
| llm.wasm WebGPU | Qwen3.5-0.8B | 59.0 | **52.2** | 0.88 | 1367 | 1497 | 1319 |
| | Qwen3-0.6B | 59.4 | 33.9 | 0.57 | 1815 | 1621 | 1028 |
| llama.cpp CPU (native) | Qwen3.5-0.8B | 42.1 | 29.2 | 0.69 | 452 | 401 | 344 |
| | Qwen3-0.6B | 43.4 | 14.7 | 0.34 | 596 | 457 | 356 |
| llama.cpp Vulkan | Qwen3.5-0.8B | 68.6 | 61.8 | 0.90 | 1873 | 2002 | 1618 |
| | Qwen3-0.6B | 64.1 | 30.6 | 0.48 | 2684 | 2515 | 1890 |

Only 6 of 24 layers (with 2 KV heads) attend over the context, so Qwen3.5-0.8B — 1.3× the weights of
Qwen3-0.6B — decodes 1.5× faster at depth 8K on both llm.wasm backends, and its prefill rate barely
drops with prompt length (the DeltaNet scan is linear). llm.wasm stays ahead of native llama.cpp CPU
at depth (1.27×) and WebGPU reaches 0.84× of native Vulkan.

**Memory: constant-size state vs KV cache** (wasm memory plan, `planMemory`, 8 threads; WebGPU allocates
the same KV + state):

| model | ctx 4096 | ctx 32768 | ctx 131072 | KV per token | recurrent state |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 1065 MiB (KV 448) | 4222 MiB (KV 3584): **over the 4 GiB wasm limit** | 15 GiB | 112 KiB | — |
| Qwen3.5-0.8B Q8_0 | 910 MiB (KV 48) | **1196 MiB** (KV 384) | **2396 MiB** (KV 1536) | 12 KiB | 19.3 MiB |
| Qwen3.5-0.8B Q4_K_M | 650 MiB | 936 MiB | 2136 MiB | 12 KiB | 19.3 MiB |

A 32K-token Qwen3.5 context costs less memory than a 4K-token Qwen3-0.6B one; 128K fits the browser.
(The default context stays 4096 for every model; Settings → Context offers the larger ones.)

**Design for what comes next** (vision, 2B / 4B, M6):
- *Vision* (done, [below](#qwen35-vision-image-input)): the mmproj GGUF (ViT encoder + merger) is a
  second, lazily loaded module on the existing matmul / quant-dispatch machinery; its embeddings
  replace the `<|image_pad|>` placeholder rows in prefill, and the rope table became per-KV-slot rows
  so image tokens get M-RoPE (t / h / w) angles.
- *2B / 4B* (done, [below](#qwen35-2b-and-4b)): same arch and code path; value heads may outnumber key
  heads (4B: 32 / 16) — the units (key head j + value heads j, j + 16, …) and the GPU kernels already
  use llama.cpp's `h % n_k` mapping. 4B at Q4_K_M is ~2.6 GiB of weights: inside wasm32 (4 GiB);
  states 50 MiB (the WebGPU state binding, 2 slots, stays under 128 MiB).
- *M6 (qwen4exp MoE + DeltaNet + sparse attention)*: the per-layer type field, the DeltaNet kernels
  (WAT + WGSL), the recurrent checkpoints in the engine, per-tensor quant dispatch (segments) and the
  arch dimension of the module composition (`ARCH_SETS`, `;;#if <arch>`) carry over unchanged; new:
  MoE routing / expert matmuls as another layer type, the IQ / UD quant kinds, and > 4 GB memory
  (multi-memory or WebGPU).

**Known issues (Qwen3.5)**: prefill below llama.cpp CPU for Q4_K_M; MTP (multi-token prediction) heads are not used;
checkpoints cost 19.3 MiB each (4 slots: 77 MiB of the memory plan).

### Qwen3.5-2B and 4B

The unsloth Qwen3.5-2B and 4B Q4_K_M files (the same Q4_K / Q5_K / Q6_K / Q8_0 mix as the 0.8B file, module
`llm-qwen35-q4km5`) run with no engine changes:

| model | layers (attention) | dim | q / kv heads | DeltaNet key / value heads | FFN | file | wasm memory, ctx 2048 / 4096 / 8192 | state (+ checkpoints) |
|---|---|---:|---|---|---:|---:|---|---|
| 0.8B | 24 (6) | 1024 | 8 / 2 | 16 / 16 | 3584 | 774 MiB (Q8_0) | — / 910 MiB / — | 19.3 MiB (+ 4 × 19.3) |
| 2B | 24 (6) | 2048 | 8 / 2 | 16 / 16 | 6144 | 1,222 MiB | 1,435 / 1,460 / 1,446 MiB | 19.3 MiB (+ 4 × 19.3) |
| 4B | 32 (8) | 2560 | 16 / 4 | 16 / **32** | 9216 | 2,614 MiB | 2,945 / 3,010 / 3,140 MiB | 50.3 MiB (+ 3 × 50.3) |

- **4B fits wasm32**: 2.6 GiB of weights plus KV, state and checkpoints stay under the 4 GiB limit up to
  ctx 8192 (3.1 GiB). In Chromium the renderer peaks at ~4.0 GiB while it loads (the File reads plus the
  wasm memory). The 4B is the first model whose value heads outnumber its key heads (32 / 16). The
  `h % n_k` mapping from M5 step 1 handled it unchanged.
- **Greedy**: "The capital of France is" → " Paris.\nA. True\nB. False\n\n<think>…" (2B) and " Paris.\nA.
  True\nB. False\nAnswer:\nA…" (4B): 24 / 24 tokens identical to `llama-completion --temp 0`. In the
  speed run below, 64 / 64 tokens were identical across all four engines for 2B. For 4B, llm.wasm (both
  backends) matches llama.cpp Vulkan for 64 / 64 tokens and llama.cpp CPU up to token 61.
- **Perplexity** (Alice ch. I–II, n_ctx 512, 11 chunks; `results/quant-2026-12-07-qwen35-2b4b.md`):
  2B 8.468 vs llama-perplexity 8.482 (−0.2%); 4B 1.932 vs 1.951 (−0.9%). The 4B has clearly memorized
  this public-domain text. Both are within 1%, as for the 0.8B files.
- **Speed** (`npm run bench:compare -- --models …2B…,…4B… --engines llmwasm,llmwasm-webgpu,llamacpp,llamacpp-vulkan
  --threads auto --runs 3`, `results/compare-2026-12-07-qwen35-2b4b.md`; 128-token prompt, 128 greedy
  tokens, median (min–max) of 3. Quick runs, and another agent was working on the machine):

| model | engine | decode tok/s | prefill tok/s | TTFT ms | peak RSS MiB |
|---|---|---:|---:|---:|---:|
| 2B Q4_K_M | **llm.wasm WebGPU** | **41.8** (40.5–43.0) | 559 | 229 | 701 |
| | llama.cpp Vulkan (native) | 47.6 (45.0–48.1) | 653 | 249 | 583 |
| | **llm.wasm (CPU), auto** | **29.2** (27.4–32.1) | 197 | 652 | 2801 |
| | llama.cpp CPU (native), auto (8) | 29.0 (27.3–29.5) | 327 | 405 | 1904 |
| 4B Q4_K_M | **llm.wasm WebGPU** | **20.1** (18.2–20.8) | 230 | 558 | 749 |
| | llama.cpp Vulkan (native) | 20.7 (20.0–20.8) | 330 | 439 | 690 |
| | **llm.wasm (CPU), auto** | **14.8** (12.5–15.3) | 84 | 1520 | 4134 |
| | llama.cpp CPU (native), auto (8) | 14.2 (12.3–14.4) | 144 | 936 | 4227 |

  Decode matches native llama.cpp CPU on wasm (1.0–1.04×), and WebGPU reaches 0.88× (2B) and 0.97× (4B)
  of llama.cpp Vulkan. Prefill is 0.6× llama.cpp CPU on wasm (as for the 0.8B Q4_K_M file: the Q5_K /
  Q6_K matrices) and 0.7–0.86× Vulkan on WebGPU (no cooperative matrices). Tool calling with these models:
  [eval](#qwen35-xml-tool-calls) (2B: 100% arguments; 4B: 100% on all 24 prompts).

### Qwen3.5 vision (image input)

M5 step 2: **images in the chat** for Qwen3.5-0.8B on both backends. The vision projector is the model's
mmproj GGUF (`Qwen3.5-0.8B-mmproj-F16.gguf` from unsloth, or ggml-org's `mmproj-Qwen3.5-0.8B-Q8_0.gguf`):
a 12-block ViT (dim 768, 12 heads, FFN 3072) plus the `qwen3vl_merger` projector to the LLM's 1024 dims.

```js
const engine = await createEngine({ model: 'models/Qwen3.5-0.8B-Q8_0.gguf', mmproj: 'models/Qwen3.5-0.8B-mmproj-F16.gguf' });
// or later: await engine.loadVision(urlOrPathOrBlob, { onProgress, maxTokens })
engine.generate([{ role: 'user', content: [{ type: 'image', image: blobOrBitmapOrRgb }, { type: 'text', text: 'What is this?' }] }]);
// events {type: 'image', status: 'encoding' | 'encoded', ms, nx, ny, ...}; stats.images / imageTokens / imageEncodeMs
```

**The vision path.** Everything below was checked against llama.cpp b13041 (`tools/mtmd/clip.cpp`, qwen3vl
graph; `mtmd.cpp`, `mtmd-helper.cpp`). The JS reference (`src/js/vision-reference.js`, f32) matches
libmtmd's F16 projector at cosine ≥ 0.99999 per token.
- *Preprocessing* (`src/js/vision.js`):
  - Smart resize to multiples of 32 (2 × patch 16), with f32 round-half-to-even. Between 8 and 2,116
    image tokens by default, llama.cpp's cap (option `maxTokens`, up to the projector's 4,096).
  - Pillow-exact bicubic resampling (a = −0.5, 22-bit fixed point, horizontal then vertical pass).
  - Normalization (x/255 − 0.5)/0.5.
  - Browsers decode images with `createImageBitmap`; Node takes raw `{width, height, data}` RGB.
- *Encoder*:
  - Patch embedding: two 16×16×3 kernels, summed.
  - Position embeddings: the 48 × 48 table, bilinearly interpolated (align corners) to the patch grid.
  - 2D RoPE in the ViT: 64-dim heads, the first 16 pairs rotate by the patch row, the next 16 by the
    column.
  - 12 pre-LN blocks: LayerNorm with bias, non-causal attention, tanh-GELU FFN.
  - Post-LN, then the 2 × 2 patch merge (4 consecutive rows → 3072) → GELU MLP → 1024.
  - Neither 0.8B, 2B nor 4B projectors have deepstack layers.
- *LLM side*:
  - The template renders `<|vision_start|><|image_pad|><|vision_end|>`. The engine expands the pad to
    one placeholder token per merged patch, and prefill takes those rows from the image embeddings
    instead of `token_embd`.
  - M-RoPE positions: image token i gets (t, h, w) = (p0, p0 + i / nx, p0 + i % nx). Text after the
    image continues at p0 + max(nx, ny), as in mtmd.
  - Each attention layer's rotary pairs take their angle from t / h / w by the interleaved sections
    [11, 11, 10] (ggml `IMROPE`). The engine writes a rope row per KV slot (`writeRope`), so text-only
    chats keep the plain table.
  - Images are part of the prompt prefix: placeholder ids are keyed by an image hash. Regenerate, the
    next turn and the recurrent-state checkpoints reuse an image without encoding it again; embeddings
    of the 8 most recently used images are kept.
- *wasm* (`src/wat/vision.wat`, 4.5 KB):
  - The encoder is its own lazily loaded module. It imports the LLM module's memory, its `matmul_mt`
    (Q8_0x8 kernels), `quantize_q8` and the thread barrier, and it links into the running worker pool,
    so text-only engines load nothing new.
  - Weights: F16 / F32 projector tensors are quantized to Q8_0 at load (100 MiB for 0.8B).
  - Activations: matmuls take int8; LayerNorm, attention (blocked over keys) and GELU stay f32.
  - Bit-identical across thread counts (tested).
- *WebGPU* (`src/js/webgpu-vision.js`): the same graph in WGSL, one command buffer per image.
  - Weights: the same Q8_0 matrices (100 MiB), through the backend's tiled matmul with f32 activations.
  - Its own kernels: LayerNorm, QKV + rope, flash attention (16-key blocks) and elementwise ops.
  - Image rows go into the prefill's embedding buffer.

**Correctness vs llama.cpp** (`scripts/oracle/mtmd-oracle.cpp` links libmtmd b13041 and dumps the
image embeddings, prompt chunks and greedy ids → `test/fixtures/vision-oracle.json`; four images:
synthetic gradient / shapes / text and llama.cpp's own newspaper photo test-1.jpeg):

| check | wasm (Q8_0 weights, int8 activations) | WebGPU (Q8_0 weights, f32 activations) | llama.cpp's Q8_0 mmproj vs its F16 |
|---|---|---|---|
| image tokens, prompt token ids | identical (12 / 240 / 84 / 300 tokens) | identical | — |
| embeddings, per-token cosine vs F16 oracle (all 1024 dims), mean | 0.9945–0.9995 | 0.9989–0.9998 | 0.991–0.999 |
| embeddings, worst token | 0.74 (shapes), 0.82 (newspaper), 0.96 (text), 0.998 (gradient) | 0.91 (newspaper), 0.97 (shapes), 0.98 (text), 0.999 (gradient) | 0.53 (newspaper), 0.64 (shapes), 0.98 (text) |
| greedy ids vs llama.cpp (F16 projector) | gradient 18 / 32, shapes 15 / 20, newspaper 6 / 6 ("MEN WALK ON MOON") | shapes 20 / 20, newspaper 6 / 6 | — |

The ViT has a few massive-activation tokens (|x| ≈ 2,300 in the last block), which per-32 int8
activation quantization blurs. This costs the same order of precision as llama.cpp's own Q8_0
projector, and the descriptions differ only in wording ("on" vs "against a white background").
WebGPU keeps activations in f32, so only the Q8_0 weights separate it from the F16 oracle.

**Speed** (`npm run bench:vision`, `results/compare-vision.md|json`; Ryzen AI 7 PRO 350 +
Radeon 860M, installed Chrome, llama.cpp b13041 `llama-mtmd-cli` with the same F16 projector; prompt
"Describe this image." + one image, median of 3 after a warm-up). Columns:
- *encode*: ViT + merger.
- *prefill*: the whole prompt with the image tokens; llama.cpp's column is the image batch only.
- *TTFT*: generate → first token, including resize, encode and prefill.

| engine | 768×768 image: tokens | encode ms | prefill ms | TTFT ms | 640×488 photo: tokens | encode ms | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| **llm.wasm WebGPU** | 576 | **766** | 423 | **1,214** | 300 | **360** | **614** |
| llama.cpp Vulkan | 576 | 380 | 308 | 766 | 300 | 189 | 411 |
| **llm.wasm (CPU), auto** (vision 12 threads) | 576 | **1,595** | 1,158 | **2,809** | 300 | **632** | **1,222** |
| llama.cpp CPU, default threads | 576 | 1,749 | 1,253 | 3,072 | 300 | 899 | 1,638 |
| **llm.wasm (CPU), 4 threads** | 576 | **2,403** | 1,542 | **3,864** | 300 | **840** | **1,665** |
| llama.cpp CPU, 4 threads | 576 | 2,376 | 1,488 | 3,960 | 300 | 1,133 | 1,967 |

- **wasm** is on par with native llama.cpp CPU: 1.0–1.35× faster encode at equal threads, and a
  slightly lower TTFT. llama.cpp runs F16 GEMMs; we run int8 Q8_0x8 tiles.
- **WebGPU** encodes at 0.5× llama.cpp Vulkan (no cooperative matrices; f32 activations).
- A 768 × 768 image is 576 LLM tokens: under 1.3 s to the first token on the iGPU, under 3 s on the
  CPU.
- Node's V8 (Node 22) runs the relaxed-SIMD int8 dot ~4× slower than Chrome (19 vs 76 GMAC/s per
  thread), so Node timings (tests) understate browser speed.

**UI.** On a Qwen3.5 or Qwen4 model the composer shows an *Image* button; images can also be pasted or dropped.
Each image is checked with `createImageBitmap` when it is attached (files the browser can't decode are
refused with a notice). Attachments show as removable thumbnails; in the conversation images are capped
at 120 px and open larger on click. If an image still fails in the engine, it is left out of later turns
and the reply offers *Remove image & retry*.

The projector ("image add-on") is paired with the model; on the first attached image the user is asked
once (*Image input needs a one-time 116 MB add-on — Download / Cancel*) unless it is already in the
browser's cache. It is found as:
1. a `models/` file with the same base name (`Qwen3.5-0.8B-mmproj-F16.gguf`, `mmproj-Qwen3.5-0.8B-Q8_0.gguf`), or for a model in
   its own folder (`models/Qwen4-35B-A3B/`) that folder's repo-style `mmproj-F16.gguf`;
2. else the `mmproj-*.gguf` of the model's Hugging Face repo (F16 preferred);
3. else the catalog's projector (Qwen3.5: ggml-org Q8_0, 116 MB; Qwen4: unsloth F16, 0.9 GB);
4. else the user picks the file.

The message is posted right away; while the add-on downloads and the images are read, the pending
reply shows "Downloading the image add-on 45% of 116 MB" / "Reading image 1 of 2… 46%" with a small
bar (also in the status line), and the message stats show the image count, tokens and encode time.
Tools are not offered in chats with images yet: the Tools toggle is disabled (with a tooltip) while
images are attached or in the chat.

**Memory and size.**
- Qwen3.5 engines reserve 1.5 GiB of extra wasm memory *maximum* for a projector. It is only committed
  when one is loaded: 100 MiB of Q8_0 weights plus activations that grow with the image. If a browser
  refuses the larger maximum, the engine loads without it.
- On WebGPU the projector's weights take the same ~100 MiB, as GPU buffers.
- The lazy vision bundle (preprocessing, image context, wasm loader + `vision.wasm`, WebGPU encoder)
  is 10.3 KB brotli (budget 11.5 KB). Text-only modules are unchanged apart from the image-row /
  rope-row hooks (`llm-qwen35-q8` 25.4 → 25.7 KB).

**Known issues (vision).**
- Only Qwen3.5 0.8B is tested end to end. The 2B / 4B projectors (24 blocks, dim 1024, 16 heads)
  load through the same code but are untested.
- On wasm, int8 activations perturb outlier tokens (see above).
- No video. No tools in image chats.
- Images above 2,116 tokens are downscaled (`loadVision(…, { maxTokens: 4096 })` raises the cap).

## Multi-memory (models > 4 GiB)

Roadmap step 5. One wasm32 memory holds at most 4 GiB (65,536 pages). Qwen3.5-4B Q8_0 has 4.16 GiB of
weights and needs 4.5 GiB with its KV cache, recurrent state and scratch at ctx 4096, so it can't load into
one memory. Memory64 would lift the limit, but a 64-bit memory has no guard regions: every access gets an
explicit bounds check, which slows the kernels. With **multi-memory** the engine keeps 32-bit memories (free
bounds checks through guard pages) and spreads the weights over several of them.

**The problem.** A wasm instruction names its memory with a static immediate (`v128.load 1 offset=…`), so a
kernel can't take "which memory" as an argument. Options:

| option | code size | speed | verdict |
|---|---|---|---|
| (a) a copy of the kernels per memory index inside `llm.wasm` | × N (45 KB per memory, all kinds), N fixed at build time, every module grows | ok, but the whole module becomes multi-memory (see the V8 note) | no |
| **(b) one weight-kernel module, instantiated once per weight memory** | **+45 KB once (`wmem.wasm`), any N** | **kernels unchanged; decode as single memory** | **chosen** |
| (c) copy each layer's weights into memory 0 before use | none | every weight byte written + read again per token: ~half the decode speed | no |

**How it works.**
- `scripts/lib/wmem.mjs` derives `dist/wmem[-simd|-scalar][-st].wasm` from `llm.wat` at build time. The module
  holds the kernel table (decode and 4-token prefill kernels of all six kinds, every variant) and the
  `repack_*` functions, with every access to weight bytes moved to their own memory (`"env" "wmem"`, memory
  0 of `wmem`). Activations and outputs are read from and written to the LLM's memory (`"env" "mem"`, memory 1
  of `wmem`). The weight accesses are found by a taint
  analysis: the kernel parameters `q`, `s` are weights and `xq`, `xs`, `y` are activations; the roles follow
  `local.set` / `local.tee` and helper-call arguments. Every load / store must resolve to exactly one side, or
  the build fails. `wmem.wasm` has 351 weight and 642 activation accesses.
- `llm.wasm` exports its kernel table `kt` (now growable). For n extra memories, the runtime instantiates
  `wmem` once per memory on every thread (the main thread and each worker; instances are per thread). It then
  appends each instance's 48 table entries, so entry `48m + 8·kind + variant` is memory m's kernel. A matrix
  segment record stores `kind + 6m`. The `$range` / `$mm_tile` index math (`kind·8 + variant`) reaches the
  right kernel, and the forward pass is unchanged. A `call_indirect` into another instance costs the same as
  a local one.
- **Memory plan** (`planMemory(cfg, { memories: 'auto' | n })`). Memory 0 keeps everything the forward pass
  reads directly: the token embedding (`$embed`), norms, records, Gated DeltaNet vectors and states, KV
  cache, RoPE table and scratch. Weight segments (the `q` + `s` arrays of one segment stay together) are
  packed in tensor order, which is layer order. Memory 0 is filled up to 4 GiB minus a 1.5 GiB reserve for
  a vision projector, then each extra memory up to 4 GiB. `memories: n` forces n memories, split evenly
  (tests). Weight memories are allocated whole (initial = maximum) and are shared like memory 0.
- **Loader.** A segment in memory m is repacked by `repack_*` of `wmem` instance m on every worker
  (`rt.run(fn, args, n, 'w' + m)`). It reads the staging slab in memory 0 and writes memory m; nothing else
  in the loader changes.
- **Policy.** `createEngine({ memories: 'auto' })` (the default) uses several memories only when the model
  doesn't fit one memory even at ctx 256, i.e. "models > 4 GB". A long context on a model that does fit
  is clamped as before.
- **Size.** The main modules grow by 4 B (the exported table). `wmem.wasm` is 45 KB raw / 4.5 KB brotli
  (every kind; `-simd` 17 KB, `-scalar` 6 KB; budget `wmemRaw`) and is fetched only for models over 4 GiB.
  The runtime JS grew by 1.6 KB brotli.
- **V8 note.** An access to a second memory costs a little more than one to a module's only memory: V8
  keeps the base of a single memory in a register, and in a multi-memory module it reloads bases from the
  instance (Node 22 / V8 12.4: 37 extra loads in the loop of `matvec_q8_relaxed`; Chrome 159: 1–9% more
  machine code per kernel). One-thread kernel micro-bench in Chromium 159, weights in `wmem` vs in memory 0:
  4-token prefill 70–72 vs 74 GMAC/s with the weights as `wmem`'s memory 0 (64–67 with them as memory 1, so
  the weights go first), decode in cache −11%. End to end (below) decode is DRAM-bound and the difference
  disappears; prefill loses 1–3%. This is also why `llm.wasm` stays single-memory: declaring a second
  memory there would make every access of the forward pass pay this.

**Browser support** (feature-detected: `features.multiMemory`). Chrome / Edge 120+, Firefox 125+. Safari
doesn't support it yet (caniuse, Dec 2026). Each memory holds up to 4 GiB; total address space and RAM are
the practical limit. A weight memory the browser refuses fails the load with a clear error (`error.code`
`'multi-memory'`). Without multi-memory a model over 4 GiB fails with "…larger models need WebAssembly
multi-memory, which this engine lacks - use the WebGPU backend or a smaller quant, e.g. Q4_K_M"
(`error.code` `'memory'`). The model picker marks such files **Tight fit**
("the weights are split across 2 memories (multi-memory)") or, without support, **Not supported**
("Needs multi-memory…").

**Correctness** (`test/multi-memory.test.js` + manual runs):
- **Bit-identical logits** with the weights forced into 2–3 memories vs one, after a 37-token prefill
  (4-token blocks + tail) and 3 decode steps:
  - Qwen3-0.6B Q8_0 (3 memories), Q4_0 (Q4_0 + Q4_1 + Q6_K), Q4_K_M (also the `llm-st` build) and Q6_K;
  - Qwen3-1.7B Q8_0 (2 memories);
  - Qwen3.5-0.8B Q4_K_M (Q4_K + Q5_K + Q6_K + Q8_0, Gated DeltaNet, 3 memories);
  - Qwen3.5-4B Q4_K_M (2 and 3 memories);
  - also 1 vs 4 threads with the weights in several memories, and the SIMD128 / scalar builds.
- **Qwen3.5-4B Q8_0** (memory 0 2.49 GiB + memory 1 2.03 GiB at ctx 4096):
  - greedy "The capital of France is" → " Paris.\nA. True\nB. False\n\n<think>…" (as the Q4_K_M file);
  - the 128-token bench prompt: 64 / 64 greedy tokens identical to llama.cpp CPU and to the WebGPU backend;
  - perplexity (Alice ch. I–II, n_ctx 512, 11 chunks) 1.6114 ± 0.035 vs llama-perplexity 1.6093 (+0.13%).

**Speed** (Chromium 159, 128-token prompt, 128 greedy tokens, median (min–max) of 3, quiet machine;
`results/compare-2026-12-07-multimemory-q8-final.md`, WebGPU and Q4_K_M rows from
`results/compare-2026-12-07-multimemory*.md`, summary in `results/compare-2026-12-07-multimemory-summary.md`):

| model | engine | threads | decode tok/s | prefill tok/s | TTFT ms | peak RSS MiB |
|---|---|---|---:|---:|---:|---:|
| 4B Q8_0 (2 memories) | **llm.wasm** | 4 | **10.3** (10.1–10.3) | 57 | 2228 | 6047 |
| | **llm.wasm** | auto (2 / 12) | **10.5** (10.3–10.6) | 76 | 1690 | 5929 |
| | llama.cpp CPU (native) | 4 | 10.0 (9.7–10.0) | 64 | 1953 | 4585 |
| | llama.cpp CPU (native) | auto (8) | 9.4 (9.3–9.5) | 69 | 1841 | 4587 |
| | llm.wasm WebGPU | gpu | 15.2 (15.0–15.5) | 227 | 564 | 693 |
| 4B Q4_K_M (1 memory) | llm.wasm | 4 | 13.9 (13.0–14.8) | 69 | 1862 | 4055 |
| | llm.wasm | auto | 15.2 (14.8–15.3) | 90 | 1417 | 4131 |
| | llama.cpp CPU (native) | 4 / auto (8) | 14.6 / 14.5 | 115 / 144 | 1110 / 895 | 4225 |
| | llm.wasm WebGPU | gpu | 20.9 | 234 | 548 | 789 |

- 4B Q8_0 on wasm decodes at the bandwidth ceiling: 10.3 tok/s × 4.47 GB of weights per token ≈ 46 GB/s,
  1.03–1.12× native llama.cpp CPU. Prefill is 0.9–1.1× llama.cpp (Q8_0 has the cheapest kernels).
- Q4_K_M decodes 1.35–1.45× faster for 1.6× fewer weight bytes.
- The renderer peaks at ~6 GiB: 4.5 GiB of wasm memories plus the File reads while loading.
- **Single memory, unchanged path** (Qwen3-0.6B Q8_0, Chromium, 4 threads, 11 interleaved rounds):
  decode 67.4 vs 68.1 tok/s before this step, prefill 492 vs 484. Within noise.
- **The same model with its weights forced into 3 memories vs 1** (9 interleaved rounds):
  - Qwen3-0.6B Q8_0: decode 77.8 vs 79.9 tok/s (ranges overlap), prefill −2.8%;
  - Qwen3-0.6B Q4_K_M: decode 100.8 vs 99.9, prefill −0.8%.

**WebGPU.** 4B Q8_0 needs no change on WebGPU. The loader already gives every weight tensor its own
buffer(s), split by rows under `maxStorageBufferBindingSize` / `maxBufferSize`, so 4.3 GB of weights is
many < 2 GiB buffers. On the Radeon 860M iGPU (shared memory) it loads in 5.9 s and runs at 15.2 tok/s
decode / 227 tok/s prefill, with the same greedy tokens as wasm and llama.cpp. The renderer stays at
~0.7 GiB; the weights live in GPU allocations.

**M6 carry-over** (done — see [Qwen4-35B-A3B (M6)](#qwen4-35b-a3b-m6); Qwen4-35B-A3B UD-Q4_K_M: 22 GB of main weights, 256 experts × 41 layers, plus a 10.7 GB
IQ4_NL n-gram embedding table):
- Any number of memories. A plan is a list of segments → memory; the record encoding `kind + 6m` and the
  table copies scale to 6–8+ memories (48 entries each). The kind stride is the table length / 8, so new
  kinds (e.g. IQ4_NL) only change the stride.
- Expert matrices are just more segments: a router picks experts and passes their records (memory + offset)
  to the same `$range` / `$mm_tile` path. Packing experts layer by layer keeps a layer's experts in one or
  two memories.
- Lookup tables such as the n-gram embedding are read row by row (a few rows per token), like `$embed`.
  They don't need to be resident in wasm memory: a JS-side row fetch (OPFS `FileSystemSyncAccessHandle` in
  a worker) can copy the rows into a memory-0 scratch region before the forward pass. Only the matmul
  weights need the bandwidth path.
- The token embedding must stay in memory 0 (or `$embed` gets per-memory copies too, a small change).
- Address space: 22 GB of weights = 6 weight memories, each a 4 GiB reservation plus guard regions (V8
  reserves ~8 GiB+ of virtual space per 32-bit memory). That is fine on 64-bit desktops; RAM is the real
  limit (and wasm memories can't be freed piecemeal).

## Qwen4-35B-A3B (M6)

[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-Q4_K_M`: 56.4B parameters, ~3.8B
active per token, 33.6 GiB in two files (`…-00001-of-00002.gguf` 23.7 GB: everything but the n-gram table;
`…-00002-of-00002.gguf` 11.5 GB: the IQ4_NL n-gram embedding table). It runs on both backends; **WebGPU is the
default** (GPU first), the wasm CPU path holds the weights in **6 wasm memories** (multi-memory).

**Architecture** (GGUF arch `qwen4exp`; checked line by line against llama.cpp b13041 `src/models/qwen4exp.cpp`):
- 40 layers (+ an MTP block, skipped) of Qwen3.5-style Gated DeltaNet (30) and gated full attention (10, every 4th;
  16 q / 2 kv heads of 256, QK-norm, partial NeoX RoPE on 64 dims, θ = 1e7). DeltaNet: 32 value heads / 16 key
  heads (value head h uses key head h mod 16), output gate **sigmoid**(z) instead of SiLU.
- **Hyper-connections**: the residual is 4 streams of 2048. Before each block, a mixer: per-stream RMSNorm,
  `[lo | inject] = W_down_inject · xn / 4` (rank 256 + 4), `gate = W_up · silu(lo)`, block input =
  mean_s(xn_s · σ(gate_s)); after it, `res_s += y · 2σ(inject_s)`. The head mixes the streams the same way (no
  output_norm) before the untied Q8_0 lm_head.
- **MoE FFN**: softmax router over 256 experts, top 8, weights renormalized; SwiGLU experts of 512; plus a shared
  expert scaled by σ(w_shexp · x).
- **Qwen Sparse Attention** (an indexer picks the top 2048 keys per query from compressed KV): exactly dense while a
  token sees ≤ 2048 keys; past that both engines run the indexer as llama.cpp does (see
  [QSA sparse attention](#qsa-sparse-attention-context--2048)), default context **16,384** (was 2,048 with dense attention only).
- **Per-layer n-gram embeddings** (layer 1): for each token 16 rows (bigram + trigram × 8 hash heads; uint64
  multiply/xor hashes of the previous token ids, cut at EOS) of a 248K-row IQ4_NL table → key / value projections →
  a sign-sqrt sigmoid gate per stream → RMSNorm → depthwise conv (K 4, dilation 3) over the history → added to the
  residual streams.
- Weight types: Q4_K / Q5_K / Q6_K / Q8_0, **IQ4_XS** (expert gate/up of some layers), **IQ4_NL** (the n-gram table),
  F32 / F16 / BF16 small matrices (router, hyper-connections, n-gram projections).

**What was built.**
- `src/js/reference-qwen4.js`: an f32 JS reference forward (experts dequantized on demand, ~5 s/token). Greedy
  `def fibonacci(n):` = llama.cpp for all 24 tokens; "The capital of France is" = llama.cpp for 5 tokens, then a
  0.055-logit near-tie ("Spain" vs "Germany"). `test/fixtures/reference-logits-qwen4.json` (10 positions, top 5 +
  the experts picked at position 0) is the oracle for both engines.
- **IQ4_XS / IQ4_NL**: dequantization identical to gguf-py (`test/qwen4.test.js`); IQ4_XS WAT kernels in every tier
  (relaxed SIMD with the sign trick on the 16-entry non-linear table via `i8x16.swizzle`, SIMD128, scalar; decode,
  4-token prefill, repack, embedding; new quant set `q4x`) and WGSL (repacked 136 → 144 B super-blocks). The n-gram
  table is never loaded: `src/js/ple.js` reads the 16 rows of a token (72 B each) from the file through a row
  cache, on both backends. A row is needed only once its token is known, so the read sits between two forwards.
  On a same-origin URL source, those reads go out as one multi-range request per token
  (`httpSource.readMany`, `multipart/byteranges`, served by `scripts/serve.mjs`) instead of 16 Range requests queued
  6 at a time by the browser. Servers that ignore multi-range requests get single ranges. On the M4 Max, cold rows
  per token took 4–7 ms → ~1 ms, and kit decode went 50 → 61 tok/s (WebGPU) and 34–45 → 52 tok/s (wasm).
- **PLE table on the GPU** (WebGPU `gpu.pleTable`, kit `pletable=1|0`): the reads still sit between
  two steps, so the backend's speculative next step (encoded before the token is read back) stays off for Qwen4. That
  leaves ~1.4 ms of readback + CPU per token next to 13.5 ms of GPU time. With `pleTable`, the 11.5 GB table is
  uploaded into buffers under the binding limit (3 on Metal, 6 at D3D12's 2 GiB; `src/js/webgpu-ple.js`, lazy). One `pleGather` dispatch per step computes the
  n-gram context: this step's tokens plus a per-position token history on the GPU. It then hashes each head's row
  exactly as `pleRows` (64-bit multiply-xor as u32 pairs, bitwise mod) and dequantizes the IQ4_NL rows into PE, so
  the speculative step chains on the device.
  - Results equal the CPU path bit for bit (logits, greedy, MTP).
  - Costs: +11.5 GB of GPU memory and ~5 s of load.
  - Default `'auto'`: on only when the whole GPU footprint fits a known budget with 10 % headroom. A known budget is
    an explicit `gpu.budgetBytes`, including "no limit", or an adapter size estimate. So by default it is on only on
    large-VRAM or large unified-memory GPUs given a budget.
  - Off under expert offload, in Safari, and with an unknown GPU memory size (unified memory without a set budget,
    or AMD); `true` / `false` override. The outcome and its reason are in `info.gpu.pleTable`.
  - Kit on the M4 Max, MTP off, median decode: 60.8 → 73.8 tok/s, now at llama.cpp Metal's 73.2; prefill 430 → 410.
  - Kit, MTP on: 56.9 → 65.5 tok/s; prefill 418 → 422.
  - Data: `results/kit-2026-12-08-m4-ple-table.md`.
- **wasm** (`llm-qwen4exp-q4x.wasm`, 64 KB, behind `;;#if qwen4exp` so other modules don't grow): the layer program
  `$q4_token` — hyper-connection mix / combine, router + top 8 + per-expert gate|up / down matvecs over the selected
  rows only (one 16-segment record list per thread, threaded through the usual `$mv`), the gated shared expert,
  the n-gram gate / conv. Small F32 / F16 / BF16 matrices are re-quantized to Q8_0 at load. Prefill ran the decode
  program token by token (until the [batched wasm MoE prefill](#batched-wasm-moe-prefill)).
- **WebGPU**: the same program in WGSL (`programQ4`), with an f32 weight kind for the small matrices and an
  **expert-major MoE prefill**: one workgroup sorts the batch's (token, slot) pairs by expert, a grouped matvec
  dequantizes each weight block once per group of 8 pairs (prefill 59 → 112 tok/s), a combine kernel sums the
  weighted outputs. Exact: with f32 tiles the prefill logits equal the decode logits within 4e-4.
- **Split GGUF**: a model source may be several files (parts concatenated into one virtual offset space); Node
  paths open their siblings, the picker / file input take both files (or drop both), same-origin URLs read each
  part over HTTP Range (no OPFS copy of 35 GB), other URLs download every part to OPFS. The dev server's
  `/api/models` lists one folder level and shows a split set as its first part with the total size.
- **Picker**: a catalog entry (family "Qwen4 (large MoE, GPU)", 35 GB download) with fit states: WebGPU present →
  *Tight fit* ("Runs on the GPU: needs ~23.7 GB of GPU memory … otherwise the CPU (WebAssembly) engine with the
  weights split across 6 memories and ~23.8 GB of free RAM"); no WebGPU but multi-memory → *Tight fit* on the CPU;
  neither → *Not supported*. `backend: 'auto'` tries WebGPU first and falls back to wasm when the GPU can't
  allocate the buffers.
- Chat template + XML tool calls (the GGUF's jinja template, identical output on 4 chats, `test/qwen4.test.js`).

**Correctness.**

| check | WebGPU | wasm (6 memories) |
|---|---|---|
| top-5 logits vs the f32 reference, 10 positions | max \|Δ\| **0.001** | max \|Δ\| 0.87 (int8 activations; argmax equal except two near-ties < 0.2) |
| greedy `def fibonacci(n):`, 24 tokens | **= llama.cpp** | **= llama.cpp** |
| perplexity (Alice ch. I–II, n_ctx 512, 11 chunks; llama-perplexity **1.0439 ± 0.0075**) | 1.0424 – 1.0471 ± 0.0075 | 1.0489 ± 0.0088 |

The PPL text is memorized by this model (PPL ≈ 1): per-token NLLs are tiny and dominated by a few uncertain
tokens, where MoE routing near-ties flip with any numeric change — the WebGPU value moves by 0.005 with the
summation order of the grouped kernel, and llama.cpp CPU and Vulkan diverge after 12 greedy tokens of the bench
prompt. All values are within the error bars of llama-perplexity.

**Speed** (Ryzen AI 7 PRO 350 + Radeon 860M sharing 64 GB DDR5-5600 SO-DIMM (55.6 GiB visible to Windows, 8 GiB reserved for the iGPU); 128-token prompt, 128 greedy tokens, ctx 2048,
3 runs; `results/compare-2026-12-07-qwen4-summary.md`):

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load s | peak RSS GB |
|---|---|---:|---:|---:|---:|---:|
| **llm.wasm WebGPU** | gpu | **12.1** | **112** | 1138 | 23.6 | 2.5 |
| **llm.wasm** (wasm, 6 memories) | auto (3 / 8) | **12.0** | 14 | 9152 | 39.2 (incl. 14 s thread tune) | 23.3 |
| **llm.wasm** (wasm, 6 memories) | 4 | 11.5 | 16 | 8209 | 30.1 | 23.3 |
| llama.cpp CPU (native) | auto (8) | 11.4 | 68 | 2298 | 6.5 (mmap) | 23.8 (8.3 private) |
| llama.cpp Vulkan (native, -ngl 99) | gpu | 11.8 | 152 | 915 | 18.4 | 31.2 |
| wllama / llm.asm | | N/A: wasm32 4 GiB limit and no qwen4exp / Qwen3 dense only | | | | |

- Decode is memory-bound and on par everywhere: ~2.9 GiB of weights per token (8 of 256 experts = 0.6 GiB, 1.7 GiB of
  attention / DeltaNet / hyper-connection / router / n-gram matrices, shared experts, the 0.5 GB lm_head) ≈ 35 GB/s.
- Prefill: WebGPU reaches 0.74× llama.cpp Vulkan. wasm prefill was the decode program per token (0.2× llama.cpp CPU);
  since the batched wasm MoE prefill it is 1.2–1.3× llama.cpp CPU at 128 tokens, see
  [Batched wasm MoE prefill](#batched-wasm-moe-prefill).
- Load: 22 GB are copied and repacked (wasm: 128 MB slabs, 4 in flight; 16 MB slabs took 60–75 s in Chromium).
  Those times are for files chosen with the file picker (Blob reads). From the dev server's `models/` folder (a
  `/models/…` URL, read with HTTP Range requests, no OPFS copy) Chromium loads take longer here: ~50 s WebGPU,
  ~110 s wasm (Node reads the same URLs in 45 s and the server serves 700–800 MiB/s; the browser's fetch path is the
  bottleneck, still to investigate). The real chat UI (`node test/ui-real.e2e.mjs --channel chrome --model
  /models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf [--backend wasm]`) answers "The capital of
  France is Paris." on both backends.
- Machine limits: the iGPU's WebGPU buffers (21.6 GiB in 526 buffers ≤ 2 GiB) and the wasm memories both come out
  of system RAM; either backend needs ~24 GB free.

**Usefulness — tool eval** (`scripts/tool-eval.mjs --backend webgpu`, system prompt default, toolset v2,
constrained decoding; `results/tool-eval-Qwen4-35B-A3B-UD-Q4_K_M-sys-v2.json`):

| model | tool selection (24) | args | valid calls | no-tool correct | avg call | arithmetic final answer (11) | used a compute tool |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B UD-Q4_K_M** (WebGPU) | **100%** | **100%** | 100% | 100% | 4.3 s | **100%** | 91% |
| Qwen3.5-4B Q4_K_M (wasm) | 100% | 100% | 100% | 100% | 6.4 s | 91% (100% with run_js) | 100% |

Qwen4 answers all 11 arithmetic / date prompts right (one mentally, correctly); Qwen3.5-4B needs run_js for 100%.
Vision: done later, see [Vision (image input)](#vision-image-input) (the 0.9 GB mmproj; the image-token id in the
n-gram hashing).

**Other machines** (not measured yet; the bench kit runs it: profiles `4090` / `m4` of `web/bench-kit.html`, see
[Benchmarking on other machines](#benchmarking-on-other-machines-intel--nvidia-laptop-apple-silicon-mac-); both parts in
`models/Qwen4-35B-A3B/`, `node scripts/get-models.mjs --machine 4090|m4`; native: `node scripts/native-bench.mjs
--machine 4090|m4`):
- **Apple M4 Max, 128 GB** (unified memory, 546 GB/s): everything fits. Chrome's Metal WebGPU has large buffer limits
  (the loader splits by `maxStorageBufferBindingSize` anyway). Decode is bandwidth-bound: expect several times this
  laptop's 12 tok/s on WebGPU. wasm runs in Chrome / Firefox (Safari has no multi-memory) at CPU bandwidth.
- **RTX 4090 laptop GPU (16 GB VRAM)**: 21.6 GiB of buffers don't fit in VRAM (Chrome on D3D12 doesn't fail the
  allocation; Windows pages buffers to shared system memory, which is slow). Set **Settings → GPU memory budget** to
  15 GB (or `gpu: { budgetBytes }`): the engine keeps every non-expert weight and the most used ~2/3 of the experts on
  the GPU and the rest in RAM — [Expert offload](#expert-offload-moe-on-smaller-gpus). Native comparison:
  `native-bench.mjs --backend cuda --n-cpu-moe 20` (llama.cpp `-ncmoe`: half the layers' experts on the CPU).

**Limits / next.** ~~QSA indexer for contexts > 2048~~ (done, [below](#qsa-sparse-attention-context--2048)); ~~batched wasm
prefill~~ (done, below); ~~MTP block (speculative decoding)~~ (done, [below](#mtp-speculative-decoding)); ~~vision (mmproj)~~ (done, [below](#vision-image-input)); the
wasm path's int8 activations cost more accuracy here (0.87 logits) than on dense models — a f32 router / hc path
would narrow it.

### QSA sparse attention (context > 2,048)

Qwen4's full-attention layers use **Qwen Sparse Attention**: an indexer picks, per query, the 2048 keys worth attending
to. Up to 2,051 keys every key is kept, so the earlier dense attention was exact there (and the default context was
2,048); now both engines run the indexer exactly as llama.cpp b13041 (`src/models/qwen4exp.cpp` `build_qsa_sel`,
`src/llama-memory-hybrid-idx.cpp`), so longer contexts give llama.cpp's results. The default context is **16,384**.

**Algorithm** (per attention layer; GGUF `attention.indexer.*` = 4 heads of 128, top_k 2048, `compress_ratios` = 4):
- every cell stores a **raw indexer key** `k_proj · x` (128, no norm / RoPE; f16 as in llama.cpp's idx cache);
- every complete **block** of R = 4 consecutive cells gets a **pooled key**: mean of its 4 raw keys → RMSNorm (`k_norm`) →
  RoPE at the block's first position → f16;
- the token at position p sees the nv = (p + 1) / 4 complete blocks and its incomplete tail (p + 1) mod 4 cells. Past
  top_k / R = 512 blocks it scores each block `Σ_h relu(q_h · pooled) / √128` (q = RoPE(RMSNorm(`q_proj · x`)) per
  head), keeps the cells of the 512 best blocks + the tail, and attends only to those (≤ 2,051 cells).

**WebGPU** (`src/js/webgpu-qsa.js`, a lazy module, 2.8 KB brotli): each forward stores the raw keys (`qsaPrep`) and pools
the blocks it completes (`qsaPool`). When a token of the batch is past 2,050 keys: queries (`qsaPrep`), scores
(`qsaScore`, a thread per block), and per token a **radix select** of the 512th score over the f32 bits (4 passes of a
256-bin workgroup histogram; ties at the threshold: lower blocks first) writing a **cell bitmask** (`qsaMask`) that
masked twins of the decode / prefill attention kernels read (skipped keys don't load K / V). Below that the unchanged
dense kernels run, so short contexts are bit-identical to before.
**wasm** (`;;#if qwen4exp`): the same steps in WAT — raw keys as f16 bits, pooled keys f32 (f16-rounded), SIMD scores split
over the threads, a radix select per token producing an ascending cell list, and the selected K / V rows **gathered**
(runs of consecutive cells as one `memory.copy`) into a per-thread buffer that the existing attention (`$group_attend_kv`)
reads. The batched prefill runs the projections as a matmul, pools / selects per token, and processes tiles with sparse
tokens token by token — **batched prefill stays bit-identical to token-by-token decode** (`test/qwen4.test.js`).

**Correctness.** llama-perplexity's `--kl-divergence-base` dumps llama.cpp's log-probabilities; `scripts/qsa-check.mjs`
compares ours position by position on the same token ids (`scripts/lib/kl-base.mjs` reads the dump).
- *Indexer stress test* (`--override-kv qwen4exp.attention.indexer.top_k=int:16`, n_ctx 128: past 19 keys a token keeps
  only its 4 best blocks; Alice ch. I–II, 3 chunks, 189 positions): mean KL to llama.cpp **1.2e-3** (wasm) / **1.2–2.3e-3**
  (WebGPU), PPL 1.0121 / 1.0130 vs llama.cpp 1.0122; with dense attention instead 7–9e-3 and 1.005–1.006. Fixture
  `test/fixtures/qsa-k16-llama.json` (log p of the next token at 63 positions) checks both engines in `npm test`.
- *8K context* (`bench/ppl/beagle-ch1-3.txt`: Darwin, The Voyage of the Beagle ch. I–III, public domain, 23K tokens;
  n_ctx 8192, 2 chunks, 8,190 scored positions, all past 4,096 keys):

| | PPL (2 chunks) | mean KL to llama.cpp QSA (chunk 1) |
|---|---:|---:|
| llama.cpp CPU, QSA (default) | **9.7543 ± 0.29** | — |
| llama.cpp CPU, dense (`top_k=8192`) | 9.7921 | 0.0708 |
| llm.wasm WebGPU, QSA | 9.7911 | **0.0574** |
| llm.wasm WebGPU, dense (before) | (chunk 1: 9.9620; QSA 10.0041, llama.cpp 9.9506) | 0.0725 |
| llm.wasm wasm, QSA | **9.7648** | **0.0587** |

  The KL between our engines and llama.cpp CPU **with the same algorithm** is ~0.058 here (dense vs dense, chunk 1: WebGPU
  0.0575, wasm 0.0589: llama.cpp's CPU path quantizes activations to Q8_K; WebGPU computes in f32 / f16), so both QSA
  engines sit **at that floor** while dense attention past 2K keys is above it (0.0725). Per-token PPL differences of
  ±0.4 % are within that noise (± 0.29 error bars).
- *Batch vs one token at a time*: llama.cpp itself gives different numbers for one prompt evaluated as one batch or token by
  token at top_k 16 (PPL 1.0273 vs 1.0353 with `-ub 1`): the selection flips on tiny numeric differences. Our engines are
  each deterministic and their batched prefill equals their decode up to float rounding (wasm: bit for bit).
- *CPU vs GPU arithmetic* (Apple M4 Max, llama.cpp b13041): on the top_k 16 fixture llama.cpp's own Metal backend lands
  at PPL 1.0560 and mean |delta log p| 0.028 from its CPU result (1.0273; the M4 CPU build: 1.0367, 0.010), because the
  near-tied block scores flip with the activation arithmetic. Our WebGPU engine on Metal is 0.004 from llama.cpp Metal
  (PPL 1.0527) and 0.025 from llama.cpp CPU, so the WebGPU test compares against both (`test/fixtures/qsa-k16-llama-metal.json`)
  and requires one of them within the original bounds.

**Decode at depth** (`scripts/depth-bench.mjs`, `results/qsa-depth-2026-12-08.json`; prompt = the first D token ids of the
Beagle text, then 32 greedy tokens; WebGPU in Chrome, wasm in Node (8 cores, auto threads), one engine per backend × mode,
ctx 16,480; llama.cpp b13041 `llama-bench -d D -n 32`, same session):

| decode tok/s at depth | 2K | 8K | 16K |
|---|---:|---:|---:|
| llm.wasm WebGPU, dense (before) | 11.45 | 10.49 | 9.63 |
| **llm.wasm WebGPU, QSA** | 11.31 | **11.18** | **11.03** |
| llm.wasm wasm, dense (before) | 10.99 | 7.97 | 5.68 |
| **llm.wasm wasm, QSA** | 10.66 | **10.76** | **10.67** |
| llama.cpp CPU (QSA) | 10.64 | 10.32 | 10.23 |
| llama.cpp Vulkan (QSA) | 12.77 | 12.07 | 12.39 |

Past 2K keys decode no longer slows down with the context (attention reads ≤ 2,051 cells per layer; the indexer reads the
pooled keys: 256 B per block of 4 cells). At 2K the wasm indexer costs 3 % (scores + gather of all 2,051 cells once a
token is past them). Prefill of those prompts is unchanged (WebGPU 104 / 103 / 86 tok/s at 2K / 8K / 16K, dense 106 / 106 /
87; wasm in Node 36 / 34 / 33, dense 35 / 33 / 26).

**Greedy at depth** (32 tokens after the D-token prompt vs `llama-completion --temp 0`, CPU): **8K: WebGPU QSA = llama.cpp
for all 32 tokens**, wasm QSA for 30 (then a near-tie: "Monads." / "Monads of"); dense wasm 4. 4K: WebGPU QSA 20 (dense
16), wasm 0 — its first token is already a near-tie ("islets" / "islands"; the int8-activation path, see above).

**Size / memory**: per token of context ~24 KB (f16 K / V of 10 attention layers 20 KB + raw / pooled indexer keys) →
16K context: +0.35 GB over 2K on either backend; the WebGPU backend +0.4 KB brotli (masked attention variants, hook), the
indexer kernels 2.8 KB brotli (lazy); `llm-qwen4exp-q4x.wasm` 71.7 → 74.4 KB raw.

### MTP speculative decoding

Qwen4 ships a **multi-token-prediction (MTP / nextn) block** (`blk.40`, `nextn_predict_layers` = 1): one more attention
(QSA) + MoE layer with its own KV cache that predicts the token after next from the token embedding and the trunk's
residual. As in llama.cpp b13041 (`src/models/qwen4exp.cpp` `graph_mtp`, `common/speculative.cpp` `draft-mtp`) it is
the **draft model**: row (token x_p, trunk residual h_{p-1}, the hc × 2048 = 8,192 floats before the final mixer) →
per hc stream `eh_proj · [RMSNorm(e) · enorm | RMSNorm(h) · hnorm]` → the block's layer → its own hc head mix
(`nextn.hc_head_*`) → the shared lm_head. The block's KV cache follows the trunk's: every trunk forward (prefill chunks,
verifications) is followed by a **catch-up** pass of its tokens through the block (one batched pass per chunk).

**Cycle** (`src/js/speculative.js`, k = 1): with the pending token x at position p, draft d = argmax / sample of the
block's row (x, h_{p-1}) (after the accepted tokens of the last cycle as catch-up rows), then **one trunk forward over
[x, d]** with logits for both rows and a recurrent-state snapshot after x. Greedy: keep d if it is the trunk's argmax
after x — then the trunk's token after d comes for free (2 tokens per forward) — else take the trunk's token and roll the
DeltaNet / conv states back to the snapshot (KV rows past p are just overwritten later). Sampling: the standard rule (keep
d with probability min(1, p(d) / q(d)), else draw from max(0, p − q)), so the output distribution is the model's.
**Greedy output is identical token for token** to plain decoding on both backends: the verification computes each row
exactly as a decode step would (`npm test` checks speculative == plain greedy on wasm and WebGPU).
- **wasm**: `mtp_batch` runs the block over n rows with the batched layer program (`$q4_layerb`, shared with prefill);
  the verification is `forward_batch` of 2 tokens with per-row logits (`$q4_heads`), bit-identical to decode.
- **WebGPU**: a `verify` program mode (the decode kernels over T ≤ 4 tokens: a multi-token matvec that runs the same
  per-row reduction for each token on one weight load, multi-query split-K attention with each token's own split as at
  decode, per-row argmax) and an `mtp` mode (the prefill kernels over the block's rows + the lazy `webgpu-mtp.js` input
  kernel). Greedy reads back 2 argmax ids per verification. A trunk-residual ring (16 rows) feeds the catch-up rows.
- Off with expert offload (the block isn't uploaded), `logitsProcessor`, repetition penalty ≠ 1 and image prompts.

**Results** (`scripts/spec-bench.mjs`, `results/mtp-spec-2026-12-08.json`; 128 greedy tokens, ignore EOS; prompts:
`bench/prompts/prompt-128.txt` (prose), a chat question with the template, a Python function header; WebGPU in Chrome
(generation in the page), wasm in Node, 8 cores; llama.cpp b13041 `llama-server --spec-type draft-mtp
--spec-draft-n-max k --spec-draft-p-min 0`, CPU `-t 8`, same token ids, same session):

| decode tok/s (acceptance) | prose | chat | code |
|---|---:|---:|---:|
| llm.wasm WebGPU, plain (before) | 13.58 | 13.20 | 12.84 |
| **llm.wasm WebGPU, MTP** | **15.61** (75 %) ×1.15 | **15.70** (76 %) ×1.19 | **16.29** (83 %) ×1.27 |
| llm.wasm wasm, plain (before) | 11.25 | 11.27 | 11.48 |
| **llm.wasm wasm, MTP** | **12.95** (68 %) ×1.15 | **13.96** (80 %) ×1.24 | **14.76** (90 %) ×1.29 |
| llama.cpp CPU, plain | 9.53 | 9.99 | 9.93 |
| llama.cpp CPU, MTP k = 1 | 10.77 (83 %) | 10.56 (70 %) | 12.32 (90 %) |
| llama.cpp CPU, MTP k = 3 | 13.46 (57 %) | 12.71 (49 %) | 16.56 (73 %) |

All six of our speculative runs produce exactly the plain greedy tokens. Costs per cycle (WebGPU, GPU timestamps / wall):
decode step 65 ms, draft 12 ms (6.5 of them the 248K-row lm_head), verification of 2 tokens 88 ms (3 tokens: 115 ms) —
the second token mostly pays for its own 8 experts (MoE 16.5 → 27 ms). wasm: decode 83 ms, draft 16 ms, verification
~100 ms. **Why k = 1**: chaining drafts (the block's output residual as the next h) costs a draft plus ~25 ms of
verification per extra token, which at the measured acceptance (68–90 %) is break-even at best here (e.g. WebGPU code:
k = 1 1.83 tokens / 100 ms vs k = 2 ~2.5 / 139 ms); llama.cpp's CPU verification batches are cheaper relative to its slower
decode step, so k = 3 pays off for it. Memory: +0.6 GB (block weights) + ~2.3 KB per token of context (its K / V +
indexer keys). Size: lazy group (i) 1.4 KB brotli (generation loop + WebGPU input kernel), WebGPU backend +1.1 KB brotli,
`llm-qwen4exp-q4x.wasm` 74.4 → 75.1 KB raw.

**Adaptive (default since 2026-12-08).** On the M4 Max a cycle is not worth it everywhere:
- With the PLE table on the GPU, a WebGPU plain step chains on the device (~14 ms), while a cycle costs ~31 ms, i.e.
  ~2.2 steps. A cycle yields at most 2 tokens, so drafting can't win at any acceptance.
- On wasm, verifying 2 tokens costs barely more than 1 step, so drafting wins even at 68 % acceptance.

`generate()` therefore measures ms per token of both modes:
- it starts with drafting, runs an 8-token plain probe, then keeps the faster mode;
- it re-probes after 64 tokens, an interval that doubles whenever a probe loses;
- it stops drafting for the generation once a cycle costs ≥ 2 plain steps.

Plain steps keep the draft block current. On wasm and with sampling they go through `prefill`, which runs the
block's catch-up; WebGPU greedy uses the device chain, and the block catches up on the last ≤ 15 tokens (the
residual ring) when drafting resumes. Output is unchanged: greedy is the trunk's either way, and sampling stays exact.
`generate({ speculative: 'always' })` drafts every step; stats.spec gives `mode`, `msPerToken`, `msPerCycle`,
`switches` and `hopeless`.

Bench kit, Qwen4 MTP on, same session, A = always / B = adaptive (`results/kit-2026-12-08-m4-mtp-adaptive.md`):
- WebGPU: 62.4 → 70.4 tok/s (= MTP off);
- wasm: 49 → 53 tok/s (noisy, other load on the machine; MTP kept);
- identical tokens.

### Vision (image input)

Qwen4's projector (`mmproj-F16.gguf` from the same HF repo, 0.9 GB, clip projector type **`qwen3vl_merger`**) has the
Qwen3.5 / Qwen3-VL architecture, so the existing encoders run it (`src/js/vision*.js`, `src/wat/vision.wat`,
`src/js/webgpu-vision.js`), at a larger size: 1152 dims, 27 blocks, 16 heads of 72, FFN 4304, merger 4608 → 2048
(0.45 B parameters, 4.6× the Qwen3.5-0.8B projector). The FFN width 4304 isn't a multiple of 32 (Q8_0 blocks): the
loaders zero-pad ffn_up rows / bias and ffn_down columns to 4320 (GELU(0) = 0, so the padding adds nothing; the JS
reference keeps 4304). Text-model side, as llama.cpp's `qwen4exp` graph + libmtmd (IMROPE → `MTMD_POS_TYPE_MROPE`):
- image tokens: `<|vision_start|>` + one placeholder per merged 2×2 patch + `<|vision_end|>`; their embeddings go to the
  residual rows (then the hc copies) — the wasm batched program (`$q4_batch`) skips the token embedding for them;
- **M-RoPE**: rows (t, h, w) per slot with the same sections as Qwen3.5 (11 / 11 / 10 of 32 pairs), text after an image
  continuing at max(nx, ny); the QSA indexer's queries and pooled keys read the same rows (llama.cpp rotates a pooled
  key to the M-RoPE position of its first cell);
- **PLE**: an image position hashes as `ple.image_token_id` (248056), as itself and in later tokens' n-gram history
  (llama.cpp stores that id in the KV cell);
- MTP speculative decoding is off for prompts with images (generate() falls back to plain decoding).
UI: the Qwen4 catalog entry carries its projector (downloaded on the first attached image, as for Qwen3.5; a model in
its own folder under `models/` pairs with that folder's repo-style `mmproj-F16.gguf`).

**Correctness** (`scripts/vision-qwen4.mjs`, `results/vision-qwen4-2026-12-08.json`, fixture `test/fixtures/vision-qwen4.json`;
llama.cpp b13041 `llama-server --mmproj`, raw `/completion` prompt with the image as a PNG of the same RGB pixels,
`<|im_start|>system\nReasoning effort is set to off.…<think></think>` = Qwen4's template without thinking; images:
the synthetic gradient / shapes / text and `test/fixtures/newspaper.jpg`):
- **prompt tokens identical** to llama.cpp on all 4 images and both backends (44 / 272 / 118 / 333: 12 / 240 / 84 / 300
  image tokens);
- **encoder embeddings vs libmtmd** (`scripts/vision-oracle.mjs` with a 2048-dim text model — the embeddings only depend
  on the projector — all 2048 dims per token): WebGPU (Q8_0 weights, f32 activations) mean cosine 0.9998 / min 0.995
  on the synthetic images, newspaper mean 0.993; wasm (Q8_0 weights, int8 activations) 0.9985 / 0.958, newspaper 0.985;
  the f32 JS reference 1.0000 (gradient);
- **greedy text**: the newspaper ("The headline of this newspaper is: **“MEN WALK ON MOON”** …") equals llama.cpp CPU
  for all 32 tokens on both backends; on the synthetic images the runs part at near-ties after 0–18 tokens. Image prompts
  are unusually sensitive here: **llama.cpp's own Vulkan backend leaves its CPU output at the first token on 3 of 4
  images** (first-token log p differ by up to 2.4, e.g. "The" −0.33 on CPU vs −1.00 on Vulkan for the text image).
  Feeding libmtmd's exact embeddings into our WebGPU text model brings the first-token top-2 to within 0.15 of llama.cpp
  CPU (text image: −0.18 / −2.00 vs −0.33 / −1.99); with M-RoPE disabled it moves away (gradient: the argmax flips) —
  so the M-RoPE positions are right and the spread comes from the embeddings' precision.
- `npm test`: wasm (text image: encoder cosine, 118 prompt tokens, 12 greedy tokens = llama.cpp) and WebGPU (newspaper:
  333 tokens, 16 greedy tokens = llama.cpp).

**Speed** (encode ms / time to first token, same session; prompt = ~33 text tokens + the image; Qwen4 had no image
input before):

| | gradient (12 img tokens) | text (84) | shapes (240) | newspaper (300) |
|---|---:|---:|---:|---:|
| **llm.wasm WebGPU** | 87 / 634 ms | 365 / 1,381 | 1,003 / 3,045 | 1,362 / 3,876 |
| llm.wasm wasm (Node, 8 cores) | 236 / 1,458 | 1,785 / 5,016 | 5,761 / 13,650 | 6,827 / 15,646 |
| llama.cpp CPU (TTFT; libmtmd encode in WSL) | (128) / 1,740 | (830) / 2,772 | (2,614) / 7,215 | (3,210) / 9,308 |
| llama.cpp Vulkan (TTFT) | 3,397 | 1,852 | 3,477 | 3,036 |

The wasm encoder is ~2× slower than libmtmd's F16 CPU encoder at this size (not profiled yet for this projector);
WebGPU encodes ~2.5× faster than libmtmd CPU and its TTFT beats llama.cpp Vulkan up to 240 image tokens. Memory: wasm reserves 1.5 GB of memory 0 for the
projector (0.48 GB of Q8_0 weights + activations of the largest image; the weights then span 7 memories instead of 6);
WebGPU ~0.5 GB of buffers. Size: vision group (e) 10.3 → 10.5 KB brotli (FFN padding).

### Batched wasm MoE prefill

Before: wasm prefill ran the decode program token by token, re-reading every weight (~2.9 GiB) per token: 14 tok/s, 0.2×
llama.cpp CPU. Now `forward_batch` runs **`$q4_batch`**, layer by layer over the whole batch (up to 128 tokens):
- **hc mixes**: per token the same norms / lo / mean code as decode (shared helpers `$q4_norms`, `$q4_lo`, `$q4_out`,
  `$q4_comb`), the two mixer matrices as matmuls over all tokens; the sigmoid of the 4 × 2048 gates now runs 4 lanes at a
  time (`$exp4`, whose lanes equal the scalar `$exp1`: same values) — the mixes went from 315 to 206 ms per batch.
- **attention / Gated DeltaNet**: the dense models' batched block (`$batch_block`, factored out of `forward_batch`: in-proj
  / qkv matmuls, DeltaNet units running their tokens in order with in-batch state checkpoints, query-tiled attention).
- **MoE**: router and shared expert as matmuls; per token softmax / top 8 (`$q4_route`, as decode); thread 0 sorts the
  (token, slot) pairs by expert (counting sort, tokens in order) and writes each picked expert's records (any weight
  memory); the pairs' quantized input rows are gathered per expert, then units of (expert, 64 rows) are taken from the
  shared counter for the gate|up and the down matmuls over each expert's token group — **every picked expert is read once
  per batch** (~250 of 256 experts per layer at 128 tokens, ~4 tokens each); per token the outputs are summed in slot
  order + σ(gate)·shared expert, exactly as decode.
- **PLE layer** (n-gram embedding, causal conv over the token history): its per-token program, token by token. Its rows
  are read from the 11 GB table in the model file; the engine now reads the next batch's rows while the current batch
  computes (`ple.prefetch`): a cold 512-token prompt 55.6 → 69.6 tok/s.

The per-(row, token) kernels are the decode ones (4-token tiles + tail), so **batched prefill is bit-identical to
token-by-token decode** (`test/qwen4.test.js`: three thread counts / splits); top-5 logits vs the f32 reference and the
24-token greedy text (= llama.cpp) unchanged. Perplexity (Node, batched): 1.0553 ± 0.0097 (llama-perplexity 1.0439 ±
0.0075; per-32 activations before the K-quant step: 1.0489 ± 0.0088 — the shift is that step's, the batched program
changes no value).

Same-session results (`node scripts/prefill-bench.mjs`, `results/prefill-2026-12-08-qwen4.md|json`; Chromium, model from
local Files, ctx 2048, token ids of `bench/prompts/long-qwen35.ids`, 3 interleaved runs, median; before = cad8b09 (the
token loop, after the K-quant step), llama.cpp b13041 `llama-bench`; TTFT ≈ prompt / prefill rate):

| threads | prefill 128 tok/s: before → **after** / llama.cpp | prefill 512 | TTFT 128-token prompt | decode tok/s (32 steps) |
|---|---:|---:|---:|---:|
| 8 | 14 → **83** / 66 (**1.24×**) | 13 → **71** / 78 (0.90×) | 9.1 → **1.5 s** (llama.cpp 1.9 s) | 11 → 12 / 11 |
| auto | 14 → **86** / 66 (**1.30×**) | 13 → **70** / 79 (0.88×) | 9.1 → **1.5 s** | 12 → 13 / 11 |

(128-token runs see the PLE rows warm from the warm-up prompt; 512-token runs mostly cold.) Profile (llm-prof, 8 threads,
128 tokens, thread 0, ms): mixes 206, in-proj / qkv 374, DeltaNet / attention units 117, o / ssm_out 141, router + shared
expert 101, experts gate|up 309, experts down 181, PLE 52, barrier waits 68.

**Size / memory**: `llm-qwen4exp-q4x.wasm` 68.8 → 71.8 KB raw (budget `wasm4Raw` raised to 80 KB, this module is fetched
only for this model); batch buffers +36 MB of wasm memory 0 (residual / mixer rows, gathered expert inputs and outputs
per (token, slot) pair at 128 tokens).

**WebGPU vs wasm on the bench prompt.** On `prompt-128.txt` WebGPU's first generated token differs from wasm's and
llama.cpp CPU's (already before these steps). It is a near-tie, not a GPU-path bug: top logits after the prompt —
f32 JS reference " each" 21.77, " these" 21.20, " the" 21.18; **WebGPU** " each" 21.85, " these" 21.65 (same argmax as
the reference); **wasm** " these" 21.31, " this" 21.27, " each" 20.92. The int8-activation paths (wasm, llama.cpp CPU's
Q8_K) flip the 0.57-logit lead of " each"; the f32 / f16 path keeps it (`scripts/ref-qwen4.mjs --prompt-file`,
`window.benchTopK` of `web/compare-llmwasm.html`).

## Expert offload (MoE on smaller GPUs)

Qwen4-35B-A3B needs 22 GB of GPU buffers, more than a 16 GB laptop GPU (RTX 4090 laptop) has. With **expert
offload** the WebGPU backend keeps every non-expert weight (attention, Gated DeltaNet, hyper-connections, routers,
shared experts, embeddings, lm_head: 3.2 GiB with KV cache and activations at ctx 2048) plus a cache of the most used
experts on the GPU, under a **GPU memory budget**, and a copy of every expert in RAM. Output is **bit-identical** to the
all-resident GPU path (same kernels; only where the weights come from changes).

```js
createEngine({ model, gpu: { budgetBytes: 15 * 2 ** 30 } })   // MoE models over the budget offload their experts
createEngine({ model, gpu: { budgetBytes: 'auto' } })         // default: the estimate below (no cap when unknown)
createEngine({ model, gpu: { budgetBytes: Infinity } })       // never offload
// gpu.offload: { policy: 'lfu' | 'lru', decode: 'resume' | 'sync', segLayers: 4, window: 3, predict: 0 } (tuning / measurements)
```
`engine.info.offload` (also `info.gpu.offload`): `{ active, budgetBytes, slots (per layer), expertsResident /
expertsTotal, poolBytes, fixedBytes, hostBytes, policy, stats }`; `stats` is live (hits, misses, `hitRate`, uploads,
`uploadBytes`, syncs, passes). Dense models ignore the budget (Qwen3-0.6B Q8_0 WebGPU decode A/B, 5 interleaved runs:
105.9 → 106.1 tok/s). The offload code is a separate lazily imported module (`src/js/webgpu-offload.js`, 6.3 KB brotli;
the backend grew by 2 KB).

**GPU memory budget.** WebGPU reports no memory size, so `'auto'` is a heuristic (`src/js/gpu-memory.js`):
`adapter.info.memoryHeaps` when Chrome exposes it (chrome://flags → "WebGPU Developer Features": device-local heap
size, or unified memory); else Apple / Qualcomm / ARM / Intel integrated GPUs share system RAM (no cap); NVIDIA and
Intel Arc are discrete GPUs of unknown size → assumed 8 GB; AMD names integrated (Radeon 860M) and discrete GPUs alike
→ unknown, no cap. An allocation probe doesn't work: Chrome on D3D12 doesn't fail allocations beyond VRAM (Windows
pages them to system memory). Hence the setting: **Settings → Engine → GPU memory budget** (Auto (shows the
estimate) / 4–48 GB / No limit; for a discrete GPU pick its size minus ~1 GB for the desktop).

**Picker.** For a MoE model larger than the (set or estimated) GPU memory the model shows **GPU + offload**: "GPU +
offload: hottest experts on GPU, rest in RAM. 8.59 GB of GPU memory (set in Settings) hold the attention and shared
weights and ~24% of the experts; needs ~21.8 GB of free RAM for the expert copies". When the device reports too little
RAM (`navigator.deviceMemory` < 8 and less than half the need) it is **Not supported**; when the GPU is too small even
for offload (< ~5 GB) the CPU engine is offered (multi-memory). The System panel adds an "Expert offload" row (slots,
RAM copies, live hit rate). Checked in the installed Chrome with an 8 GB budget (`node test/ui-real.e2e.mjs --channel
chrome --gpu-memory 8 --model /models/Qwen4-35B-A3B/…-00001-of-00002.gguf`): badge and text as above, loaded from the
dev server's `models/` in 89 s, answered "The capital of France is Paris." (cold cache: 1.9 tok/s for those 8 tokens).

### Design

- **Plan.** fixed = the non-expert weights + KV cache + activations (3.4 GB); every MoE layer gets C = (budget − fixed −
  256 MiB) / Σ(expert bytes) slots (an expert = its gate + up + down rows: 1.9 MB, 2.3 MB in layers 32–39); 16 GiB →
  170 slots per layer (67% of the experts), 12 GiB → 116 (45%), 8 GiB → 62 (24%); below ~16 slots the load fails with
  `code: 'memory'` (`backend: 'auto'` falls back to the CPU). The slot pools are ordinary weight buffers (whole experts
  per buffer); the stacked expert tensors are not uploaded.
- **Host copies.** All 256 experts of every layer are read into RAM in the GPU layout (Q4_K / Q5_K as in the file;
  IQ4_XS padded to 144 B, Q6_K split into codes + scales, the same bytes the repack kernels write — checked against the
  GPU repack by the load self-test), so an upload is a plain copy. They live in 4 GiB WebAssembly-memory slabs, like the wasm engine's weight memories (one of the first runs, with ~19 GB
  of separate ArrayBuffers, failed an allocation). Uploads go through a ring of 6 × 32 MB mapped staging buffers
  (`mapAsync(WRITE)` + `copyBufferToBuffer`: 9 GB/s here; `queue.writeBuffer` reached only 2.4–3.6 GB/s).
- **Indirection.** The MoE kernels take a per-layer map: decode `MAP[expert] → slot`, prefill `INV[slot] → expert`
  (variants of the existing kernels; the all-resident path is unchanged).
- **Decode: stop and resume (chosen).** The token's forward is one pass of indirect dispatches. After each layer's
  router a tiny check kernel looks the 8 selected experts up in MAP; on a miss it records the layer and zeroes the
  dispatch arguments of everything after it, so the rest of the pass is empty dispatches. The CPU reads back the stop
  layer and the routing of the layers that ran, uploads the missing experts and resumes the pass at that layer's experts
  (nothing is recomputed; the recurrent state / KV writes of the layers after the stop never happened). Syncs per token
  = 1 + layers with a miss. The pass is submitted as command buffers of 4 layers, at most 3 ahead of the GPU, each with
  its own small readback (stop flag + routing): the GPU process doesn't record the whole forward before the GPU starts,
  and a stop is seen one segment later (every expert resident but through this path: 13.2 tok/s on prompt-128 vs 12.7 for the normal path).
- **Why not a sync per layer.** In Chrome a GPU → CPU readback round trip costs **2.3–2.9 ms even for an empty
  queue** (submit + `mapAsync`, p50 2.5 ms; Chrome 158 and Edge on D3D12, main thread or worker, with or without vsync
  flags — Dawn's map callbacks are polled) and 6–14 ms inside the real forward (GPU idle, command recording, clock
  ramp). Reading each layer's top-8 before its experts (`decode: 'sync'`, 41 syncs per token) ran at 2.5–2.9 tok/s at
  16 GiB, below the CPU engine. Re-running the whole forward on a miss would be ~2× the work for most tokens (P(no
  miss in 320 selections) is tiny).
- **Why not the CPU for cold experts (llama.cpp `--n-cpu-moe` style).** Computing a layer's cold experts on the CPU
  needs the same GPU → CPU round trip per layer (hidden state out, result in) as the per-layer sync above — 20 such
  layers cost ≥ 50–140 ms per token in Chrome, more than the uploads they save (a miss is 2 MB = 0.1 ms over PCIe 4.0;
  the cache makes misses rare from ~12 GB up), and prefill wants the experts on the GPU anyway (each is used by many
  tokens). Not built; for reference llama.cpp Vulkan (native, where a sync costs ~0.1 ms) on this machine, `-ngl 99`:
  `-ncmoe 0` 165 / 12.5 tok/s (pp128 / tg64), `-ncmoe 20` 134 / 10.9, `-ncmoe 40` 124 / 8.9 (this iGPU shares the
  CPU's memory, so CPU experts lose little here; on a discrete GPU they run at DDR5 speed).
- **Prefill.** Per layer the expert-major prefill's grouping (pairs per expert) is read back (one sync per layer per
  batch): the resident experts run first, then the missing ones in batches of C (uploaded into the least useful slots,
  then the grouped kernels over just those slots); the last batch stays cached.
- **Policy.** LFU with exponential decay (×0.98 per token), ties by recency; never evicting an expert of the current
  selection. Routing traces (`scripts/expert-trace.mjs`: 4 texts, 1,024 decode steps, all-resident GPU, `gpu.trace`)
  replayed through per-layer caches (`scripts/offload-sim.mjs`; prefill warms the cache, initial slots arbitrary):

  | slots / layer (of 256) | 32 | 64 | 96 | 128 | 160 | 192 |
  |---|---:|---:|---:|---:|---:|---:|
  | LRU: hit rate / misses per token / layers with a miss | 71.4% / 91 / 33.1 | 86.3% / 44 / 22.7 | 93.1% / 22 / 14.4 | 96.5% / 11 / 8.6 | 98.0% / 6.5 / 5.5 | 98.8% / 4.0 / 3.6 |
  | LFU (decay 0.98) | 74.5% / 81 / 32.3 | 87.9% / 39 / 21.5 | 93.8% / 20 / 13.6 | 96.6% / 11 / 8.5 | 98.0% / 6.5 / 5.5 | 98.8% / 4.0 / 3.6 |
  | static hottest (C) — oracle table from the same texts | 46.3% | 69.2% | 83.4% | 91.8% | 96.6% | 99.0% |

  Routing has strong temporal locality (topic-specific experts), so a dynamic cache beats pinning the globally hottest
  experts even when the pinned set is chosen with hindsight; a usage table isn't shipped.
- **Tried, off by default: pre-gating prefetch** (`predict: n`: on a stop, the next n layers' routers applied to the
  current layer's input; their top-8 uploaded too). Only 5–13% of the prefetched experts were used in that token
  (hyper-connections change the input a lot between layers): 15–25% fewer stops for 2.5–3× the upload bytes.

### Results (Ryzen AI 7 PRO 350 + Radeon 860M, Chrome 158)

`node scripts/offload-bench.mjs --budgets inf,16,12,8 --gen 128` twice (budget orders interleaved; merged with
`--merge`: `results/offload-2026-12-07.md`, runs `-a.json` / `-b.json`): per budget a fresh browser loads the model, prefills a
text and decodes 128 greedy tokens through the backend (the engine's greedy path), then the next text with the cache
warm (as in a conversation). prompt-128 = `bench/prompts/prompt-128.txt` (raw); chat-code = a 45-token chat question
about CSV parsing (cold topic). Decode / prefill: best of 2 (range); the hit / miss / stop / byte counts are
deterministic (identical in both runs). Greedy tokens = the all-resident run for all 128 tokens and top-5 logits equal
(max |Δ| 0.0000) at every budget.

| budget | text | decode tok/s | prefill tok/s | TTFT ms | decode hit rate | misses / token | stops / token | MB uploaded / token | first prompt upload | est. tok/s PCIe 16 / 25 GB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all resident (22.1 GiB) | prompt-128 | 12.7 (12.5–12.7) | 72 | 1780 | – | – | – | – | – | – |
| | chat-code | 12.8 (12.4–12.8) | 54 | 832 | – | – | – | – | – | – |
| **16 GiB** (170 slots, 67%) | prompt-128 | **9.7** (7.6–9.7) | 59 | 2176 | **98.5%** | 4.9 | 4.4 | 9.7 | 3.0 GB | 9.6 / 9.6 |
| | chat-code | **6.9** (4.3–6.9) | 41 | 1105 | 97.0% | 9.7 | 8.0 | 19.5 | 1.7 GB | 6.8 / 6.8 |
| **12 GiB** (116 slots, 45%) | prompt-128 | **7.5** (5.6–7.5) | 52 | 2444 | 96.2% | 12.3 | 9.6 | 24.3 | 4.8 GB | 7.4 / 7.5 |
| | chat-code | **6.1** (2.7–6.1) | 33 | 1353 | 93.3% | 21.5 | 15.0 | 43.2 | 3.2 GB | 6.0 / 6.1 |
| **8 GiB** (62 slots, 24%) | prompt-128 | **3.4** (2.7–3.4) | 53 | 2407 | 85.5% | 46.6 | 24.9 | 92.2 | 6.6 GB | 3.3 / 3.4 |
| | chat-code | **4.0** (2.0–4.0) | 23 | 1948 | 83.9% | 51.7 | 26.7 | 103.3 | 5.1 GB | 3.9 / 3.9 |

- **Upload volume is not the bottleneck; syncs are.** The PCIe estimate adds the transfer time of the uploaded bytes to
  the measured time (on this iGPU an upload is a memcpy): even at 8 GiB the 92–103 MB per token cost 4–6 ms at 16 GB/s
  (PCIe-bound alone: 155–174 tok/s at 16 GB/s, 242–271 at 25 GB/s); at 16 GiB 0.6–1.2 ms. The cost is the ~5–14 ms
  per stop (GPU → CPU round trip + idle GPU), so decode speed follows the stops per token.
- The first prompt uploads the experts it routes to (1.7–6.6 GB: +0.1–0.4 s over PCIe 4.0); the measured TTFT includes
  the uploads (memcpy here) and the per-layer grouping syncs.
- Load: 24–30 s (all resident: 18–24 s; two outliers of 47 and 84 s): the 20.3 GB of experts are read into RAM and the initial slots uploaded.
- RAM: 18.9 GiB of expert copies in the page (+ the GPU pool, which on this iGPU is system RAM too).
- Noise: the iGPU shares power with the CPU; the same work measured 61–166 ms of GPU time per token across runs, hence
  best-of-2 with ranges.

**Guidance.**
- **RTX 4090 laptop (16 GB VRAM)**: Settings → GPU memory budget **15 GB** (or 14 GB if other apps use the GPU); needs
  ~22 GB of free RAM (32 GB laptops are fine). Expect ~97–98.5% expert hit rate, 4–9 stops and 10–25 MB of uploads per
  token. A model: GPU work ~6 ms per token (2.9 GB at ~500 GB/s) + 5–7 ms per stop (Chrome D3D12 round trip,
  unmeasured on NVIDIA) + uploads over PCIe ≈ **19–35 tok/s** decode, vs ~10–12 tok/s on the CPU engine (DDR5); the
  first prompt adds ~0.1–0.2 s of uploads. Make sure Chrome uses the NVIDIA GPU (Windows graphics settings). Auto
  assumes 8 GB for NVIDIA (24% of the experts resident, ~25 stops per token) — set the real size.
- **Apple M4 / M4 Max (unified memory)**: no offload. Auto doesn't cap Apple GPUs; with enough RAM (the M4 Max with
  128 GB) everything is resident and decode is bandwidth-bound. Offload would not help on unified memory (the expert
  copies and the GPU pool share the same RAM); a 16–24 GB Mac can't hold this model either way.

**Limits / next.** The host copies need ~20 GB of RAM (reading cold experts from the model file — OPFS / HTTP range —
instead would cut that, at a disk read per miss). Chrome's readback latency dominates; a deeper window or larger
segments may suit fast GPUs (`segLayers`, `window`), to be tuned on the 4090. Only Qwen4 (qwen4exp) MoE layers offload
(dense models ignore the budget). Profiling (`gpuProfile`) is off in offload mode.

### Safari (WebKit): per-tab memory limit

On the M4 Max (128 GB) Safari 27.2 closed the tab three times while loading Qwen4 on WebGPU, once the WebContent
process grew past its limit (`WebProcessProxy::didExceedActiveMemoryLimit … reason=ExceededMemoryLimit`): WebKit
counts GPU buffers against a per-tab limit of ~8–16 GB depending on RAM (15 + 1 GB per page with more than 16 GB of RAM,
else 7 + 1 GB; the Mac's probe measured ~16 GB on the 128 GB M4 Max: `results/kit-2026-12-08-m4-safari-memprobe.md`). Expert offload doesn't help there (its RAM
copies of all ~20 GB of experts are in the same tab), and Safari has no multi-memory for the wasm engine. So:

- **Detection** (`src/js/tab-memory.js` `isWebKit` / `tabMemoryLimit`; lazily imported, only where the UA says AppleWebKit): the UA (Safari, and every iOS / iPadOS browser,
  all WebKit) — Chrome, Edge, Opera and Firefox UAs are never WebKit — else feature signals (no multi-memory + an
  `apple` adapter vendor outside Chrome / Firefox). The budget is `SAFARI_BUDGET_GB` = **6 GB** (the low end, 8 GB, minus
  headroom for the page, JS heap and the browser's own share: Safari doesn't tell the page its RAM size) or the value measured by the memory probe (below,
  `localStorage['llmwasm.safariBudgetGB']`).
- **Mac RAM setting** (P-amd-2): Settings → Engine → **Mac memory (RAM)** (shown in WebKit only; `localStorage
  ['llmwasm.safariRamGB']`). Above 16 GB of RAM the budget becomes **12 GB** (WebKit's 16 GB limit minus 4 GB of headroom:
  the probe overshot to 17–23 GB before the periodic check killed the tab), else it stays 6 GB; a probe-measured budget
  still wins. The texts say where the value comes from (*"… over the ~12.88 GB Safari budget (Mac RAM 128 GB: set by
  you)"*, the setting's hint, the Auto GPU budget).
- **Picker** (`web/models.js` `fitState` / `tabFit`): a model whose footprint (Qwen4: the smaller of its GPU (24.7 GB) and
  CPU footprints; dense models: the wasm plan / ≈ the GPU buffers) is over the budget shows **"Doesn't fit in Safari"**:
  "Doesn't fit in Safari (per-tab memory limit ~8–16 GB depending on RAM) — use Chrome or Firefox. Needs ~X GB in this tab, over the ~6.44 GB
  Safari budget."; above 75 % of the budget **Tight fit** ("Close to Safari's per-tab memory limit … Safari may close
  the tab"). Its button is **Try anyway** → a second press ("Download / Load anyway — may crash this tab") loads it.
- **Dense models over 4 GB without multi-memory** (Safari): with WebGPU they're GPU-only. `checkCompat` accepts them
  (`gpuOnly`) and `fitState` checks their weights + 256 MiB (the engine's own measure) against the tab budget, so they
  get **Tight fit** ("Runs on the GPU only (WebGPU, ~X GB): one WebAssembly memory holds at most 4 GB and this browser
  lacks multi-memory, so the CPU engine can't load it.") or **Doesn't fit in Safari** (Try anyway) instead of "Not
  supported". With the default 6 GB budget, Qwen3.5-4B Q8_0 is a tight fit and Qwen3-14B Q6_K doesn't fit; with Mac RAM
  above 16 GB (12 GB budget) the 14B is a tight fit. Without WebGPU they stay "Not supported" (the CPU engine needs
  multi-memory for them).
- **Engine** (`createEngine({ tabMemory })`, default `'auto'`): before allocating anything the tensor bytes (minus
  Qwen4's n-gram table, which stays in the file) + 256 MiB are compared with the budget and the load throws
  `code: 'tab-memory'`; `tabMemory: false` skips the check (the picker's override, the error screen's **Load anyway (may
  crash this tab)**), a number sets the budget (any browser).
- **Auto GPU budget**: Settings → GPU memory budget **Auto** is capped at the Safari budget ("Auto (6 GB, Safari per-tab
  memory limit)") instead of "shared with RAM", so an unknown MoE model would be planned with expert offload under it
  rather than allocate everything (`estimateGpuMemory(info, { tab })`, source `'tab-limit'`).
- **Memory probe** (`web/safari-memory-probe.html`, in the bench kit): allocates GPU buffers (`mappedAtCreation`, every
  page written, out-of-memory error scope), wasm memory (grown and touched, new 4 GiB memories as needed) or both
  alternately, in 128–512 MB steps with a counter; it writes the step it is about to try to `localStorage` before each
  step (and POSTs it to the kit server), so after Safari kills the tab a reload shows the maximum reached per mode and
  **Use as the Safari budget** stores 75 % of the smallest maximum. Checked in Chrome here (GPU, wasm past 4 GiB in a
  second memory, mixed; a simulated kill). The Safari numbers are on the Mac to-do list (`bench/RUNS.md`).

Chrome and Firefox are unaffected (no tab limit: Qwen4's fit states as before; `test/ui-models.test.js`, `test/ui.test.js`).


## Build / test / bench

Portable Node lives in `tools/node` (prefix PowerShell commands with
`$env:PATH="$PWD\tools\node;$env:PATH";`).

```
npm run build        # src/wat/*.wat -> dist/*.wasm + .wasm.br (wabt CLI, 101 modules: arch x quant set x SIMD tier x threads, vision, wmem)
npm test             # build + node:test (kernels, threads, races, forward pass, engine, browser smoke; WebGPU in the
                     #   installed Chrome - test/webgpu.test.js skips without Chrome or a hardware adapter; LLM_WASM_GPU_CHANNEL=msedge)
npm run bench        # M1 matvec bench, headless Chromium via Playwright -> results/bench-chromium.json
npm run bench:node   # same bench in Node (worker_threads) -> results/bench-node.json
npm run bench:e2e    # end-to-end generation bench (Chromium + Node) -> results/bench-e2e.json
npm run bench:compare    # M3: llm.wasm vs wllama vs native llama.cpp (vs llm.asm) -> results/compare-<date>.json|md
                         #   --engines llmwasm,llmwasm-webgpu,wllama,llamacpp,llamacpp-vulkan (WebGPU: installed Chrome;
                         #   Vulkan: tools/llama.cpp-b13041-vulkan, e.g. node scripts/native-bench.mjs --backend vulkan --quick)
npm run bench:lifecycle  # M3: storage / load / OPFS / TTFT / memory / unload per model file -> results/lifecycle-<date>.json|md
npm run bench:regimes    # M3: in-cache kernels, prefill sweep, decode at depth, batched decode -> results/regimes-<date>.json|md
npm run report:charts    # docs/img/*.svg from the newest results JSON (docs/benchmark-report-v1.md)
npm run pack:bench       # benchmark kit zip for other machines (see 'Benchmarking on other machines')
npm run size         # wasm, minimal runtime JS and chat page sizes (raw / gzip / brotli) vs budgets
npm run bench:quant  # quantization comparison: speed, memory, perplexity (+ llama-perplexity check), tool eval -> results/quant-<date>.json|md
npm run bench:quants-kernels  # 1-thread kernel bench per weight kind (Chromium, web/bench-quants.html)
npm run bench:vision # Qwen3.5 image encode / TTFT: wasm + WebGPU (installed Chrome) vs llama-mtmd-cli CPU / Vulkan -> results/compare-vision.json|md
node scripts/vision-oracle.mjs  # regenerate test/fixtures/vision-oracle.json with libmtmd (WSL, scripts/oracle/build-oracle.sh)
npm run serve        # http://localhost:8080/web/bench.html, /web/bench-e2e.html, /web/smoke.html
```

`bench:e2e` options (for apples-to-apples runs against wllama / llama.cpp / llm.asm on the same
GGUF): `--target chromium|node|both`, `--threads 1,2,4,8`, `--gen 128`, `--reps 3`,
`--prompt "..."` or `--prompt-file f` (default: a fixed 128-token paragraph, raw, no template),
`--chat` (apply the chat template), `--ctx`, `--chunk`, `--prefill-chunk`, `--build llm-prof`
(adds a per-phase profile), `--json out.json`. It prints prefill tok/s, TTFT, decode tok/s and
ms/token per thread count, checks that the greedy output is identical for every thread count, and
prints the greedy token ids and text (EOS is ignored so exactly `--gen` tokens are generated).

## Architecture

**Weights: "Q8_0x8"** (v2; v1 used "Q8_0x4": 4-row groups, f32 scales). GGUF Q8_0 blocks
(f16 scale + 32 int8, 34 B, unaligned) are repacked at load time (`src/js/q8.js`, `repack_q8_0` in
the WAT): int8 `q` (16-byte aligned, clamped to [-127,127]) and **f16** scales `s` (the exact GGUF
values; negative scales are normalized by negating scale and weights), with rows padded to a
multiple of 8 and **interleaved in groups of 8 rows**; inside a group's 256-byte block of 32
columns the bytes are 4-byte column quads of 4 rows
(`W[8g+4h+r][32b+4k+j]` at `g*8*cols + b*256 + h*128 + k*16 + r*4 + j`). An 8-row group is one
sequential stream, and one `v128` holds 4 rows × 4 columns, so `relaxed_dot(w, splat(x quad))`
yields 4 row sums directly (no horizontal reductions). With plain row-major rows the kernel reads
several 1 KB streams at once and only reached 23 GB/s from DRAM on one core instead of 38–48 GB/s.
f16 scales cut the bytes per token by 5.5 %.

**Activations** are quantized once per matvec (`quantize_q8`, SIMD): per 32-block `d = amax/127`,
`xq = nearest(x/d)` — bit-exact with the JS reference; the relaxed builds also store `|xq|` and the
sign masks so the kernels load 4-byte splats, and every build stores per-block sums of `xq` (for the
offsets / mins of the 4-bit kinds). `y[r] = Σ_b s(r,b)·xs[b]·dot_i32(q(r,b), xq_b)`.

**Kernels** (8 rows = one group per pass sharing the x loads; per 32-column block each row's i32
dot is converted to f32 once and accumulated with `ws·xs`; the unrolled kernel region is generated
by `scripts/gen-kernels.mjs`). Prefill uses an **8 rows × 4 tokens** register-blocked kernel (each
weight `v128` serves 4 tokens) with the same per-(row, token) arithmetic as decode:

| variant | int8 dot | where |
|---|---|---|
| `relaxed` (default) | `i32x4.relaxed_dot_i8x16_i7x16_add_s(sign(x)·w, \|x\|)` — the llama.cpp / `vpmaddubsw` sign trick; `sign(x)·w = (w^m)-m`, `\|x\|`, `m` hoisted per block | any engine with relaxed SIMD |
| `relaxed_signed` | `relaxed_dot(w, x)` directly | only where relaxed dot is signed×signed (ARM SDOT) |
| `simd` | widen i8→i16 (`extend_low/high`), `i32x4.dot_i16x8_s` | SIMD128 without relaxed |
| `scalar` | i32 multiply-add | reference / no-SIMD |

*x86 vs ARM.* `relaxed_dot_i8x16_i7x16` is only deterministic when every lane of operand b is in
[0,127]. V8 on x86 lowers it to `pmaddubsw` (b unsigned, i16 saturation) or `vpdpbusd`
(AVX-VNNI); ARM uses `sdot` (both signed). The sign trick keeps b = |x| ∈ [0,127], so it is
exact everywhere. `features.js` probes the semantics at load time with lanes whose high bit is
set → `'signed'` / `'unsigned-b'` / `'other'`; `relaxed_signed` is enabled only if the probe says
`'signed'`, it matches the scalar kernel bit-for-bit on a random matrix, **and** it wins a
micro-bench. On this x86 machine: probe = `unsigned-b` → rejected (and a test proves it is wrong here).

**Builds.** `scripts/build.mjs` preprocesses `;;#if simd|relaxed|shared|prof|q8|q40|q4k|q6k` and
emits one module per SIMD tier (relaxed / simd / scalar) × threads (shared / `-st`) × quant set:
`llm-qwen3-q8`, `llm-qwen3-q4km` (Q4_K + Q6_K), `llm-qwen3-q40` (Q4_0 + Q4_1 + Q6_K),
`llm-qwen3-q6k`, and `llm` (every type: the fallback for unusual files), 31 modules incl.
`llm-prof.wasm` (per-phase timers) — sizes in [Low-bit weights](#low-bit-weights). The
engine reads the GGUF header first and loads the smallest set that covers the file's tensor types
(`wasmBuildName(features, { set: quantSetFor(headerKinds(header)) })`); `createRuntime` falls back
per-model → all-quants → the next tier if a module is missing or fails to compile. Every module is
also written as `.wasm.br`, which `scripts/serve.mjs` sends with `Content-Encoding: br`. The `-st`
twins (non-shared memory) are for pages that are not `crossOriginIsolated` — they run
single-threaded on the main thread with the same entry points (barrier = no-op) and contain **no
atomic opcodes** (Firefox rejects any atomic op on such pages; the build fails if one slips in).
Missing kernels are `unreachable` stubs (the kernel table keeps its indices).

**Threads (llm.asm SMP style).** JS owns one (shared) `WebAssembly.Memory` and a bump
allocator (`alloc.js`); `pool.js` spawns N module Workers (or Node `worker_threads`) that
instantiate the same compiled module on the same memory. Every worker calls the same WAT entry
with its `tid`; they synchronise only through a 2048-byte control block in shared memory, the
main thread never blocks.
- *Barrier*: generation counter. Arrive with `i32.atomic.rmw.add`; the last arriver resets the
  count and the work counter, bumps the generation and `memory.atomic.notify`s only if someone
  sleeps. Others spin on `i32.atomic.load` for `ctl+256` iterations (default 4M ≈ 1–2 ms),
  then `memory.atomic.wait32`. Measured cost in Chromium: 0.1 µs (2t) … 1.5 µs (16t). A short
  spin (100k) made 8–16 threads fall asleep and pay ~50 µs wake-ups per matvec.
- *Row split*: `chunk == 0` (decode default, v2) → static ranges of 8-row groups + **work
  stealing**: each thread walks its own range front to back in chunks taken from a private atomic
  counter (`ctl+512+64*tid`) and then takes the remaining chunks of the other threads, so slow
  cores / SMT siblings shed their tail while streams stay sequential; `chunk < 0` → plain static
  split; `chunk > 0` → dynamic: each thread loops `start = atomic.rmw.add(ctl+128, chunk)` until
  `start >= rows` (used for prefill tiles). The barrier's last arriver resets the counters, so
  back-to-back phases are race-free.
- Rows are always computed by the same code in the same order → results are **bit-identical for
  any thread count and split mode** (tested, plus a 2000-iteration race stress test).
- *Auto-tune*: `pool.autotune(measure)` tries 1,2,4,6,…,hardwareConcurrency and keeps the fastest.

## Forward pass (M2)

`forward(desc, token, pos, tid, nt, ctl, chunk)` and `forward_batch(desc, n, pos0, tid, nt, ctl,
chunk, want_logits)` are WAT exports that **every worker calls at the same time**; JS posts one
message per worker per call and the workers do the whole step, synchronising only through
barriers. All model state is described by a 256-byte descriptor in linear memory written by
`model.js` (dims, eps, kernel variant, pointers to per-layer records, buffers, KV cache, RoPE
table; layout documented at the top of the forward section of `llm.wat`). Each weight matrix is a
list of 16-byte `{kind, q, s, end row}` segment records (fused q/k/v or gate/up whose parts have
different quant types get one segment per type) and the matvec/matmul dispatch goes through
`table[kind*8 + variant]` (kinds: 0 Q8_0x8, 1 Q4_0x8, 2 Q4_1x8, 3 Q4_Kx8, 4 Q6_Kx8).

Decode step (one token), per layer:

| phase | who | barrier after |
|---|---|---|
| RMSNorm(x) → quantize | every thread, redundantly, on its private copy of the residual stream | – |
| per kv group (v2, `$qkv_attn`): its q rows (2 heads), k and v rows of the fused `[Wq;Wk;Wv]` (4096×1024) with the matvec kernel, then QK-norm, NeoX RoPE (precomputed cos/sin table), K/V → bf16 cache, and both q heads of the GQA pair attend in one pass over K and V (numerically stable softmax, SIMD exp, FMA) — no barrier between projection and attention | kv groups taken from a shared counter | 1 |
| quantize(att) → o-proj matvec | redundant / rows | 2 |
| x += o; RMSNorm → quantize → `[Wgate;Wup]` matvec (6144×1024, fused) | redundant / rows | 3 |
| SwiGLU (SIMD silu) → quantize → down matvec | redundant / rows | 4 |
| x += down | redundant | – |

then final RMSNorm → tied lm_head (151936×1024 Q8_0 token embedding) → logits in shared
memory (+1 barrier). 4 barriers per layer, 113 per token (v1: 5 per layer, 141). The residual stream is replicated per
thread: residual adds, norms, activation quantization and SwiGLU are a few µs, cheaper than the
barrier they replace, and bit-identical in every thread (same code, same inputs).

**Batched prefill** (`forward_batch`, up to `batch` = 128 tokens per call): token-parallel phases
(embedding, residual + norm + quantize, QK-norm/RoPE/KV write, SwiGLU) use a static token split
that is the same in every phase, so each residual row has one owner; matmuls cut the weight rows
into L1-sized tiles (~16 KB) and apply each tile to all n activations before moving on, so
weights are streamed from DRAM once per batch instead of once per token (prefill becomes
compute-bound); the 8 rows × 4 tokens kernel reuses each weight register for 4 tokens. Attention is
**query-tiled** (v2, ``): a work unit is (tile of up to 4 consecutive tokens, kv group),
i.e. 8 query slots (4 tokens × 2 q heads); one pass over K computes the 8 scores of each key row and
V is read once per 2 tokens, so K/V are streamed once per tile instead of once per token (tiles
whose causal range is < 64 positions keep the per-token path). Units are dynamically scheduled,
largest causal ranges first. Only the last token goes through lm_head. 9 barriers per layer.

**Determinism.** Every value is computed by exactly one code path in a fixed order, so the logits
are **bit-identical for any thread count, static or dynamic split, and batched vs token-by-token
prefill** (all tested). Node and Chromium give identical greedy outputs.

**Accuracy** vs the pure-JS f32 reference (`test/fixtures/reference-logits.json`, 10 positions of
"The capital of France is Paris. The capital of France"): argmax identical at every position,
top-5 logits within **0.16** at positions 1–9. Position 0 is off by ~2.7 logits: the
attention-sink token has one layer-27 FFN input of ~514 against a median of 0.04, and Q8_0
activation quantization (what llama.cpp does for Q8_0 weights too) zeroes the rest of that
32-block. It only affects position 0's own logits (last layer), which are never sampled.

**Threads.** Decode is DRAM-bound: 2–4 threads saturate the ~60 GB/s wasm read ceiling and more
only add barrier cost (SMT siblings, Zen 5c cores), so decode uses static row ranges (+ work
stealing for the tail). Prefill is
compute-bound and scales to 8–12 threads with dynamic L1-tile scheduling (`prefillChunk`, default
on), which evens out the fast/slow cores. With `threads: 'auto'` the engine spawns
`hardwareConcurrency` workers and picks the decode / prefill counts with a ~0.5–1 s autotune (after a
16-token JIT warm-up); the result is stored in `localStorage` (keyed by CPU count, pool size,
build and model shape) and reused by later loads, which then skip warm-up and tuning.

**Loading** (`model.js`). The GGUF header is parsed from the first 8 MB; the memory plan is
computed from the metadata and the shared memory is created **once** at its final size. The tensor
pieces (8-row-group chunks of Q8_0 tensors, f32 vectors) are sorted by file offset and coalesced
into slabs of up to 32 MB (16 MB when the KV cache is small); **4 slabs are read concurrently**
(`Blob.slice().arrayBuffer()` in browsers, `fs` reads in Node) into staging slots in the KV cache
region — unused at that point — and repacked to Q8_0x8 by the workers (`repack_q8_0`: f16 scales
kept, -128 → -127) as they land (v1: one 16 MB chunk at a time; in Chromium, reading 610 MiB of
Blob that way took ~1.0–1.3 s, 4 × 32 MB in flight ~0.3 s). q/k/v and gate/up are written into
their fused matrices. The 610 MiB file is never held in a JS ArrayBuffer. `fetchModel`
(`model-cache.js`) downloads into OPFS (resumable) and returns the OPFS `File` on later loads.
Load time in Chromium (v2, warm OS cache): ~0.5 s from a `File` with fixed threads, ~0.6 s reload
from OPFS (smoke test, 4 threads), ~1.5 s with `threads: 'auto'` when the tuning is not cached yet
(~0.5 s when it is).

### Memory map (Qwen3-0.6B, one shared `WebAssembly.Memory`)

| region | size |
|---|---|
| descriptor, layer records, profile timers | < 4 KB |
| token embedding / lm_head (Q8_0x8: int8 + f16 scales) | 155.6 + 9.7 MB |
| 28 layers × (qkv 4096×1024, o 1024×2048, gate\|up 6144×1024, down 1024×3072, 4 norms) | 28 × 15.9 MiB |
| **weights total** | **604.2 MiB** (v1 with f32 scales: 639.7 MiB) |
| RoPE table ctx × 128 f32 | 2 MB @4096 |
| decode buffers (qkv, att, proj, gate\|up, logits 151936 f32) | 0.7 MB |
| per-thread regions (residual, norm, quantized activations, 8 score rows for the attention tiles) | ~26 KB + 32 B × ctx per thread (~155 KB @4096) |
| prefill buffers (128 tokens) | ~7 MB |
| **KV cache** `[layer][kv_head][pos][head_dim]` **bf16** (also the load staging area) | 112 KiB × ctx = **448 MiB @4096** |
| **total** (16 threads) | 726 MiB @1024, 839 MiB @2048, **1.04 GiB @4096 (default)**, 1.48 GiB @8192 |

The KV cache is bf16 (f32 → bf16 round-to-nearest-even on write, bf16 → f32 is a single byte
shuffle on read): half the memory and attention bandwidth of f32 at the same test accuracy.
Models over 4 GiB keep this map in memory 0 and put the remaining weight matrices in extra memories
(see [Multi-memory](#multi-memory-models--4-gib)).

## Optimizations (v2)

Five optimizations on top of the M3 baseline (engine ce900c3 → 2070ffa). Full before/after report:
**[docs/benchmark-report-v2.md](benchmark-report-v2.md)**. Each gain below is an **interleaved
A/B on the same day** against the previous commit (Chromium, same machine, medians; details in the
commit messages) — the most reliable attribution, because absolute numbers drift ±5–10 % between
sessions on this laptop.

| commit | optimization | what it does | measured gain (A/B vs previous commit) | cost (`dist/llm.wasm`) |
|---|---|---|---|---|
| 4f67552 | **Q8_0x8 weight layout + 8×4 prefill kernel** | 8-row groups in one stream, 4-byte column quads so `relaxed_dot` yields 4 row sums directly, f16 scales (−5.5 % bytes/token); prefill kernel 8 rows × 4 tokens per weight load | prefill (128 tokens) **+41 % / +34 % / +48 %** at 1/4/8 threads; decode +2 % / +6 % / +6 %; in-cache int8 GEMM 47 → 72 GMAC/s (1 thread), 178 → 272 (8 threads) | +6,221 B (fully unrolled kernels; rolled: −1.1…−3.9 KB but 55–67 instead of 72 GMAC/s) |
| 626fab0 | **work-stealing decode split** | static 8-row-group ranges walked in chunks from per-thread atomic counters; finished threads steal the others' tails | decode +1.7 % / +2.1 % / +0.5 % at 2/4/8 threads; barrier wait 1.74 → 0.83 ms/token (4 threads) | +286 B |
| f39671c | **load path + cached thread tuning** | tensor pieces coalesced into ~32 MB slabs, 4 Blob reads in flight; `threads: 'auto'` caches the tuned counts in `localStorage`; tighter top-k scan | load (4 threads fixed, in-memory Blob) 878 → 425 ms (**−52 %**); `auto` 1248 → ~530 ms with cached tuning; OPFS reload (smoke test) 586 ms (M2: 1151). Sampler: faster in Node, within noise in Chromium — **no gain claimed** | 0 B (JS only) |
| 6347d26 | **query-tiled batched attention** | prefill attention per (tile of 4 tokens × 2 q heads, kv group): K/V streamed once per tile instead of once per token; FMA in attention | prefill at 8 threads: 32 tokens −1 % (noise), 128 **+3–5 %**, 512 **+12–13 %**, 2048 **+26–32 %**; decode at depth 2048 0…+3 % | +4,474 B (unrolled 8-query score loop) |
| 2070ffa | **fused decode q/k/v + attention** | one phase per kv group (projection rows + attention), 4 instead of 5 barriers per layer | decode within run-to-run noise (+0…2 % at 3–4 threads, never measurably worse) — **no gain claimed**; kept for the simpler phase structure | +86 B |

All five keep the logits bit-identical across thread counts and between batched prefill and
token-by-token decode (tested). Greedy output is unchanged (identical 64 tokens vs all engines).

## Results (v2): comparison

Full reports with methodology, charts and analysis: **[docs/benchmark-report-v2.md](benchmark-report-v2.md)**
(after the optimization pass) and [docs/benchmark-report-v1.md](benchmark-report-v1.md) (M3
baseline, all v1 tables). Raw data: `results/compare-2026-12-07-v2.json|md`,
`results/regimes-2026-12-07-v2.json|md` (v2); `results/compare-2026-12-07.*`,
`results/lifecycle-2026-12-07.*`, `results/regimes-2026-12-07.*` (v1).

**Setup.** AMD Ryzen AI 7 PRO 350 laptop (4 Zen 5 + 4 Zen 5c, 16 threads, 2 × DDR5-5600 = 89.6 GB/s
theoretical, 64 GB), Windows 11 Enterprise 10.0.26300, on AC; 2026-12-07. Same file for every engine:
`Qwen3-0.6B-Q8_0.gguf` (llm.asm reads a bit-exact .asmbin conversion of it). Engines:
- **llm.wasm** (this repo; v2 = engine commit 2070ffa) and **wllama 4.0.0** (llama.cpp b12637
  compiled to wasm, multi-thread build) in Chromium 159.0.8154.33 (Playwright, new headless), one
  fresh browser per measurement;
- **llama.cpp** b13041 native (Windows, Clang 22.1.8, `ggml-cpu-zen4.dll`: AVX-512 VNNI);
- **llm.asm** 4329d9d (`FAST_Q8=1`, AVX2) and the same **llama.cpp** b13041 Linux release, both in
  WSL2 (Ubuntu 26.04, Hyper-V VM) — the WSL2 llama.cpp shows the VM costs nothing measurable in decode.

**Method** (`scripts/compare.mjs`, adapters in `scripts/lib/engines/`): `bench/prompts/prompt-128.txt`
(exactly 128 tokens with every engine's tokenizer, raw text, no BOS), 128 greedy tokens, EOS ignored,
ctx 4096; threads 1/4/8 and each engine's default ("auto"); 5 runs per config, interleaved (engine
order rotated per run, system CPU < 10 % before each measurement); median (min–max). TTFT for the
browser engines = `generate()` with the untokenized prompt → first token in page JS; for the native
engines their prompt-eval time. llama.cpp throughput is `llama-bench -p 128 -n 128 -r 3`. Peak memory
= the Chromium renderer process (browser), the process (native; mmapped weights count).

v2 run (`results/compare-2026-12-07-v2.md`, all five engines measured in the same session):

| engine | decode tok/s 1t / 4t / 8t / auto | prefill tok/s 1t / 4t / 8t / auto | TTFT ms 4t / auto | load ms | peak MiB |
|---|---|---|---:|---:|---:|
| **llm.wasm v2** | 52.0 / **64.4** / 62.3 / 62.8 | 126 / 329 / 538 / **632** | 389 / **203** | 490–520 (fixed threads), 1490 (auto, incl. tuning) | 1562–1614 |
| wllama 4.0.0 | 23.9 / 40.7 / 45.1 / 45.3 | 50 / 111 / 187 / 186 | 1179 / 713 | 2270–2350 | 1356–1485 |
| llama.cpp (Windows) | 59.3 / 68.4 / 65.5 / 65.2 | 159 / 575 / 590 / 620 | 230 / 203 | 240–340 | 1142 (887 private) |
| llama.cpp (WSL2) | 59.2 / 66.6 / 64.0 / 63.7 | 177 / 568 / 649 / 646 | – | – | – |
| llm.asm (WSL2) | 64.5 / **70.4** / 64.0 / 53.7 | 244 / 626 / **725** / 412 | 204 / 310 | 11–13 | 664 |

v1 → v2 for llm.wasm (v1 = the M3 report run; each ratio uses native llama.cpp on Windows measured
**in the same session**, which removes most of the day-to-day drift):

| | 1 thread | 4 threads | 8 threads | auto |
|---|---:|---:|---:|---:|
| decode tok/s, v1 → v2 | 49.3 → 52.0 | 57.5 → 64.4 | 55.6 → 62.3 | 59.0 → 62.8 |
| decode, × native llama.cpp | 0.90× → 0.88× | 0.90× → **0.94×** | 0.95× → 0.95× | 0.97× → 0.96× |
| prefill tok/s, v1 → v2 | 102 → 126 | 316 → 329 | 378 → 538 | 432 → 632 |
| prefill, × native llama.cpp | 0.65× → 0.79× | 0.58× → 0.57× | 0.66× → **0.91×** | 0.75× → **1.02×** |
| TTFT ms (128 tokens), v1 → v2 | 1254 → 1019 | 406 → 389 | 339 → 238 | 296 → 203 |
| load ms (from `File`), v1 → v2 | 1390 → 522 | 1410 → 488 | 1394 → 497 | 2990 → 1494 |

**Day-to-day drift.** The native engines also moved between the v1 and v2 sessions (llama.cpp decode
+7…+12 %, llm.asm +4…+8 %, wllama decode −2…−20 % and prefill −21…−40 %), so the absolute v1 → v2
decode gain (+5…+12 %) is mostly machine state. A re-measurement of the *v1* llm.wasm code earlier
on the v2 day (`results/compare-2026-12-07-v1b-llmwasm-only.md`, 3 runs) even decoded faster at
4/8/auto threads (68.9–69.3 tok/s) than v2 did in the full run: decode differences below ~10 %
between sessions are not significant here. What holds up across sessions: prefill (v1b → v2:
+32…+71 %) and load time (−45…−66 %). The per-commit A/B gains above are the reliable attribution;
for decode they add up to roughly +8 % at 4 threads.

**Greedy output: identical for all five engines over the 64 compared tokens** (exact ids for
llm.wasm vs llm.asm, re-tokenized text for wllama / llama.cpp), and stable across runs and thread counts.

**Interpretation.**
- *Decode is DRAM-bound for everyone*: ~633 MB of weights per token for llm.wasm v2 (f16 scales),
  ~670 MB for v1; native engines peak at 66–70 tok/s in this session, llm.wasm at 64.4 (0.94× llama.cpp,
  0.91× llm.asm at 4 threads). More than 4 threads does not help any engine.
- *Prefill is compute-bound and follows SIMD width*: per core llm.asm (256-bit AVX2) ~107 GMAC/s,
  llama.cpp ~70, llm.wasm v2 ~55 (v1 ~45; 128-bit wasm SIMD + the x86 sign trick); the in-cache
  GEMM micro-bench gives 69–70 GMAC/s on one core. With 8+ threads llm.wasm now reaches 0.91–1.02×
  native llama.cpp and 0.74× llm.asm (v1: 0.48×).
- *TTFT* follows prefill (llm.wasm 203 ms with auto threads = llama.cpp's 203 ms).
- *Load*: 0.5 s from a `File` with fixed threads (v1: 1.4 s); with `threads: 'auto'` the first load
  still tunes (1.5 s), later loads reuse the cached tuning. Native engines mmap (0.01–0.3 s).

### Regimes that are not bandwidth-bound

`npm run bench:regimes -- --runs 3` (8 threads everywhere, same token ids; details and the kernel
micro-benchmarks in the report). v2 session: llm.wasm and native llama.cpp (Windows) only — wllama,
llm.asm and llama.cpp-WSL2 regime numbers are in the v1 report.

| engine | prefill tok/s at 32 / 128 / 512 / 2048 tokens | decode tok/s at depth 2K / 8K / 16K |
|---|---|---|
| **llm.wasm v2** | 427 / 435 / 397 / 282 | **46.3** / **24.3** / **13.3** |
| llama.cpp (Windows), same session | **549** / **640** / **528** / **442** | 42.3 / 19.7 / 9.1 |
| llm.wasm v2 ÷ llama.cpp | 0.78 / 0.68 / 0.75 / 0.64 (v1: 0.60 / 0.55 / 0.55 / 0.44) | 1.09 / 1.23 / 1.46 (v1: 0.96 / 1.18 / 1.50) |
| llm.wasm v1 (M3 report) | 324 / 329 / 285 / 186 | 40.8 / 22.2 / 12.7 |

- *In-cache kernels* (weights in L1–L3, compute-bound): llm.wasm int8 GEMM (gate 3072×1024 × 128
  tokens) 69 GMAC/s on one core (v1 47), 258 GMAC/s on 8 threads (v1 178); llama.cpp's AVX-512 GEMM
  (`test-backend-ops`, n = 512) 293 GMAC/s.
- *Long context*: llm.wasm decodes faster than native llama.cpp from 2K tokens of context on (1.46×
  at 16K); query-tiled prefill attention cut the falloff with prompt length (128 → 2048 tokens:
  −35 %, v1 −43 %; llama.cpp −31 %).
- Caveat: the v1 regimes run measured the kernel micro-benchmark first in the same page, which was
  later found (scratch runs during the optimization work, not in `results/`) to depress the
  following prefill numbers by ~20–25 %; v2 runs it last. Part of the v1
  → v2 prefill-sweep gain is therefore methodological; the 6347d26 A/B above is the clean number.
- *Batched decode* (llama.cpp only; the others decode one sequence): 58.5 tok/s for 1 sequence →
  260 tok/s aggregate for 16 (v1 run) — sharing each weight read across sequences turns decode
  compute-bound. llm.wasm does not support it yet.

### Size (vs llm.asm)

llm.asm is the size baseline as well as the speed baseline. `npm run size` (`scripts/size.mjs`,
budgets in `scripts/size-budget.json`, enforced by `test/size.test.js`; KB = 1024 B; v2 = 2070ffa,
`results/size-2026-12-07-v2.json`; v1 = `results/size-2026-12-07.json`, measured at d26b6a6; wasm and runtime JS are byte-identical at ce900c3):

| artifact | v1 raw | **v2 raw** | v2 gzip | v2 brotli | contents |
|---|---:|---:|---:|---:|---|
| (a) wasm `dist/llm.wasm` (relaxed SIMD + threads) | 11.2 KB | **22.0 KB** | 6.6 KB | 5.6 KB | all kernels + the whole forward pass (decode + batched prefill), repack, barriers |
| (b) runtime JS (esbuild, minified) | 38.4 KB | 40.4 KB | 16.4 KB | 14.9 KB | engine, GGUF parser, BPE tokenizer, chat template, sampler, loader, worker pool + worker |
| (a) + (b): everything to load a GGUF and generate | 49.6 KB | **62.4 KB** | 23.0 KB | **20.5 KB** | (v1: 19.8 KB gzip, 18.0 KB brotli) |
| (c) full chat demo page | 219.7 KB | 232.5 KB | 87.1 KB | 77.6 KB | + UI, markdown, model picker, OPFS cache, tools / MCP |
| wasm variants (v2) | | | | | `llm-scalar-st` 6.5 KB, `llm-simd` 15.8 KB, `llm-st` 21.8 KB raw |
| **llm.asm** `build/asm-llm` (4329d9d, `FAST_Q8=1`, measured) | **45.9 KB** (47,048 B) | | 22.0 KB | | static ELF, no libc: forward pass + kernels, BPE tokenizer (+ regex pre-tokenizer), Qwen3 chat template, greedy + top-p sampling, clone/futex thread pool, chat loop. (The "~14.7 KB" quoted in articles is an older build; its README says 33,248 B.) |
| wllama 4.0.0 | 10,701 KB | | 3,115 KB | | `wllama.wasm` (worker JS embedded) + `index.min.js` |
| llama.cpp b13041 (CPU, Windows) | 16,478 KB | | 6,021 KB | | `llama-completion` + the DLLs it loads incl. `ggml-cpu-zen4.dll`; the whole prebuilt folder is 64.2 MiB |

The v2 wasm doubled (+11,067 B: unrolled 8-row / 8×4 kernels +6.2 KB, tiled attention +4.5 KB);
the complete runtime is now 36 % larger than llm.asm's binary raw (62.4 vs 45.9 KB) but about the
same gzipped (23.0 vs 22.0 KB). Budgets were raised in 4f67552 and 6347d26 with the measured
speed/size trade-off (rolled kernels are smaller but slower).

**Step 2 (4-bit weights)** replaced the single `llm.wasm` by per-model modules
(`results/size-2026-12-07-v3.json`, per-variant table in [Low-bit weights](#low-bit-weights)):
a Q8_0 page loads `llm-qwen3-q8.wasm`, 22.7 KB raw / 5.9 KB brotli (+0.7 KB vs v2: segment
records, activation sums, the bigger kernel table); a Q4_K_M page `llm-qwen3-q4km.wasm`, 31.5 KB /
7.0 KB. The runtime JS grew to 44.2 KB raw / 16.4 KB brotli (quant kinds, module choice, file-type
names), so everything to load a GGUF and generate is 67–79 KB raw, **21.5–23.5 KB brotli**. The
budgets (`scripts/size-budget.json`, with the justification) are per largest per-model module
(38,912 B), `llm.wasm` with every type (57,856 B), runtime JS (18,432 B brotli) and their total
(26,368 B brotli).

**Step 3 (WebGPU)**: the runtime JS (b) grew by 0.1 KB (backend choice, the shared generation loop:
17.1 KB brotli); the WebGPU backend is a separate, lazily imported module — (d) in `npm run size`:
`src/js/webgpu.js` + `webgpu-kernels.js` + the self-test's reference dequantization, **58.0 KB raw /
19.6 KB gzip / 17.7 KB brotli** (budget 19,968 B brotli). A GPU page loads (b) + (d) ≈ 35 KB brotli and
no wasm; the WGSL (~5–15 KB per pipeline) is generated at load for the weight kinds of the file.


## Model lifecycle

For the router use case (a tiny always-on model that loads a bigger one on demand): what each model
costs on disk, in OPFS, in RAM, and how long it takes to become usable.
`npm run bench:lifecycle -- --models a.gguf,b.gguf --ctx 4096,512 --runs 3` measures per model file ×
ctx × engine (threads `auto`): storage (OPFS bytes, `navigator.storage.estimate()` delta, profile
folder bytes); load from a local `File` (fresh browser, network excluded) with llm.wasm's per-phase
breakdown; first visit through the URL loader (localhost download → OPFS → ready); load from OPFS
after a browser restart (persistent profile); TTFT right after load
(`"Question: What is the capital of France?\nAnswer:"`); memory (renderer peak, steady RSS after load
+ first generation + GC, JS heap, wasm memory split); unload (`dispose()` / `exit()`) + GC → RSS,
then reload from OPFS in the same page. Native engines: one process with a 1-token generation.
A cold OS cache is **not** measured: evicting the Windows standby list needs admin rights, so every
load here hits the page cache. Results (`results/lifecycle-2026-12-07.json`, 3 runs, Qwen3-0.6B):

> **v1 numbers.** This table was measured with the v1 engine (a9d1547) and the lifecycle benchmark
> was **not re-run for v2**. The v2 load path (f39671c: 4 concurrent ~32 MB slab reads, cached
> thread tuning) changes the llm.wasm rows: in the v2 comparison run, load from a `File` took
> 488–522 ms with fixed threads (v1: 1390–1410 ms) and 1494 ms with `threads: 'auto'` on a fresh
> profile, i.e. including tuning (v1: 2990 ms); the f39671c A/B measured `auto` with cached tuning
> at ~530 ms (from 1248 ms) and the smoke test reloads from OPFS in 586 ms (4 threads; M2: 1151 ms).
> The v2 renderer peak in the comparison run is 1562–1614 MiB, ~55 MiB above v1's although the wasm
> memory is 36 MiB smaller (f16 scales) — probably the 4 × 32 MB read buffers in flight; not profiled.

| engine | ctx | OPFS | load from File | first visit | from OPFS after restart | reload same page | TTFT | peak RSS | steady RSS | after unload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4096 | 610 MiB | 2603 ms | 4552 ms | 2257 ms | 2643 ms | 35 ms | 1528 MiB | 1026 MiB | 261 MiB |
| llm.wasm | 512 | 610 MiB | 2651 ms | 4359 ms | 2204 ms | 2739 ms | 39 ms | 1526 MiB | 1027 MiB | 264 MiB |
| wllama | 4096 | 610 MiB | 1953 ms | 3565 ms | 894 ms | 676 ms | 99 ms | 1459 MiB | 1368 MiB | 1363 MiB |
| wllama | 512 | 610 MiB | 2197 ms | 3421 ms | 777 ms | 578 ms | 104 ms | 1107 MiB | 978 MiB | 975 MiB |
| llama.cpp (mmap) | 4096 / 512 | (file) | 284 / 247 ms | | | | 29 ms | 1135 / 743 MiB (888 / 490 private) | | process exits |
| llm.asm (mmap, WSL2) | 4096 / 512 | (file) | 9 / 10 ms | | | | 31 / 27 ms | 609 MiB | | process exits |

llm.wasm wasm memory: 1101 MiB = 640 weights + 448 KV + 13 scratch at ctx 4096; 739 = 640 + 56 + 43 at
ctx 512. Load from File, ctx 4096: header + tokenizer 254 ms, compile 25, workers 42, tensors 1130
(read 1013 / repack 84, overlapped), **autotune 1182**; from OPFS: tensors 1283, autotune 566.
Earlier single runs (ctx 512) for **Qwen3-1.7B** (1749 MiB): llm.wasm File 4108 ms / OPFS 5580 ms
(autotune 2.2 s) / peak 2982 MiB / after unload 268 MiB; wllama 3456 / 1296 ms / 2250 MiB / 2112 MiB
after exit; llama.cpp 441 ms / 1883 MiB.

Observations:
- *Storage*: OPFS holds exactly the .gguf (no repacked copy) for both browser engines.
- *Load* (v1): wllama is 2.5× faster from OPFS (sync access handle straight into wasm memory; no
  autotune). llm.wasm's autotune (0.5–2.2 s per load) and Blob-slice reads were the fix targets —
  addressed in v2 (see the note above); a sync access handle in workers (~0.1 s for the reads in a
  scratch experiment, OPFS only) is not used yet.
- *Unload*: llm.wasm's `dispose()` returns the memory (renderer back to ~260 MiB); wllama's `exit()`
  keeps the model resident (975 / 1363 MiB) — relevant for on-demand loading.
- *Peak vs steady*: llm.wasm peaks ~500 MiB above steady during load (transient in the streamed read
  path, not yet profiled); ctx drives the KV cache (56 MiB at 512 vs 448 MiB at 4096).
- *Native* engines mmap the file: weights are shared page-cache memory, load is 0.01–0.3 s.

### Storage quota (Firefox)

On the M4 kit run Firefox refused Qwen3.5-4B Q8_0 with `Quota exceeded`: a fresh Firefox profile gives a site about
10 % of the disk (more once persistent storage is granted), and the earlier models' OPFS copies (~6.8 GB) were still
there. Now (`src/js/storage-quota.js`, imported only when a download starts):

- **Preflight.** `fetchModel` compares the file size + a margin (64 MiB + 2 %) with `quota − usage` of
  `navigator.storage.estimate()` (a partial download of the same file counts as already stored) once the response
  headers give the size, before anything is written; the chat page does the same with the catalog size before it starts
  (both parts of a split model). Over it: `error.code === 'quota'`, message *"Not enough storage: this model needs
  X GB, this browser allows this site Y GB (Z GB already used by other downloaded models)."*
- **During the download** a `QuotaExceededError` from an OPFS write (or the meta file) becomes the same error.
- **Chat page:** the load error shows that message with three buttons: **Delete other downloaded models** (opens the
  picker at "Downloaded in this browser"), **Grant persistent storage** (`navigator.storage.persist()`; says whether
  the model fits now — Firefox asks in a prompt), **Load from a local file instead** (the picker's "Other sources").
- **Benchmark kit:** asks for persistent storage at Start (raced against 2 s: Firefox answers with a permission prompt, which
  stalled unattended `auto=1` runs in fresh profiles; the run goes on without it) and deletes llm.wasm's OPFS copy of each model when its runs
  are done (`&keep=1` keeps them); the log shows the storage use after each model.

Tests: `test/model-cache.test.js` (the verdict / message in Node; in Chromium a mocked 50 MB quota refuses the download
with nothing written, and an injected `QuotaExceededError` on the second chunk write gives the same error, then the
download completes); `test/ui.test.js` (mock engine, `mockquota=0.5`: the message, persistent storage → fits → loads;
`mockquotaerr=1`: the error mid-download, the buttons open the picker sections). Real Firefox 160 here with a 400 MB storage
limit (pref `dom.quotaManager.temporaryStorage.fixedLimit`; the site gets 82 MB): `fetchModel` and the chat page refuse
Qwen3-0.6B Q8_0 with *"… needs 0.7 GB, this browser allows this site 0.1 GB."*, the three buttons show, nothing is written.
The persistent-storage prompt and the kit run in Firefox: on the Mac to-do list.

## Results (M2, end to end)


AMD Ryzen AI 7 PRO 350 laptop (4 Zen 5 + 4 Zen 5c, 16 threads, 2× DDR5-5600), Windows, on AC;
headless Chromium 159 (Playwright), Node 22.23 (V8 12.4); 2026-12-06. `npm run bench:e2e`:
128-token raw prompt, 128 greedy tokens (EOS ignored), median of 3, ctx 4096, bf16 KV.
Greedy output identical across all thread counts and between Node and Chromium.

| threads | Chromium prefill tok/s | Chromium TTFT ms | Chromium decode tok/s | Node prefill tok/s | Node decode tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 101 | 1270 | 46–54 | 59 | 38 |
| 2 | 193–201 | 640–665 | 58–71 | 117 | 55 |
| 3 | 275 | 466 | 61–73 | | |
| 4 | 322–394 | 330–400 | 56–74 | 201 | 56 |
| 8 | 407–583 | 230–315 | 54–70 | 269 | 52 |
| 12 | 400–452 | 284–320 | 48–52 | 228 | 42 |

Ranges are across runs on the same day: this is a laptop shared with other apps, and clocks
move by ±10–15% with heat (a Node run right before a Chromium run costs it ~15%). Best decode
seen: **74 tok/s (13.4 ms/token, 4 threads)** vs the M1 estimate of the matvec ceiling, 85 tok/s
(11.8 ms); best prefill: **583 tok/s (8 threads)**, TTFT 228 ms for 128 tokens. Long context
(1526-token prompt, 64 tokens): prefill 288 tok/s (8t, attention-heavy), decode 48 tok/s (4t).
Node is slower than Chromium (older V8: weaker codegen for the relaxed dot), as in M1.

**Profile** (`--build llm-prof`, thread 0's wall time per phase, Chromium, decode around position
160, ms/token):

| | qkv | attention | o | gate\|up | down | lm_head | norms/quant/SwiGLU | barrier wait | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 threads | 2.32 | 1.06 | 1.17 | 3.49 | 1.75 | 3.08 | 0.22 | 0.68 | 14.0 |
| 4 threads | 2.15 | 0.64 | 1.12 | 3.26 | 1.62 | 2.99 | 0.23 | 1.10 | 13.3 |

The five matvecs take 11.1 ms at 4 threads = 670 MB at **60 GB/s, the measured wasm read
ceiling**; the rest is attention (0.6 ms), barrier wait / load imbalance (1.1 ms) and ~0.25 ms of
serial work; per-token JS overhead (postMessage round trip, sampling) is ~0.2 ms. Prefill of 128
tokens at 8 threads (250 ms): matmuls 223 ms (≈ 45 GMAC/s per core, the in-L1 rate of the
relaxed kernel), attention 9 ms, token-parallel phases 5 ms, barrier wait 7 ms.

**Known issues / next steps**
- Decode is at the bandwidth ceiling; the remaining levers are fewer bytes: f16 instead of f32
  weight scales (−5.5%), and skipping work (speculative decoding).
- Long contexts: attention grows linearly (decode) / quadratically (prefill). Next: multi-query
  tiles in batched attention (share K/V loads across tokens), int8 K with the relaxed dot for
  QKᵀ, splitting long-context decode attention across positions as well as heads.
- Prefill per core is limited by 128-bit SIMD (~2.3 int8 MACs per instruction incl. the sign
  trick); a 4-row × 2-token microkernel would save weight loads/conversions (~10%).
- Position-0 logits deviate (see Accuracy); a two-pass residual quantization for "spiky" blocks
  would fix it at ~2× cost for those blocks only.
- Thread autotune is a heuristic 0.5 s measurement; on hybrid CPUs the best decode count can
  shift with load.

## Results (M1, matvec kernels)

AMD Ryzen AI 7 PRO 350 (4 Zen 5 + 4 Zen 5c, 16 threads), 2× DDR5-5600 SO-DIMM
(**89.6 GB/s theoretical**), Windows; headless Chromium 159.0.8154.33 (Playwright), 2026-12-06.
Probe: relaxed dot = `unsigned-b` (x86), kernel = `relaxed`, `crossOriginIsolated` = true.
Weights stream from DRAM (each config cycles through ≥160 MB of matrices). GB/s = weight bytes
(int8 + f32 scales) / time; time includes quantizing x and two barriers per matvec.

**Ceiling:** pure v128 read of 160 MB in wasm: 49.8 GB/s (1t), **60.3 GB/s best (6t)** ≈ 67% of
theoretical. In-L3 single-thread compute rate: relaxed ≈ 58 GB/s, simd ≈ 35 GB/s, scalar ≈ 4 GB/s.

ms per matvec (GB/s):

| kernel, threads | q 2048×1024 | gate 3072×1024 | down 1024×3072 | lm_head 151936×1024 | est. decode |
|---|---|---|---|---|---|
| relaxed 1t | 0.056 (42) | 0.081 (44) | 0.078 (46) | 3.76 (47) | 15.1 ms → 66 tok/s |
| relaxed 2t static | 0.042 (56) | 0.062 (57) | 0.062 (57) | 3.02 (58) | **11.8 ms → 85 tok/s** |
| relaxed 4t static (autotuned) | 0.043 (55) | 0.061 (58) | 0.064 (56) | 2.93 (60) | 11.9 ms → 84 tok/s |
| relaxed 4t dynamic (chunk 256) | 0.045 (53) | 0.063 (57) | 0.064 (55) | 3.17 (55) | 12.3 ms → 81 tok/s |
| relaxed 8t dynamic | 0.057 (41) | 0.084 (42) | 0.082 (43) | 3.22 (54) | 15.1 ms → 66 tok/s |
| relaxed 16t static | 0.121 (20) | 0.239 (15) | 0.186 (19) | 4.65 (38) | 35.9 ms → 28 tok/s |
| simd 1t | 0.076 (31) | 0.112 (32) | 0.115 (31) | 5.59 (31) | 21.4 ms → 47 tok/s |
| simd 2t static | 0.043 (55) | 0.065 (55) | 0.063 (56) | 3.09 (57) | 12.2 ms → 82 tok/s |
| scalar 1t | 0.58 (4.1) | 0.86 (4.1) | 0.89 (4.0) | 42.5 (4.1) | 164 ms → 6 tok/s |
| scalar 4t static | 0.156 (15) | 0.248 (14) | 0.250 (14) | 12.8 (14) | 48 ms → 21 tok/s |
| JS baseline 1t | 1.53 (1.5) | 2.25 (1.6) | 2.24 (1.6) | 113 (1.5) | 429 ms → 2.3 tok/s |

Est. decode = 28 × (q+k+v+o+gate+up+down) + lm_head = 670 MB of weights per token; it ignores
attention, norms, RoPE and activations, so it is an upper bound for M2. Full tables (k, v, o, up,
all thread counts) are printed by `npm run bench`.

Takeaways
- Matvec is memory-bound: 2 threads already reach ~57 GB/s, i.e. the wasm read ceiling. More
  threads only add contention (≥8 threads are slower, 16 threads much slower: SMT siblings and
  Zen 5c cores). Dynamic chunking costs ~2–5% here (homogeneous enough); it is the hedge for
  P/E-core machines (Apple M-series), where `hardwareConcurrency` counts both kinds.
- relaxed vs simd: 1.4× single-threaded (1.65× in-cache); equal once bandwidth-bound.
- Node 22 (V8 12.4) is slower: relaxed 1t 31 GB/s, best decode estimate 64 tok/s (simd 2t);
  Chromium's V8 lowers the relaxed dot much better: the x86-only variant that saturates under
  `pmaddubsw` computed exactly there, i.e. it uses non-saturating `vpdpbusd` (AVX-VNNI).
- Kernel variants tried are listed at the top of `src/wat/llm.wat` (scale broadcast styles,
  i16 split-sign dots, an x86-only `w^0x80` VNNI variant: +6% but wrong under `pmaddubsw`, inline
  scales). The interleaved layout was the big win (single-thread relaxed from DRAM ~21 → ~44 GB/s).

## Layout

```
src/wat/llm.wat      kernels, barrier, matvec_mt/matmul_mt, repack, forward/forward_batch (exports documented in the file)
src/js/engine.js     createEngine / generate / reset / dispose (+ raw access, autotune)
src/js/model.js      GGUF source (Blob / fs / bytes), memory plan, streaming load + repack, descriptor
src/js/sampler.js    greedy / temperature / top-k / top-p / min-p / repetition penalty, seeded RNG
src/js/model-cache.js  fetchModel: download -> OPFS cache (resumable)
src/js/gguf.js, tokenizer.js, chat-template.js, reference.js   GGUF parser, Qwen3 BPE, ChatML, pure-JS oracle
src/js/features.js   feature probes (embedded bytes, see scripts/gen-probes.mjs), relaxed-dot probe, kernel choice
src/js/runtime.js    one-call setup: build choice (+ compile fallback), memory, arena, control block, pool
src/js/pool.js       worker pool + thread auto-tune;  src/js/worker.js  worker side
src/js/alloc.js      bump allocator / memory;  src/js/q8.js  repack, JS reference + baseline
src/js/bench.js, bench-e2e.js   matvec bench, end-to-end bench (browser + Node)
web/index.html, app.js, markdown.js, style.css   streaming chat UI (?mock=1 uses web/mock-engine.js)
web/smoke.html       minimal browser check (fetchModel + OPFS + greedy answer);  web/bench*.html  bench pages
scripts/bench.mjs, bench-node.mjs, bench-e2e.mjs   Playwright / Node drivers;  scripts/pack.mjs  portable zip
scripts/compare.mjs, lifecycle.mjs   M3 engine comparison / model lifecycle drivers (docs/agent-log/STATUS.md: run status)
scripts/regimes.mjs, report-charts.mjs   M3 regime benchmarks; SVG charts for docs/benchmark-report-v1.md / -v2.md (before/after: --before-*, --prefix v2-)
scripts/lib/engines/*.mjs   engine adapters: browser.mjs (llm.wasm, llm.wasm WebGPU, wllama), llamacpp.mjs (native CPU / Vulkan), llmasm.mjs (llm.asm + llama.cpp in WSL2)
scripts/gguf-to-asmbin.py   GGUF Q8_0 -> llm.asm .asmbin v2, bit-exact weights (runs in WSL2, imports llm.asm's exporter)
web/bench-kit.html, bench-kit.js, scripts/native-bench.mjs, kit-report.mjs, lib/machine.mjs   portable benchmark kit (npm run pack:bench)
src/js/webgpu.js          WebGPU backend: device + limits, weight chunks, streaming upload + GPU repack, programs, forward,
                          speculative greedy, self-test, autotune, profile   [step 3, dynamic import]
src/js/webgpu-kernels.js  WGSL generators: deq16/dot16 + int8 codes per weight kind, matvec, f32/f16/int8 matmul, attention, ...
test/webgpu.test.js, test/fixtures/webgpu.html   WebGPU in the installed Chrome (skips without a hardware adapter)
scripts/lib/procmon.mjs, common.mjs   process-tree memory sampler (Windows PowerShell / Linux /proc), shared helpers
web/compare-llmwasm.html, compare-wllama.html, compare-common.js   identical page API for the browser engines
bench/prompts/       fixed prompts (prompt-128.txt: exactly 128 Qwen3 tokens; prompt-short.txt: TTFT after load; *.ids: token ids; long.ids: 16.9K ids for the regimes)
docs/benchmark-report-v1.md, -v2.md, docs/img/   M3 benchmark report, v2 before/after report (docs/img/v2-*.svg) + charts
scripts/gen-kernels.mjs   generates the unrolled kernel region of llm.wat (Q8_0x8 + the 4/6-bit kinds, repack, embedding rows, kernel table; --check: up to date)
test/forward.test.js   WAT vs reference logits, thread/batch bit-identity, engine (chat, multi-turn, ctx, abort, seeds), -st / scalar builds
test/smoke-browser.test.js   web/smoke.html in Chromium: download -> OPFS -> answer, reload from OPFS
test/model-cache.test.js, ui.test.js, ui-markdown.test.js   OPFS resume/verify; chat UI flows (mock engine) + markdown safety
src/js/tools-template.js   Qwen3 chat template with tools (<tools>, tool_calls, role "tool")      [M3.5, lazy]
src/js/tool-parser.js     streaming <tool_call> parser + tolerant JSON;  src/js/agent.js  runAgent loop
src/js/constrain/         json-grammar.js (schema -> byte automaton), token-mask.js (vocab trie masks),
                          tool-constraint.js (logitsProcessor), validate.js (schema validator)
src/js/mcp.js             MCP client (Streamable HTTP);  src/js/tools/builtin.js  calculator, current_time, fetch_page_text
scripts/mcp-test-server.mjs   zero-dep MCP test server;  scripts/tool-eval.mjs + bench/tool-eval.json  tool-calling eval
scripts/tools-template-oracle.mjs   HF apply_chat_template fixtures (test/fixtures/tools-template-cases.json)
test/tools-template, tool-parser, constrain, builtin-tools, agent, mcp .test.js;  test/agent-real.test.js (real model + MCP)
test/ui-tools-real.e2e.mjs   chat UI + real model + tools + MCP in Chromium (manual; screenshots in results/)
src/js/quants.js          weight kinds, repacked sizes, quant sets / per-model module names, guessTypes   [step 2]
src/js/quants-ref.js      llama.cpp dequantize_row_* ports (Q8_0, Q4_0, Q4_1, Q4_K, Q6_K) + JS repack spec of the x8 layouts
scripts/quant-bench.mjs, lib/perplexity.mjs, bench/ppl/   quantization comparison (npm run bench:quant), llama-perplexity-style PPL
scripts/bench-quants.mjs, web/bench-quants.html   1-thread kernel bench per weight kind
test/quants.test.js, forward-quants.test.js   4/6-bit kernels, repack, module choice; forward per quant file (fixtures reference-logits-<quant>.json)
docs/future-ideas.md   parked ideas
```
