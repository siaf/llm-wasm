# llm.wasm

A WebAssembly port of the [llm.asm](https://github.com/alesha-pro/llm.asm) design: hand-written
WAT for Q8_0 LLM inference (Qwen3-0.6B) in the browser. No C, no Rust, no Emscripten:
`src/wat/llm.wat` is the whole compute module — kernels **and** the complete forward pass — in
**11 KB** of wasm.

- Milestone 1: the go/no-go gate — Q8_0 matvec kernels, threading primitives, honest numbers.
- Milestone 2: full Qwen3-0.6B Q8_0 inference: WAT forward pass (decode + batched prefill)
  running on all workers in lockstep over one shared memory, streaming model loader with OPFS
  cache, a generation engine (`src/js/engine.js`), a streaming chat UI, end-to-end benchmarks.
- Milestone 3: honest comparison with wllama, native llama.cpp and llm.asm on the same GGUF
  (decode, prefill, TTFT, load/lifecycle, memory, code size, long context, kernels) —
  [docs/benchmark-report-v1.md](docs/benchmark-report-v1.md) — and a portable benchmark kit.

Parked ideas for later (not implemented): [docs/future-ideas.md](docs/future-ideas.md).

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
The model is expected at `models/Qwen3-0.6B-Q8_0.gguf` (gitignored; served as
`/models/Qwen3-0.6B-Q8_0.gguf`). The chat page can also load a `.gguf` from a URL (e.g. the
Hugging Face link above — it sends CORS headers) or a local file (picker / drag and drop). The
download is cached in the browser (OPFS) so it happens once.

Cross-origin isolation (COOP/COEP headers, sent by `scripts/serve.mjs`) is required for threads;
without it the engine falls back to a single thread (`-st` builds), and the UI says so.

## Benchmarking on other machines (Intel + NVIDIA laptop, Apple Silicon Mac, …)

One `.wasm` runs everywhere; the differences are detected at load and shown in the chat UI's
**System** panel and on `/web/bench.html`:
- **Relaxed SIMD dot semantics.** x86 lowers `i32x4.relaxed_dot_i8x16_i7x16_add_s` to
  `pmaddubsw` (unsigned × signed), ARM to `SDOT` (signed × signed). The portable sign-trick kernel
  is correct on both. A probe classifies the engine (`relaxedDot`: `unsigned-b` on x86, expected
  `signed` on ARM); only then is the faster no-sign-trick `relaxed_signed` kernel considered, and
  only if it validates and benches faster at startup.
- **P/E cores.** `hardwareConcurrency` counts both kinds; rows are handed out in dynamic chunks
  (atomic work counter) so performance cores don't wait for efficiency cores at each barrier, and
  the thread count is auto-tuned at load (override in Settings).
- **Fallbacks.** relaxed SIMD → SIMD128 → scalar builds; no cross-origin isolation → single thread.

**Benchmark kit** (`npm run pack:bench`): a self-contained zip (≈ 4 MB, no `node_modules`, no
Playwright) with llm.wasm, a vendored copy of wllama 4.0.0 (wasm + JS, MIT), the COOP/COEP server,
the kit page and the native llama.cpp script. Needs only Node 18+ on the target machine.

1. Here: `npm run pack:bench` → copy `results/llm-wasm-bench-<version>-<sha>.zip` to the machine.
2. There: unzip, put `Qwen3-0.6B-Q8_0.gguf` in `models/` (see `models/README.txt`; the same file
   for every engine), close other apps, plug in the charger.
3. **Browser engines:** run `./start-bench.sh` (macOS/Linux) or `start-bench.cmd` (Windows), open
   <http://localhost:8080/web/bench-kit.html> in a browser, give the run a label (e.g.
   `m4-max-chrome`), press **Start**, keep the tab in the foreground (~15–30 min). It downloads the
   model once into each engine's OPFS cache, then measures llm.wasm and wllama interleaved
   (threads 1/4/8/auto, 3 runs; decode, prefill, TTFT, load from OPFS), a prefill sweep
   (32–2048 tokens), decode at depth 2K/8K and the llm.wasm in-cache kernels. The server writes
   `results/kit-browser-<label>-<time>.json` (there is also a download link). Repeat per browser
   (Chrome, Edge, Firefox, Safari 26+). wllama on Safari uses its compat build, fetched from a CDN.
4. **Native llama.cpp:** `node scripts/native-bench.mjs --label <machine>` downloads the matching
   prebuilt llama.cpp release (b13041: Windows x64 CPU by default, `--backend cuda` for the CUDA 12.4
   build + runtime, ~770 MB, or `--backend vulkan`; macOS arm64 Metal) into `tools/` and runs
   llama-bench (CPU at threads 1/4/8/auto, prefill sweep, depth 2K/8K/16K; GPU builds also with all
   layers on the GPU) and llama-batched-bench → `results/kit-native-*.json`. `--quick` skips depth and
   batched runs.
5. Send back the `results/kit-*.json` files. Here, `npm run report:kit` merges any number of
   machines into `results/kit-report.md` (one section per machine + a cross-machine table).
   Machine info (CPU, cores, P/E split, RAM type/speed, GPUs, OS, power source, browser UA,
   WebGPU adapter) is recorded automatically.
- llm.asm (Linux x86-64 only): N/A on the Mac; on the Intel laptop it can run under WSL2 with the
  full harness (`npm run bench:compare` in a repo checkout, see "Results (M3)").
- The plain `npm run pack` zip (chat UI only) still works as before: `./start.sh`, open
  <http://localhost:8080/>.

## Engine API (`src/js/engine.js`)

```js
import { createEngine } from './src/js/engine.js';
const engine = await createEngine({
  model,            // URL (browser: fetchModel -> OPFS cache), Blob/File, or a file path (Node)
  threads: 'auto',  // or a number; 'auto' = hardwareConcurrency workers + ~0.5 s autotune of the
                    // decode / prefill thread counts (override: decodeThreads, prefillThreads)
  ctx,              // default: 4096 if the memory plan stays < 2 GiB (else 2048, ...), capped by the model
  onProgress,       // ({phase: 'download'|'compile'|'load'|'tune', loaded, total, cached, elapsedMs})
  // advanced: batch (prefill tokens per call, 128), chunk (decode split, 0 = static),
  //           prefillChunk (1 = dynamic), build ('llm' | 'llm-simd' | 'llm-scalar' | '*-st' | 'llm-prof'), signal
});
engine.info  // {features, build, variant, threads, prefillThreads, poolSize, ctx, batch, chunk, prefillChunk,
             //  config, memoryBytes, weightBytes, kvBytes, scratchBytes, wasmBytes, tuning,
             //  timings: {downloadMs, headerMs, compileMs, memoryMs, instantiateMs, workersMs, loadMs,
             //            readMs, repackMs (overlapping sums), tensorsMs, ropeMs, tuneMs, totalMs}}
const stream = engine.generate(messagesOrPrompt, {
  maxTokens: 1024, temperature: 0.7, topK: 20, topP: 0.8, minP: 0, repetitionPenalty: 1,
  seed, enableThinking: false, signal, raw: false,   // raw: the string is the exact prompt (no chat template)
  stopTokens: [], ignoreEos: false,
  logitsProcessor,   // optional (logits: Float32Array, generatedIds: number[]) => void, edits logits in place
                     // before each sample (constrained decoding); its time is in stats.processorMs
});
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
- Calls are serialized; the main thread only posts messages and reads logits from shared memory.
- `engine.raw` exposes `forward`, `forwardBatch`, `prefill`, `logits`, `setThreads`, `setChunk` and
  `profile()` (with `build: 'llm-prof'`) for tests and benchmarks.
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
addGenerationPrompt})`. Tools may be registry tools, MCP tools (`inputSchema`) or OpenAI-style
definitions. `<tool_call>` (151657) and `</tool_call>` (151658) are single tokens in Qwen3's
vocabulary.

**Agent loop** (`src/js/agent.js`):
```js
const { runAgent, runAgentToEnd, prepareConstraint } = await import('./src/js/agent.js');
const { builtinTools } = await import('./src/js/tools/builtin.js');      // calculator, current_time, fetch_page_text
const { connectMcp } = await import('./src/js/mcp.js');
const mcp = await connectMcp('http://127.0.0.1:8765/mcp', { prefix: '' }); // -> {client, tools, serverInfo}
for await (const ev of runAgent(engine, messagesOrString, {
  tools: [...builtinTools, ...mcp.tools], // {name, description, parameters (JSON schema), call(args, {signal}) -> string | JSON}
  maxSteps: 4,           // generations per run (tool rounds + final answer)
  constrained: true,     // schema-constrained decoding inside <tool_call>
  toolChoice: 'auto',    // 'auto' | 'none' | 'required' | {name} (first step; forcing assumes thinking off)
  enableThinking: false, maxTokens: 512, toolTimeoutMs: 30000, signal, onEvent,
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

**Prefix reuse**: within a run, the prompt for step k+1 is the step-k prompt, plus the tokens the
model actually generated, plus the tool-response turn. So the engine's prefix cache prefills only
that last turn (`stats.prefilledTokens`, `stats.cachedTokens`). The test with the mock engine
checks the token-level prefix. Across runs, the system/tools block is identical, so a new
question prefills only its own user turn (the eval prompts are about 900 tokens and about 60 new
tokens per question in the dry run). Re-rendering with the template instead would drop the empty
`<think></think>` of intermediate assistant turns, which is the only difference
(`exactTemplate: true` re-renders).

**Constrained decoding** (`src/js/constrain/`): once the model emits `<tool_call>`, a
`logitsProcessor` allows only tokens that keep `\n{"name": <tool enum>, "arguments": <that
tool's schema>}\n` valid. After the closing brace only `</tool_call>` is allowed, and special
tokens are never allowed inside the call. Outside a call the model is free (it decides whether to
call a tool).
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
- Measured without a model, on Qwen3's vocabulary, while other benchmarks loaded the machine: mask +
  bookkeeping costs **0.06 ms/token warm** (random walks over the 5 test schemas) and 0.12
  ms/token cold (canonical calls, empty cache). The worst single step is about 8 ms, a cold
  structural mask near the trie root. A Qwen3-0.6B decode step takes about 13–20 ms here
  (67–74 tok/s), so the warm overhead is under 0.5%. The in-model numbers come from
  `npm run eval:tools` (`constraint ms/token`).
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

**Built-in tools** (`src/js/tools/builtin.js`):
- `calculator`: a recursive-descent parser, never `eval`.
- `current_time`: IANA time zones via `Intl`.
- `fetch_page_text`: fetch → readable text, truncated. In browsers this is subject to CORS: most
  sites block cross-origin reads, so it only works on CORS-enabled pages or through a proxy. In
  Node it works for any URL.

**Eval** (`npm run eval:tools -- [--n 24] [--model …] [--thinking] [--configs unconstrained,constrained] [--dry-run]`):
`bench/tool-eval.json` has 24 fixed prompts over 8 tools: calculator, time zones, weather with a
unit enum, order ids, currency (number + 2 enums), timer (integer + optional label), email (3
string arguments), fetch, plus 3 prompts that need no tool. Each run scores the first assistant
turn with greedy decoding and reports:
- tool-selection accuracy (including "no tool");
- argument accuracy, with normalized matchers (case and whitespace insensitive, numeric equality,
  substring, and calculator expressions compared by their evaluated value);
- the valid-JSON rate (parsed without repair and schema-valid);
- latency and tokens per call, decode ms/token, and constraint ms/token.

| Qwen3, thinking off, greedy | tool selection | args | valid JSON | no-tool correct | avg call latency | constraint ms/token |
|---|---|---|---|---|---|---|
| 0.6B unconstrained | pending | | | | | — |
| 0.6B constrained | pending | | | | | |

(Model runs are pending: the CPU was busy with the M3 benchmark runs. `--dry-run` has validated
the harness.)

## Build / test / bench

Portable Node lives in `tools/node` (prefix PowerShell commands with
`$env:PATH="$PWD\tools\node;$env:PATH";`).

```
npm run build        # src/wat/*.wat -> dist/*.wasm (wabt CLI, 7 variants of llm.wat)
npm test             # build + node:test (kernels, threads, races, forward pass, engine, browser smoke)
npm run bench        # M1 matvec bench, headless Chromium via Playwright -> results/bench-chromium.json
npm run bench:node   # same bench in Node (worker_threads) -> results/bench-node.json
npm run bench:e2e    # end-to-end generation bench (Chromium + Node) -> results/bench-e2e.json
npm run bench:compare    # M3: llm.wasm vs wllama vs native llama.cpp (vs llm.asm) -> results/compare-<date>.json|md
npm run bench:lifecycle  # M3: storage / load / OPFS / TTFT / memory / unload per model file -> results/lifecycle-<date>.json|md
npm run bench:regimes    # M3: in-cache kernels, prefill sweep, decode at depth, batched decode -> results/regimes-<date>.json|md
npm run report:charts    # docs/img/*.svg from the newest results JSON (docs/benchmark-report-v1.md)
npm run pack:bench       # benchmark kit zip for other machines (see 'Benchmarking on other machines')
npm run size         # wasm, minimal runtime JS and chat page sizes (raw / gzip / brotli) vs budgets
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

**Weights: "Q8_0x4".** GGUF Q8_0 blocks (f16 scale + 32 int8, 34 B, unaligned) are repacked at
load time (`repackQ8_0` in `src/js/q8.js`): int8 `q` (16-byte aligned, clamped to [-127,127]) and
f32 scales `s`, with rows padded to a multiple of 4 and **interleaved in groups of 4 rows per
32-column block** (`q(r,b) = q + (r>>2)*4*cols + b*128 + (r&3)*32`, scales likewise 4 per block).
A 4-row group is then one sequential stream; with plain row-major rows the kernel reads four
1 KB streams at once and only reached 23 GB/s from DRAM on one core instead of 38–45 GB/s.

**Activations** are quantized once per matvec (`quantize_q8`, SIMD): per 32-block `d = amax/127`,
`xq = nearest(x/d)` — bit-exact with the JS reference. `y[r] = Σ_b s(r,b)·xs[b]·dot_i32(q(r,b), xq_b)`.

**Kernels** (4 rows per pass sharing the x loads; i32x4 per-block dot → f32 → lane-wise
accumulate with `ws·xs` (`v128.load32_splat`), horizontal sums once per row):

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

**Builds.** `scripts/build.mjs` preprocesses `;;#if simd|relaxed|shared|prof` and emits
`llm.wasm` (simd+relaxed+shared, 11.4 KB), `llm-simd.wasm` (10.3 KB), `llm-scalar.wasm` (6.1 KB),
`-st` twins (non-shared memory) for pages that are not `crossOriginIsolated` — they run
single-threaded on the main thread with the same entry points (barrier = no-op) and contain **no
atomic opcodes** (Firefox rejects any atomic op on such pages; the build fails if one slips in) —
and `llm-prof.wasm` (per-phase timers). `wasmBuildName(features)` picks one; `createRuntime`
falls back llm → llm-simd → llm-scalar if a build fails to compile. Missing kernels are
`unreachable` stubs.

**Threads (llm.asm SMP style).** JS owns one (shared) `WebAssembly.Memory` and a bump
allocator (`alloc.js`); `pool.js` spawns N module Workers (or Node `worker_threads`) that
instantiate the same compiled module on the same memory. Every worker calls the same WAT entry
with its `tid`; they synchronise only through a 512-byte control block in shared memory, the
main thread never blocks.
- *Barrier*: generation counter. Arrive with `i32.atomic.rmw.add`; the last arriver resets the
  count and the work counter, bumps the generation and `memory.atomic.notify`s only if someone
  sleeps. Others spin on `i32.atomic.load` for `ctl+256` iterations (default 4M ≈ 1–2 ms),
  then `memory.atomic.wait32`. Measured cost in Chromium: 0.1 µs (2t) … 1.5 µs (16t). A short
  spin (100k) made 8–16 threads fall asleep and pay ~50 µs wake-ups per matvec.
- *Row split*: `chunk == 0` → static even split over 4-row groups; `chunk > 0` → dynamic: each
  thread loops `start = atomic.rmw.add(ctl+128, chunk)` until `start >= rows` (for P/E-core
  machines). The barrier's last arriver resets the counter, so back-to-back phases are race-free.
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
16-byte `{kind, q, s}` record and the matvec/matmul dispatch goes through `table[kind*4 +
variant]` (only kind 0 = Q8_0x4 today; other quant types slot in as new kinds).

Decode step (one token), per layer:

| phase | who | barrier after |
|---|---|---|
| RMSNorm(x) → quantize | every thread, redundantly, on its private copy of the residual stream | – |
| `[Wq;Wk;Wv]` matvec (4096×1024, fused at load) | rows split over threads | 1 |
| per kv head: QK-norm, NeoX RoPE (precomputed cos/sin table), K/V → bf16 cache; both q heads of the GQA pair attend in one pass over K and V (numerically stable softmax, SIMD exp) | kv heads split over threads | 2 |
| quantize(att) → o-proj matvec | redundant / rows | 3 |
| x += o; RMSNorm → quantize → `[Wgate;Wup]` matvec (6144×1024, fused) | redundant / rows | 4 |
| SwiGLU (SIMD silu) → quantize → down matvec | redundant / rows | 5 |
| x += down | redundant | – |

then final RMSNorm → tied lm_head (151936×1024 Q8_0 token embedding) → logits in shared
memory (+1 barrier). 5 barriers per layer, 141 per token. The residual stream is replicated per
thread: residual adds, norms, activation quantization and SwiGLU are a few µs, cheaper than the
barrier they replace, and bit-identical in every thread (same code, same inputs).

**Batched prefill** (`forward_batch`, up to `batch` = 128 tokens per call): token-parallel phases
(embedding, residual + norm + quantize, QK-norm/RoPE/KV write, SwiGLU) use a static token split
that is the same in every phase, so each residual row has one owner; matmuls cut the weight rows
into L1-sized tiles (~16 KB) and apply each tile to all n activations before moving on, so
weights are streamed from DRAM once per batch instead of once per token (prefill becomes
compute-bound); attention runs per token over its causal prefix, dynamically scheduled. Only the
last token goes through lm_head. 9 barriers per layer.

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
only add barrier cost (SMT siblings, Zen 5c cores), so decode uses a static row split. Prefill is
compute-bound and scales to 8–12 threads with dynamic L1-tile scheduling (`prefillChunk`, default
on), which evens out the fast/slow cores. With `threads: 'auto'` the engine spawns
`hardwareConcurrency` workers and picks the decode / prefill counts with a ~0.5 s autotune.

**Loading** (`model.js`). The GGUF header is parsed from the first 8 MB; the memory plan is
computed from the metadata and the shared memory is created **once** at its final size. Tensors
are then streamed in 16 MB chunks (`Blob.slice().arrayBuffer()` in browsers, `fs` reads in Node)
into a double-buffered staging area — the KV cache region, unused at that point — and repacked
to Q8_0x4 in parallel by the workers (`repack_q8_0`: f16 scales → f32, -128 → -127) while the next
chunk is read. q/k/v and gate/up are written into their fused matrices. The 640 MB file is never
held in a JS ArrayBuffer. `fetchModel` (`model-cache.js`) downloads into OPFS (resumable) and
returns the OPFS `File` on later loads. Load time: ~0.4 s in Node (warm page cache), ~1.1 s in
Chromium from OPFS, ~3.5 s including the first "download" from a localhost server.

### Memory map (Qwen3-0.6B, one shared `WebAssembly.Memory`)

| region | size |
|---|---|
| descriptor, layer records, profile timers | < 4 KB |
| token embedding / lm_head (Q8_0x4: int8 + f32 scales) | 155.6 + 19.5 MB |
| 28 layers × (qkv 4096×1024, o 1024×2048, gate\|up 6144×1024, down 1024×3072, 4 norms) | 28 × 16.9 MB |
| **weights total** | **639.7 MiB** |
| RoPE table ctx × 128 f32 | 2 MB @4096 |
| decode buffers (qkv, att, proj, gate\|up, logits 151936 f32) | 0.7 MB |
| per-thread regions (residual, norm, quantized activations, 2 score rows) | ~50 KB × threads |
| prefill buffers (128 tokens) | ~7 MB |
| **KV cache** `[layer][kv_head][pos][head_dim]` **bf16** (also the load staging area) | 112 KiB × ctx = **448 MiB @4096** |
| **total** | 761 MiB @1024, 873 MiB @2048, **1.07 GiB @4096 (default)**, 1.51 GiB @8192 |

The KV cache is bf16 (f32 → bf16 round-to-nearest-even on write, bf16 → f32 is a single byte
shuffle on read): half the memory and attention bandwidth of f32 at the same test accuracy.

## Results (M3): comparison

Full report with methodology, charts and analysis: **[docs/benchmark-report-v1.md](docs/benchmark-report-v1.md)**.
Raw data: `results/compare-2026-12-07.json|md`, `results/lifecycle-2026-12-07.json|md`,
`results/regimes-2026-12-07.json|md`.

**Setup.** AMD Ryzen AI 7 PRO 350 laptop (4 Zen 5 + 4 Zen 5c, 16 threads, 2 × DDR5-5600 = 89.6 GB/s
theoretical, 64 GB), Windows 11 Enterprise 10.0.26300, on AC; 2026-12-07. Same file for every engine:
`Qwen3-0.6B-Q8_0.gguf` (llm.asm reads a bit-exact .asmbin conversion of it). Engines:
- **llm.wasm** (this repo) and **wllama 4.0.0** (llama.cpp b12637 compiled to wasm, multi-thread build)
  in Chromium 159.0.8154.33 (Playwright, new headless), one fresh browser per measurement;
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

| engine | decode tok/s 1t / 4t / 8t / auto | prefill tok/s 1t / 4t / 8t / auto | TTFT ms 4t | load ms | peak MiB |
|---|---|---|---:|---:|---:|
| llm.wasm | 49.3 / **57.5** / 55.6 / 59.0 | 102 / 316 / 378 / **432** | 406 | 1400 (fixed threads), 2990 (auto) | 1505–1558 |
| wllama 4.0.0 | 29.8 / 47.7 / 46.2 / 46.6 | 63 / 184 / 249 / 236 | 719 | 1960–2150 | 1348–1488 |
| llama.cpp (Windows) | 54.6 / 63.9 / 58.4 / 60.7 | 157 / 540 / 575 / 579 | 223 | 290 | 1142 (887 private) |
| llama.cpp (WSL2) | 55.5 / 63.9 / 57.6 / 58.7 | 173 / 421 / 597 / 590 | – | – | – |
| llm.asm (WSL2) | 61.9 / **65.1** / 59.5 / 42.7 | 240 / 662 / **781** / 508 | 193 | 13 | 664 |

llm.asm's "auto" is its default of 15 threads, which is unstable under WSL2 (decode 20–47 tok/s).

Ranges (min–max over the 5 runs) are in the report; typical spread ±5 %, llm.asm at 8/auto threads
much wider. **Greedy output: identical for all five engines over the 64 compared tokens** (exact ids
for llm.wasm vs llm.asm, re-tokenized text for wllama / llama.cpp), and stable across runs and
thread counts.

**Interpretation.**
- *Decode is DRAM-bound for everyone*: ~670 MB of weights per token; the native engines peak at
  64–65 tok/s (≈ 43 GB/s), llm.wasm at 57.5–59 (0.88–0.90×), wllama at 47.7. More than 4 threads does
  not help any engine (SMT siblings and Zen 5c cores only add contention).
- *Prefill is compute-bound and follows SIMD width*: per core llm.asm (256-bit AVX2) ~106 GMAC/s,
  llama.cpp ~69, llm.wasm ~45 (128-bit wasm SIMD + the x86 sign trick), wllama ~28. llm.wasm is 1.5×
  wllama and 0.48–0.66× native at 8 threads.
- *TTFT* follows prefill (128 tokens: llm.wasm 296–406 ms, wllama 538–719, native 164–223).
- *Load*: native engines mmap (llama.cpp 0.3 s, llm.asm ~10 ms + lazy paging); llm.wasm spends 1.1 s
  streaming + repacking and, with `threads: 'auto'`, 0.5–1.2 s on autotune every load (see lifecycle).

### Regimes that are not bandwidth-bound

`npm run bench:regimes -- --runs 3` (8 threads everywhere, same token ids; details and the kernel
micro-benchmarks in the report):

| engine | prefill tok/s at 32 / 128 / 512 / 2048 tokens | decode tok/s at depth 2K / 8K / 16K |
|---|---|---|
| llm.wasm | 324 / 329 / 285 / 186 | 40.8 / **22.2** / **12.7** |
| wllama | 187 / 201 / 187 / 136 | 18.4 / 6.0 / 3.1 |
| llama.cpp (Windows) | 543 / 600 / 516 / 423 | **42.7** / 18.9 / 8.4 |
| llama.cpp (WSL2) | 535 / 578 / 543 / 417 | 37.4 / 16.7 / 6.0 |
| llm.asm (WSL2) | **869** / **771** / **609** / 349 | 38.5 / 16.9 / n/a (max 8192 prompt tokens) |

- *In-cache kernels* (weights in L1–L3, compute-bound): llm.wasm int8 GEMM 47 GMAC/s on one core,
  167–178 GMAC/s on 8 threads; llama.cpp's AVX-512 GEMM (`test-backend-ops`, n = 512) 294 GMAC/s.
- *Long context*: from 8K tokens on, llm.wasm decodes fastest (fused GQA-pair attention over a bf16
  KV cache); its batched prefill attention (no query tiling) falls off faster with prompt length.
- *Batched decode* (llama.cpp only; the others decode one sequence): 58.5 tok/s for 1 sequence →
  260 tok/s aggregate for 16 — sharing each weight read across sequences turns decode compute-bound.

### Size (vs llm.asm)

llm.asm is the size baseline as well as the speed baseline. `npm run size` (`scripts/size.mjs`,
budgets in `scripts/size-budget.json`, enforced by `test/size.test.js`; KB = 1024 B; commit 39d4a26):

| artifact | raw | gzip | brotli | contents |
|---|---:|---:|---:|---|
| (a) wasm `dist/llm.wasm` (relaxed SIMD + threads) | 11.2 KB | 4.3 KB | 3.8 KB | all kernels + the whole forward pass (decode + batched prefill), repack, barriers |
| (b) runtime JS (esbuild, minified) | 38.4 KB | 15.6 KB | 14.2 KB | engine, GGUF parser, BPE tokenizer, chat template, sampler, loader, worker pool + worker |
| (a) + (b): everything to load a GGUF and generate | **49.6 KB** | 19.8 KB | **18.0 KB** | |
| (c) full chat demo page | 219.7 KB | 83.8 KB | 74.9 KB | + UI, markdown, model picker, OPFS cache, tools / MCP |
| wasm variants | | | | `llm-scalar-st` 5.8 KB, `llm-simd` 10.1 KB, `llm-st` 11.0 KB raw |
| **llm.asm** `build/asm-llm` (4329d9d, `FAST_Q8=1`, measured) | **45.9 KB** (47,048 B) | 22.0 KB | | static ELF, no libc: forward pass + kernels, BPE tokenizer (+ regex pre-tokenizer), Qwen3 chat template, greedy + top-p sampling, clone/futex thread pool, chat loop. (The "~14.7 KB" quoted in articles is an older build; its README says 33,248 B.) |
| wllama 4.0.0 | 10,701 KB | 3,115 KB | | `wllama.wasm` (worker JS embedded) + `index.min.js` |
| llama.cpp b13041 (CPU, Windows) | 16,478 KB | 6,021 KB | | `llama-completion` + the DLLs it loads incl. `ggml-cpu-zen4.dll`; the whole prebuilt folder is 64.2 MiB |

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
- *Load*: wllama is 2.5× faster from OPFS (sync access handle straight into wasm memory; no
  autotune). llm.wasm's autotune (0.5–2.2 s per load) and Blob-slice reads are the fix targets.
- *Unload*: llm.wasm's `dispose()` returns the memory (renderer back to ~260 MiB); wllama's `exit()`
  keeps the model resident (975 / 1363 MiB) — relevant for on-demand loading.
- *Peak vs steady*: llm.wasm peaks ~500 MiB above steady during load (transient in the streamed read
  path, not yet profiled); ctx drives the KV cache (56 MiB at 512 vs 448 MiB at 4096).
- *Native* engines mmap the file: weights are shared page-cache memory, load is 0.01–0.3 s.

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
scripts/compare.mjs, lifecycle.mjs   M3 engine comparison / model lifecycle drivers (bench/STATUS.md: run status)
scripts/regimes.mjs, report-charts.mjs   M3 regime benchmarks; SVG charts for docs/benchmark-report-v1.md
scripts/lib/engines/*.mjs   engine adapters: browser.mjs (llm.wasm, wllama), llamacpp.mjs (native), llmasm.mjs (llm.asm + llama.cpp in WSL2)
scripts/gguf-to-asmbin.py   GGUF Q8_0 -> llm.asm .asmbin v2, bit-exact weights (runs in WSL2, imports llm.asm's exporter)
web/bench-kit.html, bench-kit.js, scripts/native-bench.mjs, kit-report.mjs, lib/machine.mjs   portable benchmark kit (npm run pack:bench)
scripts/lib/procmon.mjs, common.mjs   process-tree memory sampler (Windows PowerShell / Linux /proc), shared helpers
web/compare-llmwasm.html, compare-wllama.html, compare-common.js   identical page API for the browser engines
bench/prompts/       fixed prompts (prompt-128.txt: exactly 128 Qwen3 tokens; prompt-short.txt: TTFT after load; *.ids: token ids; long.ids: 16.9K ids for the regimes)
docs/benchmark-report-v1.md, docs/img/   M3 benchmark report + charts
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
test/tools-template, tool-parser, constrain, builtin-tools, agent, mcp .test.js;  test/agent-real.e2e.mjs (real model + MCP)
docs/future-ideas.md   parked ideas
```
