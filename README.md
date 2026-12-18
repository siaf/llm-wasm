# llm.wasm

**Local LLM inference in the browser, written directly in WebAssembly text (WAT) and WGSL.**
No C, no Rust, no Emscripten. A Qwen3 Q8_0 model needs a **24 KB** wasm module. Multi-threaded
CPU decode runs within ~6 % of native llama.cpp on this laptop, and an optional WebGPU backend
matches llama.cpp's Vulkan decode.

llm.wasm ports the *design* of [llm.asm](https://github.com/alesha-pro/llm.asm) (bare-metal x86 assembly Qwen3
inference) to the web platform:
- int8 dot-product kernels (relaxed SIMD, with SIMD128 and scalar fallbacks);
- a contiguous KV cache;
- all Web Workers running the same forward pass in lockstep over one shared memory, meeting at atomic barriers.

**Built with AI coding agents.** The code, tests, benchmark harnesses and docs were written by LLM coding agents under
the maintainer's direction: several agent sessions on different machines, coordinated through files in this repository
([agent log](docs/agent-log/)). The test suite checks the engine against llama.cpp, and every benchmark number links to
the committed raw data under `results/`.

![Chat with Qwen3.5-0.8B: tool call and image input](docs/img/m5-qwen35-tools-chat.png)

## What it does

- **Models**:
  - Qwen3 (0.6B, 1.7B).
  - Qwen3.5 (0.8B, 2B, 4B): Gated DeltaNet hybrid, **image input**, tool calling.
  - **Qwen4-35B-A3B**: a 256-expert MoE with 35 GB of weights.
- **Weight formats**: Q8_0, Q6_K, Q5_K, Q4_K_M, Q4_0/1, IQ4_XS/NL, Q3_K, Q2_K, read directly from GGUF files.
  Perplexity is within 1 % of `llama-perplexity` on every supported file ([evals](docs/evals.md): KL / top-1 vs llama.cpp, task benchmarks).
- **Backends**:
  - wasm CPU: relaxed SIMD / SIMD128 / scalar, chosen at load. It uses multi-memory for models over 4 GiB.
  - **WebGPU**: the whole forward pass in WGSL. For MoE models larger than the GPU, the most-used experts stay
    on the GPU and the rest in RAM (expert offload).
- **Chat UI**:
  - streaming responses with a thinking toggle;
  - a model picker: catalog, local files, and a Hugging Face search that checks compatibility from the file header;
  - images (paste or drop);
  - tool calling with schema-constrained decoding, MCP servers over Streamable HTTP, built-in tools
    (calculator, dates, an opt-in sandboxed `run_js`);
  - **Code mode**: the model writes a small web app that runs in a sandboxed live preview, and its errors and failed
    checks go back to the model for a fix ([code mode](docs/code-mode.md));
  - models cached in the browser (OPFS).
- **Small**: one wasm module per architecture × quant set × SIMD tier, 24–75 KB (6–15 KB brotli; `npm run size`).
  Tokenizer, sampler and loader are plain JS.

## Code mode: the model builds a web app, tests it and fixes it

Click **Code** in the header and describe a small app. The model running in your browser writes one HTML / CSS / JS
file into the editor as it streams. The app then runs in a sandboxed preview: an opaque-origin frame with no network
and no access to the chat page. Uncaught errors, console errors and failed checks go back to the model, which writes a
corrected file, for up to 5 rounds. The **Test suite** runs 8 example tasks with objective checks (DOM, clicks, known
values, canvas pixels, localStorage across a reload) and reports pass rate, rounds, tokens, time to first token and
tok/s ([details](docs/code-mode.md)).

![Code mode: Qwen3.5-0.8B wrote a canvas particle simulation; 3 of its 4 checks pass in the sandboxed preview](docs/img/code-mode-particles.png)

![A fix round (mock engine, to show the flow): round 1 fails a check and throws, the error goes back, round 2 passes all checks](docs/img/code-mode-fix-round.png)

The same loop also runs in a real browser: a Node bridge drives **any W3C WebDriver endpoint** (verified with
chromedriver and safaridriver). The model's app is served locally, the task's checks run in the browser, and an agent
running in llm.wasm uses the app through constrained tool calls (click, type, select, …) and reports what works. Its
findings go back to the model: generate → test in a real browser → fix. The agent opens local pages only.

## Headline numbers

**Full benchmarking report: the [white paper](docs/white-paper.md) ([PDF](docs/white-paper.pdf))**: both machines, every
model including Qwen4-35B-A3B, correctness against llama.cpp, where llm.wasm loses, and the engineering process.

**Measure it on your hardware**: `npm ci && npm run bench:kit -- --label my-pc` runs llm.wasm and native llama.cpp on the same
machine ([how to run and share results](docs/independent-benchmarks.md)). Strix Halo and NVIDIA GPUs are still unmeasured.

The table below: one laptop, AMD Ryzen AI 7 PRO 350 (8 cores / 16 threads), DDR5-5600, Radeon 860M iGPU, Chromium 159 /
Chrome 158. Medians of 3–5 interleaved runs, 128-token prompt, greedy. Methodology and raw data:
[benchmark report v2](docs/benchmark-report-v2.md).
**Which settings to use** (backend, threads, GPU memory budget, speculative decoding, context) per machine and model: [best settings](docs/best-settings.md).
Apple M4 Max (Chrome / Safari / Firefox, native llama.cpp CPU / Metal, incl. Qwen4-35B-A3B): [bench kit results](results/kit-2026-12-08-m4-consolidated-summary.md) (consolidated run on `ece7e80`: WebGPU decode 0.76–1.33× llama.cpp Metal, Qwen4 73.2 vs 72.7 tok/s; [first run](results/kit-2026-12-08-m4-summary.md)).

| Qwen3-0.6B Q8_0 | decode tok/s | prefill tok/s |
|---|---:|---:|
| **llm.wasm, CPU** (4 threads / auto) | **64.4** | 329 / **632** |
| llama.cpp native CPU, AVX-512 (4 threads / auto) | 68.4 | 575 / 620 |
| llm.asm, native x86 asm, WSL2 (4 threads) | 70.4 | 626 |
| wllama, llama.cpp → wasm (4 threads) | 40.7 | 111 |
| **llm.wasm, WebGPU** (iGPU) | **108.1** | 1594 |
| llama.cpp Vulkan (iGPU) | 101.7 | 2737 |

- **Long context**: decode at 8K / 16K tokens of context runs at 24.3 / 13.3 tok/s, vs 19.7 / 9.1 for native llama.cpp.
- **4-bit CPU prefill** (K-quants, per-256 activation scales with integer superblock accumulation): Qwen3-1.7B Q4_K_M
  prefills 512 tokens at 297 tok/s, 0.80× native llama.cpp with AVX-512 (was 0.67×); Qwen3.5-0.8B Q4_K_M 613 tok/s (0.78×).
- **Qwen4-35B-A3B** (UD-Q4_K_M, 22 GB of weights):

  | engine | decode tok/s | prefill tok/s (128 tokens) |
  |---|---:|---:|
  | llm.wasm WebGPU | 12.1 | 112 |
  | llm.wasm CPU | 12.0 | **86** (was 14) |
  | llama.cpp CPU | 11.4 | 66 |
  | llama.cpp Vulkan | 11.8 | 152 |

  The CPU prefill groups the batch's tokens by expert, so each expert's weights are read once per batch.
  With the GPU budget capped to 16 / 12 / 8 GiB (expert offload) it still decodes at 9.7 / 7.5 / ~4 tok/s.
  **Long context** (sparse attention, as llama.cpp; default context 16K): decode at 16K tokens of context 11.0 tok/s on
  WebGPU (was 9.6) and 10.7 on the CPU (was 5.7), vs 10.2 for llama.cpp CPU.
  **MTP speculative decoding** (the model's own draft block, on by default; greedy output unchanged token for token):
  greedy decode +15-27 % on WebGPU (prose 13.6 → 15.6 tok/s, code 12.8 → 16.3) and +15-29 % on the CPU (11.3 → 13.0,
  11.5 → 14.8), vs llama.cpp CPU with MTP 10.8 / 12.3 (one draft token; 13.5 / 16.6 with three).
  **Images** (its 0.9 GB vision projector, downloaded on the first attached image): a newspaper photo (300 image tokens)
  encodes in 1.4 s and answers after 3.9 s on WebGPU (llama.cpp CPU 9.3 s), with the same answer as llama.cpp.
- **Qwen3.5-0.8B with an image**: a 768×768 image (576 tokens) encodes in 0.77 s on WebGPU.
- **Tool calling** (24-prompt eval): Qwen3.5-4B Q4_K_M picks the right tool with the right arguments 100 % of the time.
- **Correctness**: greedy output matches llama.cpp, and all five engines in the comparison produce the same first 64 tokens.

## Run it

Needs Node 18+. There are no runtime dependencies; the devDependencies are only for build and test.

```sh
npm install && npm run build      # assemble dist/*.wasm from src/wat (wabt)
npm run serve                     # http://localhost:8080/  (sends the COOP/COEP headers needed for threads)
npm run build:pages               # the static site in _site/ (deployed by .github/workflows/pages.yml)
```

Open the page and pick a model: the default, Qwen3.5-0.8B Q8_0 (~0.8 GB), downloads once and is cached in
the browser. You can also drop a local `.gguf` file on the page, or put files in `models/`:

```sh
curl -L -C - -o models/Qwen3.5-0.8B-Q8_0.gguf \
  https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q8_0.gguf
```

Browsers:
- **Threads**: need cross-origin isolation, provided by `scripts/serve.mjs`; without it the engine falls back to one thread.
- **Relaxed SIMD and multi-memory**: Chrome/Edge and Firefox have both. Safari 27.2 has neither (the wasm engine runs its SIMD128 kernels), so models over 4 GiB need WebGPU there.
- **WebGPU**: Chrome/Edge, Safari 26, and Firefox on Windows and macOS. Firefox resolves GPU readbacks on a 100 ms device poll; the engine pokes the device while it waits, so its decode speed matches Chrome's.
- **Safari's per-tab memory limit** (~8–16 GB depending on RAM; GPU buffers included) closes the tab: models over the Safari budget (6 GB: Safari doesn't report the RAM size) are marked "Doesn't fit in Safari" and refused unless you choose "Try anyway". Qwen4-35B-A3B needs Chrome or Firefox.
- **Storage**: downloads are checked against the browser's storage quota first (Firefox allows a site ~10 % of the disk on a new profile); the error offers to delete other downloaded models, ask for persistent storage, or load a local file.

### Use the engine in your own page

```js
import { createEngine } from './src/js/engine.js';
const engine = await createEngine({ model: '/models/Qwen3.5-0.8B-Q8_0.gguf', backend: 'auto', onProgress: console.log });
for await (const ev of engine.generate([{ role: 'user', content: 'What is the capital of France?' }], { temperature: 0 })) {
  if (ev.type === 'token') document.body.append(ev.text);
}
```

Tool calling (`runAgent`), MCP (`connectMcp`) and image input are separate modules, loaded only when used. See
[docs/technical-notes.md](docs/technical-notes.md).

## Development

```sh
npm test               # kernels vs reference, forward pass vs a JS reference and llama.cpp, engine, UI (Playwright), security
npm run size           # per-module size report + budgets
npm run bench:compare  # llm.wasm vs wllama / llama.cpp / llm.asm on the same GGUF
npm run bench:kit -- --label my-pc   # the whole benchmark on this machine, from a clone (docs/independent-benchmarks.md)
npm run pack:bench     # portable benchmark kit for other machines (RTX 4090 laptop, Apple Silicon, ...)
npm run eval:run -- --model <gguf>   # model-quality evals: lm-evaluation-harness tasks, llm.wasm vs llama-server (docs/evals.md)
npm run eval:kl -- --model <gguf>    # fidelity vs llama.cpp: KL divergence / top-1 agreement on the same tokens
npm run bench:codegen -- --model <url>   # code-generation task set through the UI's Code mode (docs/code-mode.md)
npm run agent:webdriver -- --smoke --model <gguf>   # the model drives a browser over W3C WebDriver
```

| Where | What |
|---|---|
| `src/wat/llm.wat` | kernels + complete forward passes (Qwen3, Qwen3.5, Qwen4), composed per model at build time |
| `src/js/` | engine, GGUF loader, tokenizer, sampler, worker pool, WebGPU backend, tools / MCP, vision |
| `web/` | chat UI and benchmark pages |
| `scripts/` | build, dev server, benchmark harnesses, report generators |
| `docs/` | [white paper](docs/white-paper.md), [technical notes](docs/technical-notes.md) (architecture, every milestone, measurements), benchmark reports ([v2](docs/benchmark-report-v2.md), [v1: the pre-optimization baseline](docs/benchmark-report-v1.md)), [model-quality evals](docs/evals.md), [agent readiness](docs/agent-readiness.md) (browser-driving agent: capability audit + BrowserGym benchmark), [code mode + WebDriver agent](docs/code-mode.md), [parked ideas](docs/future-ideas.md) |

## Acknowledgements

- [llm.asm](https://github.com/alesha-pro/llm.asm) (MIT) for the design this ports.
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT): the reference for the GGUF quant formats and the
  Qwen3.5 / Qwen4 graphs, plus the numerical oracle and native baseline for the benchmarks.
- [wllama](https://github.com/ngxson/wllama) as the browser baseline.
- The [Qwen](https://huggingface.co/Qwen) models and chat templates.
- [unsloth](https://huggingface.co/unsloth) for the GGUF conversions.

See [NOTICE.md](NOTICE.md) for third-party material.

## License

[MIT](LICENSE) © 2026 siaf. Model weights are not included; they keep their own licenses (Qwen models: Apache-2.0).
