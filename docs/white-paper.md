---
title: "llm.wasm: Native-Class LLM Inference in the Browser, Written Directly in WebAssembly and WGSL"
subtitle: "A benchmarking and engineering report"
date: "Version 1, 8 December 2026 (repository state: main `80dba7a`). Pending sections will be filled in a follow-up update."
---

> **How this was built.** llm.wasm, its benchmark harnesses and this report were written by LLM coding agents under the maintainer's direction (§10). In the coordination logs this report cites (`docs/agent-log/`), "the user" is the maintainer; "leader", "board keeper" and "worker" are agent sessions.

> **Status.** Every number in this report comes from a file committed under `results/` or `docs/` in `siaf/llm-wasm`, and the file is cited next to the number. Measurements that are still running or not yet taken are marked **[PENDING]** and carry no numbers: the Intel + RTX 4090 laptop, a same-machine comparison with WebLLM and transformers.js, memory footprint and load time on the Mac, sustained and long-generation runs, tokenizer cost on large HTML pages, and browser-agent success rate and step latency (§7.8). They will be added in a follow-up update.

## Abstract

llm.wasm runs large language models locally in a web page. Its CPU engine is written directly in WebAssembly text (WAT) and its GPU engine in WGSL; it uses no C, Rust or Emscripten. A page loads one wasm module of 24–75 KB for its model. The engine reads GGUF files directly and runs Qwen3, Qwen3.5 (including image input) and Qwen4-35B-A3B, a 256-expert mixture-of-experts model with 35 GB of weights.

We compare it against native llama.cpp (build b13041) on the same machine and in the same session. On an Apple M4 Max in Chrome, WebGPU decode is 0.76–1.33× of llama.cpp Metal; the range spans seven models, not run-to-run variation. Qwen4-35B-A3B decodes at 73.2 tok/s against llama.cpp Metal's 72.7, with its 11.5 GB n-gram table on the GPU (a non-default setting; about 61 tok/s without it). The wasm CPU engine decodes the six dense models at 0.81–1.26× of llama.cpp's CPU backend, which ran at its default thread count. On an AMD Ryzen AI 7 laptop, CPU decode is 0.94× and iGPU decode 1.06× of native for Qwen3-0.6B. Section 7.1 discloses two asymmetries in the M4 comparison that favour llm.wasm.

Quality matches the native reference. Measured as KL divergence on every model file (on the wasm backend; on WebGPU for Qwen4 only) and two texts, llm.wasm's distance from llama.cpp CPU is 0.98–2.0× the distance between llama.cpp's own Metal and CPU kernels. Perplexity is within 1 % of llama.cpp for the dense models and within 2 % for Qwen4, the same distance as llama.cpp Metal. On Qwen4-35B-A3B, four lm-evaluation-harness tasks score the same as llama-server within one standard error.

The main gap is GPU prefill, at 0.46–0.66× of Metal across the seven models. It comes mostly from the platform: default WebGPU exposes no matrix units.

## 1. Executive summary

**Headline results**, each measured in one session against native llama.cpp b13041:

1. **GPU decode reaches native speed in the browser on Apple Silicon for most models.** On the M4 Max in Chrome 158, llm.wasm's WebGPU decode is at least 0.96× of llama.cpp Metal on 5 of 7 models, with a maximum of 1.33×. Qwen4-35B-A3B decodes at **73.2 tok/s versus 72.7** with the GPU memory budget set to "No limit", which puts its 11.5 GB n-gram table on the GPU; with the default budget it decodes at about 61 tok/s. The other two models, Qwen3-1.7B and Qwen3.5-2B (Q4_K_M), reach 0.76× and 0.88×. Chrome ran two passes and the table keeps the better one; using only the first pass gives 0.72–1.28× on the six dense models. (`results/kit-2026-12-08-m4-consolidated-summary.md`, `results/kit-2026-12-08-m4-ple-table.md`)
2. **The CPU engine is at the memory-bandwidth limit, like native code.** On the M4 Max the wasm engine decodes the six dense models at 0.81–1.26× of llama.cpp CPU, which ran at its default 12 threads (not always its fastest setting, §7.1), and runs 1.7–2.1× faster than wllama (the three models wllama ran), which is llama.cpp compiled to wasm. On the AMD laptop, Qwen3-0.6B decodes at 64.4 tok/s, against 68.4 for llama.cpp and 70.4 for llm.asm (hand-written x86 assembly). (`results/compare-2026-12-07-v2.md`)
3. **Long context: sparse attention (QSA) keeps CPU decode flat.** At 16K tokens of context, Qwen4-35B-A3B decodes on the wasm CPU engine at 34.9 tok/s, on par with llama.cpp CPU's 32.8 (single runs), while dense attention falls to 14.7 tok/s. On the AMD laptop, Qwen3-0.6B decodes 1.09× faster than llama.cpp CPU at 2K tokens of context, rising to 1.46× at 16K. (`results/qsa-depth-2026-12-08-m4.json`, `results/regimes-2026-12-07-v2.md`)
4. **A 35B MoE model runs in a browser tab, up to its 8-bit quant.** On the 128 GB M4 Max, Qwen4-35B-A3B Q8_0 (60 GB of files), UD-Q8_K_XL and UD-Q5_K_XL run on both WebGPU and the wasm CPU engine. Expert offload lets the model run on GPUs smaller than its weights: on an iGPU with a simulated 16 GiB budget it decodes at 6.9–9.7 tok/s depending on the prompt, against 12.7 with everything resident. (`results/quant-2026-12-08-m4-qwen4-largest.md`, `results/offload-2026-12-07.md`)
5. **Correctness matches the native reference.** Two checks compare llm.wasm with llama.cpp:
   - KL divergence to llama.cpp is close to llama.cpp's own Metal-versus-CPU floor: 0.98–2.0× of it (median about 1.25×), a range over eight model files on the wasm backend, Qwen4 on WebGPU, and two texts. Top-1 agreement is within 1.5 points of the floor.
   - On Qwen4-35B-A3B in Chrome (WebGPU), lm-evaluation-harness scores equal llama-server Metal within one stderr: GSM8K 96.0 vs 96.0, ARC-Challenge 96.8 vs 96.8, MMLU 88.3 vs 88.3, IFEval 84.0 vs 80.0.

   (`results/eval-2026-12-08-m4-summary.md`)

**Headline loss.** WebGPU prefill on the M4 Max is **0.46–0.66× of llama.cpp Metal** across the seven models. Matrix multiplications take 88–96 % of prefill GPU time in the two models profiled, and they run without matrix-unit (simdgroup) instructions, which default WebGPU does not expose. Tile tuning cannot close the gap; we measured every tile configuration the engine can select. (`results/prefill-2026-12-08-m4-webgpu.md`)

**Assessment.** The engine is in good shape. In chat-style decode it is at or near native speed on both machines measured, with the exceptions listed in §9: two mid-size Q4_K_M models on the GPU, long-context GPU decode on the M4, and CPU speed in Safari and Firefox. Prefill-heavy uses, such as agents reading long pages, meet the GPU prefill gap. Section 12 lists what remains: a third machine to bring up, the pending measurements, and three gaps for browser-agent use.

## 2. Introduction and motivation

Running a language model in the browser has three practical benefits:

- **Privacy.** Prompts, documents and images stay on the device.
- **No install.** A URL is the whole deployment. The model downloads once into the browser's origin-private file system (OPFS) and is reused.
- **Reach.** The same page targets any OS with a modern browser, on the CPU or the GPU. This report measured Chrome, Safari and Firefox on macOS, and Chrome / Chromium on Windows; Linux and Edge were not measured.

Browser inference has usually been treated as a compromise: slower than native, and limited to small models. WebLLM (Ruan et al., arXiv:2412.15803), built on compiler-generated kernels, reports up to 80 % of native performance on the same device. wllama compiles llama.cpp to wasm.

llm.wasm takes a different route. It ports the *design* of llm.asm, a bare-metal x86-assembly Qwen3 engine, to the web platform, writing the kernels directly in the two instruction sets a browser offers: WebAssembly SIMD and WGSL compute shaders.

This report asks three questions:

1. **Performance:** how close is llm.wasm to native llama.cpp on the same machine, measured in the same session?
2. **Correctness:** does its output match the native reference?
3. **Remaining gaps:** where is it still behind, and why?

**Not covered yet.** We have not yet benchmarked WebLLM or transformers.js on the same machines; that comparison is **[PENDING]** (§7.8). The 80 % figure above is the WebLLM paper's own claim, cited for context.

## 3. System design

![Figure 1. llm.wasm architecture.](img/white-paper/fig-architecture.svg)

**Two backends behind one API.** `createEngine({ backend: 'auto' | 'wasm' | 'webgpu' })` picks a backend at load time. Tokenizer, chat templates, sampler, constrained-decoding grammar and GGUF loader are plain JavaScript and are shared by both backends. (`README.md`, `docs/technical-notes.md` "Engine API")

**CPU backend (WAT, no compiler).**

- **Kernels.** int8 dot-product kernels come in three SIMD tiers, chosen when the page loads:
  - relaxed SIMD, using `i32x4.relaxed_dot_i8x16_i7x16_add_s`;
  - SIMD128;
  - scalar.

  Weights are repacked at load into 8-row groups ("Q8_0x8"), so one `v128` holds 4 rows × 4 columns and a single relaxed dot yields 4 row sums with no horizontal reduction. Prefill uses an 8-row × 4-token register block. K-quants accumulate whole 256-column superblocks in integers, with K-format activations (one int8 scale per 256 columns, as llama.cpp's Q8_K). (`docs/technical-notes.md` "Architecture", "K-quant prefill")
- **Lockstep workers.** Every Web Worker instantiates the same module on one shared `WebAssembly.Memory` and runs the same forward pass, meeting at atomic barriers. The design follows llm.asm's SMP scheme. Decode splits rows statically with work stealing. Results are bit-identical for any thread count. (`docs/technical-notes.md` "Architecture")
- **Multi-memory for models over 4 GiB.** Weights are spread over extra 32-bit memories, one weight-kernel module per memory (`wmem.wasm`). Qwen4-35B-A3B Q8_0 uses 10 memories. (`docs/technical-notes.md` "Multi-memory", `results/quant-2026-12-08-m4-qwen4-largest.md`)
- **Per-model modules.** The build emits one module per architecture × quant set × SIMD tier. The page reads the GGUF header first and fetches the smallest module that covers the file's tensor types.

**GPU backend (WGSL).**

- **Coverage.** The whole forward pass runs in WGSL, generated at load for the file's weight kinds. It has an f16 KV cache and speculative on-device greedy decoding.
- **Load-time autotune.** The engine picks the matvec shape and the prefill tiles per adapter.
- **Expert offload.** For MoE models larger than the GPU budget, a per-layer cache of expert slots stays on the GPU and the rest of the experts stay in RAM. A miss stops the pass, uploads the expert and resumes the pass.
- **GPU n-gram table.** An optional GPU copy of Qwen4's per-layer n-gram table (11.5 GB) lets the next decode step chain on the device.
- **Constrained decoding on the device.** Under a tool-call grammar, a masked argmax on the GPU picks among the allowed tokens and reads back 4 bytes per token instead of all logits (`2d17618`).

(`docs/technical-notes.md` "WebGPU backend", "Expert offload", `results/kit-2026-12-08-m4-ple-table.md`)

**Model features on both backends.**

- **QSA sparse attention** for Qwen4 at contexts above 2,048, implemented exactly as llama.cpp b13041 does it; the default context is 16K.
- **MTP speculative decoding**, using Qwen4's own draft block. It is adaptive: drafting turns off where it doesn't pay, and the greedy output is unchanged.
- **Vision encoders** for Qwen3.5 and Qwen4.

(`docs/agent-log/STATUS.md` items 12–14, `results/kit-2026-12-08-m4-mtp-adaptive.md`)

**Size.** The per-model wasm modules (relaxed SIMD + threads) measure as follows, from `npm run size` at `c75187d` (KB = 1024 B):

| Module | Raw | Brotli |
|---|---:|---:|
| `llm-qwen3-q8` (Q8_0) | 24.0 KB | 6.4 KB |
| `llm-qwen3-q4km` (Q4_K_M) | 34.6 KB | 8.0 KB |
| `llm-qwen35-q8` | 26.8 KB | 7.4 KB |
| `llm-qwen35-q3km5` (largest Qwen3.5) | 66.1 KB | 11.8 KB |
| `llm-qwen4exp-q4x` (Qwen4) | 75.1 KB | 15.4 KB |

- The WebGPU backend is a separate, lazily loaded module: 116.7 KB raw and 32.4 KB brotli. The minimal runtime JS is 89.3 KB raw and 31.3 KB brotli.
- For comparison, wllama 4.0.0 is 10,701 KB and the llama.cpp b13041 Windows CPU binaries are 16,478 KB (`docs/benchmark-report-v2.md` §5.5).
- See section 7.6 for how the size grew over time.

## 4. Models and formats

| Family | Models measured | Notes |
|---|---|---|
| Qwen3 | 0.6B, 1.7B | dense transformer |
| Qwen3.5 | 0.8B, 2B, 4B | Gated DeltaNet hybrid; image input (mmproj); XML tool calls |
| Qwen4 | 35B-A3B | 256 experts (top 8) plus a shared expert, hyper-connections, per-layer n-gram embeddings, QSA, MTP block, image input |

**Weight formats read from GGUF on both backends.** Q8_0, Q6_K, Q5_K, Q4_K_M, Q4_0, Q4_1, IQ4_XS, IQ4_NL, Q3_K and Q2_K are supported. The IQ1–IQ3 codebook formats are not; files that use them are rejected with the reason (`README.md`, `docs/agent-log/STATUS.md` item 7). For Qwen4, the largest quant that runs is Q8_0. Its per-layer n-gram table may be stored in IQ4_NL, Q6_K, Q8_0 or (since `b4e420f`) Q5_1, and an unsupported table type is rejected while the header is read. BF16 matrices are re-quantized to Q8_0 on the CPU and stored as f32 on the GPU (`results/quant-2026-12-08-m4-qwen4-largest.md`).

## 5. Methodology

We followed the benchmarking practice of the reports we studied (WebLLM, MLPerf Inference, Hoefler & Belli's twelve rules, vLLM, FlashAttention; see References):

- each ratio names its baseline;
- ratios are formed within one session;
- browser results are reported as medians with ranges (llama-bench reports the mean of its repetitions);
- speed is claimed only together with a correctness check.

### 5.1 Machines and software

| | Apple M4 Max | AMD laptop |
|---|---|---|
| CPU | Apple M4 Max, 16 cores (12P + 4E), ARM64 | Ryzen AI 7 PRO 350, 8 cores / 16 threads (4 Zen 5 + 4 Zen 5c), AVX-512 incl. VNNI |
| Memory | 128 GB unified LPDDR5 | 64 GB DDR5-5600 SO-DIMM (89.6 GB/s theoretical; 55.6 GiB visible to Windows) |
| GPU | 40-core Apple GPU (Metal WebGPU) | Radeon 860M iGPU, RDNA 3 (D3D12 / Vulkan WebGPU) |
| OS | macOS 27.2.1 | Windows 11 Enterprise 10.0.26300 + WSL2 |
| Browsers | Chrome 158, Safari 27.2, Firefox 161 | Chromium 159 (Playwright) and Chrome 158 |
| Native baselines | llama.cpp b13041 CPU (`-ngl 0`) and Metal (`-ngl 99`) | llama.cpp b13041 CPU and Vulkan; llama.cpp in WSL2; llm.asm `4329d9d` (llm.asm repository) in WSL2 |
| Browser baseline | wllama b12637-0b51bb2 | wllama 4.0.0 |

Sources: `results/kit-2026-12-08-m4-consolidated.md` "Machines", `docs/benchmark-report-v1.md` §2, `docs/benchmark-report-v2.md` §2.

**[PENDING: Intel + RTX 4090 laptop.]** A third machine has its own profile in the kit (`4090`) and its own role in the gate. It has an Intel mobile CPU, assumed to have AVX2 but not AVX-512, and an RTX 4090 Laptop GPU with 16 GB of VRAM. It will add four measurements:

- x86 AVX2-only correctness;
- NVIDIA WebGPU (D3D12) on Chrome and Edge;
- native llama.cpp CUDA and Vulkan baselines;
- Qwen4 expert offload at a 15 GB budget.

It has not joined yet (`docs/agent-log/COORDINATION.md` "Intel + RTX 4090 laptop").

### 5.2 Workload and metrics

**Workload.**

- Prompt: `bench/prompts/prompt-128.txt`, 128 tokens, raw.
- Generation: 128 greedy tokens with EOS ignored.
- Context: 2,048 in the kit and 4,096 in `scripts/compare.mjs`.

**Metrics.**

- **Decode tok/s** covers generated tokens 2–128.
- **Prefill tok/s** is 128 prompt tokens divided by the prefill time.
- Native llama.cpp is measured with `llama-bench` tg128 / pp128, 3 repetitions averaged, in both the kit and `scripts/compare.mjs`. `compare.mjs` also records llama-completion timings from a real generation; the report quotes them in brackets as `[gen …]` and they are lower (for example 64.3 against 68.4 tok/s decode for Qwen3-0.6B at 4 threads). Against them, llm.wasm's ratios would be higher.
- Thread counts: llm.wasm's `auto` tunes decode and prefill threads separately. The kit's native run sweeps threads only for Qwen3-0.6B and runs the other models at llama.cpp's default (12 threads on the M4 Max).

(`docs/benchmark-report-v1.md` §3, `results/kit-2026-12-08-m4-consolidated.md`)

**Long context.**

- Qwen3-0.6B decodes 32 tokens after a context prefilled to depth D (`scripts/regimes.mjs`).
- Qwen4 decodes 32 greedy tokens after the first D tokens of a book text (`scripts/depth-bench.mjs`).
- llama.cpp runs `llama-bench -d D -n 32` in the same session.

### 5.3 Harnesses

**AMD machine: `scripts/compare.mjs`.**

- Each run covers every thread count (1 / 4 / 8 / auto) and, within each, every engine. The engine order rotates from run to run.
- Before each measurement the harness waits until system CPU use falls below 10 %.
- Each engine is measured in 5 interleaved runs, and the median with its range is reported.

(`docs/benchmark-report-v2.md` §3.1)

**Other machines: the bench kit.** `npm run pack:bench` builds a self-contained zip, which contains:

- a browser page, `web/bench-kit.html`, with machine profiles (`minimal` / `4090` / `m4`);
- a resumable model downloader with SHA-256 checks;
- `scripts/native-bench.mjs`, which downloads the prebuilt llama.cpp b13041 for the platform;
- `scripts/kit-report.mjs`, which merges the results across machines.

For browser engines the kit reports the best thread count, as the median of 3 runs (2 for Qwen4). Its end-to-end test is `test/kit.e2e.mjs`. (`docs/agent-log/STATUS.md` item 9, `bench/RUNS.md`)

**Per-change A/B.** Every optimization is measured against its parent commit on the same machine in one session. The two builds alternate as A1 B1 A2 B2, with 3 runs each. Raw files are committed under `results/` (`docs/agent-log/COORDINATION.md` "Protocol", rule 6).

### 5.4 Comparison rules

1. **Ratios within a session.** Absolute numbers drift between sessions. On the M4 Max, the same llama.cpp b13041 CPU binary measured Qwen4 decode at 45.9, 32.4 and 35.7 tok/s in three sessions on one day. So every ratio here is formed within one session, and any figure that spans sessions is labelled. (`results/kit-2026-12-08-m4-qwen4-summary.md`, `results/kit-2026-12-08-m4-consolidated-summary.md`)
2. **Correctness first.** A speed number counts only if the engine's output is checked against the native reference (section 8).
3. **Losses are reported** in their own section (section 9), with the cause that was measured.
4. **Ranges are spans, not confidence intervals.** A ratio range such as "0.76–1.33×" spans models, thread settings, prompts or depths. The text next to each range says which. It is not an error bar. Where a single cell shows "median (min–max)", the range is over the repeated runs of that one configuration.

## 6. Related work

- **WebLLM / MLC-LLM** generates WebGPU kernels with the TVM compiler stack and reports up to 80 % of native performance (arXiv:2412.15803).
- **wllama** compiles llama.cpp to wasm and is our in-browser CPU baseline.
- **llama.cpp / ggml** is our native baseline and our numerical oracle.
- **llm.asm** is the x86-assembly design that llm.wasm ports to the web. It is our native x86 reference and runs only on x86 Linux; we ran it in WSL2.

llm.wasm differs from these engines in three ways:

- its kernels are written directly in WAT and WGSL rather than compiled from another language;
- its CPU and GPU engines are both first-class;
- its modules are tens of kilobytes rather than megabytes.

## 7. Results

### 7.1 Apple M4 Max: llm.wasm in Chrome vs native llama.cpp (same session)

The run used one HEAD (`ece7e80`), the full `m4` kit, and native llama.cpp CPU + Metal in the same session. In each cell below, decode / prefill are in tok/s.

| Model | llm.wasm CPU | llama.cpp CPU | CPU ratio | llm.wasm WebGPU | llama.cpp Metal | GPU ratio | wllama |
|---|---:|---:|---|---:|---:|---|---:|
| Qwen3-0.6B Q8_0 | 327.5 / 2308 | 275.2 / 2816 | 1.19× / 0.82× | 336.5 / 4864 | 351.8 / 8659 | 0.96× / 0.56× | 159.1 / 476 |
| Qwen3.5-0.8B Q8_0 | 251.9 / 1722 | 199.5 / 1641 | 1.26× / 1.05× | 365.4 / 4216 | 275.1 / 6342 | 1.33× / 0.66× | 132.1 / 363 |
| Qwen3-1.7B Q4_K_M | 163.6 / 629 | 158.3 / 700 | 1.03× / 0.90× | 185.5 / 2039 | 244.5 / 3388 | 0.76× / 0.60× | 97.2 / 196 |
| Qwen3.5-2B Q4_K_M | 128.1 / 554 | 133.9 / 621 | 0.96× / 0.89× | 177.1 / 1951 | 201.4 / 3062 | 0.88× / 0.64× | – |
| Qwen3.5-4B Q4_K_M | 53.5 / 178 | 66.1 / 256 | 0.81× / 0.70× | 90.3 / 858 | 94.2 / 1305 | 0.96× / 0.66× | – |
| Qwen3.5-4B Q8_0 | 49.2 / 231 | 49.1 / 346 | 1.00× / 0.67× | 86.7 / 921 | 79.4 / 1404 | 1.09× / 0.66× | – |
| **Qwen4-35B-A3B UD-Q4_K_M** | 47.4 / 210 | 35.7 / 153 | 1.33× / 1.37× | **73.2** / 402 | 72.7 / 865 | **1.01×** / 0.46× | – |

*Source: `results/kit-2026-12-08-m4-consolidated-summary.md` (raw files: `results/kit-browser-m4c-*.json`, `results/kit-native-m4-metal-2026-12-08T20-18-26-845Z.json`, `…T20-22-48-985Z.json`).*

**How the table was built.**

- **Two Chrome passes, one native pass (asymmetric).** Chrome ran two passes for all seven models and the table keeps each engine's better result per metric, so a cell can combine decode from one pass with prefill from the other. Native llama.cpp ran twice only for Qwen4 and once for the other six. Using only Chrome's first pass, the dense-model ratios are 0.72–1.28× on WebGPU and 0.75–1.26× on the CPU (for example Qwen3-1.7B WebGPU 176.0 tok/s, 0.72×; Qwen3.5-4B Q4_K_M CPU 49.7, 0.75×). The first pass ran in a slower machine state (`results/kit-2026-12-08-m4-consolidated-summary.md`).
- **Native threads (asymmetric).** llama.cpp CPU ran at its default 12 threads for six models. On Qwen3-0.6B, the one model swept, 8 threads decoded at 275.2 tok/s against 221.3 at 12 (`results/kit-native-m4-metal-2026-12-08T20-18-26-845Z.json`), so for the other models the CPU ratios may overstate llm.wasm. A sweep on all models is deferred.
- **Qwen4 settings.** The kit sets the GPU budget to "No limit", which turns on the 11.5 GB GPU n-gram table (§7.4); the app's default budget leaves it off on Macs. Adaptive MTP was on: it switches drafting off on WebGPU but keeps drafting on the wasm CPU engine, so the Qwen4 CPU ratio (1.33×) compares speculative with non-speculative decoding. With MTP off, the same-session ratio was 0.94× on the M4 Max at an older revision (`df05d0c`, before the PLE request fix; `results/kit-2026-12-08-m4-qwen4-summary.md`) and 1.05–1.07× on the AMD laptop (§7.2). We therefore leave Qwen4 out of the CPU decode range quoted in the abstract.
- **Background load.** Another application ran on the machine all day, so numbers move a few percent between passes.

![Figure 2. Ratios to llama.cpp on the M4 Max, same session. The Qwen4 CPU bar uses adaptive MTP (speculative) against non-speculative llama-bench.](img/white-paper/fig-m4-ratios.svg)

**Reading the table.**

- **WebGPU decode.** WebGPU decode is at least 0.96× of Metal on five models. The two Q4_K_M Qwen3 / Qwen3.5 models in the middle of the size range trail, at 0.76× and 0.88×.
- **CPU decode.** CPU decode ranges from 0.81× (Qwen3.5-4B Q4_K_M) to 1.26× (Qwen3.5-0.8B) on the dense models; Qwen4's 1.33× uses speculative decoding (see above).
  - The wasm engine scales to 8–12 threads.
  - On Qwen4, llama.cpp CPU was at its lower drift level in this session, 35.7 tok/s against 45.9 in a morning session (§5.4).
- **Prefill.** CPU prefill is 0.67–1.37× of llama.cpp CPU across the seven models. Batched MoE prefill makes Qwen4 the fastest relative case (MTP doesn't affect prefill). GPU prefill is the clear loss (section 9.1).
- **Against wllama.** On the three models wllama ran, the wasm engine decodes 1.68–2.06× faster than wllama, which runs on the same browser's wasm engine.

A per-model chart from the kit report, with every engine and browser on one axis:

![Figure 3. Qwen4-35B-A3B on the M4 Max, all engines (kit-report output).](../results/kit-2026-12-08-m4-consolidated-qwen4-35b-a3b-ud-q4_k_m.svg)

### 7.2 AMD Ryzen AI 7 + Radeon 860M

**Qwen3-0.6B Q8_0, one session per backend** (medians of 5 interleaved runs for the CPU rows and 3 for the GPU rows):

| Engine | Decode tok/s | Prefill tok/s |
|---|---:|---:|
| **llm.wasm CPU**, 4 threads / auto | **64.4** | 329 / **632** |
| llama.cpp native CPU, AVX-512, 4 threads / auto | 68.4 | 575 / 620 |
| llm.asm, native x86 asm, WSL2, 4 threads | 70.4 | 626 |
| wllama, 4 threads / auto | 40.7 / 45.3 | 111 / 186 |
| **llm.wasm WebGPU** (iGPU) | **108.1** | 1594 |
| llama.cpp Vulkan (iGPU) | 101.7 | 2737 |

*Sources: the CPU rows are from `results/compare-2026-12-07-v2.md`, the GPU rows from `results/compare-2026-12-07-webgpu.md`.*

- **CPU decode** is 0.94× of llama.cpp and 0.91× of llm.asm at 4 threads. All engines run at 40–45 GB/s, about half of the DRAM's theoretical 89.6 GB/s.
- **iGPU decode** is 1.06× of Vulkan; iGPU prefill is 0.58× of Vulkan. (`docs/benchmark-report-v2.md` §5.2, §6)

**Across models.** The table below is the AMD reference column of the consolidated kit report. Each model's row comes from one 2026-12-07 `compare-*.json` session, in which llm.wasm and llama.cpp were measured together (since `a8c3416`). Different models come from different sessions. Its Qwen3-0.6B CPU ratio (66.0 / 62.8 = 1.05×, threads auto, from the WebGPU session) differs from the 0.94× above (4 threads, another session); both are same-session ratios, and the difference is thread setting plus session drift. The prefill numbers for the 4-bit models and for Qwen4 predate two prefill optimizations of 2026-12-08, covered below the table.

| Model | wasm CPU decode ÷ llama.cpp CPU | WebGPU decode ÷ llama.cpp Vulkan | WebGPU prefill ÷ Vulkan |
|---|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 66.0 / 62.8 = 1.05× | 108.1 / 101.7 = 1.06× | 1594 / 2737 = 0.58× |
| Qwen3.5-0.8B Q8_0 | 54.9 / 53.9 = 1.02× | 86.5 / 75.7 = 1.14× | 1204 / 1884 = 0.64× |
| Qwen3-1.7B Q4_K_M | 37.2 / 37.5 = 0.99× | 53.4 / 59.9 = 0.89× | 628 / 831 = 0.76× |
| Qwen3.5-2B Q4_K_M | 29.2 / 29.0 = 1.01× | 41.8 / 47.6 = 0.88× | 559 / 653 = 0.86× |
| Qwen3.5-4B Q4_K_M | 14.8 / 14.2 = 1.04× | 20.1 / 20.7 = 0.97× | 230 / 330 = 0.70× |
| Qwen3.5-4B Q8_0 | 10.2 / 9.7 = 1.05× | – | – |
| Qwen4-35B-A3B | 12.1 / 11.6 = 1.04× | 12.0 / 11.8 = 1.02× | 59 / 152 = 0.39×¹ |

*Source: `results/kit-2026-12-08-m4-consolidated.md` (column "here: Ryzen AI 7 PRO 350 + Radeon 860M"). ¹ This session's WebGPU Qwen4 prefill predates the expert-major MoE prefill; the later code measured 112 tok/s in a separate session (`results/compare-2026-12-07-qwen4-summary.md`), which is not a same-session ratio.*

**Later prefill gains, each measured in one session on the AMD laptop.**

- **K-quant prefill** (`results/prefill-2026-12-08-kquant.md`) moved 4-bit CPU prefill to 0.66–0.80× of native llama.cpp, up from 0.57–0.73×. Both ranges span three models, three thread settings (4, 8, auto) and two prompt lengths (128 and 512 tokens).
  - Qwen3-1.7B Q4_K_M at 512 tokens: 297 against 372 tok/s, which is 0.80×.
  - Qwen3.5-0.8B Q4_K_M at 512 tokens: 613 against 791 tok/s, which is 0.78×.
- **Batched MoE prefill** (`results/prefill-2026-12-08-qwen4.md`) took Qwen4 wasm prefill from 14 to 83–86 tok/s at 128 tokens, which is 1.24–1.30× of llama.cpp CPU. At 512 tokens it runs at 70–71 tok/s, which is 0.88–0.90× of llama.cpp CPU. Each range spans two thread settings (8 and auto).
- **CPU gap check** (`results/kit-2026-12-08-amd-cpu-gap.md`, `636870c`; median of 2 interleaved runs): on six model files, wasm decode is 0.96–1.16× of llama.cpp CPU, a range over the six files and two thread settings (8 and auto). Q8_0 prefill is 0.93–1.17× and K-quant prefill 0.72–0.79×, over the same files, thread settings and two prompt lengths. See §9.3.
- **Qwen4 CPU decode rerun** (`results/kit-2026-12-08-amd-qwen4-wasm-decode.md`): in one session, wasm decodes Qwen4 at 12.3 tok/s against llama.cpp CPU's 11.5–11.7 (1.05–1.07×; the range spans llama.cpp's two runs, before and after the wasm runs). Both read about 2.9 GiB of weights per token, about 36 GB/s.

### 7.3 Long context

**Dense Qwen3-0.6B on the AMD laptop.** Decode at depth 2K / 8K / 16K:

| Engine | 2K | 8K | 16K |
|---|---:|---:|---:|
| llm.wasm | 46.3 | 24.3 | 13.3 |
| llama.cpp | 42.3 | 19.7 | 9.1 |
| llm.wasm ÷ llama.cpp | 1.09× | 1.23× | 1.46× |

*Source: `results/regimes-2026-12-07-v2.md`. Measured with 8 threads, 3 runs.*

One pass over a bf16 K/V cache serves both query heads of a GQA pair. Prefill falls off faster with prompt length than llama.cpp's: at 2,048 tokens it is 282 tok/s against 442, which is 0.64×.

**Qwen4-35B-A3B with QSA sparse attention** (Figure 4; MTP off, ctx 16,480):

![Figure 4. Qwen4 decode versus context depth, QSA vs dense.](img/white-paper/fig-qsa-depth.svg)

| Decode tok/s at depth | 2K | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| M4 Max, wasm, QSA | 37.6 | 35.3 | 35.2 | 34.9 |
| M4 Max, wasm, dense | 38.7 | 30.1 | 23.0 | 14.7 |
| M4 Max, llama.cpp CPU | 41.9 | 39.7 | 36.9 | 32.8 |
| M4 Max, WebGPU, QSA | 56.3 | 54.6 | 53.2 | 51.9 |
| M4 Max, WebGPU, dense | 60.3 | 53.5 | 55.3 | 52.0 |
| M4 Max, llama.cpp Metal | 67.8 | 71.7 | 70.9 | 66.8 |
| AMD, wasm, QSA | 10.7 | 10.8 | 10.8 | 10.7 |
| AMD, WebGPU, QSA | 11.3 | 11.3 | 11.2 | 11.0 |
| AMD, llama.cpp CPU | 10.6 | – | 10.3 | 10.2 |
| AMD, llama.cpp Vulkan | 12.8 | – | 12.1 | 12.4 |

*Sources: `results/qsa-depth-2026-12-08-m4.json` and `results/qsa-depth-2026-12-08.json`; one run per engine and depth. The tables in `results/kit-2026-12-08-m4-qwen4-summary.md` and in `docs/agent-log/STATUS.md` item 12 summarize them.*

**Findings.**

- **CPU.** With QSA, the wasm engine keeps decode almost flat, while dense attention falls 2.6× (M4) and 1.9× (AMD) from 2K to 16K. Against llama.cpp CPU it is slower at 2K–8K on the M4 and on par at 16K (34.9 against 32.8 on the M4 Max, 10.7 against 10.2 on the AMD laptop): single runs, 5–6 % apart, so within noise.
- **GPU.** On the M4 Max, attention is not the WebGPU bottleneck up to 16K: QSA and dense run at the same speed. WebGPU runs at 0.75–0.83× of Metal across the four depths (2K–16K). This run predates the GPU n-gram table, which later lifted short-context decode from 60.8 to 73.8 tok/s (§7.4). The long-context sweep has not been rerun since.
- **Agreement with llama.cpp.** At 8K, greedy output matches llama.cpp for all 131 characters on WebGPU and for 122 on wasm. At 4K every engine diverges within 4–11 characters on the M4, at a near-tie ("islands is" against "islets is"). No KL measurement covers long context yet: the fidelity checks in §8 use n_ctx 512, so they don't exercise QSA.

### 7.4 Qwen4-35B-A3B in the browser

**Decode on the M4 Max.** The first M4 kit run (`ee78aac`) decoded Qwen4 on WebGPU at 48.7 tok/s; the consolidated run reached 73.2. Each change behind that gain was measured as its own A/B (Figure 5):

![Figure 5. Qwen4 WebGPU decode per change, M4 Max.](img/white-paper/fig-qwen4-steps.svg)

1. **PLE rows in one request** (`e02977a`): the per-layer n-gram (PLE) rows for a token are read in one multi-range HTTP request instead of 16 single-range requests. Decode went from 49.8 to 60.9 tok/s (1.22×). (`results/kit-2026-12-08-m4-ple-reads.md`)
2. **n-gram table on the GPU** (`0885cb5`, `2951a52`): decode went from 60.8 to 73.8 tok/s (1.21×) with MTP off. The cost is 11.5 GB more GPU memory and about 5 s more load time. (`results/kit-2026-12-08-m4-ple-table.md`)
3. **Adaptive MTP** (`6c9bf88`): going from always drafting to adaptive raised decode from 62.4 to 70.4 tok/s. With the table on the GPU, a draft-and-verify cycle costs about 2.2 plain steps, so drafting is switched off on WebGPU. (`results/kit-2026-12-08-m4-mtp-adaptive.md`)

**MTP speculative decoding.** The pay-off depends on the hardware. On the AMD laptop, greedy MTP raised WebGPU decode by 15–27 % and wasm decode by 15–29 %; each range spans three prompts (prose, chat, code), one run each, with output identical to plain greedy (`docs/agent-log/STATUS.md` item 13, `results/mtp-spec-2026-12-08.json`). On the M4 Max, the adaptive policy keeps drafting on wasm, where a 2-token verification costs barely more than one step, and drops it on WebGPU.

**Largest quant on 128 GB.** Q8_0 (60 GB) and UD-Q8_K_XL (62 GB) both run, on WebGPU and on wasm, and so does UD-Q5_K_XL (43 GB) since `b4e420f`. The check is correctness and fit: llm.wasm is teacher-forced on llama.cpp's greedy output (3 prompts × 48 tokens) and we count top-1 agreement. The source file also lists decode speeds, but they come from a best-of-2 smoke run, so we don't report them as results.

| Quant | File GB | Backend | Top-1 vs llama.cpp Metal (of 144) | Peak GB |
|---|---:|---|---:|---:|
| UD-Q4_K_M (baseline) | 35.2 | WebGPU | 143 | 34 |
| UD-Q4_K_M (baseline) | 35.2 | wasm (7 memories) | 135 | 24 |
| UD-Q5_K_XL | 43.2 | WebGPU | 141 | 27 |
| UD-Q5_K_XL | 43.2 | wasm (8 memories) | 137 | 27 |
| UD-Q6_K | 50.9 | WebGPU | 144 | 29 |
| UD-Q6_K | 50.9 | wasm (8 memories) | 135 | 28 |
| Q8_0 | 60.0 | WebGPU | 140 | 37 |
| Q8_0 | 60.0 | wasm (10 memories) | 136 | 37 |
| UD-Q8_K_XL | 62.3 | WebGPU | 144 | 44 |
| UD-Q8_K_XL | 62.3 | wasm | 136 | 37 |

*Source: `results/quant-2026-12-08-m4-qwen4-largest.md`. Peak = the `phys_footprint_peak` of the Chrome GPU process (WebGPU) or renderer (wasm). llama.cpp's own CPU and Metal outputs diverge at tokens 4–12 on two of the prompts, so exact agreement is not expected. On WebGPU, which keeps float activations, the largest logit gap at a miss is 0.43; on wasm, which quantizes activations to int8 as llama.cpp CPU does, it is up to 1.84, the same range for every quant.*

- **BF16 (113 GB)** brings no gain: WebGPU stores BF16 as f32, and wasm re-quantizes it to Q8_0.
- **UD-Q5_K_XL** stores its n-gram table as Q5_1. Before `b4e420f` it loaded 43 GB and then failed at the first token. The engine now checks the table type while it reads the header, on both backends, and reads Q5_1 rows (tested against gguf-py).
- **Wasm is not the size limit.** Q8_0 uses 10 of the 4 GiB memories; Chrome reserved 125 before refusing. RAM and the supported kernel types are the limits.
- **Safari** runs no Qwen4 quant (§7.5).

**GPUs smaller than the model (AMD iGPU, budget simulated).** The iGPU shares RAM with the CPU, so the budget is simulated and a cache miss is a host copy, not a PCIe transfer. All budgets produce the same 128 greedy tokens as the all-resident path, and the same top-5 logits. Decode tok/s, median of 2 runs:

| GPU budget | Kit prompt | Chat / code prompt | Decode hit rate (kit / chat) |
|---|---:|---:|---:|
| all resident | 12.7 | 12.8 | – |
| 16 GiB | 9.7 | 6.9 | 98.5 % / 97.0 % |
| 12 GiB | 7.5 | 6.1 | 96.2 % / 93.3 % |
| 8 GiB | 3.4 | 4.0 | 85.5 % / 83.9 % |

*Source: `results/offload-2026-12-07.md`. For reference, llama.cpp Vulkan with its experts of the first 0 / 20 / 40 layers in RAM (`-ncmoe`) decoded at 12.5 / 10.9 / 8.9 tok/s on the same machine, in another session (`docs/agent-log/STATUS.md` item 8); its split is by layer, not by budget, so the two are not directly comparable.*

The real 16 GB discrete-GPU case is the Intel + RTX 4090 laptop's item, **[PENDING]**.

**Images (AMD laptop).** A newspaper photo becomes 300 image tokens.

- Time to first token (TTFT), image plus question: llm.wasm WebGPU 3.9 s against llama.cpp Vulkan 3.0 s (0.77×), and llm.wasm wasm 15.6 s against llama.cpp CPU 9.3 s (0.60×). The image encode alone takes 1.36 s on WebGPU and 6.8 s on wasm.
- Greedy output matches llama.cpp CPU for 32 of 32 tokens on this photo. On three synthetic images both backends fork at near-ties, as llama.cpp Vulkan also does against llama.cpp CPU.

(`docs/agent-log/STATUS.md` item 14)

### 7.5 Browsers

![Figure 6. Decode by browser on the M4 Max (solid: WebGPU, light: wasm CPU; black line: llama.cpp Metal).](img/white-paper/fig-m4-browsers.svg)

| Model (M4 Max, `ece7e80`) | Safari WebGPU | Safari CPU | Firefox WebGPU | Firefox CPU |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 319.6 / 4236 | 186.7 / 351 | 319.3 / 3941 | 323.4 / 984 |
| Qwen3.5-0.8B Q8_0 | 314.6 / 3419 | 158.0 / 306 | 325.0 / 2993 | 244.3 / 897 |
| Qwen3-1.7B Q4_K_M | 174.8 / 1757 | 67.1 / 91 | 167.5 / 1772 | 113.3 / 317 |
| Qwen3.5-2B Q4_K_M | 166.2 / 1641 | 54.1 / 89 | 170.7 / 1574 | 91.9 / 303 |
| Qwen3.5-4B Q4_K_M | 86.4 / 744 | 25.9 / 34 | 84.2 / 693 | 44.2 / 117 |
| Qwen3.5-4B Q8_0 | 85.7 / 803 | – (over 4 GiB, no multi-memory) | 84.7 / 752 | 52.7 / 129 |
| Qwen4-35B-A3B | refused ("Doesn't fit in Safari") | – | 62.2 / 350 | 42.0 / 129 |

*Source: `results/kit-2026-12-08-m4-consolidated-summary.md`. Cells are decode / prefill tok/s.*

- **WebGPU** decode in Safari and Firefox is within 14 % of Chrome for the dense models; the largest gap is Safari on Qwen3.5-0.8B, at 314.6 against 365.4 tok/s. For Qwen4, Firefox reaches 62.2 tok/s against Chrome's 73.2.
- **Safari CPU** runs the SIMD128 kernels: Safari 27.2 has no relaxed SIMD and no multi-memory, so wasm models over 4 GiB need WebGPU there.
  - Safari reports 8 hardware threads on the 16-core M4. Letting the autotune try 6 and 8 decode threads raised Qwen3-0.6B from 119–124 to 193–209 tok/s. (`results/kit-2026-12-08-m4-safari-threads.md`)
- **Safari's per-tab memory limit.** A probe page found that Safari closes a tab when its WebContent process passes about 16 GB on this Mac. That matches WebKit's rule: 15 GB + 1 GB per page above 16 GB of RAM, else 7 + 1 GB. The engine therefore refuses models over a Safari budget (6 GB by default) instead of letting the tab crash. (`results/kit-2026-12-08-m4-safari-memprobe.md`)
- **Firefox** used to be capped by a 100 ms GPU device poll. Its first M4 run measured exactly 20.2 / 10.0 tok/s, the poll rate. A readback poller that pokes the device fixed it: Qwen3-0.6B now decodes at 315–318 tok/s and Qwen4 at 56–61. (`results/kit-2026-12-08-m4-firefox-checks.md`, `results/readback-2026-12-08-*`)
- **Firefox storage.** A storage-quota preflight now reports "needs 36 GB, this browser allows this site 11 GB" before any download starts.

### 7.6 Module size

![Figure 7. Code size at v2 (Qwen3 Q8_0 only, before 4-bit and new architectures), from report v2.](img/v2-code-size.svg)

Unrolled kernels doubled the v1 module, from 11.2 KB to 22.0 KB. Everything needed to load a GGUF and generate (wasm plus minified JS) was 62.4 KB raw and 20.5 KB brotli at v2 (`docs/benchmark-report-v2.md` §5.5). The modules have grown with each new quant set and architecture, as tabulated in section 3. At `c75187d`, `npm run size` reports 125.3 KB raw and 39.2 KB brotli for the largest Qwen3 module plus the minimal runtime JS. Size budgets are enforced by `test/size.test.js`.

### 7.7 Browser-agent readiness (capability audit; timing pending)

`docs/agent-readiness.md` (`a5a84ff`) audits llm.wasm as the engine of a local agent that operates web pages, for example inside an embedding browser. It is an audit of capabilities against what such a host needs, with code references. It contains no timings yet.

**Supported:** streaming with abort; tool calls with schema-constrained decoding (JSON and the Qwen3.5 / Qwen4 XML call format; element ids as an `enum`); multi-turn KV prefix reuse; long context to 16K with QSA; screenshots through the vision encoders; deterministic greedy decoding; per-step telemetry; running in a dedicated Worker.

**Gaps found, by severity in the audit:**

- **High, now fixed: constrained decoding on WebGPU** (`2d17618`). Each constrained token used to read all logits back to JavaScript (about 1 MB per token on Qwen4) and turned off the speculative next step. Now the grammar's allowed tokens go to the GPU as a bitset, a masked argmax reads back 4 bytes, and tokens the grammar forces are taken without computing their logits (9 of the 28 steps of an XML tool call). Tests check that every path produces the same tokens. The before / after timing is **[PENDING]**.
- **High for multi-tab agents: one engine serves one conversation at a time.** There is one KV cache, 3–4 recurrent-state slots, and calls are serialized, so interleaved agents evict each other's prefix.
- **Medium (provisional): prefix reuse on hybrid models.** When the page changes every step, Qwen3.5 / Qwen4 resume only from a checkpoint, so only the system prompt and tools are reused.
- **Medium: context overflow.** A prompt that doesn't fit returns `stopReason: 'ctx'`; there is no truncation policy.

The three open gaps are on the board as user-approved Mac items (`docs/agent-log/COORDINATION.md`).

**Host engines.** For Qwen4 the practical host is a Chromium page. WebKit caps a tab at about 16 GB (§7.5), below Qwen4's footprint, and Servo 0.8 has threads disabled.

**Benchmark.** A BrowserGym MiniWoB++ harness (`scripts/agent-bench/`, 31 tasks in five families) runs the same OpenAI-style endpoint against llm.wasm in Chrome and against llama-server. So far it has only run smoke tests on Qwen3-0.6B. Success rate, steps and per-step latency on Qwen4 are **[PENDING]**.

### 7.8 Pending measurements

These are running or scheduled (`docs/agent-log/COORDINATION.md`, Mac and Intel lanes). This report quotes no numbers for them; a follow-up update will add them.

- **[PENDING] Intel + RTX 4090 laptop:** x86 AVX2, NVIDIA WebGPU, llama.cpp CUDA / Vulkan, expert offload at 15 GB (§5.1).
- **[PENDING] WebLLM and transformers.js** on the same machines and models where they overlap.
- **[PENDING] Memory footprint and load time on the Mac** (the model lifecycle benchmark; so far measured only on the AMD laptop, §9.4).
- **[PENDING] Sustained and long-generation runs** (thermal behaviour, decode over thousands of tokens).
- **[PENDING] Tokenizer cost and large HTML pages:** encode throughput up to about 256K tokens, share of time to first token, main-thread blocking.
- **[PENDING] Browser-agent success rate and step latency** on Qwen4, and the constrained-decoding before / after timing (§7.7).

## 8. Correctness and quality

Five checks compare llm.wasm with llama.cpp:

| Check | Result | Source |
|---|---|---|
| Greedy equality vs llama.cpp (oracle fixtures in `npm test`) | All five engines (llm.wasm, wllama, llama.cpp Windows / WSL2, llm.asm) produce the same first 64 tokens on the benchmark prompt. Qwen3.5 32/32 tokens vs llama.cpp. Qwen4 = llama.cpp on 24 tokens (code prompt) on both backends | `results/compare-2026-12-07-v2.md`, `docs/agent-log/STATUS.md` items 4, 6 |
| Perplexity vs `llama-perplexity` | Within 1 % on the dense-model files; within 2 % for Qwen4 on WebGPU (see the fidelity table). Example: Qwen3-0.6B Q2_K 43.219 vs 43.634 after the K-quant prefill change (−0.95 %; it was −2.1 % before) | `README.md`, `docs/technical-notes.md` "K-quant prefill", `results/quant-2026-12-07-lowbit.md` |
| KL divergence / top-1 agreement, same token ids, every model file | At llama.cpp's own Metal-vs-CPU floor (see table) | `results/eval-2026-12-08-m4-summary.md` (`abddc8d`) |
| Task evals (lm-evaluation-harness 0.4.13 through both servers) | Qwen4: equal within one stderr on four generative tasks; 13 of 496 docs differ in right / wrong (8 in llm.wasm's favour, 5 in llama-server's; exact sign test p = 0.58). Small models: 3 of 214 differ | `results/eval-2026-12-08-m4-summary.md` |
| Qwen4 large quants, teacher-forced on llama.cpp Metal output | 140–144 / 144 top-1 on WebGPU and 135–137 / 144 on wasm, a range over five quants | `results/quant-2026-12-08-m4-qwen4-largest.md` |

**Fidelity on every model file** (the "Minimal" eval matrix, `abddc8d`). KL(llama.cpp CPU ‖ other) is the mean per position on the same token ids, with n_ctx 512 and the second half of each chunk scored. "Floor" is llama.cpp Metal against the same CPU base: the spread between two correct kernel sets for one file. Alice is 2,805 positions; Beagle is 11,220 (Qwen4: 2,805). Cells are KL / top-1.

| Model | Backend | Alice: llm.wasm | Alice: floor | Beagle: llm.wasm | Beagle: floor | PPL Beagle, llm.wasm / llama.cpp CPU |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | wasm | 1.87e-3 / 96.9 % | 1.57e-3 / 97.0 % | 1.57e-3 / 97.6 % | 1.42e-3 / 97.8 % | 27.54 / 27.49 |
| Qwen3-1.7B Q8_0 | wasm | 4.54e-3 / 97.0 % | 3.43e-3 / 97.1 % | 1.67e-3 / 97.8 % | 1.34e-3 / 98.2 % | 19.56 / 19.44 |
| Qwen3-1.7B Q4_K_M | wasm | 2.45e-2 / 92.4 % | 1.61e-2 / 93.9 % | 1.07e-2 / 94.6 % | 7.24e-3 / 95.5 % | 19.74 / 19.62 |
| Qwen3.5-0.8B Q8_0 | wasm | 9.81e-4 / 98.0 % | 7.82e-4 / 98.0 % | 9.12e-4 / 98.2 % | 7.20e-4 / 98.5 % | 20.29 / 20.25 |
| Qwen3.5-2B Q4_K_M | wasm | 2.01e-2 / 93.9 % | 1.58e-2 / 94.4 % | 3.78e-3 / 96.2 % | 3.21e-3 / 96.7 % | 15.19 / 15.18 |
| Qwen3.5-4B Q4_K_M | wasm | 2.72e-2 / 95.2 % | 2.54e-2 / 95.7 % | 2.36e-3 / 97.2 % | 2.41e-3 / 97.2 % | 11.77 / 11.77 |
| Qwen3.5-4B Q8_0 | wasm | 6.18e-3 / 97.8 % | 4.49e-3 / 98.3 % | 5.49e-4 / 98.6 % | 5.07e-4 / 98.7 % | 11.63 / 11.63 |
| Qwen4-35B-A3B UD-Q4_K_M | wasm | 9.22e-3 / 99.4 % | 4.59e-3 / 99.5 % | 5.46e-2 / 90.4 % | 5.34e-2 / 90.1 % | 10.25 / 10.16 |
| Qwen4-35B-A3B UD-Q4_K_M | WebGPU | 6.00e-3 / 99.5 % | (same) | 5.42e-2 / 91.0 % | (same) | 10.35 / 10.16 |

*Source: `results/eval-2026-12-08-m4-summary.md`; raw data `results/eval-kl-2026-12-08-m4-*`.*

- llm.wasm's KL is 0.98–2.0× the floor (1.0–1.5× on Beagle), a range over the nine rows and both texts; 17 of the 18 ratios are above 1.0 and the median is about 1.25×. So llm.wasm is close to the floor, slightly above it. Top-1 agreement is within 1.5 points of the floor.
- **Coverage.** The dense models were checked on the wasm backend only. On WebGPU only Qwen4 was checked; dense-model WebGPU fidelity rests on greedy equality and the top-5 logit tests in `npm test`, and a KL check is deferred.
- The Qwen4 floor itself is loose on Beagle (90.1 % top-1, because of MoE routing near-ties), so passing it is a weaker test than on the dense models.
- The largest ratios are on Alice for the larger models, which have nearly memorized that public-domain text (Qwen4 PPL about 1.05), so a few confident tail tokens dominate the mean.
- Q4_K_M rows have a higher floor than Q8_0 rows because llama.cpp CPU quantizes activations to Q8_K for K-quants.
- Perplexity on Beagle is within 1 % of llama.cpp CPU for the dense models. For Qwen4 it is within 2 % (0.9 % on wasm, 1.9 % on WebGPU), the same distance as llama.cpp Metal.

**Task benchmarks on Qwen4-35B-A3B UD-Q4_K_M.** lm-evaluation-harness 0.4.13 sent the same tasks and byte-identical prompts to llm.wasm WebGPU in Chrome and to `llama-server -ngl 99` (Metal). Settings: greedy, thinking off, GGUF chat template, the first N documents per task (about half the standard limits).

| Task (shots) | Docs | llm.wasm WebGPU | llama-server Metal | Both right / only llm.wasm / only llama-server |
|---|---:|---:|---:|---:|
| GSM8K CoT (8-shot), strict match | 125 | 96.0 ± 1.8 | 96.0 ± 1.8 | 119 / 1 / 1 |
| ARC-Challenge, chat (0-shot) | 125 | 96.8 ± 1.6 | 96.8 ± 1.6 | 121 / 0 / 0 |
| MMLU (5-shot, 3 per subject) | 171 | 88.3 ± 2.5 | 88.3 ± 2.5 | 149 / 2 / 2 |
| IFEval, prompt-level strict | 75 | 84.0 ± 4.3 | 80.0 ± 4.6 | 58 / 5 / 2 |

*Source: `results/eval-2026-12-08-m4-summary.md` §2. Two log-likelihood tasks ran on llm.wasm only (llama-server b13041 returns no prompt log-probs) and are not compared here.*

Every task difference is within one stderr. A paired test on the documents where the engines disagree finds no difference either: 8 against 5 overall (exact sign test p = 0.58), and 5 against 2 on IFEval (p = 0.45). The answer text still differs between engines, because greedy decoding forks at near-ties: byte-identical answers range from 3 of 75 on long IFEval answers to 164 of 171 on short MMLU answers. The Qwen4 model card publishes no comparable non-thinking GSM8K / MMLU / IFEval numbers, so we don't compare with vendor scores.

**Small-model smoke suite** (wasm CPU vs llama-server CPU). On Qwen3-0.6B and Qwen3.5-0.8B the engines disagree on right / wrong for 3 of 214 documents, all in llm.wasm's favour. The subsets are 10–57 documents (stderrs ±10–17 points), so they show parity only, not model quality.

**Cross-architecture verification.** A shared kernel or hot-path change counts as done only after the other architectures verify it at that SHA or later. Each verifier runs the full `npm test` and a targeted check (`docs/agent-log/COORDINATION.md` "Cross-architecture acceptance gate"):

- **Mac:** ARM64, plus x86 V8 under Rosetta 2, which has no AVX and no FMA.
- **AMD:** native x86 with AVX-512.
- **Intel:** x86 AVX2 without AVX-512, plus NVIDIA WebGPU. **[PENDING]**

The x86-versus-ARM hazard is specific to relaxed SIMD. `relaxed_dot_i8x16_i7x16` is deterministic only when operand b stays in [0, 127]:

- V8 on x86 lowers it to `pmaddubsw` / `vpdpbusd`, which treat b as unsigned.
- On ARM it becomes `sdot`, which is signed × signed.

The default kernel uses the sign trick (|x| and sign(x)·w), which is exact on both. A load-time probe enables a signed-only kernel only where the dot is signed, the kernel matches the scalar kernel bit for bit, and it wins a micro-benchmark. (`docs/technical-notes.md` "Architecture")

The gate caught **three ARM-only correctness bugs**, all uninitialized memory that happened to be zero on x86 (`3d234fe`, `778d2f2`, `182a6e5`; `docs/agent-log/COORDINATION.md` "Done"):

- the model descriptor was not initialized before optional fields were set;
- the arena scratch used by signed-kernel qualification was not cleared;
- the layer records were not zeroed.

## 9. Where llm.wasm loses, and why

### 9.1 GPU prefill (0.46–0.66× of Metal on the M4 Max)

A per-kernel profile using timestamp queries shows where the time goes:

- matrix multiplications are 88–96 % of prefill GPU time;
- they run at 3.6–8.3 TFLOPS, using dequantize-to-f16 tiles and scalar f32 accumulation;
- every tile configuration the engine can select is within −27 % to +6 % of the autotuned default.

llama.cpp's Metal kernels use simdgroup matrix instructions, which default WebGPU does not expose. (`results/prefill-2026-12-08-m4-webgpu.md`)

**What would close the gap.** Chrome's experimental subgroup-matrix extension (behind `--enable-unsafe-webgpu`) beat the production matmul by 10–54 % in TFLOPS per projection. That projects to prefill at about 0.74–0.80× of Metal, an upper bound. Two limits apply:

- Metal offers only f32→f32 and f16→f16 configurations, and f16 accumulation is too inaccurate: 0.5–3.2 % relative error.
- Safari and Firefox don't expose the extension.

So the experiment is parked until Chrome ships the extension unflagged. (`results/subgroup-matrix-2026-12-08-m4.md`)

**What remains unexplained.** The profile covers Qwen3-0.6B and Qwen3-1.7B only; Qwen4, the worst case at 0.46×, was not profiled. Even the subgroup-matrix upper bound leaves at least 20 % of the gap, so the platform explains most of it, not all.

### 9.2 Mid-size Q4_K_M models on the GPU (0.76–0.88× of Metal decode)

Two decode results stand out on the M4 Max:

- Qwen3-1.7B Q4_K_M: 185.5 against 244.5 tok/s;
- Qwen3.5-2B Q4_K_M: 177.1 against 201.4 tok/s.

Subgroup reductions in the matvec showed no win on Metal against the autotuned configuration (`results/subgroup-matvec-2026-12-08-m4.md`). We have not identified a remaining lever for these two models.

### 9.3 CPU prefill on K-quants, and one ARM decode gap

On the M4 Max, CPU prefill is 0.67–0.90× of llama.cpp CPU, a range over the five models other than Qwen3.5-0.8B and Qwen4, and CPU decode of Qwen3.5-4B Q4_K_M is 0.81×. A same-session measurement on the AMD laptop separated two effects (`results/kit-2026-12-08-amd-cpu-gap.md`, `636870c`):

- **Decode has no gap on x86.** It is 0.96–1.16× of llama.cpp CPU over six files and two thread settings, and Qwen3.5-4B Q4_K_M is at 1.06–1.09×. So the M4's 0.81× appears specific to ARM; it was not profiled on ARM. It is parked: on Macs the recommended path is WebGPU, which decodes that model at 90.3 tok/s against Metal's 94.2.
- **The prefill gap is limited to K-quant files.** Q8_0 files prefill at 0.93–1.17× and K-quant files at 0.72–0.79×, the same on Qwen3 as on Qwen3.5, so the Gated DeltaNet path (8 % of prefill time) is not the cause. The cause is the per-thread rate of the int8 dot product. Wasm SIMD is 128-bit, so `relaxed_dot` does 16 int8 MACs per instruction; AVX-512 VNNI does 64. The same limit explains why llm.asm's AVX2 kernel is still 1.35× faster at 8 threads (`docs/benchmark-report-v2.md` §6).

The item was closed with no code change (`docs/agent-log/COORDINATION.md`). The AMD result does not fully explain the M4: there, Q8_0 files also trail in prefill (Qwen3.5-4B Q8_0 0.67×, Qwen3-0.6B Q8_0 0.82×), so the cause on ARM is not established.

### 9.4 Load time

On the AMD laptop:

- llama.cpp mmaps a warm Qwen4 file in 6.5 s;
- llm.wasm copies and repacks 22 GB into wasm memories in 28–30 s, or into GPU buffers in 24 s.

(`results/compare-2026-12-07-qwen4-summary.md`) For Qwen3-0.6B the load from a local `File` takes 0.5 s against llama.cpp's 0.25 s (`docs/benchmark-report-v2.md` §6). Load time and memory footprint on the Mac are **[PENDING]** (§7.8).

### 9.5 CPU speed depends on the browser

On the M4 Max the wasm engine runs very differently across browsers (`results/kit-2026-12-08-m4-consolidated-summary.md`). For Qwen3-0.6B Q8_0:

- **Safari** decodes at 186.7 tok/s and prefills at 351 against Chrome's 327.5 / 2308 (0.57× and 0.15×). Safari 27.2 has no relaxed SIMD, so it runs the SIMD128 kernels, and it caps the thread pool at 8.
- **Firefox** decodes at about Chrome's speed (323.4) but prefills at 984 (0.43×).

WebGPU decode is close to Chrome's in both browsers (§7.5), so on Safari and Firefox the GPU backend is the recommended path (`docs/best-settings.md`).

## 10. Engineering process and lessons

**Timeline.** Between 2026-12-06 and 2026-12-08 the project went through these milestones (`git log`, `docs/agent-log/STATUS.md`):

- the Qwen3 engine and its benchmark harness;
- the v2 optimization pass;
- 4-bit and low-bit weights;
- the WebGPU backend;
- Qwen3.5 with vision and tools;
- multi-memory;
- Qwen4-35B-A3B with expert offload, QSA, MTP and vision;
- the multi-machine bench kit, quality evals and the browser-agent audit.

At `80dba7a`, `main` has 298 commits: 62 on 2026-12-06, 84 on 2026-12-07 and 152 on 2026-12-08.

**Multi-machine coordination through the repository.** Since 2026-12-08, AI coding agent sessions on several machines work on `main` at the same time under a written protocol (`docs/agent-log/COORDINATION.md`):

- **Roles.** A leader session owns the backlog and acceptance. A board-keeper session applies the leader's decisions. Each worker session works on one machine and has a lane: AMD owns the shared WAT kernels and x86; the Mac owns Apple/Metal tuning, Safari and ARM correctness.
- **Pushes.** Fast-forward only.
- **Evidence.** A performance claim needs same-session A/B data under `results/`.
- **Gate.** Shared changes stay "done, verifying" until every architecture signs the verification table with the SHA it tested.
- **Privacy.** A test forbids hostnames and local paths in tracked files.

**Lessons, each backed by a committed record.**

1. **Uninitialized memory showed up only on ARM.** Three bugs (§8) passed every x86 test because the dirty arena happened to be zero there. Verifying on a second architecture is not optional.
2. **Safari OPFS dropped the last partial download chunk.** `write(view)` writes the whole underlying buffer; `ee78aac` fixes it with a copy.
3. **A timer-bound measurement looks like a real number.** Firefox reported exactly 20.2 and 10.0 tok/s, the rate of its 100 ms device poll. The kit now flags timer-bound runs by comparing wall-clock decode with the per-token rate. (`results/kit-2026-12-08-m4-firefox-checks.md`)
4. **Compare against the tuned baseline.** A subgroup-reduction prototype first showed +3–6 % decode. The comparison was against the matvec's untuned default; against the configuration the autotune actually picks, the gain vanished. (`results/subgroup-matvec-2026-12-08-m4.md`)
5. **Benchmark order matters.** Running the in-cache kernel micro-benchmark first in a page depressed the next prefill numbers by about 20–25 %. The regimes driver now runs it last. (`docs/benchmark-report-v2.md` §3.1)
6. **Native baselines drift too.** The same llama.cpp binary measured Qwen4 CPU decode at 45.9, 32.4 and 35.7 tok/s across sessions on one day. Only same-session ratios are claims. (§5.4)
7. **Measure limits, don't infer them.** A first reading put Safari's per-tab limit at about 8 GB; that was a misread notification threshold. The probe page measured about 16 GB, which matches WebKit's source. (`results/kit-2026-12-08-m4-safari-memprobe.md`, `docs/agent-log/COORDINATION.md`)
8. **Tests that use wall-clock timing fail under load.** The adaptive-MTP policy tests failed under the full AMD suite. They now use an injected clock and pass 10 / 10 under a 16-process CPU burn (`4f936b4`).

## 11. Threats to validity

- **Two machines.** All results come from one Apple Silicon laptop and one AMD laptop. NVIDIA and Intel hardware are not yet measured **[PENDING]**.
- **Missing comparisons.** WebLLM and transformers.js have not been measured on the same machines yet **[PENDING]**; wllama is the only other browser engine in the tables.
- **Session drift.** Absolute tok/s moves between sessions, for native engines as well: by ±5–15 % on the AMD laptop (`docs/benchmark-report-v2.md` §3.3), and by up to 29 % for llama.cpp CPU on Qwen4 on the M4 Max (§5.4).
  - Ratios are formed within sessions.
  - In the AMD cross-model table (§7.2) each row is one session, but different rows come from different sessions.
  - The step chart (Figure 5) shows one A/B per change, not one session.
- **Shared machines.** Another application ran on the M4 Max during the consolidated run and several A/B runs. Wasm numbers in `results/kit-2026-12-08-m4-mtp-adaptive.md` vary by ±15 % within each arm.
- **Asymmetric measurement.**
  - On the M4 Max, Chrome's two passes against one native pass, and llama.cpp CPU at a fixed 12 threads against llm.wasm's tuned threads, both favour llm.wasm (§7.1). Qwen4's CPU ratio compares adaptive MTP with non-speculative llama-bench.
  - The headline Qwen4 WebGPU figure needs a non-default GPU budget ("No limit"), which adds 11.5 GB of GPU memory.
  - Native numbers in both harnesses come from `llama-bench`, which runs pp128 and tg128 as separate tests at positions 0–127. The browser engines generate for real at positions 128–255.
  - The kit reports each browser engine's best thread count separately for decode and for prefill. So decode and prefill can come from different thread counts; for example, Firefox CPU Qwen3-0.6B shows 323.4 decode at 8 threads and 984 prefill at auto.
- **Statistical limits.** The paper has no error bars or confidence intervals.
  - Most results are medians of 2–3 runs per configuration: 3 in the bench kit (2 for Qwen4), and 3 per pass in the A/B files, which interleave two passes per arm. The AMD `compare.mjs` runs use 5. The Qwen4 long-context sweep, the MTP prompts and the largest-quant smoke test are single runs or best-of-2, and are labelled as such.
  - Ratio ranges ("0.76–1.33×") span models and settings, not runs (§5.4, rule 4).
  - Treat differences under about 5 % as within noise. Within-arm spreads in the committed A/B files are often that large; the wasm arms in `results/kit-2026-12-08-m4-mtp-adaptive.md` vary by ±15 %.
  - Only same-session comparisons back a ratio, because the native baseline drifts between sessions. On the AMD laptop, llama.cpp's decode moved by up to 12 % between two sessions, and its WSL2 prefill by up to 35 % (`docs/benchmark-report-v2.md` §3.3). On the M4 Max, llama.cpp CPU decode of Qwen4 measured 45.9, 32.4 and 35.7 tok/s on one day; the lowest is 29 % below the highest (§5.4).
  - llama-bench reports the mean of its 3 repetitions, not a median; browser engines report medians.
  - Future work, which needs new measurements: more runs per configuration, bootstrap confidence intervals, an A/A run (the same build against itself) to measure the noise floor, and geometric-mean summaries across models in place of min–max spans.
- **Workload.** There is one 128-token prompt, greedy decoding and a single sequence; batched decode is not supported. Speculative decoding speedups depend on the prompt: on the M4 Max, acceptance was 68 % on the kit prompt against 92 % on a repetitive code prompt (`results/kit-2026-12-08-m4-qwen4-summary.md`).
- **Kit context size.** The kit loads Qwen4 at ctx 2048, so QSA is not exercised there; the long-context sweep (§7.3) covers it separately.
- **Fidelity coverage.** KL was measured on the wasm backend for every model, but on WebGPU for Qwen4 only, and only at n_ctx 512, so long-context (QSA) fidelity rests on greedy agreement at 4K and 8K.
- **Eval subsets.** The Qwen4 task evals use 75–171 documents per task (stderrs ±1.6–4.6 points); the small-model smoke suite uses 10–57 (±10–17 points). Fidelity covers two English prose texts only.
- **Browser and OS versions.** Results hold for Chrome 158 / Chromium 159, Safari 27.2 and Firefox 161. Relaxed SIMD and multi-memory support differ between browsers (§7.5).
- **Thermal state.** Laptop thermals and power state were not controlled beyond AC power and the harness's idle-CPU wait.

## 12. Status and outlook

llm.wasm is in **maintenance mode**: the roadmap is closed, and new items need evidence of a meaningful user-facing gain (`docs/agent-log/COORDINATION.md`, roadmap status). Measured against native llama.cpp, its CPU decode is at or near native speed on both machines (in Chrome). On the GPU it reaches native decode speed on most models, and on Qwen4-35B-A3B on Apple Silicon with the GPU n-gram table. Its output is close to the reference's own noise floor.

The remaining items that matter:

1. **Bring up the Intel + RTX 4090 laptop** (board items i1–i5). It is the only way to verify the x86 AVX2 kernels, NVIDIA WebGPU, and Qwen4 expert offload on a real 16 GB discrete GPU. Its column in the verification table is still empty. **[PENDING]**
2. **Finish the pending measurements** in §7.8 (Mac lane, user-approved): WebLLM / transformers.js, Mac lifecycle, sustained runs, tokenizer and large HTML pages, and the browser-agent benchmark.
3. **Re-measure the comparisons the reviews questioned** (no code change): native llama.cpp CPU with a thread sweep on every M4 model, Qwen4 CPU with MTP off in the same session, a KL check on WebGPU for the dense models, KL at long context (4K–16K), and a per-kernel profile of Qwen4 prefill.
4. **Close the browser-agent gaps** in §7.7 (Mac lane, user-approved): serving several conversations from one engine, checkpoints at message boundaries for hybrid models, and a context-overflow policy.

Parked, with a reason (`docs/agent-log/COORDINATION.md`):

- **Subgroup-matrix prefill on WebGPU,** estimated at 0.74–0.80× of Metal: revisit when Chrome ships the extension without a flag.
- **The ARM CPU decode gap on Qwen3.5-4B Q4_K_M (0.81×):** WebGPU is the recommended path on Macs.
- **Benchmark statistical rigor** (§11): the user asked to revisit it later.

We are deliberately not adding more items. The ideas parked in `docs/future-ideas.md` (codebook quants, more architectures, router models) are optional and have no measured user need behind them yet.

## References

1. C. F. Ruan et al., "WebLLM: A High-Performance In-Browser LLM Inference Engine", arXiv:2412.15803.
2. V. J. Reddi et al., "MLPerf Inference Benchmark", arXiv:1911.02549.
3. T. Hoefler and R. Belli, "Scientific Benchmarking of Parallel Computing Systems: Twelve Ways to Tell the Masses when Reporting Performance Results", SC15.
4. W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", arXiv:2309.06180.
5. T. Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", arXiv:2205.14135.
6. llama.cpp / ggml, https://github.com/ggml-org/llama.cpp (build b13041); wllama, https://github.com/ngxson/wllama; llm.asm, https://github.com/alesha-pro/llm.asm.
7. L. Gao et al., lm-evaluation-harness (version 0.4.13), https://github.com/EleutherAI/lm-evaluation-harness.

## Appendix A. Reproducibility

**Repository state for this draft.**

- `main` at `80dba7a`.
- Authoritative M4 run: kit packed at `ece7e80`, results committed in `4c362b9`.
- Native baseline: llama.cpp b13041 prebuilt, downloaded by `scripts/native-bench.mjs`.
- wllama: 4.0.0 on AMD, b12637-0b51bb2 in the kit.
- llm.asm: commit `4329d9d` of the llm.asm repository, built in WSL2 with `make inference test-math FAST_Q8=1`.

**Commands** (from `README.md`, `bench/RUNS.md`, `docs/benchmark-report-v2.md` appendix):

```sh
npm install && npm run build          # assemble dist/*.wasm from src/wat (wabt)
npm test                              # kernels, forward vs JS reference and llama.cpp fixtures, engine, UI, security
npm run size                          # per-module sizes + budgets (scripts/size-budget.json)
npm run bench:compare -- --engines llmwasm,wllama,llamacpp,llmasm,llamacppwsl --runs 5
npm run bench:regimes -- --engines llmwasm,llamacpp --sections kernel,prefill,depth --runs 3
npm run pack:bench                    # portable kit; open web/bench-kit.html?profile=m4 (or 4090 / minimal)
node scripts/native-bench.mjs --machine <label>
node scripts/kit-report.mjs results/kit-browser-m4c-*.json results/kit-native-m4-metal-*.json --out <report>.md
node scripts/depth-bench.mjs --browser --spec 0 --llama cpu,metal    # QSA long-context sweep
node scripts/gpu-prefill-sweep.mjs                                    # WebGPU prefill per-kernel profile
npm run eval:kl -- --model <gguf>; npm run eval:run -- --model <gguf> # fidelity and task evals (docs/evals.md)
```

**Figures and PDF.** Figures 1, 2, 4, 5 and 6 (`docs/img/white-paper/`) are generated from the committed results files, and the PDF is rendered from this Markdown with headless Chrome:

```sh
python3 scripts/white-paper/make_figures.py      # writes docs/img/white-paper/*.svg
pip install markdown && python3 scripts/white-paper/render.py   # writes docs/white-paper.pdf
```

The script parses the tables and JSON files directly and asserts that every hard-coded value it plots is present in its cited file. Figures 3 and 7 are committed SVGs: `results/kit-2026-12-08-m4-consolidated-qwen4-35b-a3b-ud-q4_k_m.svg` and `docs/img/v2-code-size.svg`.

**Commit references.** Every llm.wasm SHA cited here resolves on `main`. The history before 2026-12-08 was rewritten once; `a8c3416` mapped the old SHAs in the older documents to the current ones. The v2 optimizations, for example, are `4f67552` (Q8_0x8 layout and 8×4 prefill kernel), `626fab0` (work-stealing decode split), `6347d26` (query-tiled attention) and `2070ffa` (fused q/k/v and attention).
