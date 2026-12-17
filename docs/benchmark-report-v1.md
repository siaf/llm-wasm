# llm.wasm benchmark report v1 — baseline before optimization

> Like the code and its benchmark harnesses, this report was written by LLM coding agents under the maintainer's
> direction ([agent log](agent-log/)).

> Superseded for llm.wasm's numbers by [report v2](benchmark-report-v2.md) (after the optimization
> pass, with before/after tables). This report is kept unchanged as the baseline.

*Date: 2026-12-07. Machine: one AMD Ryzen AI 7 PRO 350 laptop (Windows 11 + WSL2). Model: Qwen3-0.6B,
Q8_0. Engines: llm.wasm (this project), wllama 4.0.0, llama.cpp b13041 (native, Windows and WSL2),
llm.asm 4329d9d (native, WSL2). All raw data are in `results/` (JSON + markdown), produced by the
scripts named in each section. Every number in this report comes from those files.*

## 1. Executive summary

- **Batch-1 decode is memory-bandwidth-bound for every engine, and llm.wasm reaches 88–90 % of
  native.** At 4 threads, all native engines decode at 64–65 tok/s (llama.cpp on Windows 63.9,
  llama.cpp in WSL2 63.9, llm.asm 65.1) and llm.wasm in Chromium at 57.5 tok/s; wllama (llama.cpp
  compiled to wasm) reaches 47.7. Each token streams ~670 MB of weights, so 64 tok/s ≈ 43 GB/s,
  about half of the DDR5-5600 theoretical 89.6 GB/s.
- **Prefill is compute-bound, and there the SIMD width decides.** At 8 threads (128-token prompt):
  llm.asm 781 tok/s (AVX2, 256-bit), llama.cpp 575 (AVX-512 VNNI build), llm.wasm 378 (128-bit wasm
  SIMD), wllama 249. llm.wasm is 1.5× wllama and 0.48–0.66× the native engines; single-threaded,
  its int8 GEMM runs at ~45–47 GMAC/s vs ~106 GMAC/s for llm.asm's AVX2 code.
- **Long context is where llm.wasm leads.** Decoding at 8K / 16K tokens of context (attention- and
  KV-bound), llm.wasm runs 22.2 / 12.7 tok/s vs 18.9 / 8.4 for native llama.cpp, 16.9 / n/a for
  llm.asm and 6.0 / 3.1 for wllama. All five engines produce the same greedy text for the 64
  compared tokens of the benchmark prompt.
- **The code is as small as the assembly baseline.** llm.wasm's wasm module is 11.2 KB and the
  complete inference runtime (wasm + minified JS: GGUF parser, BPE tokenizer, chat template,
  sampler, loader, thread pool) is 49.6 KB raw / 19.8 KB gzip / 18.0 KB brotli, vs 45.9 KB raw /
  22.0 KB gzip for the measured llm.asm binary, 10.5 MiB for wllama and 16.1 MiB for llama.cpp's
  CLI + DLLs. The largest practical gaps for llm.wasm are model load time (2.2–2.6 s vs wllama's
  0.6–0.9 s from OPFS, half of it a per-load thread autotune) and prefill (SIMD width).

## 2. Test setup

| item | value |
|---|---|
| CPU | AMD Ryzen AI 7 PRO 350 (Strix Point): 8 cores / 16 threads = 4 Zen 5 + 4 Zen 5c, AVX-512 (incl. VNNI, BF16) |
| RAM | 64 GB (2 × 32 GB SO-DIMM, Micron MTC16C2085S1SC56BD1) DDR5-5600, 2 channels → 89.6 GB/s theoretical; 55.6 GiB visible to Windows (8 GiB reserved for the Radeon 860M) |
| OS | Windows 11 Enterprise 10.0.26300 (build 26300), on AC power |
| WSL2 | Ubuntu 26.04.1 LTS, kernel 6.18.58.1-microsoft-standard-WSL2, 16 vCPUs, 27 GB |
| Browser | Chromium 159.0.8154.33 (Playwright, `channel: 'chromium'` = new headless mode), flags `--js-flags=--expose-gc --enable-precise-memory-info` |
| Node | 22.23.5 (harness only) |
| llm.wasm | commit 1e9883a (comparison), a9d1547 (lifecycle), 42a5af7 (regimes); the engine code (`src/js/engine.js`, `src/wat/llm.wat`) is identical in all three. Build `llm` (relaxed SIMD + threads), kernel `relaxed` (x86 sign trick) |
| wllama | `@wllama/wllama` 4.0.0, bundling llama.cpp b12637-0b51bb2 compiled with SIMD + relaxed SIMD, multi-thread build (page is `crossOriginIsolated`), CPU only (`n_gpu_layers: 0`), `n_parallel: 1`, f16 KV cache |
| llama.cpp (Windows) | prebuilt release b13041 (commit 56354d960), Clang 22.1.8; selected backend `ggml-cpu-zen4.dll` (AVX-512, AVX512_VNNI, AVX512_BF16, OpenMP, REPACK); f16 KV cache |
| llama.cpp (WSL2) | prebuilt Linux release b13041 (same commit), GCC 11.4.0, backend `libggml-cpu-zen4.so` — used as the reference for the VM overhead of llm.asm |
| llm.asm | github.com/alesha-pro/llm.asm commit 4329d9d (2026-12-06), `make inference FAST_Q8=1` (AVX2 + FMA + F16C, INT8 × INT8 activations), NASM 3.01, GNU ld 2.46; `build/asm-llm` = 47,048 B stripped static ELF |
| Model | `Qwen3-0.6B-Q8_0.gguf`, 639,446,688 B, SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` (Qwen/Qwen3-0.6B-GGUF on Hugging Face) |
| llm.asm model | `Qwen3-0.6B-Q8_0.asmbin` (.asmbin v2, fp16 block scales), 643,469,504 B, SHA-256 `6b81346b82853014e449d5947fab92eec3d526b3176708b4ed4954aab3f7bf41`, made from the GGUF by `scripts/gguf-to-asmbin.py`: the int8 weights and fp16 scales are copied bit for bit (0 values needed the -128 → -127 clamp), the tokenizer blob is byte-identical to the one llm.asm's own exporter builds from Hugging Face `tokenizer.json`, and the file size equals the upstream exporter's. Stored on the WSL2 ext4 disk |
| Prompt | `bench/prompts/prompt-128.txt`: 608 bytes of English, exactly 128 tokens with our tokenizer, `llama-tokenize`, and llm.asm's `--raw` tokenizer (ids identical); raw text, no chat template, no BOS |
| Generation | 128 tokens, greedy (temperature 0 / top-k 1), EOS ignored (llm.asm has no ignore-EOS flag; it did not emit EOS in 128 tokens) |
| Context | ctx 4096 (comparison); 4096 and 512 (lifecycle); 16 672 (regimes) |
| Threads | 1, 4, 8 and each engine's own default ("auto") |
| Runs | comparison: 5 interleaved runs per config; lifecycle: 3; regimes: 3. Reported: median (min–max) |

## 3. Methodology and fairness

**Harness.** `scripts/compare.mjs` drives every engine through an adapter (`scripts/lib/engines/`).
Run r visits every thread count and, for each, every engine, rotating the engine order per run, so
slow drifts (heat, background load) spread over all engines. Before each measurement the harness
waits until system CPU use is below 10 %. The machine was otherwise idle, except for an idle local
chat server.

**What each metric measures.**
- *Decode tok/s* — forward passes per second for generated tokens 2–128 at positions 128–255.
  llm.wasm: 127 forward passes / their time incl. sampling; wllama: llama.cpp's own
  `predicted_per_second`; llama.cpp: `llama-bench -n 128 -r 3` (positions 0–127; the separately
  measured llama-completion run at positions 128–255 is within 10 %, see the JSON); llm.asm: its own
  decode timer, corrected from G/time to (G−1)/time because its timer covers G−1 forward passes.
- *Prefill tok/s* — 128 prompt tokens / time to process them (and produce the first logits).
  llama.cpp: `llama-bench -p 128` (random token ids; prefill cost does not depend on the ids).
- *TTFT* — browser engines: wall time from calling `generate()` with the **untokenized** prompt on a
  loaded engine with an empty cache, until the first generated token reaches page JS (tokenization
  + prefill + first sampling + worker→page messages). Native engines: the engine's own prompt
  evaluation time (tokenization excluded; llm.asm receives the token ids). For a 128-token prompt
  tokenization costs < 1 ms, so the definitions differ by little, but the browser number includes
  message passing.
- *Load* — browser: `File` (from `<input type=file>`, so no network and no OPFS) → engine ready;
  llm.wasm includes its ~0.5–1.3 s thread autotune when threads = auto. llama.cpp: its `load time`
  (mmap of a file that is in the OS page cache). llm.asm: process wall time minus prefill and decode
  (exec + mmap + init; the weights are paged in lazily during the first forward pass).
- *Peak memory* — browser: exact `PeakWorkingSet64` of the Chromium **renderer** process (which holds
  the wasm memory and the worker threads), sampled by `scripts/lib/procmon.mjs`; the other Chromium
  processes add ~150–200 MiB. Native Windows: `PeakWorkingSet64` of llama-completion — the mmapped
  model counts as resident; "private" is the peak private commit. llm.asm: `Maximum resident set
  size` from `/usr/bin/time -v` inside WSL2.

**Fairness notes.**
- *llm.asm runs in a Hyper-V VM (WSL2)*, the others on Windows. To size the VM effect the same
  llama.cpp release was also run inside WSL2: its decode is within 3 % of the Windows build at every
  thread count (63.9 vs 63.9 tok/s at 4 threads), and its prefill is within −22 %…+10 % (different compiler,
  GCC 11 vs Clang 22). So for these CPU-bound/bandwidth-bound workloads the VM overhead is small,
  but it is not zero-cost in every respect (see llm.asm's thread scaling below).
- *Warm OS cache everywhere.* Windows keeps the .gguf in its file cache between runs; WSL2 reclaims
  its page cache when idle, so the llm.asm and llama.cpp-WSL2 adapters read the model file once,
  untimed, before each measurement. A cold-cache variant was not possible: evicting the Windows
  standby list needs admin rights.
- *Same weights.* All engines use the same Q8_0 values. They differ in how activations are
  quantized (llm.wasm, llm.asm and llama.cpp all quantize activations to 8 bit per 32-block, with
  different rounding/accumulation orders) and in KV-cache precision (llm.wasm bf16; llama.cpp and
  wllama f16), which can flip near-tie greedy choices. None did in the 64 compared tokens.
- *Thread "auto"* means each engine's own default: llm.wasm spawns 16 workers and autotunes
  (picked 2–3 decode / 12 prefill threads here), wllama uses hardwareConcurrency / 2 = 8, llama.cpp
  8, llm.asm `min(32, cpus − 1)` = 15.
- *Variance.* This is a laptop; clocks move ±10–15 % with temperature. Decode numbers on this day
  are ~10 % below the best values measured on the same machine before (M2: up to 74 tok/s for
  llm.wasm), for all engines alike. Differences below ~10 % between engines are not significant.

## 4. Results

### 4.1 Decode and prefill (128-token prompt, 128 generated tokens)

`npm run bench:compare -- --engines llmwasm,wllama,llamacpp,llmasm,llamacppwsl --runs 5` →
`results/compare-2026-12-07.json|md`.

![decode](img/decode.svg)

Decode tok/s, median (min–max) of 5 runs:

| engine | 1 thread | 4 threads | 8 threads | auto |
|---|---:|---:|---:|---:|
| llm.wasm (Chromium) | 49.3 (45.7–53.3) | 57.5 (56.7–58.9) | 55.6 (53.3–56.9) | 59.0 (55.1–62.6) |
| wllama 4.0.0 (Chromium) | 29.8 (28.1–30.8) | 47.7 (43.2–48.6) | 46.2 (44.5–49.3) | 46.6 (42.7–47.4) |
| llama.cpp, Windows | 54.6 (52.1–55.9) | 63.9 (58.7–66.2) | 58.4 (53.3–60.2) | 60.7 (55.9–60.9) |
| llama.cpp, WSL2 | 55.5 (54.6–59.3) | 63.9 (59.8–65.1) | 57.6 (54.9–59.5) | 58.7 (57.3–59.8) |
| llm.asm, WSL2 | 61.9 (58.9–63.9) | 65.1 (63.4–66.5) | 59.5 (43.4–64.2) | 42.7 (20.1–46.5) |

![prefill](img/prefill.svg)

Prefill tok/s (128-token prompt):

| engine | 1 thread | 4 threads | 8 threads | auto |
|---|---:|---:|---:|---:|
| llm.wasm | 102 (98–104) | 316 (271–331) | 378 (346–410) | 432 (315–452) |
| wllama | 63 (62–64) | 184 (171–198) | 249 (219–272) | 236 (202–247) |
| llama.cpp, Windows | 157 (155–157) | 540 (365–559) | 575 (535–605) | 579 (563–585) |
| llama.cpp, WSL2 | 173 (169–175) | 421 (402–568) | 597 (558–605) | 590 (565–618) |
| llm.asm, WSL2 | 240 (228–251) | 662 (566–679) | 781 (693–838) | 508 (85–555) |

![ttft](img/ttft.svg)

Time to first token (ms) and other per-run metrics:

| engine | TTFT 1t | TTFT 4t | TTFT 8t | TTFT auto | load (ms) | peak memory |
|---|---:|---:|---:|---:|---:|---|
| llm.wasm | 1254 | 406 | 339 | 296 | 1390–1410 (fixed threads); 2990 (auto, incl. autotune) | renderer 1505–1558 MiB |
| wllama | 2052 | 719 | 538 | 568 | 1960–2147 | renderer 1348–1488 MiB |
| llama.cpp, Windows | 826 | 223 | 216 | 214 | 286–415 | 1141 MiB working set (887 MiB private) |
| llm.asm, WSL2 | 533 | 193 | 164 | 252 | 13–16 | 664 MiB max RSS |

**Greedy output.** All five engines generate the same 64 tokens (exact ids for llm.wasm vs llm.asm;
for wllama and llama.cpp, whose CLIs expose text only, the text re-tokenized with the Qwen3
tokenizer): *" the evolution of computing has led to the development of the Internet and the
Internet of Things (IoT).\nAnswer:\n\nThe evolution of computing has led to the development of the
Internet and the Internet of Things (IoT) through several key technological advancements and shifts
in how computing is used and integrated into daily life.\n\n1."* — first divergence: none within 64
tokens, for every pair. Each engine's output was also identical across all runs and thread counts.

### 4.2 Model lifecycle

`npm run bench:lifecycle -- --runs 3` → `results/lifecycle-2026-12-07.json|md`. Threads auto; TTFT on
a short prompt (11 tokens) right after load.

![lifecycle](img/lifecycle-Qwen3-0.6B-Q8_0.svg)

| engine | ctx | load from File | first visit (localhost download → OPFS → ready) | load from OPFS after a browser restart | unload + reload in the same page | TTFT after load |
|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4096 | 2603 (2212–2976) | 4552 (4318–4622) | 2257 (2211–2265) | 2643 (2604–2781) | 35 |
| llm.wasm | 512 | 2651 (2412–3263) | 4359 (4350–4859) | 2204 (2172–2515) | 2739 (2736–3124) | 39 |
| wllama | 4096 | 1953 (1949–1966) | 3565 (3410–3946) | 894 (853–923) | 676 (658–714) | 99 |
| wllama | 512 | 2197 (1961–2268) | 3421 (3267–3546) | 777 (757–902) | 578 (573–663) | 104 |
| llama.cpp (mmap) | 4096 / 512 | 284 / 247 | – | – | – | 29 / 29 |
| llm.asm (mmap, WSL2) | 4096 / 512 | 9 / 10 | – | – | – | 31 / 27 |

Memory (MiB; browser = renderer process):

| engine | ctx | peak | steady (after load + first generation + GC) | after unload + GC | wasm memory = weights + KV + scratch |
|---|---:|---:|---:|---:|---|
| llm.wasm | 4096 | 1528 | 1026 | 261 | 1101 = 640 + 448 + 13 |
| llm.wasm | 512 | 1526 | 1027 | 264 | 739 = 640 + 56 + 43 |
| wllama | 4096 | 1459 | 1368 | 1363 (not released) | llama.cpp buffers: model 604, KV 448, compute 32 |
| wllama | 512 | 1107 | 978 | 975 (not released) | model 604, KV 56, compute 29 |
| llama.cpp | 4096 / 512 | 1135 / 743 | – | process exits | private 888 / 490 |
| llm.asm | 4096 / 512 | 609 / 609 | – | process exits | – |

Storage: both browser engines store exactly the .gguf in OPFS (610 MiB). llm.wasm load breakdown
(ctx 4096, from File): GGUF header + tokenizer 254 ms, compile 25 ms, workers 42 ms, tensors 1130 ms
(read 1013 ms overlapped with repack 84 ms), **thread autotune 1182 ms**; from OPFS the autotune is
566 ms and the tensor stream 1283 ms.

Observations: (1) wllama loads 2.5× faster from OPFS (it reads OPFS through a sync access handle
straight into wasm memory; llm.wasm streams Blob slices and then autotunes on every load).
(2) llm.wasm's load peak is ~500 MiB above its steady state (a transient during the streamed read,
not yet profiled); wllama's peak is 90–130 MiB above its steady state. (3) llm.wasm's `dispose()` returns memory to the
page baseline; wllama's `exit()` does not within the measurement window. (4) KV-cache size is the
lever between ctx 512 and 4096 (56 vs 448 MiB) for both browser engines. (5) Native engines mmap the
file, so "load" is ~0.3 s (llama.cpp, which repacks weights) or ~10 ms (llm.asm, lazy paging).

### 4.3 Code size

`npm run size` (llm.wasm; `results/size-2026-12-07.json`, measured at commit d26b6a6) and the
harness's size report (others). KB = 1024 bytes.

![code size](img/code-size.svg)

| artifact | raw | gzip -9 | brotli | contents |
|---|---:|---:|---:|---|
| llm.wasm: `dist/llm.wasm` | 11.2 KB | 4.3 KB | 3.8 KB | all kernels + the whole forward pass (decode + batched prefill), repack, barriers |
| llm.wasm: runtime JS (esbuild, minified) | 38.4 KB | 15.6 KB | 14.2 KB | engine, GGUF parser, BPE tokenizer, chat template, sampler, streaming loader, worker pool + worker |
| **llm.wasm: wasm + runtime JS** | **49.6 KB** | **19.8 KB** | **18.0 KB** | everything needed to load a GGUF and generate (the browser provides the JIT, threads, OPFS) |
| llm.wasm: full chat page | 219.7 KB | 83.8 KB | 74.9 KB | + UI, markdown, model picker, OPFS cache, tool calling / MCP (M3.5) |
| **llm.asm: `build/asm-llm`** | **45.9 KB (47,048 B)** | 22.0 KB | – | static ELF, no libc: forward pass + int8 kernels, BPE tokenizer, Qwen3 chat template, greedy + temperature/top-p sampling, clone/futex thread pool, interactive chat loop (`.text` 35,453 B, `.rodata` 10,981 B, `.bss` 699,720 B not stored) |
| wllama 4.0.0 | 10,701 KB | 3,115 KB | – | `wllama.wasm` (worker JS embedded) + `index.min.js` |
| llama.cpp b13041 (Windows) | 16,478 KB | 6,021 KB | – | `llama-completion` + the DLLs it loads incl. `ggml-cpu-zen4.dll` (the full prebuilt folder is 64.2 MiB) |

The "~14.7 KB" figure that circulates for llm.asm is not reproduced at commit 4329d9d: its README
quotes 33,248 B for `FAST_Q8=1`, and the binary measured here is 47,048 B (newer features, e.g. the
regex pre-tokenizer). The functional scope of llm.asm's binary and of llm.wasm's wasm + runtime JS is
similar (both include tokenizer, chat template and sampling): llm.wasm is 8 % larger raw and 10 %
smaller gzipped. Neither number includes what each relies on (the browser's wasm JIT and workers;
the Linux kernel).

### 4.4 Regimes that are not bandwidth-bound

`npm run bench:regimes -- --runs 3` → `results/regimes-2026-12-07.json|md`; llm.asm's depth numbers come
from `results/regimes-llmasm-ctx32k-2026-12-07.json` (see below). Fixed 8 threads for every engine (no
autotune), the same token ids for every engine (`bench/prompts/long.ids`: the README tokenized and
repeated), raw ids, greedy. Each browser run loads the model once (ctx 16 672) and runs all tests;
native engines use `llama-bench` (`-p 32,128,512,2048 -n 0`, and `-p 0 -n 32 -d 2048,8192,16384`)
and `asm-llm --tokens`.

**(a) In-cache kernels** — raw int8 multiply-add throughput with the weights in L1–L3, i.e. the
compute ceiling of the kernel, not of DRAM. llm.wasm: `matmul_mt` (the prefill GEMM: L1-sized
weight tiles × 128 tokens) and `bench_matvec` with a single matrix copy (GEMV, weights stay in
L2/L3), in Chromium. llama.cpp: `test-backend-ops perf -o MUL_MAT` for q8_0 × f32, built from the
same commit with `GGML_NATIVE=ON` (GCC, WSL2; the tool is not in the release archives; it uses its
own thread count and fixed shapes m = 4096, k = 14336). wllama and llm.asm have no kernel-level
entry point: not measured (their per-core prefill rates in §5 are the closest proxy).

| kernel | 1 thread | 4 threads | 8 threads |
|---|---:|---:|---:|
| llm.wasm GEMM, gate 3072×1024, 128 tokens | 47 (47–48) | 144 (141–146) | 178 (162–186) |
| llm.wasm GEMM, down 1024×3072, 128 tokens | 32 (30–44) | 111 (93–119) | 167 (166–170) |
| llm.wasm GEMV in cache, gate 3072×1024 | 47 (46–48) | 126 (107–132) | 118 (110–121) |
| llm.wasm GEMV in cache, down 1024×3072 | 35 (28–46) | 70 (69–89) | 111 (110–118) |
| llama.cpp MUL_MAT q8_0, n = 512 (GEMM) | – | – | 294 (default threads, 1 run) |
| llama.cpp MUL_MAT q8_0, n = 1 / 4 / 8 (62 MB of weights: DRAM-bound) | – | – | 50 / 169 / 253 |

GMAC/s, median (min–max) of 3 runs. llm.wasm's multi-threaded GEMM reaches ~0.6× llama.cpp's
AVX-512 GEMM; one wasm core does ~47 GMAC/s whether the weights are in cache or not (GEMM vs GEMV
at 1 thread), i.e. the single-core rate is bounded by the 128-bit relaxed-dot pipeline.

**(b) Prefill vs prompt length** (tok/s, empty cache, 8 threads):

![prefill sweep](img/prefill-sweep.svg)

| engine | 32 tokens | 128 tokens | 512 tokens | 2048 tokens |
|---|---:|---:|---:|---:|
| llm.wasm | 324 (320–329) | 329 (307–334) | 285 (271–292) | 186 (183–191) |
| wllama | 187 (177–191) | 201 (192–205) | 187 (176–187) | 136 (132–140) |
| llama.cpp, Windows | 543 (538–549) | 600 (595–609) | 516 (506–522) | 423 (406–427) |
| llama.cpp, WSL2 | 535 (475–609) | 578 (552–582) | 543 (525–548) | 417 (417–427) |
| llm.asm, WSL2 | 869 (811–895) | 771 (764–836) | 609 (434–666) | 349 (329–354) |

From 128 to 2048 tokens, prefill drops by 43 % for llm.wasm, 32 % for wllama, 30 % for llama.cpp and
55 % for llm.asm: attention over the causal prefix grows quadratically, and llama.cpp's batched
attention (flash-attention path, 512-token ubatches) holds up best.

**(c) Decode at context depth** (tok/s for 32 tokens after a prefilled context, 8 threads):

![depth decode](img/depth-decode.svg)

| engine | depth 2048 | depth 8192 | depth 16384 |
|---|---:|---:|---:|
| llm.wasm | 40.8 (40.6–41.4) | **22.2** (21.7–22.2) | **12.7** (12.6–12.8) |
| wllama | 18.4 (17.8–18.5) | 6.0 (5.4–6.2) | 3.1 (2.8–3.2) |
| llama.cpp, Windows | **42.7** (36.2–43.3) | 18.9 (16.8–19.1) | 8.4 (8.2–8.7) |
| llama.cpp, WSL2 | 37.4 (36.1–38.1) | 16.7 (14.0–17.0) | 6.0 (5.4–6.1) |
| llm.asm, WSL2 | 38.5 (38.4–39.2) | 16.9 (16.2–17.1) | n/a |

llm.asm caps the context at the .asmbin header's `max_seq_len` (4096, the exporter's default) and
`--tokens` keeps at most 8192 prompt tokens (`MAX_PROMPT_TOKENS`), so its row uses a second .asmbin
with `max_seq_len = 32768` (same weights; SHA-256 `555ad31ddff65bed59e632f37c72edc64817d7d50728b2c40564e8eccab6b4e5`)
and depth 16 384 is not possible. Note that llm.wasm's numbers here include a JS argmax per token
but no sampler; the others use their normal greedy path.

At 16K tokens of context the KV cache read per token (bf16/f16: 16 384 × 112 KiB = 1.75 GiB) is
~2.8× the weights, so decode is bound by attention and KV bandwidth. llm.wasm is the fastest engine
from 8K on (1.17× llama.cpp at 8K, 1.5× at 16K).

**(d) Batched decode** (several independent sequences decoded together, so each weight read serves
all of them): only llama.cpp supports it (`llama-batched-bench`, 128 prompt + 128 generated tokens
per sequence, 8 threads, Windows build). llm.wasm, wllama (through its API) and llm.asm decode one
sequence at a time: N/A.

| sequences | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| llama.cpp decode tok/s (all sequences) | 58.5 | 101.3 | 166.2 | 204.4 | 260.0 |
| per sequence | 58.5 | 50.7 | 41.5 | 25.5 | 16.2 |

With 16 sequences the aggregate is 4.4× single-sequence decode: once weights are shared across
sequences, decode turns from bandwidth-bound into compute-bound.

## 5. Analysis

- **Long context (attention).** At depth ≥ 8K llm.wasm decodes faster than every other engine
  (12.7 tok/s at 16K vs 8.4 for llama.cpp and 3.1 for wllama). Its decode attention handles both
  query heads of a GQA pair in one pass over K and V (bf16 KV, SIMD exp), so each KV byte is read
  once per kv head. Its batched *prefill* attention, by contrast, runs per token over the causal
  prefix without query tiling, which is why its prefill falls off faster with prompt length (−43 %
  from 128 to 2048 tokens) than llama.cpp's (−30 %). wllama's long-context decode is 2.7–4× slower
  than native llama.cpp; we did not investigate why (hypothesis: a different attention path in its
  wasm build).
- **Bandwidth ceiling (decode).** Every decoded token reads all 670 MB of Q8_0 weights (int8 + fp16
  or f32 scales). At 4 threads the native engines reach 43–44 GB/s effective, llm.wasm 38.5 GB/s, i.e.
  0.88–0.90× native. The gap is consistent with the wasm read ceiling measured in M1 (~60 GB/s for
  pure `v128.load` streams at 2–6 threads) plus llm.wasm's per-token barrier and attention
  overheads (profiled in M2: ~1.1 ms barrier wait/imbalance and ~0.6 ms attention of ~13.3 ms).
  llm.wasm stores scales as f32 (+5.5 % bytes vs fp16 scales in llm.asm/llama.cpp). More threads do
  not help any engine beyond 4: decode saturates DRAM with 2–4 cores, and SMT siblings / Zen 5c cores
  add contention. Single-threaded, llm.asm streams the fastest (61.9 tok/s ≈ 41 GB/s from one core),
  llm.wasm 49.3 (≈ 33 GB/s), wllama 29.8.
- **SIMD width (prefill).** Prefill reuses each weight across the batch, so it is bound by int8
  multiply-add throughput. Per core: llm.asm's AVX2 `vpmaddubsw`/`vpmaddwd` kernel on 256-bit vectors
  ~106 GMAC/s (240 tok/s × 0.44 G MAC/token), llama.cpp's AVX-512 VNNI build ~69 GMAC/s (157 tok/s),
  llm.wasm ~45 GMAC/s (102 tok/s; the in-cache GEMM micro-bench gives 43–44), wllama ~28.
  Wasm SIMD is 128-bit: `i32x4.relaxed_dot_i8x16_i7x16_add_s` does 16 int8 MACs per instruction,
  and the x86 sign trick (|x|, sign(x)·w) adds two ops per block. Zen 5 mobile cores execute
  AVX-512 as 2 × 256-bit, so AVX2 code already gets the full datapath; that llm.asm beats the
  AVX-512 llama.cpp build per core points at its kernel and memory layout, not at the ISA.
- **Batching.** llm.wasm's batched prefill applies L1-sized weight tiles to all tokens of a 128-token
  chunk; wllama/llama.cpp use 512-token ubatches; llm.asm uses 32-token chunks. Prefill throughput
  drops with prompt length for all engines as attention (quadratic in context) grows.
- **Threading.** llm.wasm's lockstep workers with spin-then-wait barriers scale prefill to 8–12
  threads (dynamic tile scheduling evens out Zen 5 / Zen 5c cores). llm.asm's default of 15 threads
  under WSL2 collapses (decode 20–47 tok/s, prefill 85–555 tok/s, very unstable): its spin/futex pool
  with 15 workers on 16 vCPUs of a VM that also hosts the system's interrupts loses to scheduling
  noise; at 4–8 explicit threads it is the fastest engine. wllama's default (8) is close to its best.
- **Load path.** llm.wasm repacks the GGUF into its interleaved Q8_0x4 layout while streaming
  (84 ms of repack overlapped with ~1 s of reading) and then autotunes threads for 0.5–1.2 s on every
  load. Caching the tuning result per device and reading OPFS through a sync access handle (as wllama
  does) are the obvious fixes.

## 6. Limitations and threats to validity

- One machine, one model size (0.6B), one quantization (Q8_0). Results for other CPUs (Apple M-series,
  Intel with P/E cores, desktop Zen 5 with a full 512-bit datapath) can differ in ranking; the
  portable kit (`npm run pack:bench`) exists to measure that.
- Laptop thermals and power management: ±10–15 % run-to-run; medians of 3–5 interleaved runs reduce
  but do not remove this. Absolute decode numbers on this day are ~10 % below the machine's best.
- llm.asm and llama.cpp-WSL2 run inside a Hyper-V VM; the matched llama.cpp builds show equal decode
  and similar prefill, but VM scheduling clearly hurts llm.asm's 15-thread default.
- Native llama.cpp throughput comes from `llama-bench` (random prompt ids, positions 0–127 for decode),
  the browser engines from real generations (positions 128–255). The llama-completion generation run
  (also in the JSON) agrees within 10 % (decode at 1 thread −9 %, all other cells ≤ 6 %).
- Browser memory is the renderer process only; total Chromium adds ~150–200 MiB. Native memory counts
  mmapped file pages as resident.
- wllama's numbers depend on its build (b12637, older than the native b13041) and its default options
  (f16 KV, n_batch 2048 / n_ubatch 512); no tuning was attempted.
- Greedy equality was checked on one prompt and 64 tokens; with different activation rounding,
  divergence at a near tie is expected eventually on other prompts.
- Cold-cache (first read from SSD) load times were not measured (no admin rights to flush the cache).

## 7. Next steps

1. Load path: cache the autotune result per device/model, read OPFS with a sync access handle in a
   worker, find the ~500 MiB transient peak during load.
2. 4-bit weights (Q4_K_M first): fewer bytes per token is the only lever left for decode (~1.7×
   expected); per-model wasm variants start there.
3. Prefill kernel: multi-token micro-kernels (e.g. 4 rows × 2 tokens) to cut weight loads and sign-
   trick work per MAC; f16 weight scales (−5.5 % bytes).
4. Long context: multi-query attention tiles, int8 K for QKᵀ, splitting decode attention across
   positions.
5. WebGPU backend for machines with a GPU (RTX 4090 laptop, M4 Mac), measured with the same kit.
6. Run the kit on the Intel + RTX 4090 laptop and the M4 Mac, and publish a multi-machine v2.

## Appendix: reproduce

```
npm install && npm run build
npm run bench:compare -- --engines llmwasm,wllama,llamacpp,llmasm,llamacppwsl --runs 5
npm run bench:lifecycle -- --runs 3
npm run bench:regimes -- --runs 3
npm run size
npm run report:charts        # docs/img/*.svg from the newest results/*.json
```
llm.asm and llama.cpp-WSL2 need WSL2 with llm.asm built in `/root/llm.asm`
(`make inference FAST_Q8=1`) and the llama.cpp Linux release in `/root/llama.cpp/llama-b13041`; the
.asmbin is created on first use by `scripts/gguf-to-asmbin.py` (needs numpy). The native kernel
micro-benchmark uses `test-backend-ops` built from the same llama.cpp commit in WSL2
(`cmake -B build -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON && cmake --build build --target test-backend-ops`).
