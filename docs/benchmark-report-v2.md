# llm.wasm benchmark report v2 — after the optimization pass

> Like the code and its benchmark harnesses, this report was written by LLM coding agents under the maintainer's
> direction ([agent log](agent-log/)).

*Date: 2026-12-07. Same machine, model and engines as [report v1](benchmark-report-v1.md): one AMD
Ryzen AI 7 PRO 350 laptop (Windows 11 + WSL2), Qwen3-0.6B Q8_0; llm.wasm (this project), wllama
4.0.0, llama.cpp b13041 (native, Windows and WSL2), llm.asm 4329d9d (native, WSL2). This report
compares llm.wasm **v1** (engine ce900c3, the M3 baseline) with **v2** (engine 2070ffa, after five
optimizations). All raw data are in `results/` (JSON + markdown), produced by the scripts named in
each section; every number below comes from those files or from the A/B measurements recorded in
the optimization commit messages.*

## 1. Executive summary

- **Prefill got 1.3–1.7× faster** (v2 vs the v1 code re-measured on the same day; 1.04–1.46× vs
  the v1 report run) **and is now at native llama.cpp's level with many threads.** On the
  128-token prompt llm.wasm v2 prefills at 538 tok/s with 8 threads (v1: 378) and 632 tok/s with
  its auto thread count (v1: 432), i.e. **0.91× and 1.02× native llama.cpp measured in the same
  session** (v1: 0.66× and 0.75×). The single-core rate went from ~45 to ~55 GMAC/s (in-cache GEMM
  47 → 69 GMAC/s). Most of it comes from the new Q8_0x8 weight layout with an 8 rows × 4 tokens
  prefill kernel (interleaved A/B: +34…+48 %); query-tiled prefill attention adds +12…+32 % on
  512–2048-token prompts. llm.asm's AVX2 kernel is still 1.35× faster at 8 threads (725 tok/s).
- **Decode is within ~6 % of native, at the memory-bandwidth ceiling.** 64.4 tok/s at 4 threads
  = 0.94× llama.cpp (68.4) and 0.91× llm.asm (70.4) in the same session (v1: 0.90× / 0.88×).
  The per-commit A/B gains add up to about +8 % at 4 threads (layout and f16 scales +6 %,
  work-stealing split +2 %); the absolute v1 → v2 decode numbers (+5…+12 %) are within the
  day-to-day drift of this laptop and should not be read as the gain (§3.3).
- **Load time is down ~2.8×.** From a local `File` with fixed threads: 0.49–0.52 s (v1: 1.39–1.41 s);
  with `threads: 'auto'` on a fresh profile, including the thread tuning: 1.49 s (v1: 2.99 s), and
  ~0.53 s when the tuning is cached (A/B). wllama needed 2.3 s in the same session. The lifecycle
  benchmark (OPFS, first visit, unload) was **not re-run** for v2.
- **Long context: faster than native llama.cpp from 2K tokens on.** Decode at depth 2K / 8K / 16K:
  46.3 / 24.3 / 13.3 tok/s vs 42.3 / 19.7 / 9.1 for llama.cpp (1.09× / 1.23× / 1.46×).
  Prefill falls off less with prompt length (128 → 2048 tokens: −35 %, v1 −43 %, llama.cpp −31 %).
- **The price is code size: the wasm module doubled** from 11.2 KB to 22.0 KB (fully unrolled
  kernels), the complete runtime (wasm + minified JS) grew from 49.6 to 62.4 KB raw, 19.8 → 23.0 KB
  gzip, 18.0 → 20.5 KB brotli — now 36 % larger than llm.asm's 45.9 KB binary raw, about equal
  gzipped (22.0 KB). Greedy output is unchanged: all five engines still produce the same 64 tokens.

## 2. Test setup

Hardware, OS, browser, competitor builds, model, prompt and generation settings are **identical to
v1** (see [report v1 §2](benchmark-report-v1.md#2-test-setup)): AMD Ryzen AI 7 PRO 350 (4 Zen 5 + 4
Zen 5c, 16 threads, AVX-512 incl. VNNI), 64 GB DDR5-5600 (89.6 GB/s theoretical), Windows 11
Enterprise 10.0.26300 on AC power, WSL2 Ubuntu 26.04.1, Chromium 159.0.8154.33 (Playwright, new
headless), Node 22.23.5, `Qwen3-0.6B-Q8_0.gguf` (SHA-256 `9465e63a…bb031`), prompt
`bench/prompts/prompt-128.txt` (128 tokens), 128 greedy tokens, EOS ignored, ctx 4096.

| item | v1 (report v1) | v2 (this report) |
|---|---|---|
| llm.wasm engine | 1e9883a / ce900c3 (identical engine code) | **2070ffa** (`src/wat/llm.wat`, `src/js/*`); harness/doc commits after it do not touch the engine |
| comparison run | `results/compare-2026-12-07.json\|md` (5 runs, 5 engines) | `results/compare-2026-12-07-v2.json\|md` (5 runs, same 5 engines, re-measured) |
| v1 code re-measured on the v2 day | – | `results/compare-2026-12-07-v1b-llmwasm-only.json\|md` (ce900c3, llm.wasm only, 3 runs, ~2 h before the v2 run) |
| regimes | `results/regimes-2026-12-07.json\|md` (+ llm.asm 32K run) | `results/regimes-2026-12-07-v2.json\|md` (llm.wasm + llama.cpp Windows, 3 runs) |
| lifecycle | `results/lifecycle-2026-12-07.json\|md` (a9d1547) | **not re-run** (§5.4) |
| size | `results/size-2026-12-07.json` | `results/size-2026-12-07-v2.json` |
| per-optimization A/B | – | commit messages of 4f67552, 626fab0, f39671c, 6347d26, 2070ffa |
| Build / kernel | `llm` (relaxed SIMD + threads), kernel `relaxed` (x86 sign trick) | same |

## 3. Methodology

### 3.1 Benchmarks (unchanged)

The comparison, regime and size benchmarks are the v1 scripts with the v1 definitions of every
metric (decode tok/s over generated tokens 2–128, prefill = 128 prompt tokens / time, TTFT, load
from `File`, renderer peak memory; see [report v1 §3](benchmark-report-v1.md#3-methodology-and-fairness)).
Run r visits every thread count and, for each, every engine, rotating the engine order per run;
before each measurement the harness waits until system CPU use is below 10 %. The machine was
otherwise idle except for an idle local chat server.

One change in the regimes driver: `scripts/regimes.mjs` now runs the in-cache kernel
micro-benchmark **after** the prefill and depth tests of a page. Running it first (as in v1)
depressed the following prefill numbers in the same page by ~20–25 % (observed in scratch runs
during the optimization work; those runs are not in `results/`). The v1 regimes numbers were not
re-measured with the new order (an attempt was interrupted), so the v1 → v2 prefill-sweep gain in
§5.3 is partly methodological.

### 3.2 Per-optimization A/B

Each optimization was committed separately with an interleaved A/B against the previous commit on
the same day (two builds alternated in fresh Chromium pages, same prompt / token ids, medians of
3–6 runs). These numbers isolate each change from machine drift and are the attribution used in §4.
Their absolute values (e.g. ~75 tok/s decode at 4 threads) are higher than in the 5-engine runs,
which keep the machine busier and include fresh-browser start-up for every measurement.

### 3.3 Day-to-day drift

The v1 and v2 comparison runs are hours apart, and this laptop's sustained clocks move by ±5–15 %
with temperature and background state. Between the two sessions the competitors moved by:

| engine | decode, v2 session ÷ v1 session (1t / 4t / 8t / auto) | prefill, v2 ÷ v1 |
|---|---|---|
| llama.cpp, Windows | 1.09 / 1.07 / 1.12 / 1.07 | 1.01 / 1.06 / 1.03 / 1.07 |
| llama.cpp, WSL2 | 1.07 / 1.04 / 1.11 / 1.09 | 1.02 / 1.35 / 1.09 / 1.10 |
| llm.asm, WSL2 | 1.04 / 1.08 / 1.08 / 1.26 | 1.02 / 0.95 / 0.93 / 0.81 |
| wllama (unchanged code) | 0.80 / 0.85 / 0.98 / 0.97 | 0.79 / 0.60 / 0.75 / 0.79 |

and the **v1 llm.wasm code, re-measured ~2 h before the v2 run** (`compare-2026-12-07-v1b-llmwasm-only`),
decoded at 46.2 / 68.9 / 69.3 / 69.1 tok/s — *faster* than v2's 52.0 / 64.4 / 62.3 / 62.8 at 4/8/auto
threads in the full run. Decode differences below ~10 % between sessions are therefore not
significant, in either direction. This report gives three views and relies on the most robust one
for each claim:
1. absolute v1 and v2 numbers (cross-session, drift included);
2. **ratios to native llama.cpp (Windows) measured in the same session** — removes the common drift;
3. the per-commit interleaved A/B gains (§4) — the attribution of each change.

wllama's drop between sessions (prefill −21…−40 %) was not investigated; its v2-session numbers make
the llm.wasm ÷ wllama ratios look better than on the v1 day, so this report quotes the v1-day ratios
where it compares with wllama.

## 4. The optimizations

| commit | optimization | what it does | A/B gain vs the previous commit | wasm bytes |
|---|---|---|---|---:|
| 4f67552 | **Q8_0x8 weight layout + 8×4 prefill kernel** | Weights in 8-row groups streamed as one sequence; inside a 32-column block, 4-byte column quads of 4 rows, so `i32x4.relaxed_dot(4 rows × 4 cols, splatted x quad)` yields 4 row sums with no transposes; f16 block scales (exact GGUF values; −5.5 % bytes per token); `quantize_q8` also writes \|x\| and sign masks. Decode kernel: 8 rows per pass. Prefill: 8 rows × 4 tokens register block (each weight `v128` serves 4 tokens). Kernel region generated by `scripts/gen-kernels.mjs`. | prefill (128 tokens) 1t 103 → 145 (**+41 %**), 4t 194 → 260 (**+34 %**), 8t 331 → 488 (**+48 %**); decode 1t +2 %, 4t 70.2 → 74.6 (**+6 %**), 8t 69.7 → 73.9 (**+6 %**); in-cache GEMM 1t 47 → 72, 8t 178 → 272 GMAC/s | 11,446 → 17,667 (+6,221) |
| 626fab0 | **work-stealing decode split** | Each thread walks its own static range of 8-row groups in chunks from a private atomic counter and then steals the remaining chunks of the others; streams stay sequential, slow cores / SMT siblings shed their tail. | decode 2t 63.0 → 64.1 (+1.7 %), 4t 75.2 → 76.8 (**+2.1 %**), 8t 75.0 → 75.4 (+0.5 %); barrier wait 1.74 → 0.83 ms/token (4t) | +286 |
| f39671c | **load path + cached thread tuning** | Tensor pieces sorted by file offset and coalesced into ≤ 32 MB slabs; 4 slab reads in flight into staging slots in the (still unused) KV cache, repacked as they land. `threads: 'auto'` stores the tuned decode/prefill counts in `localStorage` and reuses them. Top-k scan as a tight skip loop. | load, 4t fixed (in-memory Blob): 878 → 425 ms (**−52 %**); auto: 1248 → ~530 ms with cached tuning (first, tuning load 1.1–1.35 s); OPFS reload (smoke test) 586 ms (M2: 1151). Sampler: Node top-k 0.20–0.26 → 0.13–0.16 ms, Chromium within noise — **no gain claimed** | 0 (JS only) |
| 6347d26 | **query-tiled batched attention** | Prefill attention per work unit (tile of ≤ 4 consecutive tokens × 2 q heads, kv group): one pass over K computes 8 scores per key row, V read once per 2 tokens; largest causal ranges scheduled first; FMA (`f32x4.relaxed_madd`) in attention, lowered to mul+add for builds without relaxed SIMD. | prefill 8t: 32 tokens 438 → 435 (−1 %, noise), 128: **+3–5 %**, 512: 370 → 414–419 (**+12–13 %**), 2048: 212–224 → 281–282 (**+26–32 %**); decode at depth 2048 0…+3 % | +4,474 |
| 2070ffa | **fused decode q/k/v + attention** | Work unit = kv group: its q, k and v rows are projected and immediately attended by the same thread; 4 barriers per layer instead of 5 (113 instead of 141 per token). | decode 2t/3t/4t/8t: 64.9 → 64.7, 70.2 → 71.0, 73.8 → 75.1 (and 70.0 → 70.2), 67.5 → 67.1 — within noise; **no gain claimed** (kept for the simpler phase structure) | +86 |

Every change keeps the logits bit-identical across thread counts and between batched prefill and
token-by-token decode (tests in `test/forward.test.js`, `test/threads.test.js`, `test/kernels.test.js`).
4f67552 changed the arithmetic (8-row accumulation, f16 → f32 scale conversion); its greedy output
matched the previous build for the first 87 tokens of the benchmark prompt, and the reference-logit
test now requires the exact argmax only where the f32 reference's top-2 gap exceeds 0.25 logits
(two fixture positions are near-ties, gaps 0.077 and 0.069).

Ideas tried and rejected along the way are listed at the top of `src/wat/llm.wat` (e.g. 4×1, 8×2,
8×6, 16×2, 16×4 prefill register blocks; two 4-row streams; rolled kernels).

## 5. Results

### 5.1 Decode and prefill (128-token prompt, 128 generated tokens)

`npm run bench:compare -- --engines llmwasm,wllama,llamacpp,llmasm,llamacppwsl --runs 5` →
`results/compare-2026-12-07-v2.json|md`. In the charts the light blue bars are llm.wasm v1 from the
v1 session; all other bars are from the v2 session.

![decode](img/v2-decode.svg)

Decode tok/s, v2 session, median (min–max) of 5 runs:

| engine | 1 thread | 4 threads | 8 threads | auto |
|---|---:|---:|---:|---:|
| **llm.wasm v2** (Chromium) | 52.0 (50.8–54.7) | 64.4 (62.9–66.0) | 62.3 (61.1–62.4) | 62.8 (56.9–67.1) |
| wllama 4.0.0 (Chromium) | 23.9 (23.0–24.8) | 40.7 (39.8–41.1) | 45.1 (44.0–47.3) | 45.3 (42.8–45.8) |
| llama.cpp, Windows | 59.3 (59.0–59.9) | 68.4 (67.3–69.2) | 65.5 (63.0–66.0) | 65.2 (61.7–65.6) |
| llama.cpp, WSL2 | 59.2 (57.6–60.6) | 66.6 (66.3–66.8) | 64.0 (63.7–64.3) | 63.7 (62.2–64.7) |
| llm.asm, WSL2 | 64.5 (60.4–66.1) | 70.4 (68.5–72.8) | 64.0 (63.6–64.7) | 53.7 (22.2–54.1) |
| *llm.wasm v1 (v1 session)* | *49.3 (45.7–53.3)* | *57.5 (56.7–58.9)* | *55.6 (53.3–56.9)* | *59.0 (55.1–62.6)* |

![prefill](img/v2-prefill.svg)

Prefill tok/s (128-token prompt), v2 session:

| engine | 1 thread | 4 threads | 8 threads | auto |
|---|---:|---:|---:|---:|
| **llm.wasm v2** | 126 (107–134) | 329 (269–409) | 538 (468–570) | 632 (469–647) |
| wllama | 50 (43–53) | 111 (108–113) | 187 (183–189) | 186 (181–190) |
| llama.cpp, Windows | 159 (158–159) | 575 (514–585) | 590 (565–660) | 620 (587–681) |
| llama.cpp, WSL2 | 177 (176–177) | 568 (395–633) | 649 (622–661) | 646 (637–650) |
| llm.asm, WSL2 | 244 (242–249) | 626 (599–676) | 725 (716–837) | 412 (101–434) |
| *llm.wasm v1 (v1 session)* | *102 (98–104)* | *316 (271–331)* | *378 (346–410)* | *432 (315–452)* |

Before/after, llm.wasm relative to the native engines **measured in the same session**:

| ratio | 1 thread | 4 threads | 8 threads | auto |
|---|---:|---:|---:|---:|
| decode ÷ llama.cpp (Windows), v1 → v2 | 0.90 → 0.88 | 0.90 → **0.94** | 0.95 → 0.95 | 0.97 → 0.96 |
| decode ÷ llm.asm, v1 → v2 | 0.80 → 0.81 | 0.88 → **0.91** | 0.93 → 0.97 | (1.38 → 1.17)¹ |
| prefill ÷ llama.cpp (Windows), v1 → v2 | 0.65 → **0.79** | 0.58 → 0.57 | 0.66 → **0.91** | 0.75 → **1.02** |
| prefill ÷ llm.asm, v1 → v2 | 0.42 → 0.52 | 0.48 → 0.53 | 0.48 → **0.74** | (0.85 → 1.53)¹ |
| llm.wasm v2 ÷ v1 code on the same day (v1b), decode | 1.13 | 0.93 | 0.90 | 0.91 |
| llm.wasm v2 ÷ v1 code on the same day (v1b), prefill | 1.50 | 1.71 | 1.49 | 1.32 |

¹ llm.asm's "auto" (15 threads) is unstable under WSL2 (min 22 tok/s decode, 101 tok/s prefill).

Reading: prefill improved robustly in every view (×1.3–1.7 against the v1 code on the same day,
ratio to native up at 1, 8 and auto threads). The 4-thread prefill cell is the exception: v2's
runs spread from 269 to 409 tok/s and the median ratio did not move; we did not investigate it.
Decode improved by a few percent relative to native at 4 threads (0.90× → 0.94×), consistent with
the A/B (+8 %) but within cross-session noise; the 1-thread ratio did not improve.

**TTFT, load and memory** (v2 session; v1 in parentheses):

| engine | TTFT 1t | TTFT 4t | TTFT 8t | TTFT auto | load (ms) | peak memory |
|---|---:|---:|---:|---:|---:|---|
| **llm.wasm v2** | 1019 (1254) | 389 (406) | 238 (339) | **203** (296) | **488–522 fixed threads (1390–1410); 1494 auto incl. tuning (2990)** | renderer 1562–1614 MiB (1505–1558) |
| wllama | 2601 | 1179 | 710 | 713 | 2271–2354 | renderer 1356–1485 MiB |
| llama.cpp, Windows | 805 | 230 | 203 | 203 | 240–341 | 1142 MiB working set (887 MiB private) |
| llm.asm, WSL2 | 524 | 204 | 177 | 310 | 11–13 | 664 MiB max RSS |

![ttft](img/v2-ttft.svg)

With its auto thread choice (2–4 decode / 8–12 prefill threads picked by the tuner in these runs)
llm.wasm's TTFT for 128 tokens now equals native llama.cpp's (203 ms). The renderer peak grew by
~55 MiB although the wasm memory shrank by 36 MiB (f16 scales: weights 639.7 → 604.2 MiB); the
likely cause is the 4 × 32 MB read buffers in flight during load — not profiled.

**Greedy output.** All five engines generate the same 64 tokens as in v1 (exact ids for llm.wasm vs
llm.asm; re-tokenized text for wllama and llama.cpp); llm.wasm v2's output is identical to v1's and
stable across runs and thread counts.

### 5.2 Effective bandwidth (decode)

With f16 scales llm.wasm now streams the same Q8_0 bytes as llama.cpp and llm.asm, ~633 MB per
token (596 M int8 weights + 37 M of scales; v1 llm.wasm: ~670 MB with f32 scales). At 4 threads:
llm.wasm v2 64.4 tok/s ≈ **40.8 GB/s**, llama.cpp 68.4 ≈ 43.3 GB/s, llm.asm 70.4 ≈ 44.6 GB/s
(v1 llm.wasm: 57.5 tok/s × 670 MB ≈ 38.5 GB/s). That is ~46–50 % of the 89.6 GB/s theoretical DRAM
bandwidth and ~68 % of the pure wasm `v128.load` stream rate measured in M1 (~60 GB/s).

### 5.3 Regimes that are not bandwidth-bound

`npm run bench:regimes -- --engines llmwasm,llamacpp --sections kernel,prefill,depth --runs 3` →
`results/regimes-2026-12-07-v2.json|md`.
Fixed 8 threads, same token ids for every engine (`bench/prompts/long.ids`), ctx 16 544; native
llama.cpp via `llama-bench`. Only llm.wasm and native llama.cpp (Windows) were re-measured; the
wllama, llm.asm and llama.cpp-WSL2 rows are in [report v1 §4.4](benchmark-report-v1.md#44-regimes-that-are-not-bandwidth-bound).

**(a) Prefill vs prompt length** (tok/s, empty cache, 8 threads):

![prefill sweep](img/v2-prefill-sweep.svg)

| engine | 32 tokens | 128 tokens | 512 tokens | 2048 tokens |
|---|---:|---:|---:|---:|
| **llm.wasm v2** | 427 (416–434) | 435 (432–456) | 397 (394–406) | 282 (280–283) |
| llama.cpp, Windows (v2 session) | 549 (541–553) | 640 (639–655) | 528 (519–540) | 442 (422–450) |
| *llm.wasm v1 (v1 session, kernel bench first)* | *324 (320–329)* | *329 (307–334)* | *285 (271–292)* | *186 (183–191)* |
| *llama.cpp, Windows (v1 session)* | *543* | *600* | *516* | *423* |
| llm.wasm ÷ llama.cpp, v1 → v2 | 0.60 → 0.78 | 0.55 → 0.68 | 0.55 → 0.75 | 0.44 → **0.64** |

From 128 to 2048 tokens, v2 prefill drops by 35 % (v1: 43 %; llama.cpp: 31 %): query tiling
removed most of the extra falloff. The v1 → v2 ratio gain here (+24…+45 %) is larger than the
6347d26 A/B suggests for short prompts because the v1 row was measured after the kernel
micro-benchmark (§3.1). Absolute regime prefill numbers are also lower than in the 5-engine run
(435 vs 538 tok/s for 128 tokens at 8 threads: different page, ctx 16 544 vs 4096, and the
benchmark id sequence vs the text prompt); single runs of an intermediate build (f39671c) earlier the
same day reached 655–713 tok/s for 128 tokens. Treat the regime prefill numbers as ±30 % across
sessions and rely on the same-session ratios.

**(b) Decode at context depth** (tok/s for 32 tokens after a prefilled context, 8 threads):

![depth decode](img/v2-depth-decode.svg)

| engine | depth 2048 | depth 8192 | depth 16384 |
|---|---:|---:|---:|
| **llm.wasm v2** | **46.3** (45.9–46.7) | **24.3** (23.6–24.8) | **13.3** (13.2–13.9) |
| llama.cpp, Windows (v2 session) | 42.3 (42.1–44.1) | 19.7 (15.4–20.1) | 9.1 (6.8–9.2) |
| *llm.wasm v1 (v1 session)* | *40.8* | *22.2* | *12.7* |
| *llama.cpp, Windows (v1 session)* | *42.7* | *18.9* | *8.4* |
| llm.wasm ÷ llama.cpp, v1 → v2 | 0.96 → **1.09** | 1.18 → **1.23** | 1.50 → 1.46 |

llm.wasm now decodes faster than native llama.cpp at every measured depth. At 16K tokens the KV
cache read per token (1.75 GiB, bf16) dominates and the ratio is unchanged within noise; at 2K the
fused projection + attention phase and the layout/f16 gains show (+13 % absolute, +14 % in ratio).
(For reference, v1-session values of the other engines at 2K / 8K / 16K: wllama 18.4 / 6.0 / 3.1,
llm.asm 38.5 / 16.9 / n/a.)

**(c) In-cache kernels** (GMAC/s, weights in L1–L3, median (min–max) of 3 runs; v2 run with the
kernel micro-benchmark last in the page, v1 run with it first):

| kernel | 1 thread v1 → v2 | 4 threads v1 → v2 | 8 threads v1 → v2 |
|---|---:|---:|---:|
| llm.wasm GEMM, gate 3072×1024, 128 tokens | 47 → **69** (68–70) | 144 → **226** (224–228) | 178 → **258** (227–258) |
| llm.wasm GEMM, down 1024×3072, 128 tokens | 32 → **70** (46–72) | 111 → **143** (128–150) | 167 → **214** (195–233) |
| llm.wasm GEMV in cache, gate 3072×1024 | 47 → 52 (43–60) | 126 → 184 (179–189) | 118 → 151 (117–152) |
| llm.wasm GEMV in cache, down 1024×3072 | 35 → 59 (30–60) | 70 → 99 (98–100) | 111 → 146 (127–148) |
| llama.cpp `test-backend-ops` MUL_MAT q8_0, n = 512 (GEMM) | – | – | 294 → 293 (default threads, 1 run) |

The 4f67552 A/B measured the gate GEMM at 72 (1 thread) and 272 GMAC/s (8 threads). llm.wasm's
8-thread GEMM is now ~0.88–0.93× llama.cpp's AVX-512 VNNI GEMM (v1: 0.6×); one wasm core does
~69–72 GMAC/s in cache and ~55 GMAC/s in the real 128-token prefill (126 tok/s × 0.44 G MAC/token).

**(d) Batched decode** was not re-measured: only llama.cpp supports it (v1: 58.5 tok/s for one
sequence → 260 tok/s aggregate for 16), and llm.wasm still decodes one sequence at a time.

### 5.4 Model lifecycle — not re-run

The lifecycle benchmark (`npm run bench:lifecycle`: load from `File`, first visit through OPFS,
load from OPFS after a browser restart, unload + reload, memory before/after unload) was **not
re-run for v2**; its v1 results stay in [report v1 §4.2](benchmark-report-v1.md#42-model-lifecycle).
What we have for the v2 load path:

| measurement | v1 | v2 | source |
|---|---:|---:|---|
| load from `File`, fixed threads (1 / 4 / 8), median | 1390 / 1410 / 1394 ms | **522 / 488 / 497 ms** | comparison runs (5 each) |
| load from `File`, `threads: 'auto'`, fresh profile (tuning not cached) | 2990 ms | **1494 ms** | comparison runs |
| load, 4 threads fixed, in-memory Blob | 878 ms | **425 ms** | f39671c A/B (vs 626fab0) |
| load, `threads: 'auto'`, tuning cached | 1248 ms | **~530 ms** | f39671c A/B |
| reload from OPFS, 4 threads (smoke test) | 1151 ms (M2) | **586 ms** | f39671c commit message |
| wllama, load from `File` (auto = 8 threads) | 1953 ms (lifecycle), 1960–2147 (comparison) | 2271–2354 ms (comparison) | — |
| wllama, load from OPFS after restart | 894 ms | not measured | lifecycle v1 |

In v1, wllama loaded 2.5× faster than llm.wasm from OPFS (0.9 vs 2.3 s), half of llm.wasm's time
being a per-load autotune. In v2 the autotune is cached and the reads are 3–4× faster, so a
cached-tuning OPFS load (~0.5–0.6 s by the A/B and smoke-test numbers) should now be at or below
wllama's 0.9 s — but this has not been measured with the lifecycle harness, and the first load
with `threads: 'auto'` on a new device still pays ~1 s for tuning.

### 5.5 Code size

`npm run size` (`results/size-2026-12-07-v2.json`, 2070ffa; v1: `results/size-2026-12-07.json`,
byte-identical wasm and runtime JS at ce900c3). KB = 1024 bytes. Budgets (`scripts/size-budget.json`,
enforced by `test/size.test.js`): wasm raw ≤ 24,576 B, runtime JS brotli ≤ 15,872 B, total brotli
≤ 22,528 B — all met (22,513 / 15,276 / 21,021 B).

![code size](img/v2-code-size.svg)

| artifact | v1 raw | v2 raw | v2 gzip -9 | v2 brotli | v1 gzip / brotli |
|---|---:|---:|---:|---:|---:|
| llm.wasm: `dist/llm.wasm` | 11.2 KB (11,446 B) | **22.0 KB (22,513 B)** | 6.6 KB | 5.6 KB | 4.3 / 3.8 KB |
| llm.wasm: runtime JS (esbuild, minified) | 38.4 KB | 40.4 KB | 16.4 KB | 14.9 KB | 15.6 / 14.2 KB |
| **llm.wasm: wasm + runtime JS** | **49.6 KB** | **62.4 KB** | **23.0 KB** | **20.5 KB** | 19.8 / 18.0 KB |
| llm.wasm: full chat page | 219.7 KB | 232.5 KB | 87.1 KB | 77.6 KB | 83.8 / 74.9 KB |
| **llm.asm: `build/asm-llm`** | 45.9 KB (47,048 B) | (same) | 22.0 KB | – | |
| wllama 4.0.0 | 10,701 KB | (same) | 3,115 KB | – | |
| llama.cpp b13041 (Windows) | 16,478 KB | (same) | 6,021 KB | – | |

Where the +11,067 wasm bytes went: unrolled 8-row decode and 8×4 prefill kernels +6,221 B
(4f67552; rolled variants were 1.1–3.9 KB smaller but ran the GEMM at 55–67 instead of 72 GMAC/s),
work stealing +286 B, tiled attention with an unrolled 8-query score loop and 4-row decode score
loop +4,474 B (6347d26), fused q/k/v + attention +86 B. Runtime JS +2.0 KB raw / +0.7 KB brotli
(Q8_0x8 repack helpers, slab loader, tuning cache). Fallback builds: `llm-simd` 15.8 KB,
`llm-scalar` 6.7 KB, `-st` twins 6.5–21.8 KB.

The complete llm.wasm runtime (similar functional scope to llm.asm's binary: tokenizer, chat
template, sampling, threads) is now 36 % larger than llm.asm raw and 5 % larger gzipped (v1: 8 %
larger raw, 10 % smaller gzipped).

## 6. Analysis — what is left versus native

- **Decode (bandwidth): ~6 % from llama.cpp, ~9 % from llm.asm at 4 threads.** All engines are at
  40–45 GB/s, about half the theoretical DRAM bandwidth. llm.wasm's remaining overhead is per token:
  113 barriers (v1: 141), attention, the residual/norm work replicated in every thread, and ~0.2 ms of
  JS (postMessage round trip, sampling). The 626fab0 profile showed barrier wait at 0.83 ms of
  ~12.7 ms per token at 4 threads; the matvec phases are at the ~60 GB/s wasm read ceiling for the
  threads that run them. Single-threaded the gap is larger (0.88× llama.cpp, 0.81× llm.asm): one
  wasm core streams less than one native core. The remaining lever is fewer bytes per token
  (4-bit weights), not faster code: Q4_K_M reads ~0.57 of Q8_0's bytes (~4.85 vs 8.5 bits per weight), so ~1.7× decode is expected.
- **Prefill (compute): SIMD width.** Per core: llm.asm ~107 GMAC/s (AVX2 `vpmaddubsw` / `vpmaddwd`
  on 256-bit vectors), llama.cpp ~70 (AVX-512 VNNI, executed as 2 × 256-bit on these Zen 5 mobile
  cores), llm.wasm ~55 in the real prefill and 69–72 in cache. Wasm SIMD is 128-bit:
  `i32x4.relaxed_dot_i8x16_i7x16_add_s` does 16 int8 MACs per instruction (`vpdpbusd` on a 512-bit
  register: 64), and the x86 sign trick (|x|, sign(x)·w) costs extra ops per block. The 8×4 register
  block amortizes the weight loads and sign handling over 4 tokens, which is why in-cache GEMM rose
  by 47 %; a wider vector ISA is not available to wasm. With 8–12 threads llm.wasm now matches
  native llama.cpp (0.91–1.02×) because it scales to more threads (dynamic L1-tile scheduling) while
  llama.cpp's default is 8; llm.asm is still 1.35× faster at 8 threads.
- **Long prompts.** At 2048 tokens llm.wasm is 0.64× llama.cpp (v1 0.44×). Its attention is still
  computed per tile over the causal prefix in f32 from a bf16 cache; llama.cpp uses a flash-attention
  path with 512-token ubatches. int8 K for QKᵀ and larger tiles are the next steps.
- **Long-context decode** is llm.wasm's strength (1.09–1.46× llama.cpp from 2K to 16K): both q heads
  of a GQA pair are served by one pass over a bf16 K/V cache.
- **Load.** 0.5 s from a `File` vs wllama's 2.3 s in this session and llama.cpp's 0.25 s (mmap).
  Remaining: the first `threads: 'auto'` load on a device still tunes (~1 s); reading OPFS through a
  sync access handle in the workers (~0.1 s for the reads in a scratch experiment) would cut the
  read time further, but only for OPFS sources. The lifecycle (OPFS, restart, unload) needs a re-run.
- **Batched decode is unsupported.** llama.cpp turns decode compute-bound with several sequences
  (4.4× aggregate at 16); llm.wasm decodes one sequence. Useful for parallel tool calls or
  speculative decoding later; not on the current roadmap.
- **Size** doubled for the wasm module; the gzipped runtime is still at llm.asm's size.

## 7. Limitations and threats to validity

- Everything from report v1 §6 still applies: one machine, one model (0.6B), one quantization
  (Q8_0); laptop thermals; llm.asm and llama.cpp-WSL2 in a Hyper-V VM; native throughput from
  `llama-bench` (positions 0–127) vs browser engines from real generations (positions 128–255);
  renderer-only browser memory; warm OS cache only; greedy equality on one prompt.
- **Cross-session drift is the dominant uncertainty of the v1 → v2 comparison.** The native engines
  moved by up to ±12 % between sessions and wllama by up to −40 %; the v1 llm.wasm code measured on
  the v2 day decoded faster than v2 in the full run. Only the same-session ratios and the per-commit
  A/B numbers support decode claims; we claim ~+8 % (A/B) and 0.90× → 0.94× of llama.cpp, nothing more.
- The A/B gains were measured on single builds alternated in fresh pages, 3–6 runs each; two of the
  five changes (f39671c's sampler part, 2070ffa) showed no gain beyond noise and are not claimed.
- The v1 regimes run had the kernel micro-benchmark first in the page, which depresses the
  following prefill numbers; the v1 → v2 prefill-sweep ratios overstate the gain for short prompts.
  The scratch observation behind this (~20–25 %) and the single-run regime numbers of intermediate
  builds are not part of the committed results.
- Regimes, lifecycle and batched decode were not re-measured for wllama, llm.asm and llama.cpp-WSL2;
  the lifecycle benchmark was not re-run at all for v2 (machine reserved for other work).
- The 4-thread prefill of llm.wasm v2 had a wide spread (269–409 tok/s) and no ratio improvement;
  unexplained.

## 8. Next steps

1. **Finish M3.5 (tools / MCP):** validation with the real model, tool-calling eval with and without
   constrained decoding (`npm run eval:tools`), polish.
2. **4-bit weights, Q4_K_M first** (then Q4_0 / Q6_K if cheap): WAT kernels, tests, a
   quant-comparison harness; ~1.7× decode expected from fewer bytes per token. Per-model wasm
   variants start here.
3. **WebGPU backend** — the main lever for the machines with a GPU (RTX 4090 laptop, M4 Mac).
4. **Qwen3.5** (M5): 0.8B text → vision → 2B → 4B Q4.
5. **Run the benchmark kit (`npm run pack:bench`) on the M4 Mac and the Intel + RTX 4090 laptop**
   and publish a multi-machine report (CPU and, later, WebGPU).
6. Smaller items: re-run the lifecycle benchmark for v2; OPFS sync-access-handle reads; profile the
   load-time memory peak; int8 K / larger tiles for long-prompt prefill attention.

## Appendix: reproduce

```
npm install && npm run build
npm test                                   # 135 tests (incl. forward bit-identity, kernels, threads)
npm run size                               # budgets in scripts/size-budget.json
npm run bench:compare -- --engines llmwasm,wllama,llamacpp,llmasm,llamacppwsl --runs 5 --out results/compare-<date>-v2.json
npm run bench:regimes -- --engines llmwasm,llamacpp --sections kernel,prefill,depth --runs 3 --out results/regimes-<date>-v2.json
node scripts/report-charts.mjs --compare results/compare-2026-12-07-v2.json --before-compare results/compare-2026-12-07.json \
  --regimes results/regimes-2026-12-07-v2.json --before-regimes results/regimes-2026-12-07.json --lifecycle none \
  --size-json results/size-2026-12-07-v2.json --before-size results/size-2026-12-07.json --prefix v2- --out docs/img
```
Per-optimization A/B: check out the commit and its parent (e.g. `git worktree add scratch/base <sha>^`)
and alternate the two builds; the measured numbers are in each commit message
(`git log --format=%B -5 2070ffa`).
