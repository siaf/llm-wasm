# Best settings by machine and model

Which configuration runs fastest, per machine class and model. Every row cites the measured number, the results file
it comes from, and llama.cpp's best on the same machine. Status:
**M** = measured in the same session as its comparison · **MD** = measured, in a different session from the number it
is compared with · **E** = expected, not measured.

Decode = generation speed (tok/s while writing an answer); prefill = prompt processing (tok/s, matters for long
prompts, documents, chat history). Defaults are already good on most machines: **Compute Auto, Threads Auto, Context
Auto**. The tables say when to change them.

## How to apply a setting

| setting | web UI (Settings → Engine) | JS API |
|---|---|---|
| backend | **Compute**: Auto / CPU (WebAssembly) / GPU (WebGPU) | `createEngine({ model, backend: 'auto' \| 'wasm' \| 'webgpu' })`. `'auto'` = WebGPU when a hardware adapter passes the self-test |
| threads (CPU backend) | **Threads**: Auto / 1 … n | `threads: 'auto' \| n`. Auto tunes decode and prefill counts at load and caches them; to pin them, `decodeThreads: n`, `prefillThreads: n` |
| GPU memory budget | **GPU memory budget**: Auto / 4 … 48 GB / No limit | `gpu: { budgetBytes: 'auto' \| bytes \| Infinity }` (Infinity = No limit) |
| Qwen4 n-gram table on the GPU | follows the budget: on when the budget is **No limit** or big enough (≥ ~40 GB). With Auto on a Mac, the budget hint says so | `gpu: { pleTable: 'auto' \| true \| false }`, outcome in `engine.info.gpu.pleTable` |
| expert offload (Qwen4, WebGPU) | automatic when the weights exceed the budget | automatic; `engine.info.gpu.offload` shows it |
| speculative decoding (Qwen4 MTP) | — (always the default) | load: `speculative: 'mtp'` (default) \| `false`. Per call: `generate(input, { speculative: true \| 'always' \| false })`; `true` = adaptive |
| context length / QSA | **Context length**: Auto / sizes | `ctx: n` (Qwen4 default 16384); `qsa: { topK }` or `qsa: false` (Qwen4 sparse attention, on by default) |

## Apple Silicon — M4 Max (40-core GPU, 128 GB), Chrome 158

Use **Compute Auto (WebGPU)** for everything (the CPU only ties on Qwen3-0.6B decode); keep **Threads Auto**. For
Qwen4 set **GPU memory budget: No limit**. Numbers: the consolidated run on main `ece7e80`, llama.cpp b13041 in the
same session (`results/kit-2026-12-08-m4-consolidated-summary.md`), unless the row cites another file.

| model | workload | best setting | llm.wasm tok/s | llama.cpp best on this Mac | source | status |
|---|---|---|---:|---:|---|---|
| Qwen3-0.6B Q8_0 | decode | WebGPU or CPU (equal) | **336.5** WebGPU, 327.5 CPU | Metal 351.8 | consolidated | M |
| Qwen3-0.6B Q8_0 | prefill, long prompts | WebGPU | **4864** pp128 (CPU 2308) | Metal 8659 | consolidated | M |
| Qwen3-0.6B Q8_0 | long context | WebGPU | **153** decode at 8K depth (CPU 78) | – | `results/kit-2026-12-08-m4.md` | MD |
| Qwen3.5-0.8B Q8_0 | all | WebGPU | **365.4** / 4216 (CPU 251.9 / 1722) | Metal 275.1 / 6342 | consolidated | M |
| Qwen3-1.7B Q4_K_M | all | WebGPU | **185.5** / 2039 (CPU 163.6 / 629) | Metal 244.5 / 3388 | consolidated | M |
| Qwen3.5-2B Q4_K_M | all | WebGPU | **177.1** / 1951 | Metal 201.4 / 3062 | consolidated | M |
| Qwen3.5-4B Q4_K_M | all | WebGPU | **90.3** / 858 | Metal 94.2 / 1305 | consolidated | M |
| Qwen3.5-4B Q8_0 | all | WebGPU | **86.7** / 921 | Metal 79.4 / 1404 | consolidated | M |
| Qwen4-35B-A3B UD-Q4_K_M | decode | WebGPU, **budget No limit** (n-gram table on the GPU), speculative adaptive (default) | **73.2** | Metal 72.7 | consolidated | M |
| Qwen4-35B-A3B UD-Q4_K_M | prefill | WebGPU | **402** | Metal 865 | consolidated | M |
| Qwen4-35B-A3B UD-Q4_K_M | CPU only | CPU (6 wasm memories), threads Auto, speculative adaptive (keeps MTP: it wins on wasm) | **47.4** / 210 | CPU 35.7 / 153 | consolidated | M |
| Qwen4-35B-A3B UD-Q4_K_M | long context | default ctx 16K with **QSA on** (the default) | 16K depth: WebGPU **51.9**, CPU **34.9** (dense CPU: 14.7) | Metal 66.8, CPU 32.8 | `results/qsa-depth-2026-12-08-m4.json` (summary in `results/kit-2026-12-08-m4-qwen4-summary.md`) | MD |
| Qwen4-35B-A3B **Q8_0** | highest precision | WebGPU, **budget No limit**, speculative adaptive | smoke run (not a benchmark): **68** decode / 415 pp128, 37 GB GPU footprint (UD-Q4_K_M in the same session: 72 / 415, 34 GB) | – | `results/quant-2026-12-08-m4-qwen4-largest.md` | M |

**Largest model on 128 GB.**
- **Q8_0** (60 GB of files) is the largest Qwen4 quant to run, on WebGPU (37 GB GPU footprint) and on the wasm CPU
  backend (10 wasm memories, 37 GB; smoke decode ~50 tok/s).
- WebAssembly is not the limit: multi-memory spreads the weights over 4 GiB memories, and Chrome reserved 125 of them.
  RAM and the GPU working set (~107 GiB on this Mac) are.
- Skip **UD-Q8_K_XL**: WebGPU stores its BF16 matrices as f32 (−35 % decode), and wasm turns them into Q8_0. Skip
  **BF16**: it needs about 180 GB on the GPU and only re-quantizes to Q8_0 on the CPU.
- **UD-Q5_K_XL** (Q5_1 n-gram table) runs on both backends too, smoke decode 56 tok/s on WebGPU. It is slower than Q8_0
  there, so it's no reason to pick it over Q8_0.
- See `results/quant-2026-12-08-m4-qwen4-largest.md` for the details.

**Other browsers on the Mac**
- **Firefox 161:** same choices as Chrome. WebGPU decode: 319 (0.6B), 62 tok/s (Qwen4); Qwen4 CPU 42 tok/s
  (consolidated, M). Before AMD's readback fix it was timer-bound at 20 / 10 tok/s.
- **Safari 27:**
  - Use **WebGPU**: Safari's wasm has no relaxed SIMD and no multi-memory, so its CPU engine is slower than
    Chrome's. Threads Auto now picks 8 decode threads in Safari: Qwen3-1.7B CPU 67 tok/s, was ~36
    (`results/kit-2026-12-08-m4-safari-threads.md`); WebGPU 175 (consolidated, M).
  - A tab dies above ~16 GB on Macs with more than 16 GB RAM, ~8 GB otherwise
    (`results/kit-2026-12-08-m4-safari-memprobe.md`). llm.wasm refuses models over its Safari budget: 6 GB by default,
    ~12 GB on this Mac after the probe page's **Use as the Safari budget**.
  - Qwen4 doesn't fit: use Chrome or Firefox.

## AMD laptop — Ryzen AI 7 PRO 350 (8 cores / 16 threads, AVX-512) + Radeon 860M iGPU, 64 GB DDR5-5600 (55.6 GiB visible to Windows), Windows, Chrome

Use **WebGPU** for every model (it beats the CPU on decode and prefill here), in Chrome / Edge or Firefox. On the CPU
backend: **4 threads** decode best, **Auto** prefill best. For Qwen4 set **GPU memory budget: No limit** (the iGPU shares
system RAM: 8 GiB reserved for it, the rest of the 64 GB shared; Auto can't tell its size).

| model | workload | best setting | llm.wasm tok/s | llama.cpp best on this laptop | source | status |
|---|---|---|---:|---:|---|---|
| Qwen3-0.6B Q8_0 | all | WebGPU | **108.1** / 1594 | Vulkan 101.7 / 2737 | `results/compare-2026-12-07-webgpu.md` | M |
| Qwen3-0.6B Q8_0 | CPU only | CPU, **threads 4** for decode (Auto for prefill) | **64.4** at 4 threads, prefill **632** Auto | CPU 68.4 at 4 threads / 620 Auto | `docs/benchmark-report-v2.md`, `results/compare-2026-12-07-v2.md` | M |
| Qwen3-0.6B Q8_0 | long context (CPU) | CPU, 8 threads | **13.3** decode at 16K depth | CPU 9.1 | `results/regimes-2026-12-07-v2.md` | M |
| Qwen3-0.6B Q4_K_M | all | WebGPU | **132.6** / 1842 | Vulkan 142.7 / 2582 | `results/compare-2026-12-07-webgpu.md` | M |
| Qwen3-1.7B Q4_K_M | all | WebGPU | **53.4** / 628 | Vulkan 59.9 / 831 | same | M |
| Qwen3.5-0.8B Q8_0 | all | WebGPU | **86.5** / 1204 | Vulkan 75.7 / 1884 | `results/compare-2026-12-07-qwen35.md` | M |
| Qwen3.5-2B Q4_K_M | all | WebGPU | **41.8** / 559 | Vulkan 47.6 / 653 | `results/compare-2026-12-07-qwen35-2b4b.md` | M |
| Qwen3.5-4B Q4_K_M | all | WebGPU | **20.1** / 230 | Vulkan 20.7 / 330 | same | M |
| Qwen4-35B-A3B UD-Q4_K_M | decode | WebGPU, everything resident: **budget No limit** (the n-gram table goes on the GPU too: +24 s load); not a smaller budget (expert offload costs 24–73 %: 16 GiB → 9.7, 8 GiB → 3.4 tok/s) | **16.0** with the table on the GPU (13.2 with it off / budget Auto), prefill 114 | Vulkan 11.8 / 152, CPU 11.6 | `results/kit-2026-12-08-amd-ple-table.md`, `results/offload-2026-12-07.md`, `results/compare-2026-12-07-qwen4-summary.md` | MD |
| Qwen4-35B-A3B UD-Q4_K_M | CPU only | CPU (6 wasm memories), threads Auto | **12.5** MTP off (prefill 83) | CPU 11.4 / 68 | `results/kit-2026-12-08-amd-ple-reads.md`, `results/compare-2026-12-07-qwen4-summary.md` | MD |
| Qwen4-35B-A3B UD-Q4_K_M | prefill, long prompts | CPU, threads Auto (batched MoE prefill) | **86** pp128, 70 pp512 | CPU 66 / 79 | `results/prefill-2026-12-08-qwen4.md` | M |
| Qwen4-35B-A3B UD-Q4_K_M | long context | default ctx 16K with **QSA on** | 16K depth: WebGPU **11.0** (dense 9.6), CPU **10.7** (dense 5.7) | Vulkan 12.4, CPU 10.2 | `results/qsa-depth-2026-12-08.json` | M |

- **Qwen4 n-gram table on the GPU** (`gpu.pleTable`): `'auto'` stays off with the Auto budget, because the iGPU's memory
  size is unknown. With **No limit** it turns on (6 buffers at D3D12's 2 GiB binding limit, ~35 GB of GPU memory in
  total): decode 13.2 → **16.0** tok/s (1.22×), load 45 → 68–71 s, prefill −4 %, same greedy tokens in all 21 runs
  (`results/kit-2026-12-08-amd-ple-table.md`, M).
- **Firefox** (160 here) is as fast as Chrome on WebGPU since the readback fix: 0.6B Q8_0 **107.3** tok/s, Qwen3.5-0.8B
  **82.3** (before: timer-bound at 20.0), prefill pp128 1381 (`results/readback-2026-12-08-firefox-auto.md`, M; Chrome in
  the same session 107.5 / 85.8). Leave `gpu.mapPoll` and `gpu.steps` at Auto. Qwen4 didn't load in Firefox on this
  iGPU (`Mapping WebGPU buffer failed`): use Chrome / Edge for it. A new Firefox profile allows a site ~10 % of the disk:
  grant persistent storage when the download preflight asks.
- **Same-day WebGPU baseline** (bench kit `?profile=m4-gpu`, Chrome 158, budget No limit, `results/kit-browser-amd-m4gpu-*`,
  M): 0.6B Q8_0 102.2 / 1622, Qwen3.5-0.8B Q8_0 84.5 / 1242, Qwen4 16.0 / 118 tok/s (decode / prefill); GPU time per decoded
  token 10.7 / 12.0 / 61.5 ms, led by the FFN gate·up (0.6B), the lm_head (0.8B) and the MoE experts (Qwen4).
- **Speculative decoding (Qwen4 MTP):** keep the adaptive default. It drafts only while drafting beats plain decoding
  on the machine (E for this laptop).

## Intel + NVIDIA laptop (RTX 4090 Laptop, 16 GB VRAM) — to be measured

Expected (E) until the `4090` bench-kit profile runs (`bench/RUNS.md`):

| model | expected best setting |
|---|---|
| dense models up to 4B | WebGPU (Compute Auto) |
| Qwen4-35B-A3B | WebGPU, **budget 15 GB** (the VRAM minus ~1 GB): expert offload keeps the hot experts on the GPU and the rest in RAM. The n-gram table stays on the CPU (offloading). Speculative adaptive. Compare llama.cpp CUDA with `--n-cpu-moe` |
| CPU backend | threads Auto; whether AVX2-only CPUs prefer fixed threads is not measured |

## Notes

- **Threads Auto** measures the fastest decode and prefill counts at load and caches them per model shape. A fixed
  count helped only where the table says so (AMD, decode).
- **No limit on a unified-memory Mac** is safe as long as the model fits in RAM. WebGPU reports no memory size, so
  Auto can't tell, and keeps the Qwen4 n-gram table on the CPU (see `engine.info.gpu.pleTable.reason`).
- **Speculative modes:** `'always'` drafts every step, which is slower on the M4's WebGPU at any acceptance (a cycle
  costs ~2.2 plain steps). `false` skips it; load with `speculative: false` to save its 0.6 GB.
- **WebGPU prefill vs llama.cpp Metal (0.46–0.66×)** comes from matrix hardware: default WebGPU can't use it. Chrome's
  experimental subgroup matrices could close part of the gap once shipped (est. ~0.75–0.8× on Qwen3 0.6B / 1.7B;
  `results/subgroup-matrix-2026-12-08-m4.md`). No setting enables it today.
- **CPU (wasm) K-quant prefill vs llama.cpp CPU (0.72–0.79× on x86)** is the SIMD width: WebAssembly has 128-bit
  SIMD, llama.cpp's Q4_K GEMM uses 512-bit VNNI on AVX-512 machines (~88 vs ~120 GMAC/s per thread). CPU decode is at
  parity on x86 (0.96–1.16×). `results/kit-2026-12-08-amd-cpu-gap.md`. On machines with WebGPU, prefill there instead.
- Numbers move a few % between sessions. Within a row, compare engines from the same file.
