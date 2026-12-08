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

Use **Compute Auto (WebGPU)** for everything except the smallest model's decode; keep **Threads Auto**. For Qwen4, set
**GPU memory budget: No limit**.

| model | workload | best setting | llm.wasm tok/s | llama.cpp best on this Mac | source | status |
|---|---|---|---:|---:|---|---|
| Qwen3-0.6B Q8_0 | decode | CPU, threads Auto (8 decode / 12 prefill) | **328–335** (WebGPU 309) | Metal 343 | `results/kit-2026-12-08-m4.md` | M |
| Qwen3-0.6B Q8_0 | prefill, long prompts | WebGPU | **4503** pp128, 4612 pp2048 (CPU 2522, 758); ~5500 pp128 with the bm32 autotune pick | Metal 8639 pp128 | same; `results/prefill-2026-12-08-m4-webgpu.md` | M / MD |
| Qwen3-0.6B Q8_0 | long context | WebGPU | **153** decode at 8K depth (CPU 78) | – | same | M |
| Qwen3.5-0.8B Q8_0 | all | WebGPU | **352** / 4300 (CPU 260 / 1780) | Metal 275 / 6318 | `results/kit-2026-12-08-m4-summary.md` | M |
| Qwen3-1.7B Q4_K_M | all | WebGPU | **173** / 2027 (CPU 167 / 631) | Metal 244 / 3411 | same | M |
| Qwen3.5-2B Q4_K_M | all | WebGPU | **168** / 1943 | Metal 201 / 3075 | same | M |
| Qwen3.5-4B Q4_K_M | all | WebGPU | **84.5** / 852 | Metal 96.9 / 1297 | same | M |
| Qwen3.5-4B Q8_0 | all | WebGPU | **89.6** / 924 | Metal 77.4 / 1365 | same | M |
| Qwen4-35B-A3B UD-Q4_K_M | decode | WebGPU, **budget No limit** (n-gram table on the GPU), speculative adaptive (default) | **73.8** with MTP off; **70.4** with adaptive MTP (always-on MTP: 62.4) | Metal 73.2 | `results/kit-2026-12-08-m4-ple-table.md`, `results/kit-2026-12-08-m4-mtp-adaptive.md` | MD |
| Qwen4-35B-A3B UD-Q4_K_M | prefill | WebGPU | **~430** | Metal 869 | `results/kit-2026-12-08-m4-qwen4-summary.md` | M |
| Qwen4-35B-A3B UD-Q4_K_M | CPU only | CPU (6 wasm memories), threads Auto, speculative adaptive (keeps MTP: it wins on wasm) | **50.6** MTP off; **53.1** adaptive MTP; prefill 232 | CPU 45.9 / 183 | `results/kit-2026-12-08-m4-ple-reads.md`, `results/kit-2026-12-08-m4-mtp-adaptive.md` | MD |
| Qwen4-35B-A3B UD-Q4_K_M | long context | default ctx 16K with **QSA on** (the default) | 16K depth: WebGPU **51.9**, CPU **34.9** (dense CPU: 14.7) | Metal 66.8, CPU 32.8 | `results/qsa-depth-2026-12-08-m4.json` (summary in the Qwen4 summary) | M |

**Other browsers on the Mac**
- **Firefox 161:** same choices as Chrome. WebGPU decode reaches 315 (0.6B) and 56–61 tok/s (Qwen4); before AMD's
  readback fix it was timer-bound at 20 / 10 tok/s (`results/kit-2026-12-08-m4-firefox-checks.md`, M). The best Qwen4
  CPU decode was 43–44 tok/s, before the n-gram read fix (`results/kit-2026-12-08-m4-qwen4-summary.md`, MD).
- **Safari 27:**
  - Use **WebGPU**: Safari's wasm has no relaxed SIMD and no multi-memory, so its CPU engine is slower than
    Chrome's. Threads Auto now picks 8 decode threads in Safari: Qwen3-0.6B CPU decode ~200 tok/s, was ~122
    (`results/kit-2026-12-08-m4-safari-threads.md`, M); WebGPU decodes at 321 (`results/kit-2026-12-08-m4-summary.md`).
  - A tab dies above ~16 GB on Macs with more than 16 GB RAM, ~8 GB otherwise
    (`results/kit-2026-12-08-m4-safari-memprobe.md`). llm.wasm refuses models over its Safari budget: 6 GB by default,
    ~12 GB on this Mac after the probe page's **Use as the Safari budget**.
  - Qwen4 doesn't fit: use Chrome or Firefox.

## AMD laptop — Ryzen AI 7 PRO 350 (8 cores / 16 threads, AVX-512) + Radeon 860M iGPU, 56 GB, Windows, Chrome

Use **WebGPU** for every model (it beats the CPU on decode and prefill here), in Chrome / Edge or Firefox. On the CPU
backend: **4 threads** decode best, **Auto** prefill best. For Qwen4 set **GPU memory budget: No limit** (the iGPU shares
the 56 GB of RAM; Auto can't tell its size).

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
- Numbers move a few % between sessions. Within a row, compare engines from the same file.
