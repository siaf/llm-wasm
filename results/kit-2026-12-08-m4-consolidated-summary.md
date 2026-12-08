# M4 Max consolidated run (2026-12-08, main `ece7e80`)

One HEAD snapshot replacing the day's patchwork of partial runs. Bench kit packed at `ece7e80`, profile `m4`
(GPU budget "No limit": Qwen4's n-gram table goes on the GPU), MTP adaptive (the default). Passes ran one at a time:
Chrome 158, Safari 27.2, Firefox 161, native llama.cpp b13041 CPU (`-ngl 0`) + Metal (`-ngl 99`), then a second
Chrome pass and a Qwen4-only native rerun in the same session.

Cells are decode / prefill tok/s. Browser engines: best thread count, median of 3 runs (Qwen4: 2); llama.cpp:
llama-bench tg128 / pp128.
- Where a model has two passes (Chrome; native Qwen4), the report keeps the better pass for each engine. That is
  symmetric for both sides.
- The first Chrome pass hit a slower machine state, e.g. Qwen3.5-4B Q4_K_M CPU 49.7 vs 53.5. A same-session A/B of
  the `ee78aac` and `ece7e80` kits on that model showed no regression (61.6–69.8 vs 60.4–67.5).
- Another app ran on the machine all day; numbers move a few % between passes.

Full tables and charts: [kit-2026-12-08-m4-consolidated.md](kit-2026-12-08-m4-consolidated.md). Raw:
`results/kit-browser-m4c-*.json`, `results/kit-native-m4-metal-2026-12-08T20-18-26-845Z.json`,
`results/kit-native-m4-metal-2026-12-08T20-22-48-985Z.json`.

## Chrome vs native llama.cpp

| model | llm.wasm CPU | llama.cpp CPU | CPU ratio | llm.wasm WebGPU | llama.cpp Metal | GPU ratio | wllama |
|---|---:|---:|---|---:|---:|---|---:|
| Qwen3-0.6B Q8_0 | 327.5 / 2308 | 275.2 / 2816 | 1.19× / 0.82× | 336.5 / 4864 | 351.8 / 8659 | 0.96× / 0.56× | 159.1 / 476 |
| Qwen3.5-0.8B Q8_0 | 251.9 / 1722 | 199.5 / 1641 | 1.26× / 1.05× | 365.4 / 4216 | 275.1 / 6342 | 1.33× / 0.66× | 131.6 / 363 |
| Qwen3-1.7B Q4_K_M | 163.6 / 629 | 158.3 / 700 | 1.03× / 0.90× | 185.5 / 2039 | 244.5 / 3388 | 0.76× / 0.60× | 97.2 / 196 |
| Qwen3.5-2B Q4_K_M | 128.1 / 554 | 133.9 / 621 | 0.96× / 0.89× | 177.1 / 1951 | 201.4 / 3062 | 0.88× / 0.64× | – |
| Qwen3.5-4B Q4_K_M | 53.5 / 178 | 66.1 / 256 | 0.81× / 0.70× | 90.3 / 858 | 94.2 / 1305 | 0.96× / 0.66× | – |
| Qwen3.5-4B Q8_0 | 49.2 / 231 | 49.1 / 346 | 1.00× / 0.67× | 86.7 / 921 | 79.4 / 1404 | 1.09× / 0.66× | – |
| **Qwen4-35B-A3B UD-Q4_K_M** | 47.4 / 210 | 35.7 / 153 | 1.33× / 1.37× | **73.2** / 402 | 72.7 / 865 | **1.01×** / 0.46× | – |

- **Decode:** llm.wasm WebGPU is at 0.96× or better of llama.cpp Metal on 5 of 7 models (up to 1.33×; Qwen4 1.01×).
  Qwen3-1.7B and Qwen3.5-2B are at 0.76–0.88×. The CPU engine is 0.81–1.33× llama.cpp CPU and beats wllama 1.7–2.1×.
- **Prefill:** WebGPU is 0.46–0.66× of Metal. The matmuls run without matrix units in default WebGPU
  ([prefill-2026-12-08-m4-webgpu.md](prefill-2026-12-08-m4-webgpu.md)). CPU prefill is 0.67–1.37× of llama.cpp CPU.
- **Qwen4:** WebGPU 48.7 → **73.2** tok/s since the first M4 run (`ee78aac`), from:
  - one multi-range request per token for the n-gram rows (`e02977a`);
  - the n-gram table on the GPU with budget "No limit" (`0885cb5` / `2951a52`);
  - adaptive MTP, which stays off on WebGPU where drafting doesn't pay (`6c9bf88`).
  llama.cpp CPU measured 32.4 and 35.7 in two passes this session (45.9 in a morning session), so compare within a
  session.

## Other browsers (same HEAD)

| model | Safari WebGPU | Safari CPU | Firefox WebGPU | Firefox CPU |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 319.6 / 4236 | 186.7 / 351 | 319.3 / 3941 | 323.4 / 984 |
| Qwen3.5-0.8B Q8_0 | 314.6 / 3419 | 158.0 / 306 | 325.0 / 2993 | 244.3 / 897 |
| Qwen3-1.7B Q4_K_M | 174.8 / 1757 | 67.1 / 91 | 167.5 / 1772 | 113.3 / 317 |
| Qwen3.5-2B Q4_K_M | 166.2 / 1641 | 54.1 / 89 | 170.7 / 1574 | 91.9 / 303 |
| Qwen3.5-4B Q4_K_M | 86.4 / 744 | 25.9 / 34 | 84.2 / 693 | 44.2 / 117 |
| Qwen3.5-4B Q8_0 | 85.7 / 803 | – (> 4 GiB, no multi-memory) | 84.7 / 752 | 52.7 / 129 |
| Qwen4-35B-A3B UD-Q4_K_M | refused: "Doesn't fit in Safari" | – | 62.2 / 350 | 42.0 / 129 |

- **Firefox:** WebGPU is no longer timer-bound. In the first run it decoded at 20.2 / 10.0 tok/s; AMD's readback
  fix `f3d3064` now gives 319 (0.6B) and 62 (Qwen4). No storage quota errors.
- **Safari:**
  - Its CPU engine now uses 8 decode threads (`e3ff671`): Qwen3-1.7B 35 → 67 tok/s.
  - Qwen4 is refused before loading instead of crashing the tab: its per-tab limit is ~16 GB on this Mac,
    [kit-2026-12-08-m4-safari-memprobe.md](kit-2026-12-08-m4-safari-memprobe.md).
