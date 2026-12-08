# Qwen4 PLE table on the GPU over D3D12 (AMD Ryzen AI 7 PRO 350 / Radeon 860M, 2026-12-08)

AMD gate verification of the Mac's `0885cb5` (opt-in `gpu.pleTable`), `2951a52` (default `'auto'`) and `c7fb645`
(explicit `false` first, buffer cap from the device limit), at `e87c5b8`.

**Setup.** Ryzen AI 7 PRO 350 (AVX-512), 56 GB RAM, Radeon 860M iGPU (RDNA 3, Chrome 158 on D3D12: 2 GiB storage
binding, so the 11.5 GB table needs 6 buffers). Bench kit `?profile=m4&models=qwen4-35b-a3b-ud-q4_k_m&spec=0&runs=3
&engines=llmwasm-webgpu`; Qwen4-35B-A3B UD-Q4_K_M, 128-token prompt, 128 greedy tokens, ctx 2048, MTP off. Passes in
order C1 B1 C2 B2 D1 E1 D2, a fresh engine per run.

Raw data: `results/kit-browser-amd-pt2-*.json`.

| pass | setting | `info.gpu.pleTable` | decode tok/s: median (min–max) | prefill tok/s | load s |
|---|---|---|---:|---:|---:|
| D | `pletable=0`, budget "No limit" | off: "gpu.pleTable: false" | 13.2 (12.5–13.3) | 119 | 45 |
| E | app default budget (Auto) | off: "GPU memory size unknown (set gpu.budgetBytes)" | 13.2 (12.5–13.2) | 117 | 45 |
| C | `pletable=1`, budget "No limit" | on, 6 buffers, 11.52 GB | **15.8** (15.6–16.0) | 111 | 71 |
| B | default `'auto'`, budget "No limit" | on, 6 buffers: "no GPU memory limit set" | **16.1** (15.6–16.1) | 114 | 68 |

- GPU table on D3D12 with 6 buffers: decode 1.22× (13.2 → 16.0 tok/s); load +24 s (table upload); prefill −4 %.
- All 21 runs produce the same 128 greedy tokens (table on, off and auto).
- The app's default (Auto budget, unknown iGPU size) keeps the table off, as designed.
- `npm test` at `e87c5b8`: 446 pass / 0 fail / 1 skipped, plus 1 cancelled (AMD's own
  `model-cache.test.js` quota preflight times out under full-suite load; it passes alone; AMD fixes it). At `87a9b95`,
  before `c7fb645`, "gpu.pleTable: logits identical …" failed with "6 buffers (max 4)"; it now passes. The `pleGather`
  kernel test and the `auto` decision unit test pass on the Radeon.
- At `87a9b95` (before `c7fb645`), Qwen4 WebGPU decode with the table off was unchanged against `89ef758`
  (A 12.9, B 13.3 tok/s, interleaved A1 B1 A2 B2; ranges overlap).
