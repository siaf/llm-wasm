# WebGPU prefill on the M4 Max: per-kernel profile and matmul tile sweep (2026-12-08)

This file backs the board's "WebGPU prefill on Metal" closure (no code change, leader-accepted). llm.wasm WebGPU
prefill runs at 0.60–0.66× of llama.cpp Metal. Matmuls are 88–96% of the prefill GPU time, and they reach
3.6–8.3 TFLOPS of dequantize-to-f16-tile + scalar f32 accumulation. Every option-selectable tile config is within
−27 … +6% of the autotuned default, and no config wins on both models.
llama.cpp's Metal kernels use simdgroup matrix instructions. Default WebGPU has no matrix-unit access:
`chromium-experimental-subgroup-matrix` needs `--enable-unsafe-webgpu`. That keeps the subgroup-matrix experiment
at P3 as the remaining lever.

**Setup.**
- Apple M4 Max (40-core GPU, 128 GB), macOS 27.2, Chrome 158, main at `8d39c17`. Another app was running on the
  machine; the numbers vary by a few %.
- `node scripts/gpu-prefill-sweep.mjs --out prefill-2026-12-08-m4-webgpu`: 128-token prompt
  (`bench/prompts/prompt-128.txt`), ctx 2048, MTP off.
- Each config is a fixed `gpu.matmul` (`tune: false`) in a fresh page.
- The per-kernel time is from timestamp queries (one pass per dispatch), 3 prefills after 2 warm-ups. The prefill
  tok/s column comes from the same prefill without profiling (one compute pass per step).
- TFLOPS = 2 × T × rows × cols × layers per projection / its GPU time.

Raw data: `results/prefill-2026-12-08-m4-webgpu.json`. llama.cpp b13041 Metal pp128 is from the same-day kit run
(`results/kit-native-m4-metal-2026-12-08T07-50-49-161Z.json`):
- Qwen3-0.6B Q8_0: **8639** tok/s
- Qwen3-1.7B Q4_K_M: **3411** tok/s

| model | prefill matmul tiles (bm × bn × bk) | prefill tok/s | vs autotuned | GPU ms (profiled) | matmul share | TFLOPS qkv / o / gate_up / down |
|---|---|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q8_0 | autotuned (= f16 64×64×32) | 5174 | 1.00× | 24.6 | 89 % | 6.4 / 3.7 / 6.3 / 3.7 |
| Qwen3-0.6B-Q8_0 | f16 64×64×32 | 5132 | 0.99× | 24.8 | 89 % | 6.4 / 3.6 / 6.4 / 3.8 |
| Qwen3-0.6B-Q8_0 | f16 64×128×32 | 3780 | 0.73× | 33.3 | 92 % | 6.4 / 2.2 / 4.9 / 2.3 |
| Qwen3-0.6B-Q8_0 | f16 128×64×32 | 3912 | 0.76× | 32.2 | 92 % | 6.6 / 2.4 / 4.9 / 2.4 |
| Qwen3-0.6B-Q8_0 | f16 32×64×32 | 5501 | 1.06× | 23.1 | 88 % | 6.3 / 4.6 / 5.9 / 4.9 |
| Qwen3-0.6B-Q8_0 | f16 64×64×64 | 5359 | 1.04× | 23.3 | 89 % | 6.6 / 4.0 / 6.5 / 4.1 |
| Qwen3-0.6B-Q8_0 | f32 64×64×32 | 4013 | 0.78× | 31.5 | 92 % | 4.2 / 3.4 / 4.2 / 3.4 |
| Qwen3-1.7B-Q4_K_M | autotuned (= f16 64×64×32) | 2242 | 1.00× | 56.7 | 94 % | 5.9 / 5.8 / 8.1 / 5.8 |
| Qwen3-1.7B-Q4_K_M | f16 64×64×32 | 2232 | 1.00× | 56.9 | 95 % | 5.9 / 5.7 / 8.0 / 5.7 |
| Qwen3-1.7B-Q4_K_M | f16 64×128×32 | 1839 | 0.82× | 68.6 | 95 % | 4.8 / 4.4 / 7.1 / 4.3 |
| Qwen3-1.7B-Q4_K_M | f16 128×64×32 | 1900 | 0.85× | 66.7 | 95 % | 4.9 / 4.7 / 7.1 / 4.7 |
| Qwen3-1.7B-Q4_K_M | f16 32×64×32 | 2019 | 0.90× | 62.9 | 95 % | 5.9 / 5.5 / 6.5 / 5.5 |
| Qwen3-1.7B-Q4_K_M | f16 64×64×64 | 2319 | 1.03× | 54.8 | 94 % | 6.1 / 6.2 / 8.3 / 6.0 |
| Qwen3-1.7B-Q4_K_M | f32 64×64×32 | 1650 | 0.74× | 77.1 | 96 % | 4.1 / 4.8 / 5.3 / 4.8 |

- **Tile choice.**
  - 32×64 helps the small-row projections of the 0.6B (o / down: 3.7 → 4.6–4.9 TFLOPS) but costs 10% on the
    1.7B Q4_K_M.
  - bk 64 gains 3–4% on both models. The autotune keeps 64×64×32 because a candidate must win by more than 3%.
  - The run's JSON also has an `i8` row. That request ran with f32 tiles (see its `matmul` field), so it isn't an
    int8 result.
- **Earlier code experiments, not reproducible through options and since reverted.** On Q8 the per-matrix tile
  choice (bm 32 for the small-row matrices only) reached about +11% in total, and ≤ 3% on Q4_K_M. Register tiles
  (8×4, 4×8, 8×8 outputs per thread) and f16 partial accumulation were slower or neutral.
