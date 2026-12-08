# Safari: automatic decode thread count on the M4 Max (2026-12-08)

Safari 27.2 reports `navigator.hardwareConcurrency` = 8 on this 16-core M4 Max, so llm.wasm's wasm engine gets a pool
of 8 threads. Its thread autotune tried at most half the pool for decode (≤ 4), on the reasoning that decode is
memory-bound and extra SMT threads only add barrier cost. Safari, though, has no relaxed SIMD (SIMD128 kernels,
compute-bound) and caps the pool, and 8 threads decode much faster: the first M4 kit run measured 153.8 tok/s at
8 threads vs 122.8 with Auto (`results/kit-2026-12-08-m4.md`).

Change: pools of ≤ 8 threads also try 6 and 8 decode threads. The count is still measured, so a slower one is never
picked. Larger pools are unchanged (Chrome / Firefox on the M4: 16; AMD: 16). The tuning cache key moves to v3, so
cached choices are re-tuned.

**A/B.**
- Safari 27.2, bench kit, CPU engine, threads Auto, 3 runs per model.
- A = `engine.js` before `e3ff671`, B = `e3ff671`; passes A1 B1 A2 B2.
- Each pass on its own origin (fresh localStorage: tuning from scratch), Safari quit between passes.
- Only the first model of a pass is complete by design; the second is cut when Safari quits.

Raw: `results/kit-browser-m4-sthr-*.json`.

| model | A: decode tok/s (threads decode / prefill) | B | B / A | prefill tok/s A → B |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 118.9–124.1 (4 / 6–8) | **193.3–208.9** (8 / 8) | 1.65× | 255–355 → 308–342 |
| Qwen3-1.7B Q4_K_M | 34.4–35.7 (4 / 8), partial passes | **58.8–59.7** (8 / 8) | 1.68× | 86–90 → 80–82 |

Safari still decodes fastest on WebGPU (Qwen3-0.6B 320.6 tok/s, `results/kit-2026-12-08-m4-summary.md`). This
change matters for Safari's CPU engine, e.g. when WebGPU is unavailable.
