# Qwen4 PLE row reads: one multi-range request per decode token (AMD Ryzen AI 7 PRO 350, 2026-12-08)

AMD gate verification of the Mac's `e02977a`; same method as `results/kit-2026-12-08-m4-ple-reads.md`.
A = `03bc7c7` (before), B = `89ef758` (`e02977a` + results / board only); only `scripts/serve.mjs`, `src/js/model.js`
and `src/js/ple.js` differ between them.

**Setup.** Ryzen AI 7 PRO 350 (8 cores / 16 threads, AVX-512), 56 GB RAM, Radeon 860M iGPU (RDNA 3, D3D12 WebGPU),
Windows 11, Chrome 158 (headless, real adapter). Bench kit served by each worktree's `scripts/serve.mjs`,
`?profile=m4&models=qwen4-35b-a3b-ud-q4_k_m&spec=0&runs=3&threads=auto&regimes=0&vision=0` (GPU budget "No limit"):
- Qwen4-35B-A3B UD-Q4_K_M, 128-token prompt, 128 greedy tokens, ctx 2048, MTP off;
- 3 runs per pass, passes interleaved A1 B1 A2 B2, a fresh engine per run.

Raw data: `results/kit-browser-amd-ple-{a1,b1,a2,b2}-*.json`.

| engine | decode tok/s A: median (min–max) | decode tok/s B | B / A | prefill tok/s A (median) | prefill B |
|---|---:|---:|---:|---:|---:|
| llm.wasm WebGPU (Radeon 860M) | 10.5 (9.7–11.2) | **12.7** (12.6–13.5) | 1.21× | 118 | 117 |
| llm.wasm wasm (auto threads) | 11.0 (10.6–11.3) | **12.5** (12.1–12.6) | 1.13× | 81 | 83 |

- Every B run is above every A run on both engines; prefill is unchanged (within noise), as on the M4.
- `npm test` at `89ef758`: 435 pass / 0 fail / 1 skipped, including both `ple-reads` tests (multi-range request,
  fallback to single ranges); `npm run size` passes.
