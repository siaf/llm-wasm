# Adaptive MTP speculative decoding on the M4 Max (2026-12-08)

Change: adaptive speculative decoding, the new default (`src/js/speculative.js`). A = always draft (the previous
default: `speculative.js` / `engine.js` of `198328e`), B = adaptive (the same files of `6c9bf88`, measured
before its rebase onto AMD's `f3d3064` / `2568e2a`). `generate()` measures ms per token of drafting and of plain steps,
keeps the faster mode, and stops drafting for good once a cycle costs ≥ 2 plain steps.

**Setup.**
- Apple M4 Max, Chrome 158. Bench kit served from the workspace (`scripts/serve.mjs`), profile `m4` (budget
  "No limit", so the WebGPU PLE table is on).
- Qwen4-35B-A3B UD-Q4_K_M with MTP on (kit default), 128-token prompt, 128 greedy tokens, ctx 2048.
- Revisions interleaved A1 B1 A2 B2 per engine, 3 runs each.
- Another application was using the CPU during the wasm passes: wasm numbers vary ±15 % within each arm.

Raw data: `results/kit-browser-m4-mtpad-{gpu,wasm}-{a,b}{1,2}-*.json`.

| engine | decode tok/s A (always): median (min–max) | decode tok/s B (adaptive) | B / A |
|---|---:|---:|---:|
| llm.wasm WebGPU | 62.4 (62.1–62.8) | **70.4** (68.6–71.7) | 1.13× |
| llm.wasm wasm (auto threads) | 49.2 (40.2–56.4) | **53.1** (45.1–57.1) | 1.08× (noisy) |

- **Identical output.** All 24 runs of an engine produce the same 128 tokens.
- **WebGPU.** The PLE table is on the GPU, so plain steps chain on the device (~14 ms per token) while a draft + verify
  cycle costs ~31 ms. Adaptive stops drafting after its first probe and matches MTP-off decoding: 73.8 tok/s in the
  `pletable=1` run with `spec=0` (`results/kit-2026-12-08-m4-ple-table.md`), 70–72 tok/s in direct runs this session.
- **wasm.** A 2-token verification costs barely more than one step, so drafting wins at the kit prompt's 68 %
  acceptance and adaptive keeps it.
- **Direct check, same Chrome session, 2–3 reps** (`kit` = `bench/prompts/prompt-128.txt`, `code` = a quicksort
  docstring prompt):

  | backend | prompt | plain | always | adaptive |
  |---|---|---:|---:|---:|
  | WebGPU | kit | 71.8–72.5 | 57.9–59.7 | 68.6–69.9 |
  | WebGPU | code | 67.9–70.0 | 65.3–65.8 | 67.9–68.7 |
  | wasm | kit | 45.8–48.1 | 41.2–46.4 | 46.2–47.2 |
  | wasm | code | 43.1–45.1 | 50.1–52.0 | 48.4–50.7 |

  Adaptive stays within a few % of the faster mode. What it gives up goes to the probes: 8 drafted tokens at the
  start and short re-probes.
