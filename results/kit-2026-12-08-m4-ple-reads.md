# Qwen4 PLE row reads: one multi-range request per decode token (M4 Max, 2026-12-08)

Change: `e02977a` (A = `0d8e1ad`, B = `e02977a`; only `scripts/serve.mjs`, `src/js/model.js`, `src/js/ple.js` differ).

Qwen4's per-layer n-gram (PLE) embedding needs 16 hashed rows of 72 B per token. The hash depends on the token, so
the rows are read between two forwards: on the CPU, serial with the GPU / wasm forward. From a same-origin URL
source (dev server, bench kit), each row used to be one HTTP Range request. The browser queues those 6 at a time,
which cost 4–7 ms per token with cold rows. The bench kit loads a fresh engine per run, so every token there is cold.
B sends one multi-range request per token (`multipart/byteranges`).

**Setup.** Apple M4 Max (12P + 4E, 40-core GPU, 128 GB), macOS 27.2, Chrome 158. The bench kit is served by
`scripts/serve.mjs` from the workspace, `?profile=m4&models=qwen4-35b-a3b-ud-q4_k_m&spec=0&budget=none`:
- Qwen4-35B-A3B UD-Q4_K_M, 128-token prompt, 128 greedy tokens, ctx 2048, MTP off;
- 3 runs per pass, passes interleaved A1 B1 A2 B2, one engine per sequence: WebGPU, then wasm.

Raw data: `results/kit-browser-m4-ple-{gpu,wasm}-{a,b}{1,2}-*.json`.

| engine | decode tok/s A: median (min–max) | decode tok/s B | B / A | prefill tok/s A (median) | prefill B |
|---|---:|---:|---:|---:|---:|
| llm.wasm WebGPU | 49.8 (48.4–50.1) | **60.9** (60.2–61.4) | 1.22× | 431 | 431 |
| llm.wasm wasm (auto threads) | 39.3 (34.5–44.6) | **50.6** (49.3–51.3) | 1.29× | 199 | 238 |

- Prefill was already batched (rows merged into ranges, 6 reads in flight), so it doesn't change. The wasm prefill
  varies from run to run in both arms (A 190–264, B 106–252 tok/s).
- Direct in-page measurement (test fixture page, Qwen4 WebGPU, 3 generations per load in one Chrome session):
  - File source: first generation 59.7 tok/s (PLE 1.85 ms per forward), warm-cache generations 65–66 tok/s;
  - URL source before the change: 52.4 tok/s first (PLE 7.4 ms per forward), warm 67–68;
  - URL source after: 64.6 first (PLE 1.1 ms per forward), warm 67–70.
- The remaining gap to llama.cpp Metal (73.2 tok/s, same session as `results/kit-2026-12-08-m4-qwen4-summary.md`)
  is ~67–70 → 73 warm. On cold rows the read latency is still ~1 ms per token. llama.cpp reads the table from the
  OS page cache through mmap.
- The multi-range reads also work in Firefox and WebKit: one request, bytes identical to single-range reads.
