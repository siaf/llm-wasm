# Qwen4-35B-A3B wasm CPU decode vs llama.cpp CPU (AMD Ryzen AI 7 PRO 350, 2026-12-08)

Board item "Qwen4 wasm CPU decode vs llama.cpp (0.94× on the M4)". The 0.94× (43.2 vs 45.9 tok/s) is from
`results/kit-2026-12-08-m4-qwen4-summary.md`, measured before the Mac's `e02977a` (PLE rows as one multi-range request
per token), which moved the M4's wasm decode to 50.6 tok/s (`results/kit-2026-12-08-m4-ple-reads.md`; llama.cpp CPU
45.9 in the earlier session: ~1.10×).

**Setup.** Ryzen AI 7 PRO 350 (8 cores / 16 threads, AVX-512), 56 GB RAM, Windows 11; Chrome 158 (wasm, 6 memories),
llama.cpp b13041 CPU build. Same session, in this order: llama.cpp (n1), wasm threads Auto (w1), wasm threads 4 and 8
(w2, interleaved), llama.cpp (n2). Qwen4-35B-A3B UD-Q4_K_M, 128-token prompt, 128 greedy tokens, ctx 2048, MTP off
(`spec=0`), a fresh engine per run; llama-bench pp128 / tg128, 3 reps, 8 threads.
Raw: `results/kit-browser-amd-q4dec-w{1,2}-*.json`, `results/kit-native-amd-q4dec-n{1,2}-cpu-*.json`.

| engine | threads (decode / prefill) | decode tok/s: median (min–max) | prefill tok/s |
|---|---|---:|---:|
| llama.cpp CPU (n1) | 8 | 11.7 | 66.9 |
| llm.wasm wasm | Auto (picked 2 / 12) | **12.3** (12.2–12.4) | 82 |
| llm.wasm wasm | 4 | 12.2 (11.6–12.8) | 61 |
| llm.wasm wasm | 8 | 11.4 (11.3–11.5) | 81 |
| llama.cpp CPU (n2) | 8 | 11.5 | 65.2 |

- wasm decode with Threads Auto is **1.05–1.07×** llama.cpp CPU here (12.3 vs 11.5–11.7); prefill 1.23–1.26×.
- Decode is memory-bound: ~2.9 GiB per token at 12.3 tok/s ≈ 36 GB/s. Auto's thread tune picks 2 decode threads, and
  more threads don't help (8 threads: 11.4). Same picture as llama.cpp, which also reads ~2.9 GiB per token.
- With the M4's post-`e02977a` numbers (wasm 50.6, llama.cpp 45.9) and these, the 0.94× gap is closed on both machines;
  no WAT change proposed. A per-phase profile of `$q4_token` (it has no `llm-prof` timers yet) would be the next step if
  a gap reappears.
