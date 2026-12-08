# Multi-memory (roadmap step 5) — results, 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 + Radeon 860M (16 logical CPUs, 56 GB RAM), Windows 11, Chromium 159.0.8154.33
(Playwright), Chrome 158 (WebGPU), Node 22.23.5. Another agent used the machine during some runs; every run below
notes whether the machine was quiet.

## Files

- `compare-2026-12-07-multimemory-q8-final.md|json`: Qwen3.5-4B Q8_0 (2 memories), llm.wasm (final build:
  weights-first `wmem`, working tree on top of 175fbea) vs llama.cpp CPU, threads 4 / auto, 3 runs, quiet.
- `compare-2026-12-07-multimemory-q8.md|json`: the same plus llm.wasm WebGPU, quiet except one llama.cpp run.
  It ran the earlier activations-first `wmem`; decode is the same.
- `compare-2026-12-07-multimemory.md|json`: Qwen3.5-4B Q8_0 + Q4_K_M, llm.wasm / llama.cpp / WebGPU. The Q8_0
  rows ran on a busy machine (55–83% CPU from another agent; superseded by the two files above); the Q4_K_M rows
  ran on a quiet machine.
- `quant-2026-12-07-qwen35-4b-q8-multimemory.md|json`: perplexity of Qwen3.5-4B Q8_0 (2 memories, Node) vs
  llama-perplexity. The module column reads `llm-qwen3-q8`; the run actually used `llm-qwen35-q8` (a labelling
  quirk of quant-bench).

## Qwen3.5-4B Q8_0 on wasm (2 memories: 2.49 + 2.03 GiB at ctx 4096)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|
| llm.wasm (multi-memory) | 4 | 10.3 (10.1–10.3) | 57 (52–59) | 2228 | 2637 | 6047 |
| llm.wasm (multi-memory) | auto (2/12) | 10.5 (10.3–10.6) | 76 (76–78) | 1690 | 6278 | 5929 |
| llama.cpp CPU (native) | 4 | 10.0 (9.7–10.0) | 64 (62–70) | 1953 | 1035 | 4585 |
| llama.cpp CPU (native) | auto (8) | 9.4 (9.3–9.5) | 69 (68–70) | 1841 | 957 | 4587 |
| llm.wasm WebGPU | gpu | 15.2 (15.0–15.5) | 227 (224–230) | 564 | 5925 | 693 |

- Greedy, 64 / 64 tokens identical across llm.wasm, llama.cpp and WebGPU.
- Perplexity (Alice ch. I–II, n_ctx 512, 11 chunks): 1.6114 ± 0.0349 vs llama-perplexity 1.6093 ± 0.0347
  (+0.13%).
- Decode reads 4.47 GB of weights per token: 10.3 tok/s ≈ 46 GB/s, the DRAM rate this machine sustains
  (llama.cpp: 10.0 tok/s).

Qwen3.5-4B Q4_K_M (one memory, quiet), same harness: llm.wasm 13.9 / 15.2 tok/s decode (4 / auto), prefill
69 / 90. llama.cpp: 14.6 / 14.5 decode, prefill 115 / 144. WebGPU: 20.9 decode, prefill 234.

## Single-memory speed unchanged (Qwen3-0.6B Q8_0, Chromium, 4 threads, interleaved rounds, quiet)

Medians, min–max in brackets:

| build | decode tok/s | prefill tok/s |
|---|---:|---:|
| this step (exported growable kernel table) | 67.4 (63.4–68.6) | 492 |
| before (39a3715) | 68.1 (65.8–68.8) | 484 |

An earlier 9-round A/B: 65.5 vs 67.8 decode, 488 vs 480 prefill. Within noise.

## Weights in several memories vs one (same model, `memories: 3` vs 1, Chromium, 4 threads, 9 rounds, quiet)

| model | wmem layout | decode tok/s 1 → 3 memories | prefill tok/s 1 → 3 memories |
|---|---|---:|---:|
| Qwen3-0.6B Q8_0 | weights-first (final) | 79.9 → 77.8 (ranges overlap) | 514 → 500 (−2.8%) |
| Qwen3-0.6B Q4_K_M | weights-first (final) | 99.9 → 100.8 | 585 → 580 (−0.8%) |
| Qwen3-0.6B Q8_0 | activations-first | 78.8 → 79.2 | 522 → 500 (−4.2%) |
| Qwen3-0.6B Q4_K_M | activations-first | 101.0 → 102.0 | 591 → 587 (−0.6%) |

One earlier activations-first run gave −11% prefill with the same decode (machine less quiet).

## Kernel micro-bench (1 thread, Chromium 159, weights in memory 0 of `llm` vs in a `wmem` instance)

- 4-token prefill kernel (`matmul_mt`, 64 tokens, 2048 × 2048 Q8_0, 4 MB):
  - weights in memory 0: 74.0 / 74.1 GMAC/s;
  - activations-first `wmem`: 64.1 / 66.9;
  - weights-first `wmem`: 70.4 / 72.3.
- Decode kernel in cache: 64.5 / 65.3 GB/s in memory 0, 57.2 / 57.4 activations-first, 58.0 / 57.6
  weights-first.
- Machine code size of the kernels (Chrome 159, TurboFan): `wmem` / `llm` = +1–9%. For example,
  `matvec_q8_relaxed` is 1104 / 1064 B and `mm4_q8_relaxed` is 2900 / 2756 B.
- Node 22 (V8 12.4): in a multi-memory module every access reloads its memory's base from the instance (37
  extra loads in the loop of `matvec_q8_relaxed`). A single-memory module keeps the base in a register.

## Bit-identity (logits after a 37-token prefill + 3 decode steps, weights forced into n memories vs 1)

All identical (`test/multi-memory.test.js` + manual runs):
- Qwen3-0.6B Q8_0 (3), Q4_0 (2), Q4_K_M (2, `llm-st`; 3; SIMD128 and scalar builds), Q6_K (3);
- Qwen3-1.7B Q8_0 (2);
- Qwen3.5-0.8B Q4_K_M (3), Qwen3.5-4B Q4_K_M (2, 3);
- 1 vs 4 threads with 3 memories.
