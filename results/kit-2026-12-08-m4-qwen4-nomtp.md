# Benchmark kit report

Generated 2026-12-08 from 3 result file(s) (2 browser runs, 1 native runs). Raw 128-token prompt (`bench/prompts/prompt-128.txt`), 128 greedy tokens, EOS ignored; tok/s, best thread count per engine (median of runs); llama.cpp: llama-bench pp128 / tg128.

## Machines

| machine | hardware | browsers | native llama.cpp |
|---|---|---|---|
| m4 | Apple M4 Max, 16 cores / 16 threads, 12P + 4E, 128 GB RAM LPDDR5, Apple M4 Max, macOS 27.2.1 (26B131), power: AC | Chrome 158.0.0.0, Firefox 161.0 | Metal (b13041) |
| here: Ryzen AI 7 PRO 350 + Radeon 860M (reference) | AMD Ryzen AI 7 PRO 350 w/ Radeon 860M, 16 threads, 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300 | Chrome / Chromium (scripts/compare.mjs) | CPU, Vulkan (b13041) |

## Decode / prefill tok/s per model

Cells: decode / prefill (pp128) tok/s. Rows: backend · browser.

### Qwen4-35B-A3B UD-Q4_K_M

![Qwen4-35B-A3B UD-Q4_K_M](kit-2026-12-08-m4-qwen4-nomtp-qwen4-35b-a3b-ud-q4_k_m.svg)

| backend · browser | m4 | here: Ryzen AI 7 PRO 350 + Radeon 860M |
|---|---:|---:|
| llm.wasm WebGPU · Chrome | 50.0 / 429 | 12.1 / 112 |
| llm.wasm WebGPU · Firefox | 10.0 / 321 | – |
| llm.wasm WebGPU (expert offload) · Chrome | – | 9.7 / 59 |
| llm.wasm (wasm) · Chrome | 43.2 / 232 | 12.1 / 16 |
| llm.wasm (wasm) · Firefox | 43.3 / 136 | – |
| llama.cpp CPU | 45.9 / 183 | 11.6 / 68 |
| llama.cpp Metal | 73.2 / 869 | – |
| llama.cpp Vulkan | – | 11.8 / 152 |

## Expert offload (MoE on WebGPU under a GPU memory budget)

Decode-only cache stats over the measured 128 tokens. Experts on the GPU: slots in the GPU cache / all experts.

| machine · browser | model | budget | experts on GPU | decode tok/s | prefill tok/s | decode hit rate | expert uploads / token | MB uploaded / token | stops / token |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| here: Ryzen AI 7 PRO 350 + Radeon 860M · Chrome (offload-bench) | Qwen4-35B-A3B UD-Q4_K_M | 16 GiB | 6818 / 10240 | 9.7 | 59 | 98.5% | 4.9 | 9.7 | 4.4 |
| here: Ryzen AI 7 PRO 350 + Radeon 860M · Chrome (offload-bench) | Qwen4-35B-A3B UD-Q4_K_M | 12 GiB | 4649 / 10240 | 7.5 | 52 | 96.2% | 12.3 | 24.3 | 9.6 |
| here: Ryzen AI 7 PRO 350 + Radeon 860M · Chrome (offload-bench) | Qwen4-35B-A3B UD-Q4_K_M | 8 GiB | 2480 / 10240 | 3.4 | 18 | 85.5% | 46.6 | 92.2 | 24.9 |

## llama.cpp --n-cpu-moe (MoE experts of the first n layers in RAM)

| machine | backend | model | n-cpu-moe | pp128 tok/s | tg128 tok/s |
|---|---|---|---:|---:|---:|
| m4 | Metal | Qwen4-35B-A3B UD-Q4_K_M | 0 | 869 | 73.2 |

## Details per machine

### m4

Apple M4 Max, 16 cores / 16 threads, 12P + 4E, 128 GB RAM LPDDR5, Apple M4 Max, macOS 27.2.1 (26B131), power: AC

**Qwen4-35B-A3B UD-Q4_K_M — Chrome 158.0.0.0** (label m4q4-chrome-nomtp, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm-webgpu llm.wasm 1.0.0 (df05d0c) | auto (gpu) | 50.0 (49.9–50.1) | 429 (428–431) | 298 (297–299) | 9795 (9673–9918) |
| llmwasm llm.wasm 1.0.0 (df05d0c) | auto (8/12) | 43.2 (43.1–43.4) | 232 (230–235) | 552 (546–558) | 31998 (31504–32491) |

**Qwen4-35B-A3B UD-Q4_K_M — Firefox 161.0** (label m4q4-firefox-nomtp, 2026-12-08; WebGPU: ; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm-webgpu llm.wasm 1.0.0 (df05d0c) | auto (gpu) | 10.0 (9.9–10.0) | 321 (321–321) | 400 (400–400) | 14635 (7787–21484) |
| llmwasm llm.wasm 1.0.0 (df05d0c) | auto (8/12) | 43.3 (42.7–43.8) | 136 (132–141) | 941 (909–972) | 10321 (9870–10771) |

**Native llama.cpp 1.1.1-dev (build 13041, commit 56354d960) AppleClang 21.0.0.21000101 for Darwin arm64 (metal, 2026-12-08)**

| model | suite | ngl | threads | test | tok/s |
|---|---|---:|---:|---|---:|
| Qwen4-35B-A3B UD-Q4_K_M | cpu | 0 | 12 | pp128 | 182.7 |
| Qwen4-35B-A3B UD-Q4_K_M | cpu | 0 | 12 | tg128 | 45.9 |
| Qwen4-35B-A3B UD-Q4_K_M | gpu ncmoe=0 | 99 | 12 | pp128 | 868.9 |
| Qwen4-35B-A3B UD-Q4_K_M | gpu ncmoe=0 | 99 | 12 | tg128 | 73.2 |

Reference column (here: Ryzen AI 7 PRO 350 + Radeon 860M): compare-2026-12-07-multimemory-q8-final.json, compare-2026-12-07-multimemory-q8.json, compare-2026-12-07-multimemory.json, compare-2026-12-07-webgpu.json, compare-2026-12-07-q4km.json, compare-2026-12-07-v1b-llmwasm-only.json, compare-2026-12-07-v2.json, compare-2026-12-07-qwen35-2b4b.json, compare-2026-12-07-qwen35.json, compare-2026-12-07-qwen4.json, compare-2026-12-07-qwen4-webgpu.json, compare-2026-12-07.json, offload-2026-12-07-b.json, offload-*.json — scripts/compare.mjs runs llm.wasm / wllama in Playwright's Chromium (WebGPU: installed Chrome) and llama.cpp natively (llama-completion timings, not llama-bench); offload: scripts/offload-bench.mjs.

