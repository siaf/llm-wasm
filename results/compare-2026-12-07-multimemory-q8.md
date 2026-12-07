### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm: llm.wasm 1.0.0 (faf3565)
- llamacpp: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- llmwasm-webgpu: llm.wasm WebGPU backend (1.0.0 (faf3565)), browser channel chrome, 158.0.8127.108
- Chromium 159.0.8154.33 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 4096.

#### Qwen3.5-4B-Q8_0.gguf (4275 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 10.2 (9.3–10.2) | 55 | 2315 (2314–2333) | 2666 (2631–3050) | 6002 (5808–6114) | 6866 (6797–6913) |
| llm.wasm | auto (3/12,3/8,4/12) | 10.1 (10.0–10.3) | 74 (72–76) | 1719 (1691–1769) | 6395 (5881–7410) | 5807 (5743–5834) | 6893 (6892–6896) |
| llama.cpp (native CPU) | 4 (4) | 9.7 (9.3–9.7) [gen 9.6 (9.6–9.9)] | 58 (57–61) [gen 67 (62–67)] | 1919 (1902–2074) | 1045 (1039–1108) | 4586 (4585–4586) | 1103 (1102–1103) |
| llama.cpp (native CPU) | auto (8) | 9.1 (5.7–9.4) [gen 9.0 (7.5–9.3)] | 68 (46–70) [gen 62 (56–68)] | 2078 (1879–2288) | 1260 (998–1270) | 4587 | 1104 |
| llm.wasm (WebGPU) | auto (gpu) | 15.2 (15.0–15.5) | 227 (224–230) | 564 (556–571) | 5925 (5921–6282) | 693 (685–710) | 548 (540–564) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llamacpp (re-tokenized text): identical for all 64 compared tokens
- llmwasm vs llmwasm-webgpu (exact ids): identical for all 64 compared tokens
- llamacpp vs llmwasm-webgpu (re-tokenized text): identical for all 64 compared tokens
- llmwasm: " the transition from vacuum tubes to transistors to integrated circuits enabled this exponential growth in computing power and miniaturization.\n\n<think>\n\n</think>\n\nThe transition from vacuum tubes to transistors, and finally to integrated circuits, represents the fundamental shift that allowed computing to evolve from massive, fragile room-sized behemoths into"
- llamacpp: " the transition from vacuum tubes to transistors to integrated circuits enabled this exponential growth in computing power and miniaturization.\n\n<think>\n\n</think>\n\nThe transition from vacuum tubes to transistors, and finally to integrated circuits, represents the fundamental shift that allowed computing to evolve from massive, fragile room-sized behemoths into"
- llmwasm-webgpu: " the transition from vacuum tubes to transistors to integrated circuits enabled this exponential growth in computing power and miniaturization.\n\n<think>\n\n</think>\n\nThe transition from vacuum tubes to transistors, and finally to integrated circuits, represents the fundamental shift that allowed computing to evolve from massive, fragile room-sized behemoths into"

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm | 324 KiB | 108 KiB | dist/llm-qwen3-q8.wasm (the per-model module Chromium loads for a Q8_0 file; Q4_K_M files load llm-qwen3-q4km.wasm) + the engine JS module graph (unminified); fallback builds (-simd, -scalar, -st, all-quants llm.wasm) are fetched only when needed |
| llama.cpp (native CPU) | 16478 KiB | 6021 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 64.2 MiB (all CPU backends + tools) |
| llm.wasm (WebGPU) | 301 KiB | 101 KiB | the engine JS module graph incl. src/js/webgpu.js + webgpu-kernels.js (WGSL generated at load; unminified); no wasm is loaded on the GPU path |