### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm: llm.wasm 1.0.0 (7db9c6c)
- llamacpp: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- Chromium 159.0.8154.33 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 4096.

#### Qwen3.5-4B-Q8_0.gguf (4275 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 10.3 (10.1–10.3) | 57 (52–59) | 2228 (2182–2443) | 2637 (2594–2701) | 6047 (5996–6165) | 6866 (6865–6938) |
| llm.wasm | auto (2/12) | 10.5 (10.3–10.6) | 76 (76–78) | 1690 (1641–1696) | 6278 (6075–6314) | 5929 (5928–6033) | 6919 (6894–6938) |
| llama.cpp (native CPU) | 4 (4) | 10.0 (9.7–10.0) [gen 9.9 (9.8–10.0)] | 64 (62–70) [gen 66 (63–69)] | 1953 (1846–2029) | 1035 (1030–1064) | 4585 | 1102 |
| llama.cpp (native CPU) | auto (8) | 9.4 (9.3–9.5) [gen 9.3] | 69 (68–70) [gen 70 (69–72)] | 1841 (1786–1861) | 957 (951–964) | 4587 | 1104 (1103–1104) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llamacpp (re-tokenized text): identical for all 64 compared tokens
- llmwasm: " the transition from vacuum tubes to transistors to integrated circuits enabled this exponential growth in computing power and miniaturization.\n\n<think>\n\n</think>\n\nThe transition from vacuum tubes to transistors, and finally to integrated circuits, represents the fundamental shift that allowed computing to evolve from massive, fragile room-sized behemoths into"
- llamacpp: " the transition from vacuum tubes to transistors to integrated circuits enabled this exponential growth in computing power and miniaturization.\n\n<think>\n\n</think>\n\nThe transition from vacuum tubes to transistors, and finally to integrated circuits, represents the fundamental shift that allowed computing to evolve from massive, fragile room-sized behemoths into"

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm | 324 KiB | 108 KiB | dist/llm-qwen3-q8.wasm (the per-model module Chromium loads for a Q8_0 file; Q4_K_M files load llm-qwen3-q4km.wasm) + the engine JS module graph (unminified); fallback builds (-simd, -scalar, -st, all-quants llm.wasm) are fetched only when needed |
| llama.cpp (native CPU) | 16478 KiB | 6021 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 64.2 MiB (all CPU backends + tools) |