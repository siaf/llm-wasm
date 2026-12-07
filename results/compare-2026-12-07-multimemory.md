### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm: llm.wasm 1.0.0 (8450c19)
- llamacpp: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- llmwasm-webgpu: llm.wasm WebGPU backend (1.0.0 (8450c19)), browser channel chrome, 158.0.8127.108
- Chromium 159.0.8154.33 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 4096.

#### Qwen3.5-4B-Q8_0.gguf (4275 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 7.6 (5.4–10.0) | 25 (24–52) | 5216 (2459–5354) | 6062 (2736–6438) | 5446 (5328–6061) | 6804 (6798–6889) |
| llm.wasm | auto (3/8,2/12) | 6.4 (6.0–10.5) | 41 (39–75) | 3109 (1707–3299) | 10538 (6205–11541) | 5846 (5544–5847) | 6868 (6772–6873) |
| llama.cpp (native CPU) | 4 (4) | 5.3 (4.4–5.4) [gen 6.7 (6.1–7.9)] | 28 (28–58) [gen 30 (27–31)] | 4234 (4194–4701) | 2928 (1718–3479) | 4586 | 1103 (1102–1103) |
| llama.cpp (native CPU) | auto (8) | 4.2 (3.4–4.6) [gen 5.9 (5.8–6.7)] | 37 (29–68) [gen 36 (36–52)] | 3568 (2481–3582) | 1911 (1776–2030) | 4587 | 1104 (1103–1104) |
| llm.wasm (WebGPU) | auto (gpu) | 9.5 (9.3–10.1) | 129 (114–198) | 990 (647–1126) | 13705 (10008–15767) | 669 (666–713) | 534 (530–553) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llamacpp (re-tokenized text): identical for all 64 compared tokens
- llmwasm vs llmwasm-webgpu (exact ids): identical for all 64 compared tokens
- llamacpp vs llmwasm-webgpu (re-tokenized text): identical for all 64 compared tokens
- llmwasm: " the transition from vacuum tubes to transistors to integrated circuits enabled this exponential growth in computing power and miniaturization.\n\n<think>\n\n</think>\n\nThe transition from vacuum tubes to transistors, and finally to integrated circuits, represents the fundamental shift that allowed computing to evolve from massive, fragile room-sized behemoths into"
- llamacpp: " the transition from vacuum tubes to transistors to integrated circuits enabled this exponential growth in computing power and miniaturization.\n\n<think>\n\n</think>\n\nThe transition from vacuum tubes to transistors, and finally to integrated circuits, represents the fundamental shift that allowed computing to evolve from massive, fragile room-sized behemoths into"
- llmwasm-webgpu: " the transition from vacuum tubes to transistors to integrated circuits enabled this exponential growth in computing power and miniaturization.\n\n<think>\n\n</think>\n\nThe transition from vacuum tubes to transistors, and finally to integrated circuits, represents the fundamental shift that allowed computing to evolve from massive, fragile room-sized behemoths into"

#### Qwen3.5-4B-Q4_K_M.gguf (2614 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 13.9 (13.0–14.8) | 69 (64–71) | 1862 (1807–2003) | 2798 (2744–2924) | 4055 (4051–4083) | 5067 (5063–5088) |
| llm.wasm | auto (2/12,3/12,4/12) | 15.2 (14.8–15.3) | 90 (74–92) | 1417 (1393–1731) | 5321 (5121–5639) | 4131 (4130–4132) | 5207 (5204–5207) |
| llama.cpp (native CPU) | 4 (4) | 14.6 (14.5–15.2) [gen 14.3 (13.6–15.1)] | 115 (112–119) [gen 115 (92–118)] | 1110 (1087–1395) | 1508 (1492–1511) | 4225 | 2403 (2401–2403) |
| llama.cpp (native CPU) | auto (8) | 14.5 (14.3–14.6) [gen 14.2 (14.2–14.4)] | 144 (144–150) [gen 143 (142–152)] | 895 (844–904) | 1525 (1500–1538) | 4227 | 2405 (2404–2405) |
| llm.wasm (WebGPU) | auto (gpu) | 20.9 (20.7–20.9) | 234 (232–237) | 548 (541–552) | 4735 (4657–4803) | 789 (740–795) | 634 (611–686) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llamacpp (re-tokenized text): first divergence at generated token 61
- llmwasm vs llmwasm-webgpu (exact ids): identical for all 64 compared tokens
- llamacpp vs llmwasm-webgpu (re-tokenized text): first divergence at generated token 61
- llmwasm: " the invention of the transistor and the integrated circuit led to the miniaturization of computers and the rise of personal computing.\n\n<think>\n\n</think>\n\nThe transition from massive, room-sized mainframes to the pocket-sized devices we use today is not merely a result of better engineering; it is a direct consequence of the fundamental shift"
- llamacpp: " the invention of the transistor and the integrated circuit led to the miniaturization of computers and the rise of personal computing.\n\n<think>\n\n</think>\n\nThe transition from massive, room-sized mainframes to the pocket-sized devices we use today is not merely a result of better engineering; it is a direct consequence of two pivotal breakthrough"
- llmwasm-webgpu: " the invention of the transistor and the integrated circuit led to the miniaturization of computers and the rise of personal computing.\n\n<think>\n\n</think>\n\nThe transition from massive, room-sized mainframes to the pocket-sized devices we use today is not merely a result of better engineering; it is a direct consequence of the fundamental shift"

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm | 324 KiB | 108 KiB | dist/llm-qwen3-q8.wasm (the per-model module Chromium loads for a Q8_0 file; Q4_K_M files load llm-qwen3-q4km.wasm) + the engine JS module graph (unminified); fallback builds (-simd, -scalar, -st, all-quants llm.wasm) are fetched only when needed |
| llama.cpp (native CPU) | 16478 KiB | 6021 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 64.2 MiB (all CPU backends + tools) |
| llm.wasm (WebGPU) | 301 KiB | 101 KiB | the engine JS module graph incl. src/js/webgpu.js + webgpu-kernels.js (WGSL generated at load; unminified); no wasm is loaded on the GPU path |