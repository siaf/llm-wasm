### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm: llm.wasm 1.0.0 (6fb0e8a)
- llamacpp: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- Chromium 159.0.8154.33 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 4096.

#### Qwen3-0.6B-Q4_K_M.gguf (378 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 92.1 (92.0–92.7) | 538 (529–545) | 239 (236–242) | 669 (633–687) | 1114 (1113–1118) | 1377 (1376–1382) |
| llama.cpp (native CPU) | 4 (4) | 98.8 (98.2–99.2) [gen 96.6 (95.7–98.3)] | 988 (988–1003) [gen 955 (904–959)] | 134 (134–142) | 349 (348–365) | 1117 | 1094 |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llamacpp (re-tokenized text): first divergence at generated token 1
- llmwasm: " the evolution of computing has led to the current state of the world.\nAnswer:\n\nThe evolution of computing has led to the current state of the world in several key ways. First, the transition from vacuum tubes to transistors and then to integrated circuits has significantly reduced the size and cost of computers, making them more accessible"
- llamacpp: " the development of computing technology has changed the way we live and work, and what are the implications for the future.\nAnswer:\n\nThe development of computing technology has profoundly changed the way we live and work, and it has also had significant implications for the future. Here's a step-by-step explanation:\n\n1. **Early Computing"

#### Qwen3-1.7B-Q4_K_M.gguf (1056 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 36.8 (36.2–38.5) | 172 (161–177) | 743 (723–797) | 1072 (1060–1098) | 2490 | 2756 (2755–2757) |
| llama.cpp (native CPU) | 4 (4) | 39.4 (39.0–39.8) [gen 38.0 (36.8–38.3)] | 322 (319–324) [gen 328 (245–329)] | 390 (389–523) | 732 (727–736) | 2242 | 1550 |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llamacpp (re-tokenized text): first divergence at generated token 17
- llmwasm: " the first computer was built. The first computer was built in 1943 by a team of scientists at the University of Pennsylvania. The team was working on the ENIAC, the first general-purpose electronic computer. The ENIAC was built in 1943, and it was the first computer"
- llamacpp: " the first computer was built. The first computer was built in 1943, by a team of scientists at the University of Pennsylvania. The team was working on the ENIAC, the first general-purpose electronic computer. The team had to build the computer from scratch, and the first computer was not a complete"

#### Qwen3-0.6B-Q8_0.gguf (610 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 64.9 (62.6–65.2) | 477 (439–479) | 269 (268–292) | 508 (496–512) | 1574 (1572–1574) | 1836 (1835–1838) |
| llama.cpp (native CPU) | 4 (4) | 67.5 (66.5–67.6) [gen 64.2 (64.0–64.6)] | 552 (422–570) [gen 497 (397–563)] | 258 (227–322) | 258 (252–260) | 1142 | 887 |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llamacpp (re-tokenized text): identical for all 64 compared tokens
- llmwasm: " the evolution of computing has led to the development of the Internet and the Internet of Things (IoT).\nAnswer:\n\nThe evolution of computing has led to the development of the Internet and the Internet of Things (IoT) through several key technological advancements and shifts in how computing is used and integrated into daily life.\n\n1."
- llamacpp: " the evolution of computing has led to the development of the Internet and the Internet of Things (IoT).\nAnswer:\n\nThe evolution of computing has led to the development of the Internet and the Internet of Things (IoT) through several key technological advancements and shifts in how computing is used and integrated into daily life.\n\n1."

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm | 119 KiB | 43 KiB | dist/llm-qwen3-q8.wasm (the per-model module Chromium loads for a Q8_0 file; Q4_K_M files load llm-qwen3-q4km.wasm) + the engine JS module graph (unminified); fallback builds (-simd, -scalar, -st, all-quants llm.wasm) are fetched only when needed |
| llama.cpp (native CPU) | 16478 KiB | 6021 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 64.2 MiB (all CPU backends + tools) |