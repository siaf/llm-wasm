### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm: llm.wasm 1.0.0 (a3674d0)
- llmwasm-webgpu: llm.wasm WebGPU backend (1.0.0 (a3674d0)), browser channel chrome, 158.0.8127.108
- llamacpp: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- llamacpp-vulkan: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- Chromium 159.0.8154.33 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 4096.

#### Qwen3.5-2B-Q4_K_M.gguf (1222 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | auto (6/12,4/8,2/8) | 29.2 (27.4–32.1) | 197 (187–236) | 652 (543–685) | 3887 (3119–4081) | 2801 (2695–2875) | 2972 (2946–2973) |
| llm.wasm (WebGPU) | auto (gpu) | 41.8 (40.5–43.0) | 559 (554–562) | 229 (228–232) | 3897 (3459–4578) | 701 (653–708) | 567 (513–583) |
| llama.cpp (native CPU) | auto (8) | 29.0 (27.3–29.5) [gen 29.0 (28.7–29.5)] | 327 (279–331) [gen 316 (274–320)] | 405 (400–468) | 866 (820–918) | 1904 | 1407 (1406–1407) |
| llama.cpp (native Vulkan, -ngl 99) | auto (8) | 47.6 (45.0–48.1) [gen 48.5 (45.5–48.6)] | 653 (638–660) [gen 513 (431–556)] | 249 (230–297) | 902 (839–1254) | 583 (583–605) | 2601 (2599–2609) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llmwasm-webgpu (exact ids): identical for all 64 compared tokens
- llmwasm vs llamacpp (re-tokenized text): identical for all 64 compared tokens
- llmwasm vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- llmwasm-webgpu vs llamacpp (re-tokenized text): identical for all 64 compared tokens
- llmwasm-webgpu vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- llamacpp vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- llmwasm: " the transistor and the integrated circuit changed the history of computing.\n\n<think>\n\n</think>\n\nThe history of computing is indeed a narrative of exponential progress, driven by two pivotal technological breakthroughs: the **transistor** and the **integrated circuit**. Before these inventions, computers were massive, fragile, and expensive machines that required"
- llmwasm-webgpu: " the transistor and the integrated circuit changed the history of computing.\n\n<think>\n\n</think>\n\nThe history of computing is indeed a narrative of exponential progress, driven by two pivotal technological breakthroughs: the **transistor** and the **integrated circuit**. Before these inventions, computers were massive, fragile, and expensive machines that required"
- llamacpp: " the transistor and the integrated circuit changed the history of computing.\n\n<think>\n\n</think>\n\nThe history of computing is indeed a narrative of exponential progress, driven by two pivotal technological breakthroughs: the **transistor** and the **integrated circuit**. Before these inventions, computers were massive, fragile, and expensive machines that required"
- llamacpp-vulkan: " the transistor and the integrated circuit changed the history of computing.\n\n<think>\n\n</think>\n\nThe history of computing is indeed a narrative of exponential progress, driven by two pivotal technological breakthroughs: the **transistor** and the **integrated circuit**. Before these inventions, computers were massive, fragile, and expensive machines that required"

#### Qwen3.5-4B-Q4_K_M.gguf (2614 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | auto (3/12,2/8,8) | 14.8 (12.5–15.3) | 84 (79–89) | 1520 (1442–1623) | 5722 (5532–6893) | 4134 (4130–4220) | 5156 (5095–5208) |
| llm.wasm (WebGPU) | auto (gpu) | 20.1 (18.2–20.8) | 230 (206–231) | 558 (554–621) | 4958 (4898–6591) | 749 (694–768) | 622 (552–638) |
| llama.cpp (native CPU) | auto (8) | 14.2 (12.3–14.4) [gen 14.3 (12.0–14.4)] | 144 (137–148) [gen 137 (120–141)] | 936 (910–1063) | 1506 (1506–2494) | 4227 | 2404 (2404–2405) |
| llama.cpp (native Vulkan, -ngl 99) | auto (8) | 20.7 (20.0–20.8) [gen 20.4 (16.9–20.9)] | 330 (329–331) [gen 291 (213–296)] | 439 (432–602) | 1335 (1331–1705) | 690 (690–691) | 4298 (4297–4300) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llmwasm-webgpu (exact ids): identical for all 64 compared tokens
- llmwasm vs llamacpp (re-tokenized text): first divergence at generated token 61
- llmwasm vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- llmwasm-webgpu vs llamacpp (re-tokenized text): first divergence at generated token 61
- llmwasm-webgpu vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- llamacpp vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 61
- llmwasm: " the invention of the transistor and the integrated circuit led to the miniaturization of computers and the rise of personal computing.\n\n<think>\n\n</think>\n\nThe transition from massive, room-sized mainframes to the pocket-sized devices we use today is not merely a result of better engineering; it is a direct consequence of the fundamental shift"
- llmwasm-webgpu: " the invention of the transistor and the integrated circuit led to the miniaturization of computers and the rise of personal computing.\n\n<think>\n\n</think>\n\nThe transition from massive, room-sized mainframes to the pocket-sized devices we use today is not merely a result of better engineering; it is a direct consequence of the fundamental shift"
- llamacpp: " the invention of the transistor and the integrated circuit led to the miniaturization of computers and the rise of personal computing.\n\n<think>\n\n</think>\n\nThe transition from massive, room-sized mainframes to the pocket-sized devices we use today is not merely a result of better engineering; it is a direct consequence of two pivotal breakthrough"
- llamacpp-vulkan: " the invention of the transistor and the integrated circuit led to the miniaturization of computers and the rise of personal computing.\n\n<think>\n\n</think>\n\nThe transition from massive, room-sized mainframes to the pocket-sized devices we use today is not merely a result of better engineering; it is a direct consequence of the fundamental shift"

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm | 311 KiB | 104 KiB | dist/llm-qwen3-q8.wasm (the per-model module Chromium loads for a Q8_0 file; Q4_K_M files load llm-qwen3-q4km.wasm) + the engine JS module graph (unminified); fallback builds (-simd, -scalar, -st, all-quants llm.wasm) are fetched only when needed |
| llm.wasm (WebGPU) | 288 KiB | 97 KiB | the engine JS module graph incl. src/js/webgpu.js + webgpu-kernels.js (WGSL generated at load; unminified); no wasm is loaded on the GPU path |
| llama.cpp (native CPU) | 16478 KiB | 6021 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 64.2 MiB (all CPU backends + tools) |
| llama.cpp (native Vulkan, -ngl 99) | 58900 KiB | 18538 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 105.6 MiB (all CPU backends + tools) |