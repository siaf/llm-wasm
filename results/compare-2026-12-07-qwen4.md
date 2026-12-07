### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm: llm.wasm 1.0.0 (3007f5f)
- llmwasm-webgpu: llm.wasm WebGPU backend (1.0.0 (3007f5f)), browser channel chrome, 158.0.8127.108
- llamacpp: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- llamacpp-vulkan: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- Chromium 159.0.8154.33 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 2048.

#### Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf (33555 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 12.0 (12.0–12.2) | 16 (15–16) | 8245 (8175–8308) | 59309 (57789–60522) | 22815 (22804–22816) | 23071 (23068–23073) |
| llm.wasm | auto (3/8,2/8) | 12.1 (11.7–12.1) | 14 (13–14) | 9225 (9193–9633) | 75331 (74432–77324) | 22870 (22867–22874) | 23161 (23158–23167) |
| llm.wasm (WebGPU) | auto (gpu) | 12.0 (11.9–12.0) | 59 (59–60) | 2156 (2150–2161) | 26216 (26187–26245) | 2567 (2512–2622) | 2441 (2400–2481) |
| llama.cpp (native CPU) | 4 (4) | 11.6 (11.1–12.1) [gen 11.6 (11.5–11.8)] | 55 (52–62) [gen 51 (43–52)] | 2497 (2479–2967) | 6541 (6310–6563) | 23821 | 8341 |
| llama.cpp (native CPU) | auto (8) | 11.4 (11.3–11.4) [gen 11.2 (11.1–11.2)] | 68 (64–69) [gen 56] | 2298 (2296–2303) | 6491 (6485–6650) | 23822 | 8343 (8343–8344) |
| llama.cpp (native Vulkan, -ngl 99) | auto (8) | 11.8 (11.6–12.4) [gen 11.5 (11.5–12.1)] | 152 (149–153) [gen 140 (139–141)] | 915 (906–923) | 18428 (17958–18449) | 31164 | 34538 |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llmwasm-webgpu (exact ids): first divergence at generated token 12
- llmwasm vs llamacpp (re-tokenized text): first divergence at generated token 14
- llmwasm vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 12
- llmwasm-webgpu vs llamacpp (re-tokenized text): first divergence at generated token 12
- llmwasm-webgpu vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 20
- llamacpp vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 12
- llmwasm: " these technological advances changed the way people work, communicate and learn.\n\nThe evolution of computing from room-sized vacuum tube machines to pocket-sized smartphones has fundamentally reshaped human civilization. This transformation was driven by a steady reduction in size and cost, coupled with exponential increases in speed and reliability. Here is how these technological advances changed"
- llmwasm-webgpu: " these technological advances changed the way people work, communicate and learn.*\n\nStep 1 – From vacuum tubes to transistors (1940s‑1950s)** \n- Vacuum‑tube computers occupied entire rooms, consumed huge amounts of power, and generated a lot of heat. \n- The"
- llamacpp: " these technological advances changed the way people work, communicate and learn.\n\nTechnological advances in computing have transformed work, communication, and learning by making computers smaller, more accessible, and interconnected. The transition from room-sized machines to personal computers and smartphones has enabled remote work, instant communication, and easy access to information. These"
- llamacpp-vulkan: " these technological advances changed the way people work, communicate and learn.*\n\nStep 1 – From vacuum‑tube giants to transistors** \n- Vacuum‑tube computers occupied entire rooms, consumed large amounts of power, and were prone to failure. \n- Transistors replaced vacuum tubes, reducing size, heat and"

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm | 386 KiB | 125 KiB | dist/llm-qwen3-q8.wasm (the per-model module Chromium loads for a Q8_0 file; Q4_K_M files load llm-qwen3-q4km.wasm) + the engine JS module graph (unminified); fallback builds (-simd, -scalar, -st, all-quants llm.wasm) are fetched only when needed |
| llm.wasm (WebGPU) | 363 KiB | 118 KiB | the engine JS module graph incl. src/js/webgpu.js + webgpu-kernels.js (WGSL generated at load; unminified); no wasm is loaded on the GPU path |
| llama.cpp (native CPU) | 16478 KiB | 6021 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 64.2 MiB (all CPU backends + tools) |
| llama.cpp (native Vulkan, -ngl 99) | 58900 KiB | 18538 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 105.6 MiB (all CPU backends + tools) |