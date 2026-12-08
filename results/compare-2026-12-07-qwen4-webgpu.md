### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm-webgpu: llm.wasm WebGPU backend (1.0.0 (9d4d2f4)), browser channel chrome, 158.0.8127.108
- Chromium 158.0.8127.108 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 2048.

#### Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf (33555 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm (WebGPU) | auto (gpu) | 12.1 (12.1–12.2) | 112 (112–113) | 1138 (1131–1139) | 23586 (23245–23958) | 2507 (2505–2644) | 2395 (2347–2511) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm-webgpu: " each of these technological advances changed the way people work, communicate and learn.\n\nThe evolution of computing from room-sized vacuum tube machines to pocket-sized smartphones has transformed work, communication, and learning. Each technological advance, from transistors to the internet, has made computers smaller, faster, and more accessible, fundamentally changing"

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm (WebGPU) | 363 KiB | 118 KiB | the engine JS module graph incl. src/js/webgpu.js + webgpu-kernels.js (WGSL generated at load; unminified); no wasm is loaded on the GPU path |