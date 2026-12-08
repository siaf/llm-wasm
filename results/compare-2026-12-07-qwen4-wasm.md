### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm: llm.wasm 1.0.0 (725e6a4)
- Chromium 159.0.8154.33 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 2048.

#### Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf (33555 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 11.5 (11.4–12.0) | 16 (15–16) | 8209 (8182–8712) | 30086 (27480–30240) | 23252 (23251–23254) | 24056 (24052–24057) |
| llm.wasm | auto (3/8,2/8) | 12.0 (12.0–12.2) | 14 | 9152 (9096–9216) | 39200 (38241–40218) | 23315 (23305–23359) | 24126 (24123–24128) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm: " these technological advances changed the way people work, communicate and learn.\n\nThe evolution of computing from room-sized vacuum tube machines to pocket-sized smartphones has fundamentally reshaped human civilization. This transformation was driven by a steady reduction in size and cost, coupled with exponential increases in speed and reliability. Here is how these technological advances changed"

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm | 386 KiB | 126 KiB | dist/llm-qwen3-q8.wasm (the per-model module Chromium loads for a Q8_0 file; Q4_K_M files load llm-qwen3-q4km.wasm) + the engine JS module graph (unminified); fallback builds (-simd, -scalar, -st, all-quants llm.wasm) are fetched only when needed |