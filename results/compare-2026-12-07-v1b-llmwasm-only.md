### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm: llm.wasm 1.0.0 (435d6c6)
- Chromium 159.0.8154.33 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 4096.

#### Qwen3-0.6B-Q8_0.gguf (610 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 1 (1) | 46.2 (36.5–47.6) | 84 (81–94) | 1524 (1359–1588) | 1503 (1391–1590) | 1505 (1505–1508) | 1852 (1851–1854) |
| llm.wasm | 4 (4) | 68.9 (66.3–69.0) | 192 (182–197) | 667 (649–703) | 1417 (1386–1479) | 1516 (1515–1516) | 1869 (1869–1870) |
| llm.wasm | 8 (8) | 69.3 (69.1–70.0) | 363 (361–366) | 353 (350–355) | 1444 (1422–1453) | 1532 (1530–1533) | 1896 (1894–1897) |
| llm.wasm | auto (6/12,6/8) | 69.1 (67.6–69.2) | 480 (346–505) | 267 (254–371) | 2714 (2547–2771) | 1558 (1556–1560) | 1942 (1939–1944) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm: " the evolution of computing has led to the development of the Internet and the Internet of Things (IoT).\nAnswer:\n\nThe evolution of computing has led to the development of the Internet and the Internet of Things (IoT) through several key technological advancements and shifts in how computing is used and integrated into daily life.\n\n1."

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm | 93 KiB | 34 KiB | dist/llm.wasm (the build Chromium picks) + the engine JS module graph (unminified); the 6 fallback builds (-simd, -scalar, -st) are another ~50 KB, fetched only when needed |