### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm: llm.wasm 1.0.0 (d4af061)
- llmwasm-webgpu: llm.wasm WebGPU backend (1.0.0 (d4af061)), browser channel chrome, 158.0.8127.108
- wllama: @wllama/wllama 4.0.0 (llama.cpp b12637-0b51bb2)
- llamacpp: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- llamacpp-vulkan: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- Chromium 159.0.8154.33 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 4096.

#### Qwen3.5-0.8B-Q8_0.gguf (774 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 53.8 (51.2–64.7) | 366 (357–411) | 350 (311–359) | 1005 (1001–1121) | 1920 (1917–1921) | 1932 (1929–1933) |
| llm.wasm | auto (4/12,3/12,4/8) | 54.9 (53.3–64.3) | 451 (447–551) | 285 (233–287) | 1947 (1886–2030) | 1956 (1956–1959) | 1996 (1995–1999) |
| llm.wasm (WebGPU) | auto (gpu) | 86.5 (86.5–86.6) | 1204 (1138–1208) | 107 (107–113) | 2524 (2449–2537) | 681 (674–689) | 556 (529–561) |
| wllama | 4 (4) | 41.5 (41.2–43.4) | 177 (167–178) | 728 (721–770) | 2158 (2154–2168) | 1187 (1180–1194) | 2297 (2284–2301) |
| wllama | auto (8) | 39.3 (39.1–42.3) | 220 (194–227) | 585 (566–664) | 2347 (2342–2369) | 1291 (1285–1291) | 2555 (2552–2557) |
| llama.cpp (native CPU) | 4 (4) | 53.9 (49.7–59.7) [gen 54.8 (49.7–59.6)] | 458 (391–462) [gen 435 (421–451)] | 294 (284–304) | 418 (417–448) | 962 | 899 (898–899) |
| llama.cpp (native CPU) | auto (8) | 47.6 (46.5–50.3) [gen 48.2 (47.4–53.5)] | 461 (430–493) [gen 467 (463–483)] | 274 (265–276) | 425 (422–530) | 963 (963–964) | 900 |
| llama.cpp (native Vulkan, -ngl 99) | auto (8) | 75.7 (75.4–75.8) [gen 74.9 (74.7–75.3)] | 1884 (1876–1910) [gen 1612 (285–1733)] | 79 (74–449) | 658 (646–2007) | 433 (433–507) | 1990 (1990–2033) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llmwasm-webgpu (exact ids): identical for all 64 compared tokens
- llmwasm vs wllama (re-tokenized text): first divergence at generated token 61
- llmwasm vs llamacpp (re-tokenized text): first divergence at generated token 16
- llmwasm vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 1
- llmwasm-webgpu vs wllama (re-tokenized text): first divergence at generated token 61
- llmwasm-webgpu vs llamacpp (re-tokenized text): first divergence at generated token 16
- llmwasm-webgpu vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 1
- wllama vs llamacpp (re-tokenized text): first divergence at generated token 16
- wllama vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 1
- llamacpp vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 1
- llmwasm: " the history of computing has changed from the 1940s to the 1990s.\n\n<think>\n\n</think>\n\nThe history of computing is a narrative of technological evolution, moving from **manual, room-sized machines** to **automated, connected networks**. This shift is driven by the fundamental changes"
- llmwasm-webgpu: " the history of computing has changed from the 1940s to the 1990s.\n\n<think>\n\n</think>\n\nThe history of computing is a narrative of technological evolution, moving from **manual, room-sized machines** to **automated, connected networks**. This shift is driven by the fundamental changes"
- wllama: " the history of computing has changed from the 1940s to the 1990s.\n\n<think>\n\n</think>\n\nThe history of computing is a narrative of technological evolution, moving from **manual, room-sized machines** to **automated, connected networks**. This shift is driven by three primary factors"
- llamacpp: " the history of computing has changed from the 1940s to the present day.\n\n<think>\n\n</think>\n\nThe history of computing is a narrative of technological evolution, moving from **manual, room-sized machines** to **automated, connected networks**. This shift is driven by the fundamental change in how we think"
- llamacpp-vulkan: " the invention of the transistor and the integrated circuit changed the history of computing.\n\n<think>\n\n</think>\n\nThe history of computing is fundamentally a story of **scaling**. As the physical size of the machine shrinks, the number of operations it can perform per second (its speed) increases exponentially. However, the number of components"

#### Qwen3.5-0.8B-Q4_K_M.gguf (508 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | 4 (4) | 72.9 (72.2–73.4) | 415 (403–421) | 309 (304–318) | 1144 (1117–1182) | 1392 | 1403 |
| llm.wasm | auto (3/8,4/8) | 75.1 (74.8–75.8) | 504 (496–509) | 255 (252–259) | 2097 (1940–2106) | 1429 (1429–1432) | 1469 (1468–1472) |
| llm.wasm (WebGPU) | auto (gpu) | 96.2 (92.5–98.5) | 1214 (1214–1231) | 106 (104–106) | 2659 (2619–2701) | 663 (608–666) | 501 (474–502) |
| wllama | 4 (4) | 49.3 (47.8–50.3) | 120 (117–121) | 1070 (1064–1093) | 1850 (1832–1870) | 988 (975–991) | 1940 (1940–1944) |
| wllama | auto (8) | 50.9 (49.5–53.0) | 157 (146–162) | 819 (794–878) | 2106 (2078–2120) | 1050 (1049–1056) | 1974 (1969–1980) |
| llama.cpp (native CPU) | 4 (4) | 69.7 (69.4–70.2) [gen 70.9 (68.0–71.0)] | 736 (734–751) [gen 732 (700–738)] | 175 (173–183) | 458 (449–463) | 858 | 1061 (1061–1062) |
| llama.cpp (native CPU) | auto (8) | 66.6 (65.9–67.1) [gen 67.1 (65.7–67.7)] | 926 (922–936) [gen 873 (803–898)] | 147 (142–159) | 461 (454–481) | 860 | 1063 |
| llama.cpp (native Vulkan, -ngl 99) | auto (8) | 97.1 (96.7–97.9) [gen 95.6 (85.0–95.7)] | 1841 (1833–1874) [gen 1615 (472–1627)] | 79 (79–271) | 564 (555–758) | 376 (376–416) | 1666 (1666–1691) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llmwasm-webgpu (exact ids): first divergence at generated token 38
- llmwasm vs wllama (re-tokenized text): identical for all 64 compared tokens
- llmwasm vs llamacpp (re-tokenized text): first divergence at generated token 17
- llmwasm vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 38
- llmwasm-webgpu vs wllama (re-tokenized text): first divergence at generated token 38
- llmwasm-webgpu vs llamacpp (re-tokenized text): first divergence at generated token 17
- llmwasm-webgpu vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- wllama vs llamacpp (re-tokenized text): first divergence at generated token 17
- wllama vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 38
- llamacpp vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 17
- llmwasm: " the history of computing has changed from the 1940s to the present day.\n\n<think>\n\n</think>\n\nThe history of computing is a narrative of exponential growth, driven by the relentless pursuit of efficiency, reliability, and connectivity. From the vacuum tubes of the 1940s to the smartphones of"
- llmwasm-webgpu: " the history of computing has changed from the 1940s to the present day.\n\n<think>\n\n</think>\n\nThe history of computing is a narrative of exponential growth, driven by the fundamental shift from **physical, hand-wired machines** to **electronic, programmable systems**. This evolution has been defined by"
- wllama: " the history of computing has changed from the 1940s to the present day.\n\n<think>\n\n</think>\n\nThe history of computing is a narrative of exponential growth, driven by the relentless pursuit of efficiency, reliability, and connectivity. From the vacuum tubes of the 1940s to the smartphones of"
- llamacpp: " the history of computing has changed from the 1940s to the present.\n\n<think>\n\n</think>\n\nThe history of computing is a narrative of exponential growth, driven by a fundamental shift from **manual, physical assembly** to **automated, digital processing**. This evolution has been shaped by three primary drivers:"
- llamacpp-vulkan: " the history of computing has changed from the 1940s to the present day.\n\n<think>\n\n</think>\n\nThe history of computing is a narrative of exponential growth, driven by the fundamental shift from **physical, hand-wired machines** to **electronic, programmable systems**. This evolution has been defined by"

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm | 252 KiB | 83 KiB | dist/llm-qwen3-q8.wasm (the per-model module Chromium loads for a Q8_0 file; Q4_K_M files load llm-qwen3-q4km.wasm) + the engine JS module graph (unminified); fallback builds (-simd, -scalar, -st, all-quants llm.wasm) are fetched only when needed |
| llm.wasm (WebGPU) | 229 KiB | 76 KiB | the engine JS module graph incl. src/js/webgpu.js + webgpu-kernels.js (WGSL generated at load; unminified); no wasm is loaded on the GPU path |
| wllama | 10701 KiB | 3115 KiB | esm/wasm/wllama.wasm (one build for single + multi-thread; the worker JS is embedded in it) + esm/index.min.js |
| llama.cpp (native CPU) | 16478 KiB | 6021 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 64.2 MiB (all CPU backends + tools) |
| llama.cpp (native Vulkan, -ngl 99) | 58900 KiB | 18538 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 105.6 MiB (all CPU backends + tools) |