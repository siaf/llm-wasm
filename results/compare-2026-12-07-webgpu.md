### Engine comparison — 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
- llmwasm: llm.wasm 1.0.0 (cd76ce8)
- llmwasm-webgpu: llm.wasm WebGPU backend (1.0.0 (cd76ce8)), browser channel chrome, 158.0.8127.108
- wllama: @wllama/wllama 4.0.0 (llama.cpp b12637-0b51bb2)
- llamacpp: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- llamacpp-vulkan: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64, backend ggml-cpu-zen4.dll
- Chromium 159.0.8154.33 (Playwright, new headless mode)
- 3 runs per config, interleaved; median (min–max). Prompt: prompt-128.txt, 128 greedy tokens, EOS ignored, ctx 4096.

#### Qwen3-0.6B-Q8_0.gguf (610 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | auto (4/8,3/8) | 66.0 (64.9–68.2) | 620 (602–629) | 207 (204–213) | 1519 (1396–1691) | 1614 (1611–1615) | 1908 (1906–1908) |
| llm.wasm (WebGPU) | auto (gpu) | 108.1 (104.6–108.1) | 1594 (1589–1619) | 81 (80–81) | 2558 (2510–2624) | 603 (594–635) | 484 (453–522) |
| wllama | auto (8) | 47.3 (46.6–49.1) | 266 (223–275) | 504 (489–600) | 1927 (1915–2059) | 1470 (1464–1489) | 2519 (2514–2537) |
| llama.cpp (native CPU) | auto (8) | 62.8 (57.9–64.1) [gen 58.1 (55.6–59.5)] | 605 (577–625) [gen 611 (575–612)] | 210 (209–223) | 269 (267–280) | 1143 | 888 |
| llama.cpp (native Vulkan, -ngl 99) | auto (8) | 101.7 (101.4–102.4) [gen 96.8 (96.7–98.2)] | 2737 (2729–2764) [gen 2244 (2188–2360)] | 57 (54–59) | 474 (472–482) | 301 | 1728 (1727–1728) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llmwasm-webgpu (exact ids): identical for all 64 compared tokens
- llmwasm vs wllama (re-tokenized text): identical for all 64 compared tokens
- llmwasm vs llamacpp (re-tokenized text): identical for all 64 compared tokens
- llmwasm vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- llmwasm-webgpu vs wllama (re-tokenized text): identical for all 64 compared tokens
- llmwasm-webgpu vs llamacpp (re-tokenized text): identical for all 64 compared tokens
- llmwasm-webgpu vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- wllama vs llamacpp (re-tokenized text): identical for all 64 compared tokens
- wllama vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- llamacpp vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- llmwasm: " the evolution of computing has led to the development of the Internet and the Internet of Things (IoT).\nAnswer:\n\nThe evolution of computing has led to the development of the Internet and the Internet of Things (IoT) through several key technological advancements and shifts in how computing is used and integrated into daily life.\n\n1."
- llmwasm-webgpu: " the evolution of computing has led to the development of the Internet and the Internet of Things (IoT).\nAnswer:\n\nThe evolution of computing has led to the development of the Internet and the Internet of Things (IoT) through several key technological advancements and shifts in how computing is used and integrated into daily life.\n\n1."
- wllama: " the evolution of computing has led to the development of the Internet and the Internet of Things (IoT).\nAnswer:\n\nThe evolution of computing has led to the development of the Internet and the Internet of Things (IoT) through several key technological advancements and shifts in how computing is used and integrated into daily life.\n\n1."
- llamacpp: " the evolution of computing has led to the development of the Internet and the Internet of Things (IoT).\nAnswer:\n\nThe evolution of computing has led to the development of the Internet and the Internet of Things (IoT) through several key technological advancements and shifts in how computing is used and integrated into daily life.\n\n1."
- llamacpp-vulkan: " the evolution of computing has led to the development of the Internet and the Internet of Things (IoT).\nAnswer:\n\nThe evolution of computing has led to the development of the Internet and the Internet of Things (IoT) through several key technological advancements and shifts in how computing is used and integrated into daily life.\n\n1."

#### Qwen3-0.6B-Q4_K_M.gguf (378 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | auto (3/8,2/8,4/8) | 93.3 (86.5–94.2) | 712 (702–732) | 180 (175–183) | 1624 (1589–1734) | 1155 (1154–1155) | 1447 (1447–1448) |
| llm.wasm (WebGPU) | auto (gpu) | 132.6 (127.2–133.2) | 1842 (1681–1968) | 70 (65–76) | 2572 (2544–2690) | 548 (548–549) | 417 |
| wllama | auto (8) | 63.9 (63.4–65.6) | 207 (204–208) | 637 (634–649) | 1667 (1663–1683) | 1219 (1219–1228) | 2036 (2034–2044) |
| llama.cpp (native CPU) | auto (8) | 93.9 (91.8–94.7) [gen 88.5 (88.0–90.7)] | 1292 (1079–1341) [gen 1125 (1114–1189)] | 114 (108–115) | 368 (366–368) | 1119 | 1096 |
| llama.cpp (native Vulkan, -ngl 99) | auto (8) | 142.7 (139.4–143.5) [gen 131.3 (121.6–134.9)] | 2582 (2512–2620) [gen 2133 (310–2188)] | 60 (59–413) | 420 (417–771) | 265 (265–307) | 1459 (1459–1485) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llmwasm-webgpu (exact ids): first divergence at generated token 1
- llmwasm vs wllama (re-tokenized text): first divergence at generated token 5
- llmwasm vs llamacpp (re-tokenized text): first divergence at generated token 1
- llmwasm vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 1
- llmwasm-webgpu vs wllama (re-tokenized text): first divergence at generated token 1
- llmwasm-webgpu vs llamacpp (re-tokenized text): first divergence at generated token 3
- llmwasm-webgpu vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- wllama vs llamacpp (re-tokenized text): first divergence at generated token 1
- wllama vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 1
- llamacpp vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 3
- llmwasm: " the evolution of computing has led to the current state of the world.\nAnswer:\n\nThe evolution of computing has led to the current state of the world in several key ways. First, the transition from vacuum tubes to transistors and then to integrated circuits has significantly reduced the size and cost of computers, making them more accessible"
- llmwasm-webgpu: " the development of microprocessors and microcomputers has changed the way we use computers.\nAnswer:\n\nThe development of microprocessors and microcomputers has significantly changed the way we use computers in several key ways:\n\n1. **Increased Processing Power**: Microprocessors allow computers to perform complex calculations and data processing much faster than earlier vacuum"
- wllama: " the evolution of computing has been and what it means for the future.\nAnswer:\n\nThe evolution of computing has been marked by significant technological advancements that have transformed the way we perform tasks and interact with information. Here's a step-by-step explanation of this evolution and its implications for the future:\n\n1. **Early Computing (1"
- llamacpp: " the development of computing technology has changed the way we live and work, and what are the implications for the future.\nAnswer:\n\nThe development of computing technology has profoundly changed the way we live and work, and it has also had significant implications for the future. Here's a step-by-step explanation:\n\n1. **Early Computing"
- llamacpp-vulkan: " the development of microprocessors and microcomputers has changed the way we use computers.\nAnswer:\n\nThe development of microprocessors and microcomputers has significantly changed the way we use computers in several key ways:\n\n1. **Increased Processing Power**: Microprocessors allow computers to perform complex calculations and data processing much faster than earlier vacuum"

#### Qwen3-1.7B-Q8_0.gguf (1749 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | auto (3/8,4/12) | 24.2 (24.2–24.5) | 218 (202–222) | 588 (576–634) | 2874 (2830–2954) | 3384 (3250–3451) | 4028 (3950–4054) |
| llm.wasm (WebGPU) | auto (gpu) | 39.3 (39.1–39.9) | 611 (596–616) | 210 (208–215) | 5141 (5119–5178) | 607 (596–620) | 456 (454–473) |
| wllama | auto (8) | 20.1 (19.7–20.3) | 88 (85–92) | 1506 (1437–1554) | 3243 (3238–3270) | 2621 (2617–2639) | 5055 (5049–5073) |
| llama.cpp (native CPU) | auto (8) | 23.6 (23.4–23.7) [gen 23.1 (21.9–23.3)] | 186 (182–188) [gen 190 (189–197)] | 673 (649–676) | 402 (385–409) | 2288 | 902 |
| llama.cpp (native Vulkan, -ngl 99) | auto (8) | 38.3 (38.2–38.4) [gen 37.5 (37.4–37.7)] | 872 (825–890) [gen 810 (782–837)] | 158 (153–164) | 794 (775–794) | 467 | 3040 (3039–3040) |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llmwasm-webgpu (exact ids): first divergence at generated token 1
- llmwasm vs wllama (re-tokenized text): first divergence at generated token 35
- llmwasm vs llamacpp (re-tokenized text): first divergence at generated token 38
- llmwasm vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 41
- llmwasm-webgpu vs wllama (re-tokenized text): first divergence at generated token 1
- llmwasm-webgpu vs llamacpp (re-tokenized text): first divergence at generated token 1
- llmwasm-webgpu vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 1
- wllama vs llamacpp (re-tokenized text): first divergence at generated token 35
- wllama vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 35
- llamacpp vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 38
- llmwasm: " the evolution of computing from vacuum tubes to modern smartphones has changed the way we use computers. 1. The first computers were large, room-sized machines that required a lot of physical space and were expensive. 2. The invention of the transistor allowed for smaller, more reliable computers. 3. The invention of the"
- llmwasm-webgpu: " the first computer was built. The first computer was built in 1943 by a team of scientists at the University of Pennsylvania, known as the ENIAC project. The ENIAC was the first general-purpose electronic computer, and it was designed to calculate artillery firing tables for the U.S. Army."
- wllama: " the evolution of computing from vacuum tubes to modern smartphones has changed the way we use computers. 1. The first computers were large, room-sized machines that required a lot of electricity and were difficult to maintain. 2. The invention of the transistor allowed for the creation of smaller, more reliable computers. 3."
- llamacpp: " the evolution of computing from vacuum tubes to modern smartphones has changed the way we use computers. 1. The first computers were large, room-sized machines that required a lot of physical space and resources. 2. The invention of the transistor allowed for the creation of smaller, more reliable computers. 3. The invention"
- llamacpp-vulkan: " the evolution of computing from vacuum tubes to modern smartphones has changed the way we use computers. 1. The first computers were large, room-sized machines that required a lot of physical space and were expensive. They were built from vacuum tubes, which were large, bulky, and consumed a lot of power. 2."

#### Qwen3-1.7B-Q4_K_M.gguf (1056 MiB, prompt 128 tokens)

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB | peak private MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llm.wasm | auto (3/12,2/8) | 37.2 (36.6–38.1) | 254 (239–261) | 505 (491–535) | 2548 (2537–2582) | 2533 (2529–2536) | 2828 (2824–2831) |
| llm.wasm (WebGPU) | auto (gpu) | 53.4 (52.0–56.0) | 628 (627–649) | 204 (198–205) | 4525 (4478–4549) | 618 (581–628) | 486 (473–517) |
| wllama | auto (8) | 29.6 (28.6–29.7) | 68 (65–71) | 1908 (1844–1992) | 2546 (2519–2549) | 1890 (1888–1897) | 3630 (3628–3637) |
| llama.cpp (native CPU) | auto (8) | 37.5 [gen 36.4 (33.8–36.5)] | 412 (406–417) [gen 410 (406–415)] | 312 (308–315) | 755 (733–756) | 2243 | 1552 (1551–1552) |
| llama.cpp (native Vulkan, -ngl 99) | auto (8) | 59.9 (59.6–59.9) [gen 59.3 (58.2–59.4)] | 831 (785–843) [gen 677 (619–737)] | 189 (174–207) | 663 (661–664) | 396 | 2273 |

Greedy outputs (first 64 tokens; exact generated ids where both engines report them (llm.wasm, llm.asm); otherwise our Qwen3 tokenizer applied to each engine's generated text (wllama and llama-completion expose text only)):
- llmwasm vs llmwasm-webgpu (exact ids): first divergence at generated token 17
- llmwasm vs wllama (re-tokenized text): first divergence at generated token 17
- llmwasm vs llamacpp (re-tokenized text): first divergence at generated token 17
- llmwasm vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 17
- llmwasm-webgpu vs wllama (re-tokenized text): first divergence at generated token 32
- llmwasm-webgpu vs llamacpp (re-tokenized text): first divergence at generated token 18
- llmwasm-webgpu vs llamacpp-vulkan (re-tokenized text): identical for all 64 compared tokens
- wllama vs llamacpp (re-tokenized text): first divergence at generated token 18
- wllama vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 32
- llamacpp vs llamacpp-vulkan (re-tokenized text): first divergence at generated token 18
- llmwasm: " the first computer was built. The first computer was built in 1943 by a team of scientists at the University of Pennsylvania. The team was working on the ENIAC, the first general-purpose electronic computer. The ENIAC was built in 1943, and it was the first computer"
- llmwasm-webgpu: " the first computer was built. The first computer was built in 1943, in a room of 1000 cubic feet, with a 1000 vacuum tube, and a 100000000000000000000"
- wllama: " the first computer was built. The first computer was built in 1943, in a room of 1000 cubic feet, with a room temperature of 70 degrees Fahrenheit. The computer was built by a team of 10 people, and it was called the ENIAC. It"
- llamacpp: " the first computer was built. The first computer was built in 1943, by a team of scientists at the University of Pennsylvania. The team was working on the ENIAC, the first general-purpose electronic computer. The team had to build the computer from scratch, and the first computer was not a complete"
- llamacpp-vulkan: " the first computer was built. The first computer was built in 1943, in a room of 1000 cubic feet, with a 1000 vacuum tube, and a 100000000000000000000"

Binary / download size (excluding the model):

| engine | bytes | gzip -9 | what |
|---|---:|---:|---|
| llm.wasm | 220 KiB | 74 KiB | dist/llm-qwen3-q8.wasm (the per-model module Chromium loads for a Q8_0 file; Q4_K_M files load llm-qwen3-q4km.wasm) + the engine JS module graph (unminified); fallback builds (-simd, -scalar, -st, all-quants llm.wasm) are fetched only when needed |
| llm.wasm (WebGPU) | 197 KiB | 67 KiB | the engine JS module graph incl. src/js/webgpu.js + webgpu-kernels.js (WGSL generated at load; unminified); no wasm is loaded on the GPU path |
| wllama | 10701 KiB | 3115 KiB | esm/wasm/wllama.wasm (one build for single + multi-thread; the worker JS is embedded in it) + esm/index.min.js |
| llama.cpp (native CPU) | 16478 KiB | 6021 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 64.2 MiB (all CPU backends + tools) |
| llama.cpp (native Vulkan, -ngl 99) | 58900 KiB | 18538 KiB | llama-completion + the DLLs it loads incl. the selected CPU backend (ggml-cpu-zen4.dll); the whole prebuilt folder is 105.6 MiB (all CPU backends + tools) |