# Vision benchmark: Qwen3.5-0.8B-Q8_0.gguf + Qwen3.5-0.8B-mmproj-F16.gguf

2026-12-07, AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs). Median of 3 runs after a warm-up; prompt "Describe this image." with one image, greedy, 1 token.
encode = vision tower + merger (image → LLM embeddings); prefill = the whole chat prompt incl. the image tokens (llama.cpp: image batch only);
TTFT = wall time from generate() to the first token incl. preprocessing, encode and prefill, image file already decoded to RGB (llama.cpp: "prompt eval time").

| engine | image | image tokens | encode ms | prefill ms | TTFT ms |
|---|---|---:|---:|---:|---:|
| llama.cpp CPU, 4 threads | 768×768 PNG (synthetic shapes) | 576 | 2,376 | 1,488 | 3,960 |
| llama.cpp CPU, 4 threads | 640×488 JPEG (newspaper photo) | 300 | 1,133 | 747 | 1,967 |
| llama.cpp CPU, default threads | 768×768 PNG (synthetic shapes) | 576 | 1,749 | 1,253 | 3,072 |
| llama.cpp CPU, default threads | 640×488 JPEG (newspaper photo) | 300 | 899 | 671 | 1,638 |
| llama.cpp Vulkan | 768×768 PNG (synthetic shapes) | 576 | 380 | 308 | 766 |
| llama.cpp Vulkan | 640×488 JPEG (newspaper photo) | 300 | 189 | 83 | 411 |
| llm.wasm wasm, 4 threads (decode 4t / prefill 4t / vision 4t) | 768×768 PNG (synthetic shapes) | 576 | 2,403 | 1,542 | 3,864 |
| llm.wasm wasm, 4 threads (decode 4t / prefill 4t / vision 4t) | 640×488 JPEG (newspaper photo) | 300 | 840 | 821 | 1,665 |
| llm.wasm wasm, auto threads (decode 2t / prefill 12t / vision 12t) | 768×768 PNG (synthetic shapes) | 576 | 1,595 | 1,158 | 2,809 |
| llm.wasm wasm, auto threads (decode 2t / prefill 12t / vision 12t) | 640×488 JPEG (newspaper photo) | 300 | 632 | 600 | 1,222 |
| llm.wasm WebGPU | 768×768 PNG (synthetic shapes) | 576 | 766 | 423 | 1,214 |
| llm.wasm WebGPU | 640×488 JPEG (newspaper photo) | 300 | 360 | 237 | 614 |
