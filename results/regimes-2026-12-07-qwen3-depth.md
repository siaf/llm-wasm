### Regimes — 2026-12-07 (Qwen3-0.6B-Q8_0.gguf, 4 threads, 1 runs, median (min–max))

Prefill tok/s from an empty cache:

| engine | 128 tok | 512 tok | 2048 tok |
|---|---:|---:|---:|
| llm.wasm | 473 | 415 | 304 |
| llm.wasm (WebGPU) | 1815 | 1621 | 1028 |
| llama.cpp (Win) | 596 | 457 | 356 |
| llama.cpp (Vulkan, -ngl 99) | 2684 | 2515 | 1890 |

Decode tok/s at context depth (32 tokens after the prefilled context):

| engine | depth 2048 | depth 8192 |
|---|---:|---:|
| llm.wasm | 48.2 | 24.0 |
| llm.wasm (WebGPU) | 59.4 | 33.9 |
| llama.cpp (Win) | 43.4 | 14.7 |
| llama.cpp (Vulkan, -ngl 99) | 64.1 | 30.6 |
