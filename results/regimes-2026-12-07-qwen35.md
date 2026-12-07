### Regimes — 2026-12-07 (Qwen3.5-0.8B-Q8_0.gguf, 4 threads, 1 runs, median (min–max))

Prefill tok/s from an empty cache:

| engine | 128 tok | 512 tok | 2048 tok |
|---|---:|---:|---:|
| llm.wasm | 383 | 378 | 364 |
| llm.wasm (WebGPU) | 1367 | 1497 | 1319 |
| llama.cpp (Win) | 452 | 401 | 344 |
| llama.cpp (Vulkan, -ngl 99) | 1873 | 2002 | 1618 |

Decode tok/s at context depth (32 tokens after the prefilled context):

| engine | depth 2048 | depth 8192 |
|---|---:|---:|
| llm.wasm | 48.3 | 37.0 |
| llm.wasm (WebGPU) | 59.0 | 52.2 |
| llama.cpp (Win) | 42.1 | 29.2 |
| llama.cpp (Vulkan, -ngl 99) | 68.6 | 61.8 |
