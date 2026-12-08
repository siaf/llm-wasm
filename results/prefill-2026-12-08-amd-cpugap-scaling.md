# Prefill benchmark 2026-12-08

Chromium (Playwright bundled), llm.wasm wasm backend; llama.cpp native CPU (llama-bench). 2 interleaved runs, median (min–max) tok/s; best of 1 per run.

| model | threads | tokens | llmwasm | llamacpp | llmwasm / llama.cpp |
|---|---|---:|---:|---:|---:|
| Qwen3.5-4B-Q4_K_M.gguf | 1 | 128 | 19 (14–25) | 34 (33–35) | 0.57× |
| Qwen3.5-4B-Q4_K_M.gguf | 8 | 128 | 85 (54–116) | 144 (123–165) | 0.59× |
| Qwen3.5-4B-Q8_0.gguf | 1 | 128 | 17 (17–18) | 20 (20–20) | 0.87× |
| Qwen3.5-4B-Q8_0.gguf | 8 | 128 | 64 (56–72) | 63 (50–75) | 1.02× |
