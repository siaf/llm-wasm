# Prefill benchmark 2026-12-08

Chromium (Playwright bundled), llm.wasm wasm backend; llama.cpp native CPU (llama-bench). 3 interleaved runs, median (min–max) tok/s; best of 1 per run.

| model | threads | tokens | llmwasm:cur | llmwasm:base | llamacpp | llmwasm:cur / llama.cpp | llmwasm:base / llama.cpp |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | 8 | 128 | 83 (77–85) | 14 (14–14) | 66 (66–67) | 1.24× | 0.21× |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | 8 | 512 | 71 (67–72) | 13 (13–13) | 78 (77–79) | 0.90× | 0.17× |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | 8 | decode 32 | 12 (11–12) | 11 (11–11) | 11 (11–11) | 1.04× | 0.98× |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | auto | 128 | 86 (84–89) | 14 (14–14) | 66 (66–67) | 1.30× | 0.20× |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | auto | 512 | 70 (69–70) | 13 (13–13) | 79 (79–79) | 0.88× | 0.17× |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | auto | decode 32 | 13 (13–13) | 12 (12–12) | 11 (11–11) | 1.15× | 1.11× |
