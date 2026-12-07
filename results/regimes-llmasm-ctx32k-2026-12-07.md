### Regimes — 2026-12-07 (Qwen3-0.6B-Q8_0.gguf, 8 threads, 3 runs, median (min–max))

Decode tok/s at context depth (32 tokens after the prefilled context):

| engine | depth 2048 | depth 8192 | depth 16384 |
|---|---:|---:|---:|
| llm.asm (WSL2) | 38.5 (38.4–39.2) | 16.9 (16.2–17.1) | n/a (max 8192 prompt tokens) |


llm.asm with a .asmbin whose header max_seq_len is 32768 (same weights, sha256 555ad31d...); the default 4096 header caps the context. Depth 16384 is not possible: --tokens keeps at most 8192 prompt tokens.
