# Quantization comparison (2026-12-07)

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
Speed: Chromium (fresh browser per run, model from a local File), `prompt-128.txt` (raw, 128 tokens), 128 greedy tokens, EOS ignored, ctx 4096, median of 3 runs (min–max), threads 4 / auto (auto = autotuned; used decode/prefill threads in the JSON). Peak = the Chromium renderer's peak working set; wasm = the engine's wasm memory (weights + KV cache at ctx 4096 + scratch). PPL: `alice-ch1-2.txt` (Alice in Wonderland ch. I–II, public domain), n_ctx 512, second half of each chunk scored, as llama-perplexity; ours in Node, llama.cpp = its llama-perplexity on the same file. Tools: scripts/tool-eval.mjs, 24 prompts, constrained, thinking off, tool system prompt (selection / args accuracy).

| model | quant | file MiB | wasm module | weights in memory MiB | wasm memory MiB | renderer peak MiB | prefill tok/s 4 / auto | decode tok/s 4 / auto | PPL (ours) | PPL (llama.cpp) | tools: selection / args |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | Q8_0 | 4275 | `llm-qwen3-q8` (0.0 KB) | 4264 | – | – | – / – | – / – | 1.611 ± 0.03 | 1.609 ± 0.03 | – |

Weight bytes by type (matrices):

- Qwen3.5-4B-Q8_0.gguf: Q8_0 4261 MiB, F32 3 MiB
