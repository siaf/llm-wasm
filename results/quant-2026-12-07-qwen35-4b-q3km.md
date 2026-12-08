# Quantization comparison (2026-12-07)

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
Speed: Chromium (fresh browser per run, model from a local File), `prompt-128.txt` (raw, 128 tokens), 128 greedy tokens, EOS ignored, ctx 2048, median of 3 runs (min–max), threads 4 / gpu (auto = autotuned; used decode/prefill threads in the JSON; gpu = the WebGPU backend in the installed Chrome, adapter amd rdna-3). Peak = the Chromium renderer's peak working set; wasm = the engine's wasm memory (weights + KV cache at ctx 2048 + scratch). PPL: `alice-ch1-2.txt` (Alice in Wonderland ch. I–II, public domain), n_ctx 512, second half of each chunk scored, as llama-perplexity; ours in Node, llama.cpp = its llama-perplexity on the same file. Tools: scripts/tool-eval.mjs, 24 prompts, constrained, thinking off, tool system prompt (selection / args accuracy).

| model | quant | file MiB | wasm module | weights in memory MiB | wasm memory MiB | renderer peak MiB | prefill tok/s 4 / gpu | decode tok/s 4 / gpu | PPL (ours) | PPL (llama.cpp) | tools: selection / args |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | Q4_K_M | 2614 | `llm-qwen35-q4km5` (52.2 KB) | 2651 | 2945 | 4020 (4020–4022) | 72 (65–72) / 258 (221–265) | 16.0 (15.2–18.4) / 22.8 (21.5–22.8) | 1.932 ± 0.05 | 1.950 ± 0.05 | – |
| Qwen3.5-4B | Q3_K_M | 2187 | `llm-qwen35-q3km5` (61.5 KB) | 2230 | 2524 | 3531 (3521–3587) | 67 (57–70) / 256 (245–265) | 18.0 (16.4–18.5) / 23.6 (22.5–23.7) | 2.947 ± 0.10 | 2.974 ± 0.10 | – |

Weight bytes by type (matrices):

- Qwen3.5-4B-Q4_K_M.gguf: Q6_K 803 MiB, Q4_K 1298 MiB, Q5_K 495 MiB, Q8_0 4 MiB, F32 3 MiB
- Qwen3.5-4B-Q3_K_M.gguf: Q6_K 497 MiB, Q3_K 799 MiB, Q4_K 838 MiB, Q5_K 34 MiB, Q8_0 4 MiB, F32 3 MiB
