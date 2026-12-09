# Fidelity vs llama.cpp: Qwen3.5-2B-Q4_K_M (2026-12-08)

Same GGUF, same token ids (from llama-perplexity's dump), n_ctx 512, second half of each chunk scored. Base: llama.cpp CPU (`llama-perplexity -ngl 0`, llama.cpp-b13041-metal). llm.wasm: wasm backend, 6 threads, scored positions through the decode path. Floor: llama.cpp GPU (-ngl 99) vs the same CPU base. KL = KL(llama.cpp CPU || other) per position (nats); top-1 = same argmax.

| text | positions | comparison | mean KL | median KL | p99 KL | max KL | top-1 agree | PPL other | PPL llama.cpp CPU |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| alice-ch1-2.txt | 2805 | llm.wasm wasm | 2.01e-2 | 3.89e-3 | 3.84e-1 | 1.41e+0 | 93.87% | 8.5151 | 8.5346 |
| alice-ch1-2.txt | 2805 | llama.cpp GPU (floor) | 1.58e-2 | 3.20e-3 | 2.83e-1 | 1.26e+0 | 94.37% | 8.4794 | 8.5346 |
| beagle-ch1-3.txt | 11220 | llm.wasm wasm | 3.78e-3 | 2.95e-3 | 1.71e-2 | 3.03e-1 | 96.18% | 15.1907 | 15.1768 |
| beagle-ch1-3.txt | 11220 | llama.cpp GPU (floor) | 3.21e-3 | 2.30e-3 | 1.62e-2 | 8.98e-1 | 96.68% | 15.1534 | 15.1768 |
