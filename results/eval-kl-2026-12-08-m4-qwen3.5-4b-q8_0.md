# Fidelity vs llama.cpp: Qwen3.5-4B-Q8_0 (2026-12-08)

Same GGUF, same token ids (from llama-perplexity's dump), n_ctx 512, second half of each chunk scored. Base: llama.cpp CPU (`llama-perplexity -ngl 0`, llama.cpp-b13041-metal). llm.wasm: wasm backend, 6 threads, scored positions through the decode path. Floor: llama.cpp GPU (-ngl 99) vs the same CPU base. KL = KL(llama.cpp CPU || other) per position (nats); top-1 = same argmax.

| text | positions | comparison | mean KL | median KL | p99 KL | max KL | top-1 agree | PPL other | PPL llama.cpp CPU |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| alice-ch1-2.txt | 2805 | llm.wasm wasm | 6.18e-3 | 5.11e-4 | 7.47e-2 | 8.47e-1 | 97.83% | 1.6114 | 1.6088 |
| alice-ch1-2.txt | 2805 | llama.cpp GPU (floor) | 4.49e-3 | 3.59e-4 | 5.05e-2 | 4.71e-1 | 98.32% | 1.6024 | 1.6088 |
| beagle-ch1-3.txt | 11220 | llm.wasm wasm | 5.49e-4 | 3.95e-4 | 3.13e-3 | 3.53e-2 | 98.56% | 11.6284 | 11.6266 |
| beagle-ch1-3.txt | 11220 | llama.cpp GPU (floor) | 5.07e-4 | 3.29e-4 | 3.43e-3 | 2.50e-2 | 98.71% | 11.6238 | 11.6266 |
