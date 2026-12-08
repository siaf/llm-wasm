# Fidelity vs llama.cpp: Qwen3.5-0.8B-Q8_0 (2026-12-08)

Same GGUF, same token ids (from llama-perplexity's dump), n_ctx 512, second half of each chunk scored. Base: llama.cpp CPU (`llama-perplexity -ngl 0`, llama.cpp-b13041-metal). llm.wasm: wasm backend, 6 threads, scored positions through the decode path. Floor: llama.cpp GPU (-ngl 99) vs the same CPU base. KL = KL(llama.cpp CPU || other) per position (nats); top-1 = same argmax.

| text | positions | comparison | mean KL | median KL | p99 KL | max KL | top-1 agree | PPL other | PPL llama.cpp CPU |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| alice-ch1-2.txt | 2805 | llm.wasm wasm | 9.81e-4 | 8.01e-4 | 4.17e-3 | 1.21e-2 | 97.97% | 14.8771 | 14.8692 |
| alice-ch1-2.txt | 2805 | llama.cpp GPU (floor) | 7.82e-4 | 5.91e-4 | 4.16e-3 | 1.59e-2 | 98.04% | 14.8602 | 14.8692 |
| beagle-ch1-3.txt | 11220 | llm.wasm wasm | 9.12e-4 | 7.13e-4 | 4.41e-3 | 2.36e-2 | 98.22% | 20.2904 | 20.2465 |
| beagle-ch1-3.txt | 11220 | llama.cpp GPU (floor) | 7.20e-4 | 5.41e-4 | 3.92e-3 | 1.49e-2 | 98.51% | 20.2702 | 20.2465 |
