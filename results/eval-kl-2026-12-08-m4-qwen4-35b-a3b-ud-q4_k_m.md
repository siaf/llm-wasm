# Fidelity vs llama.cpp: Qwen4-35B-A3B-UD-Q4_K_M (2026-12-08)

Same GGUF, same token ids (from llama-perplexity's dump), n_ctx 512, second half of each chunk scored. Base: llama.cpp CPU (`llama-perplexity -ngl 0`, llama.cpp-b13041-metal). llm.wasm: wasm backend, 6 threads, scored positions through the decode path. Floor: llama.cpp GPU (-ngl 99) vs the same CPU base. KL = KL(llama.cpp CPU || other) per position (nats); top-1 = same argmax.

| text | positions | comparison | mean KL | median KL | p99 KL | max KL | top-1 agree | PPL other | PPL llama.cpp CPU |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| alice-ch1-2.txt | 2805 | llm.wasm wasm | 9.22e-3 | 2.13e-6 | 1.36e-1 | 4.25e+0 | 99.39% | 1.0553 | 1.0475 |
| alice-ch1-2.txt | 2805 | llama.cpp GPU (floor) | 4.59e-3 | 2.00e-6 | 9.71e-2 | 1.67e+0 | 99.50% | 1.0439 | 1.0475 |
| beagle-ch1-3.txt | 2805 | llm.wasm wasm | 5.46e-2 | 1.98e-2 | 4.86e-1 | 3.48e+0 | 90.37% | 10.2525 | 10.1579 |
| beagle-ch1-3.txt | 2805 | llama.cpp GPU (floor) | 5.34e-2 | 1.86e-2 | 5.15e-1 | 1.90e+0 | 90.05% | 10.3527 | 10.1579 |
