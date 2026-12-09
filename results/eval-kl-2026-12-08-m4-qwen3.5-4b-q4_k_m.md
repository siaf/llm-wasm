# Fidelity vs llama.cpp: Qwen3.5-4B-Q4_K_M (2026-12-08)

Same GGUF, same token ids (from llama-perplexity's dump), n_ctx 512, second half of each chunk scored. Base: llama.cpp CPU (`llama-perplexity -ngl 0`, llama.cpp-b13041-metal). llm.wasm: wasm backend, 6 threads, scored positions through the decode path. Floor: llama.cpp GPU (-ngl 99) vs the same CPU base. KL = KL(llama.cpp CPU || other) per position (nats); top-1 = same argmax.

| text | positions | comparison | mean KL | median KL | p99 KL | max KL | top-1 agree | PPL other | PPL llama.cpp CPU |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| alice-ch1-2.txt | 2805 | llm.wasm wasm | 2.72e-2 | 4.05e-3 | 2.91e-1 | 1.22e+0 | 95.22% | 1.9532 | 1.9517 |
| alice-ch1-2.txt | 2805 | llama.cpp GPU (floor) | 2.54e-2 | 3.93e-3 | 2.65e-1 | 5.82e-1 | 95.65% | 1.9421 | 1.9517 |
| beagle-ch1-3.txt | 11220 | llm.wasm wasm | 2.36e-3 | 1.66e-3 | 1.35e-2 | 7.74e-2 | 97.17% | 11.7735 | 11.7681 |
| beagle-ch1-3.txt | 11220 | llama.cpp GPU (floor) | 2.41e-3 | 1.58e-3 | 1.48e-2 | 1.76e-1 | 97.20% | 11.7555 | 11.7681 |
