# Fidelity vs llama.cpp: Qwen4-35B-A3B-UD-Q4_K_M (2026-12-08)

Same GGUF, same token ids (from llama-perplexity's dump), n_ctx 512, second half of each chunk scored. Base: llama.cpp CPU (`llama-perplexity -ngl 0`, llama.cpp-b13041-metal). llm.wasm: webgpu backend, scored positions through the decode path. Floor: llama.cpp GPU (-ngl 99) vs the same CPU base. KL = KL(llama.cpp CPU || other) per position (nats); top-1 = same argmax.

| text | positions | comparison | mean KL | median KL | p99 KL | max KL | top-1 agree | PPL other | PPL llama.cpp CPU |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| alice-ch1-2.txt | 2805 | llm.wasm webgpu | 6.00e-3 | 1.73e-6 | 1.13e-1 | 2.71e+0 | 99.47% | 1.0443 | 1.0475 |
| beagle-ch1-3.txt | 2805 | llm.wasm webgpu | 5.42e-2 | 1.98e-2 | 5.22e-1 | 1.77e+0 | 90.98% | 10.3525 | 10.1579 |
