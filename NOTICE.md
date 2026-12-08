# Third-party material

llm.wasm is MIT-licensed (see [LICENSE](LICENSE)). It contains no third-party source files. The following
works were used as references or are included as small data files.

| What | Where in this repo | Origin | License |
|---|---|---|---|
| Kernel / inference design | whole project | [llm.asm](https://github.com/alesha-pro/llm.asm) by alesha-pro | MIT |
| GGUF quantization formats (dequantization logic ported to JS / WAT / WGSL), Qwen3.5 / Qwen4 model graphs used as the reference | `src/js/quants*.js`, `src/js/reference*.js`, `src/wat/llm.wat`, `src/js/webgpu-kernels.js` | [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | MIT |
| Qwen3 / Qwen3.5 chat and tool-call templates (ported to JS) | `src/js/chat-template.js`, `src/js/tools-template.js` | [Qwen](https://huggingface.co/Qwen) model repositories | Apache-2.0 |
| Test image (newspaper front page) | `test/fixtures/newspaper.jpg` | llama.cpp's `tools/mtmd` test image `test-1.jpeg` | redistributed with llama.cpp |
| Perplexity text: *Alice's Adventures in Wonderland*, chapters I–II | `bench/ppl/alice-ch1-2.txt` | Lewis Carroll (1865), via Project Gutenberg | public domain |
| Tokenizer / template test fixtures | `test/fixtures/*.json` | generated with [Hugging Face Transformers](https://github.com/huggingface/transformers) (devDependency) from the Qwen tokenizers | Apache-2.0 (tool) |
| Browser baseline (benchmarks only; vendored into the benchmark kit zip, not the repo) | `node_modules/@wllama/wllama` | [wllama](https://github.com/ngxson/wllama) | MIT |

Model weights are not part of this repository. They are downloaded from Hugging Face under their own licenses:
Qwen3 / Qwen3.5 / Qwen4 are Apache-2.0, and the GGUF conversions come from Qwen, ggml-org and unsloth.
