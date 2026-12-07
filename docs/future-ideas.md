# llm.wasm — ideas to revisit later

Parked ideas, not scheduled. Current priority: Qwen3-0.6B Q8_0 chat working → apples-to-apples comparison (wllama, native llama.cpp, llm.asm via WSL2).

## Compression techniques

Decode is memory-bandwidth bound, so fewer bytes per token ≈ proportionally faster.

| Technique | What it is | Fit for llm.wasm | Effort |
|---|---|---|---|
| KV-cache quantization (int8 / 4-bit, TurboQuant-style mixed precision) | Store keys/values in fewer bits; e.g. higher precision in early layers, 4-bit in late layers | Best quick win. Current f32 cache ≈ 460 MB at 2K context; int8 → ~4× smaller and faster attention on long chats | Low–medium |
| Lower-bit weights: K-quants (Q4_K_M, Q5_K_M, Q6_K), Q4_0 | Standard GGUF variants | Needed for 4B/9B in-browser; one WAT kernel per format | Medium per format |
| IQ quants (IQ2/IQ3, importance-matrix) | 2–3-bit GGUF variants | Big size win; lookup-table dequant is awkward in Wasm SIMD | High |
| Ternary weights (BitNet b1.58) | Weights in {-1, 0, +1}, ~1.6 bits | Largest speedup; needs natively-trained models, few strong ones | Medium kernel, model-limited |
| Speculative decoding | Small model drafts tokens, large model verifies in a batch | 0.6B drafting for Qwen3/3.5 4B–9B → ~2–3× decode | Medium |
| Pruning / distillation | Remove or retrain weights | Requires training; out of scope | — |

## Models

- **Qwen3-1.7B Q8_0** (~1.8 GB, downloaded) — second model once the engine reads dims from GGUF metadata.
- **Qwen3.5 small series (0.8B / 2B / 4B / 9B)** — native image+text, tool calling, Apache 2.0. Reported BFCL-V4: 25.3 / 43.6 / 50.3 / 66.1. Needs Gated DeltaNet hybrid layers + vision encoder (mmproj) kernels. Order: 0.8B text → vision → 2B → 4B → 9B. Planned as M5 after good M3 numbers.
- Alternatives: Gemma 4 E4B, Ministral 3 8B (vision); Phi-4-mini (text reasoning).

## Quantization comparison harness

Run the same model across variants (Q8_0 vs Q6_K vs Q5_K_M vs Q4_K_M …) and report one table: model, quant, file size, peak memory, prefill/decode tok/s, perplexity on fixed text, small task/tool-call eval.

## Reliability features

- **Schema-constrained decoding** — mask logits so output must match a tool's JSON schema. Makes small-model tool calls far more reliable.

## Embedding in the custom Rust + Chromium browser

- **One shared engine:** load llm.wasm once in a privileged hidden page/background context; tabs talk to it via messaging → one model copy in memory; COOP/COEP controlled by the host.
- **Host-side option:** run the same `.wasm` in the Rust process via wasmtime (relaxed SIMD + threads; custom `MemoryCreator` to mmap the GGUF like Ollama, no renderer memory caps). Caveat: in a native host, llama.cpp/candle will be faster; Wasm's value there is sandboxing + one portable artifact.
- **Browser powers:** DOM/accessibility tree access across tabs, summarize, form fill, tab agent, a `window.ai`-style API (cf. Chrome's built-in Gemini Nano Prompt API).
- **Model sizing:** 0.6B is fine for short summaries, titles, tagging, classification (misses nuance, may hallucinate on long/dense text); 1.7B / Qwen3.5-2B noticeably better; real page automation needs 4B–9B.

## G-buffer-aware page understanding (browser renders pages on GPU with a per-pixel element-ID G-buffer)

1. **Exact grounding (Set-of-Marks):** overlay numbered marks on interactive elements known from the G-buffer; the model answers "click #7"; map back to the exact element — no coordinate guessing.
2. **Often skip vision:** serialize the G-buffer into compact text layout (role, bbox, text, z-order, visibility) for a cheap text-only model; use the vision encoder only for canvas/charts/images, and only on cropped regions → fewer image tokens, faster.
3. **Prompt-injection defense:** true visibility/occlusion is known, so drop hidden, off-screen or covered text before it reaches the model.
4. **Zero-copy vision:** run the vision encoder on the same GPU as the renderer and read the framebuffer directly, no CPU readback.

## Platform

- Apple Silicon (M4): WebGPU backend likely fastest (unified memory); test Chrome, Safari, Firefox via the pack script.
- Multi-memory split for models > 4 GB at Q8.
