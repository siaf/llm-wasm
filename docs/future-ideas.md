# llm.wasm — ideas to revisit later

Parked ideas, not scheduled. Current priority: Qwen3-0.6B Q8_0 chat working → apples-to-apples comparison (wllama, native llama.cpp, llm.asm via WSL2).

## Compression techniques

Decode is memory-bandwidth bound, so fewer bytes per token ≈ proportionally faster.

| Technique | What it is | Fit for llm.wasm | Effort |
|---|---|---|---|
| KV-cache quantization (int8 / 4-bit, TurboQuant-style mixed precision) | Store keys/values in fewer bits; e.g. higher precision in early layers, 4-bit in late layers | Best quick win. Current f32 cache ≈ 460 MB at 2K context; int8 → ~4× smaller and faster attention on long chats | Low–medium |
| Lower-bit weights: K-quants (Q4_K_M, Q5_K_M, Q6_K), Q4_0 | Standard GGUF variants | **Done for Q4_K_M / Q4_0 / Q6_K (step 2), Q5_K (M5), IQ4_XS (M6), Q3_K / Q2_K / IQ4_NL (docs/technical-notes.md "Low-bit weights")**: every K-quant and IQ4 file runs on both backends | Medium per format |
| ~~Per-256 activation scales for K-quants (llama.cpp's Q8_K)~~ | **Done** (2026-12-08): K-format activations, integer superblock accumulation in the K-quant kernels — prefill +7–20 %, 0.66–0.80× llama.cpp; see technical-notes "K-quant prefill" | | |
| IQ1 / IQ2 / IQ3 codebook quants (IQ1_S/M, IQ2_XXS/XS/S/M, IQ3_XXS/S; importance-matrix) | 1.5–3.4-bit GGUF variants: each group of 8 (IQ2/IQ3: 4) weights is an index into a fixed codebook grid (IQ2_XXS 256 entries × 8 values, IQ2_XS 512, IQ2_S 1024, IQ3_XXS 256 × 4, IQ3_S 512 × 4, IQ1 2048 × 8) plus sign bits / a per-group delta | **Parked (out of scope for the low-bit step).** unsloth's UD-Q2_K_XL / UD-Q3_K_XL (and UD-IQ*) files use them for some tensors (attn_q / attn_k / ffn_gate / ffn_up of a few layers), so those files are still rejected by the header check with the reason; UD-Q4_K_XL (K-quants + IQ4_XS) runs. Effort: the dequant is a table lookup per 8 (or 4) weights. Wasm SIMD has no gather: `i8x16.swizzle` is a 16-entry byte lookup, enough for IQ4's 16 levels but not for 256–2048-entry grids of 8-byte vectors, so a kernel would load each grid row with a scalar `i64.load` (codebook in linear memory, 2–16 KB, cache-resident) and `i64x2.replace_lane` it into a vector, or build multi-stage swizzle lookups (split the index, select between 16-entry sub-tables) — either way several scalar ops per 8 weights, i.e. a decode kernel that is compute-bound well below the DRAM ceiling (estimate ~0.5–0.7× the Q2_K kernel's weights/s per thread; prefill amortizes the lookup over 4 tokens). Signs (IQ2/IQ3: 7 sign bits + parity per 8 values, via ksigns) would apply as the sign trick on the activations. WebGPU is easier: the grids are `array<u32>` constants / a storage buffer indexed per thread (no gather problem), ~1 deq16 per kind. Validation as for Q2_K / Q3_K (gguf-py oracle, llama-perplexity) | High (wasm), medium (WebGPU) |
| Ternary weights (BitNet b1.58) | Weights in {-1, 0, +1}, ~1.6 bits | Largest speedup; needs natively-trained models, few strong ones | Medium kernel, model-limited |
| Speculative decoding | Small model drafts tokens, large model verifies in a batch | 0.6B drafting for Qwen3/3.5 4B–9B → ~2–3× decode | Medium |
| Pruning / distillation | Remove or retrain weights | Requires training; out of scope | — |

## Models

- **Qwen3-1.7B Q8_0** (~1.8 GB, downloaded) — second model once the engine reads dims from GGUF metadata.
- **Qwen3.5 small series (0.8B / 2B / 4B / 9B)** — native image+text, tool calling, Apache 2.0. Reported BFCL-V4: 25.3 / 43.6 / 50.3 / 66.1. Needs Gated DeltaNet hybrid layers + vision encoder (mmproj) kernels. Order: 0.8B text → vision → 2B → 4B → 9B. Planned as M5 after good M3 numbers.
- Alternatives: see the ranking below.
- **Qwen4 (watch list):** first open-weight Qwen4 (Dec 4 2026) is a ~56B-total MoE (~3.8B active, 1M ctx, multimodal, built-in MTP drafter) — too big for browser memory even at 4-bit (~30 GB). Qwen3.6/3.8 open releases are 27B+ or large MoE. Revisit when small Qwen4 dense sizes ship; ideas to borrow now: MTP drafter for speculative decoding, MoE expert streaming from disk in the Rust host.
- **M6 (user-approved, after the current plan): large MoE models via unsloth quants** — target `unsloth/Qwen4-35B-A3B-GGUF` (arch `qwen4exp`, UD dynamic quants ~20–30 GB), plus a few other strong unsloth picks.
  - Why it's attractive: only ~3.8B params active per token → per-token weight reads ≈ 2 GB at 4-bit → bandwidth-wise similar to a 4B dense model, if all experts are resident.
  - Memory: 20–30 GB won't fit wasm32 (4 GB per memory). Options: many 32-bit memories (multi-memory, ~8 × 4 GB), Memory64 (browser caps ~16 GB — too small), WebGPU buffers (M4 128 GB unified memory = best fit; 4090 laptop 16 GB VRAM = partial offload), or the Rust host via wasmtime + mmap (no browser caps).
  - Expert offload: keep hot experts in memory, stream cold ones from OPFS/disk; measure hit rate.
  - Kernels needed: MoE router + top-k expert matvecs, Gated DeltaNet + Qwen Sparse Attention (builds on M5 Qwen3.5 work), n-gram embedding tables, K-quants/IQ quants used by unsloth UD files, MTP drafter for speculative decoding.
  - Test machines: this box (64 GB DDR5, 55.6 GiB visible to Windows; CPU), M4 128 GB (WebGPU/unified), Intel + 4090 laptop.

## Small-model ranking (vendor-reported scores, Oct 2026)

Vendors use different harnesses — compare within a family more than across. Sources: [vdf.ai](https://vdf.ai/blog/best-small-language-models/), [awesomeagents](https://awesomeagents.ai/leaderboards/small-language-model-leaderboard/).
Note: Gemini Nano is not open-weights (Chrome built-in API only) — can't be loaded in our engine. Gemma is its open sibling.

### Under 2B (phone/CPU)
| Rank | Model | License | Best for |
|---|---|---|---|
| 1 | Qwen3.5-0.8B | Apache 2.0 | Image+text at tiny size; tool calling weak (BFCL 25) |
| 2 | Gemma 3 1B | Gemma terms | Math (GSM8K 63), short Q&A; text only |
| 3 | Llama 3.2 1B / LFM2.5-1.2B | Llama / LFM Open | Summaries, extraction; LFM cheap long context |
| 4 | Qwen3-0.6B (current) | Apache 2.0 | Classification, short summaries |

### 2–4B (laptop — sweet spot)
| Rank | Model | License | Best for |
|---|---|---|---|
| 1 | Qwen3.5-4B | Apache 2.0 | All-rounder: MMLU-Pro 79, TAU2 ~80, vision, 262K ctx |
| 2 | Phi-4-mini 3.8B | MIT | Reasoning/math: ARC-C 84, GSM8K 89; text only |
| 3 | Gemma 3 4B / Gemma 4 E4B | Gemma terms / Apache 2.0 | Coding (HumanEval 71); E4B adds audio+image in ~3 GB |
| 4 | Granite 4.2 3B | Apache 2.0 | Tool calling (BFCL 52), text only |
| 5 | Qwen3.5-2B | Apache 2.0 | Cheap multimodal, decent tools (TAU2 49) |
| 6 | Llama 3.2 3B, SmolLM3-3B | Llama / Apache 2.0 | Simple chat; SmolLM3 fully open data |

### 7–9B (needs multi-memory or WebGPU)
| Rank | Model | License | Best for |
|---|---|---|---|
| 1 | Qwen3.5-9B | Apache 2.0 | Best overall: MMLU-Pro 82.5, GPQA 81.7, BFCL 66 |
| 2 | Ministral 3 8B | Apache 2.0 | Images + function calling |
| 3 | Granite 4.2 8B | Apache 2.0 | Text-only agents |

### Engine effort per architecture
- Llama-style dense (Llama 3.2, SmolLM3, Granite dense, Phi-4-mini): nearly free once Qwen3 works.
- Gemma 3/4: medium (sliding-window attention, softcapping, per-layer embeddings in E-models).
- Qwen3.5 / LFM2.5: medium–high (Gated DeltaNet / conv hybrid layers + vision encoder).

### Pick for the custom browser
Qwen3.5-4B as the main model (vision + tools); Phi-4-mini for text reasoning; Gemma 4 E4B if audio matters; Qwen3.5-0.8B for always-on micro tasks.

## Features each tier could enable in the browser

| Tier / model | Features |
|---|---|
| **Tiny, always-on** (Qwen3-0.6B, Qwen3.5-0.8B, Gemma 3 270M/1B) | Tab titles/grouping, page classification, smart omnibox suggestions, form-field type detection, scam/phishing hints, clickbait flags, 2–3 sentence page gists, cookie-banner/overlay detection from G-buffer layout text, history-search query rewriting |
| **Small** (Qwen3.5-2B, Llama 3.2 3B, Granite 4.2 3B) | Reliable summaries, reader-mode cleanup, structured extraction (prices/dates/contacts → JSON), single-step tool calls (open tab, bookmark, search), rewrite/polish drafts, semantic history & bookmark search |
| **Mid** (Qwen3.5-4B, Phi-4-mini, Gemma 4 E4B) | Page Q&A and multi-tab comparison, screenshot/chart/image understanding, G-buffer Set-of-Marks clicking for simple multi-step tasks (fill form, add to cart), accessibility (describe images/layouts), MCP with a few tools, explain/fix code on dev pages, voice notes (E4B) |
| **Large-small** (Qwen3.5-9B, Ministral 3 8B) | Real browser agent across sites, multi-tab research reports, long-document reasoning (262K ctx), richer MCP workflows; needs multi-memory or WebGPU |
| **Combos** | Speculative decoding (0.8B drafts for 4B/9B); router — tiny model triages, bigger only when needed; constrained decoding on every tool call |

## Router + on-demand models: footprint & load-time estimates (to be measured)

Approach: user can pick a model manually; default = tiny always-on router that triages and hands off to a bigger model on demand.

| Model | File Q8_0 | File Q4_K_M | RAM (Q4 + 4K ctx) | Est. load from local storage |
|---|---|---|---|---|
| Qwen3-0.6B | 0.64 GB (measured) | ~0.4 GB | ~0.6 GB | ~0.3–0.6 s |
| Qwen3.5-0.8B (router) | ~0.95 GB | ~0.55 GB | ~0.6 GB | ~0.4–0.8 s |
| Qwen3.5-2B | ~2.4 GB | ~1.4 GB | ~1.5 GB | ~1–1.5 s |
| Qwen3.5-4B | ~5.0 GB | ~2.9 GB | ~3.1 GB | ~2–3 s |
| Phi-4-mini | ~4.1 GB | ~2.3 GB | ~2.8 GB | ~1.5–2.5 s |
| Qwen3.5-9B | ~10.3 GB | ~5.9 GB | ~6.2 GB | ~4–6 s |

Assumes ~1–2 GB/s storage→memory + repack. First download ≈ 80 s/GB at 100 Mbps. Qwen3.5 hybrid layers keep the KV cache small; dense models (Phi, Llama) need much more for long context.

- Bundle example: router 0.8B + 4B (Q4) ≈ 3.5 GB disk; + 9B ≈ 9.4 GB. Shipped with the browser in an app data dir → zero per-site OPFS duplication.
- Policy: router always resident (~0.6 GB); preload the predicted model while the user types; keep the mid model warm while memory allows; large models strictly on demand.
- Rust host: mmap GGUF → near-instant reloads from the OS page cache; unloading just drops pages.
- Measure for each model and quant: file size, OPFS bytes, cold load, warm load, repack vs read, compile/instantiate, worker spin-up, time to first token, peak/steady memory (weights/KV/scratch), unload→reload.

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
- **GPU n-gram table for Q8_0 / Q6_K Qwen4 files** (parked by the leader on 2026-12-08: the recommended Qwen4 is
  UD-Q4_K_M, and Q8_0 users on 128 GB machines are a niche). Today `gpu.pleTable` (`src/js/webgpu-ple.js`, `pleGather`)
  keeps only IQ4_NL tables on the GPU; the Q8_0 table shared by the UD-Q6_K, Q8_0 and UD-Q8_K_XL files (21.8 GB) is
  read on the CPU per token. A Q8_0 dequant in `pleGather` plus the same auto footprint check would put Q8_0 at
  about 59 GB of GPU memory. Expected gain: like UD-Q4_K_M's table (+21 % decode on the M4,
  `results/kit-2026-12-08-m4-ple-table.md`). Q8_0 on WebGPU already decodes at 68 tok/s with the CPU path
  (`results/quant-2026-12-08-m4-qwen4-largest.md`).
