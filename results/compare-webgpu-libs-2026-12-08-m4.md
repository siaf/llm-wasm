### Browser WebGPU engines on the M4 Max — 2026-12-08

Apple M4 Max, 128 GB, Darwin 27.2.0; adapter apple metal-3, installed Chrome. llmwasm: llm.wasm 649b49e (WebGPU backend); webllm: @mlc-ai/web-llm 0.2.89; transformersjs: @huggingface/transformers 4.3.2.

**Not matched-weight comparisons.** Each engine runs its own prebuilt variant of the same model: llm.wasm GGUF (Q4_K_M, Q8_0); WebLLM MLC q4f16_1 (4-bit groups, f16 activations) and q0f16 (unquantized f16); transformers.js ONNX q4f16 (MatMulNBits 4-bit, f16 activations). Weight formats, quantization and activation precision differ, so this compares engines on the closest available build, not identical math.

Method: `node scripts/compare-webgpu-libs.mjs --label m4 --rounds 2 --gens 3` (main at `649b49e`). Per round a fresh page: load, a 16-token warm-up, 3 measured generations of 128 greedy tokens after the 128-token raw prompt (EOS ignored); rounds interleave the engines (round 2 in reverse order). Prefill / decode are the engines' own figures (llm.wasm, WebLLM) or from token arrival times (transformers.js, which reports none); the token-arrival decode rate is the same method for all. Median (min–max) over all measured generations. Load s = the first round's includes downloads / compilation not cached; round 2 is warm.

Machine load: the 1-min load average at each run's start was 2.5–5.0. Qwen3.5-4B's original second round ran under foreign load (a rustc build and another project's node jobs, load 7.0–8.8; llm.wasm decode fell 90 → 62, WebLLM 46 → 35); it was discarded and rerun on 2026-12-09 on a quiet machine (load 3.3–4.3, main `953d955`, no engine changes in between) as round 2.

| model | engine | weights | prompt tokens | prefill tok/s | decode tok/s | decode tok/s (token arrival) | rounds | load s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | llmwasm | Qwen3-0.6B-Q4_K_M.gguf | 128 | 4749 (4706–4779) | 329.8 (327.2–331.1) | 329.6 (327.0–330.8) | 2 | 0.7 (0.2–1.2) |
| Qwen3-0.6B | llmwasm | Qwen3-0.6B-Q8_0.gguf | 128 | 5132 (4891–5244) | 349.7 (331.9–362.1) | 349.2 (331.3–361.8) | 2 | 0.7 (0.3–1.2) |
| Qwen3-0.6B | webllm | Qwen3-0.6B-q4f16_1-MLC | 128 | 4496 (3604–4747) | 125.7 (117.6–133.0) | 124.6 (116.0–131.8) | 2 | 4.5 (0.6–8.5) |
| Qwen3-0.6B | webllm | Qwen3-0.6B-q0f16-MLC | 128 | 4361 (4333–4468) | 112.0 (110.9–116.2) | 111.3 (109.9–115.5) | 2 | 13.2 (0.9–25.6) |
| Qwen3-0.6B | transformersjs | Qwen3-0.6B-ONNX:q4f16 | 128 | 2321 (2254–2379) | 169.6 (161.1–179.8) | 169.6 (161.1–179.8) | 2 | 7.0 (0.9–13.1) |
| Qwen3-1.7B | llmwasm | Qwen3-1.7B-Q4_K_M.gguf | 128 | 2086 (2023–2104) | 181.2 (179.0–182.8) | 181.2 (178.8–182.7) | 2 | 1.2 (0.3–2.1) |
| Qwen3-1.7B | webllm | Qwen3-1.7B-q4f16_1-MLC | 128 | 2392 (2383–2429) | 105.5 (104.4–106.8) | 105.0 (103.6–106.1) | 2 | 11.0 (0.8–21.3) |
| Qwen3-1.7B | transformersjs | Qwen3-1.7B-ONNX:q4f16 | – | **fails to load**: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc | | | 2 attempts | |
| Qwen3.5-0.8B | llmwasm | Qwen3.5-0.8B-Q4_K_M.gguf | 128 | 4039 (3996–4073) | 308.8 (304.7–314.7) | 308.6 (304.4–314.4) | 2 | 0.9 (0.5–1.4) |
| Qwen3.5-0.8B | llmwasm | Qwen3.5-0.8B-Q8_0.gguf | 128 | 4448 (4375–4505) | 346.5 (341.1–351.0) | 346.2 (340.7–350.6) | 2 | 1.2 (0.5–1.8) |
| Qwen3.5-0.8B | webllm | Qwen3.5-0.8B-q4f16_1-MLC | 128 | 1366 (1272–1373) | 90.1 (78.2–92.4) | 89.5 (77.6–91.8) | 2 | 5.4 (0.7–10.1) |
| Qwen3.5-0.8B | webllm | Qwen3.5-0.8B-q0f16-MLC | 128 | 1326 (1244–1340) | 79.5 (77.4–80.8) | 79.0 (77.0–80.3) | 2 | 17.2 (1.2–33.3) |
| Qwen3.5-0.8B | transformersjs | Qwen3.5-0.8B-ONNX:q4f16 | 128 | 51 (46–52) | 61.6 (60.8–62.8) | 61.6 (60.8–62.8) | 2 | 6.8 (1.0–12.6) |
| Qwen3.5-4B | llmwasm | Qwen3.5-4B-Q4_K_M.gguf | 128 | 863 (838–870) | 85.5 (80.3–90.6) | 85.5 (80.2–90.5) | 2 | 5.2 (4.8–5.5) |
| Qwen3.5-4B | webllm | Qwen3.5-4B-q4f16_1-MLC | 128 | 590 (571–592) | 45.5 (44.4–46.4) | 45.2 (44.1–46.2) | 2 | 51.1 (47.5–54.7) |
| Qwen3.5-4B | transformersjs | Qwen3.5-4B-ONNX:q4f16 | 128 | 29 (26–30) | 42.0 (38.9–43.4) | 42.0 (38.9–43.4) | 2 | 59.4 (57.3–61.4) |

**Findings** (medians; 4-bit pairs = GGUF Q4_K_M vs MLC q4f16_1 vs ONNX q4f16)

- Decode: llm.wasm is 1.7–3.4× WebLLM and 1.9–5.0× transformers.js on the 4-bit pairs (Qwen3-0.6B 330 vs 126 / 170; Qwen3-1.7B 181 vs 106; Qwen3.5-0.8B 309 vs 90 / 62; Qwen3.5-4B 86 vs 46 / 42 tok/s). At 8 / 16 bits: Qwen3-0.6B Q8_0 350 vs q0f16 112; Qwen3.5-0.8B Q8_0 347 vs q0f16 80.
- Prefill: on Qwen3 about even (0.6B 4749 vs WebLLM 4496; 1.7B 2086 vs WebLLM 2392, WebLLM ahead by 15 %); on Qwen3.5 (Gated DeltaNet hybrid) llm.wasm is 1.5–3.0× WebLLM (0.8B 4039 vs 1366; 4B 863 vs 590), and transformers.js manages 29–51 tok/s.
- transformers.js cannot load `onnx-community/Qwen3-1.7B-ONNX` q4f16 in Chrome here: ONNX Runtime Web fails to create the session (`std::bad_alloc`; the export is a single 1.4 GB `.onnx` file). Both attempts failed the same way.
- Load time: llm.wasm 1.2–4.8 s on the first round; WebLLM 8.5–55 s and transformers.js 13–61 s (shader / session compilation; the models were already in the browser cache), 0.6–2 s warm.
