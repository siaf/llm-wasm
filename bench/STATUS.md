# M3 benchmark status (resume notes)

Last updated: 2026-12-07 (after the WSL2 reboot).

## Done (committed)
- Harness: `scripts/compare.mjs` (`bench:compare`), `scripts/lifecycle.mjs` (`bench:lifecycle`), engine
  adapters in `scripts/lib/engines/` (llm.wasm + wllama in Chromium, llama.cpp native Windows, llama.cpp
  native in WSL2 = VM-overhead reference, llm.asm in WSL2), `scripts/lib/procmon.mjs` (process memory).
- llm.asm: commit 4329d9d built in WSL2 (`make inference test-math FAST_Q8=1`; test_math + test_model_check
  pass). `scripts/gguf-to-asmbin.py` converts our GGUF to .asmbin v2 bit for bit (643,469,504 B = the
  upstream exporter's size; tokenizer blob identical to the one built from HF tokenizer.json; 0 int8 -128
  values). llm.asm's tokenizer gives the same ids as ours for both bench prompts. Model lives in
  /root/models (from /mnt/c the first-touch page faults cost ~3 s per process).
- **Full comparison run** (5 interleaved runs, 5 engines, threads 1/4/8/auto): `results/compare-2026-12-07.json|md`.
  All engines produce identical greedy text for the 64 compared tokens.
- Regime benchmarks `scripts/regimes.mjs` (`bench:regimes`): in-cache kernels, prefill sweep, decode at
  depth, batched decode (written, being validated).
- Benchmark kit for other machines: `web/bench-kit.html` (+ `/api/machine`, `POST /api/bench-results` in
  `scripts/serve.mjs`), `scripts/native-bench.mjs` (downloads prebuilt llama.cpp b13041 for the platform),
  `scripts/kit-report.mjs` (merges machines), `npm run pack:bench` (written, being validated).

## M3 complete (2026-12-07)
- Full runs committed: `results/compare-2026-12-07.*` (5 runs), `results/lifecycle-2026-12-07.*` (3 runs),
  `results/regimes-2026-12-07.*` + `results/regimes-llmasm-ctx32k-2026-12-07.*` (3 runs), `results/size-2026-12-07.json`.
- Report: `docs/benchmark-report-v1.md` + `docs/img/*.svg` (`npm run report:charts`). README sections updated.
- Benchmark kit validated end to end on this machine (pack:bench → bench-kit page → native-bench → kit-report).
- Open: run the kit on the Intel + RTX 4090 laptop and the M4 Mac → report v2 (multi-machine).
## Roadmap after M3 (user-approved)
1. ~~Finish M3.5 tools/MCP~~ — done (b815660, 89c5607): real-model e2e in `npm test`, 24-prompt eval
   (constrained decoding → 100% valid JSON; 1.7B + tool system prompt 92% selection / 90% args), MCP e2e + browser check.
2. ~~4-bit weights~~ — done (a1ee62f … bcec86a): Q4_K / Q6_K / Q4_0 / Q4_1 WAT kernels (no sign trick:
   unsigned codes), per-tensor dispatch with segment records, per-model wasm modules (`llm-qwen3-<set>`,
   brotli served), UI support + catalog, `npm run bench:quant` (speed, memory, PPL validated against
   llama-perplexity, tool eval). Decode vs Q8_0: 0.6B Q4_K_M 1.35×, 1.7B Q4_K_M 1.54× (bytes: 1.6×);
   0.93× native llama.cpp decode, 0.53× prefill. Results: `results/quant-2026-12-07.md`,
   `results/compare-2026-12-07-q4km.md`; README "4-bit weights".
3. ~~WebGPU backend~~ — done (b7927d3 … see `git log`): whole forward pass in WGSL (`src/js/webgpu.js`,
   `src/js/webgpu-kernels.js`, dynamic import), all quant files, f16 KV cache, speculative on-device
   greedy, load-time autotune (matvec shape; f32 / f16 / int8 `dot4I8Packed` prefill tiles), backend
   `auto | wasm | webgpu` + UI setting, tests in the installed Chrome, compare engines `llmwasm-webgpu`
   + `llamacpp-vulkan`, bench kit engine. Results (RDNA3 iGPU): `results/compare-2026-12-07-webgpu.md`,
   README "WebGPU backend". Open: run the kit on the RTX 4090 laptop and the M4 Mac (Chrome + Safari;
   Windows: force the NVIDIA GPU for Chrome) → per-vendor numbers / tuning.
4. **M5 Qwen3.5**: 0.8B text → vision → 2B → 4B Q4 (design new kernels so both backends carry
   them: a WAT kernel + a WGSL `deq16`/`dot16`/int8-code function per new weight kind).
   - ~~0.8B text~~ — done (bd473ca, b2e9a90, c9b5fbe + bench/docs commit): arch `qwen35` (Gated DeltaNet
     + gated attention, partial RoPE) on wasm (`;;#if qwen35`, modules `llm-qwen35-q8|q4km5`) and WebGPU,
     Q5_K kind, `qwen35` pre-tokenizer + chat template, recurrent-state checkpoints for multi-turn reuse,
     catalog entries. Greedy 32/32 vs llama.cpp (Q8_0), PPL within 0.1 % / 0.5 %. Results:
     `results/compare-2026-12-07-qwen35.md`, `results/regimes-2026-12-07-qwen35.json`, README "Qwen3.5 (M5)".
   - ~~vision~~ — done (7792adf wasm, 79393b0 WebGPU, bedfd97 UI + docs commit): mmproj (qwen3vl_merger)
     ViT encoder as a lazily loaded module (`vision.wat` linked into the worker pool, 4.5 KB; WGSL encoder),
     Q8_0 projector weights, Pillow-exact preprocessing, image tokens at `<|image_pad|>`, per-KV-slot M-RoPE
     rows, images in the prefix cache / checkpoints; composer attach / paste / drop, model ↔ mmproj pairing.
     Oracle: libmtmd b13041 (`scripts/oracle/`, `test/fixtures/vision-oracle.json`): identical image tokens
     and prompt ids, embeddings mean cosine ≥ 0.994 (wasm) / 0.999 (WebGPU), greedy "MEN WALK ON MOON" as
     llama.cpp. 768×768 image (576 tokens): encode 766 ms WebGPU / 1.6 s wasm (llama.cpp Vulkan 380 ms, CPU
     1.7 s); `results/compare-vision.md`, README "Qwen3.5 vision". Review fixes: merged `attn_qkv_gate` /
     `ssm_beta_alpha` tensors + MTP block (e2ebb9d), checkpoints inside one prefill + counted in the memory
     plan (1b3aec3).
   - **Next**: vision on 2B / 4B (projectors untested), MTP heads (speculative decoding), M6.
   - ~~Qwen3.5 XML tool calls + 2B / 4B~~ — done (a40d2af, ab24e28, bfc4fd7, 64ae40d + docs commit): Qwen3.5
     tools template (8 HF oracle cases, text + ids), XML call parser (schema-typed values), XML-call grammar
     for constrained decoding (0.5–0.75 ms per constrained token on the 248k vocab), agent format by arch,
     checkpoint pinning so follow-up turns / new conversations resume after tool runs, UI cards + Continue
     with the model template. Eval (24 prompts, sys prompt, thinking off): 0.8B Q8_0 96% / 95%, 2B 96% / 100%,
     4B 100% / 100% vs Qwen3-1.7B Q4_K_M 92% / 90%. 2B / 4B Q4_K_M load unchanged (4B: 2.9 GiB wasm memory at
     ctx 2048), greedy = llama.cpp, PPL −0.2% / −0.9% vs llama-perplexity; decode wasm 29 / 15 tok/s, WebGPU
     42 / 20 tok/s. Results: `results/tool-eval-*`, `results/quant-2026-12-07-qwen35-2b4b.md`,
     `results/compare-2026-12-07-qwen35-2b4b.md`; README "Qwen3.5 XML tool calls", "Qwen3.5-2B and 4B".
   - ~~Arithmetic / dates / run_js (user requests)~~ — done (654e053, a07e269 + docs commit): `date_math` built-in
     (days between / add / weekday; DST- and leap-safe; results carry today's date), richer `current_time`, tool
     prompt v2 (no mental arithmetic, chain tools, get today's date first), `run_js` sandbox (browser: sandboxed
     opaque-origin iframe + CSP + worker; Node: worker_threads + vm; off by default, "Ask before running code"),
     11 final-answer arithmetic prompts in the eval with a pinned clock. "Days until New Year" now 25 on all 4
     models; arithmetic accuracy before → after: 0.8B 36 → 82%, 2B 55 → 100%, 4B 82 → 91% (100% with run_js),
     Qwen3-1.7B 27 → 64%. README "Arithmetic and dates", "run_js (sandboxed JavaScript)". Open: a security
     review of run_js; memory caps for run_js in browsers without process-isolated sandboxed iframes.
5. ~~wasm multi-memory only for models > 4 GB~~ — done (3176aa1, 8450c19, 07d86aa + bench/docs commit): weight segments
   packed over extra 32-bit memories (memory 0 keeps embedding, norms, records, KV, state, scratch);
   `dist/wmem*.wasm` (45 KB, derived from llm.wat by `scripts/lib/wmem.mjs`: kernels + repack with the weight
   accesses in their own memory) instantiated per weight memory on every thread, its kernel table appended to llm's
   (record kind + 6·mem), forward pass unchanged; `createEngine({ memories: 'auto' | n })`; picker "Tight fit" /
   "Needs multi-memory". Logits bit-identical with weights forced into 2–3 memories (every kind, Qwen3 +
   Qwen3.5, -st, thread counts); Qwen3.5-4B Q8_0 (2 memories): " Paris", PPL +0.13% vs llama-perplexity;
   decode 10.3 tok/s at 4 threads (46 GB/s, 1.03–1.12× llama.cpp CPU); single-memory speed unchanged; weights in
   3 memories: same decode, prefill −1–3%; 4B Q8_0 also runs on WebGPU unchanged (15.2 tok/s). Results:
   `results/compare-2026-12-07-multimemory-summary.md` (+ `-q8-final`, `-q8`, `quant-…-4b-q8-multimemory`);
   README "Multi-memory (models > 4 GiB)". **Next: M6.**
6. M6 large MoE models: primarily unsloth/Qwen4-35B-A3B-GGUF (arch qwen4exp: MoE ~3.8B active, Gated
   DeltaNet + Qwen Sparse Attention, n-gram embeddings, MTP) plus a few strong unsloth picks. Needs MoE
   routing/expert kernels, the K-quant/IQ formats of unsloth UD files, > 4 GB memory (multi-memory / WebGPU /
   wasmtime host) and possibly expert streaming. Design steps 2–5 (quant dispatch, DeltaNet kernels,
   multi-memory, per-model wasm variants) so they carry forward. Ask before any download > 5 GB.
   Step 2 carried forward: quant kinds + segment records + build-time `;;#if` composition per quant set
   (add an arch dimension to `buildFileName` / `QUANT_SETS` for new architectures).
