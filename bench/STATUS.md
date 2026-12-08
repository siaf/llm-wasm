# M3 benchmark status (resume notes)

> Three machines work on `main` at the same time under a leader: roles, lanes, backlog and protocol in [COORDINATION.md](COORDINATION.md).

Last updated: 2026-12-08 (CPU prefill: K-quant kernels, batched Qwen4 MoE prefill; Qwen4 QSA sparse attention; M4 follow-ups: Safari fit state, Firefox readbacks + quota, m4-gpu profile).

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
- Report: `docs/benchmark-report-v1.md` + `docs/img/*.svg` (`npm run report:charts`). docs/technical-notes.md updated.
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
   `results/compare-2026-12-07-q4km.md`; docs/technical-notes.md "4-bit weights".
3. ~~WebGPU backend~~ — done (b7927d3 … see `git log`): whole forward pass in WGSL (`src/js/webgpu.js`,
   `src/js/webgpu-kernels.js`, dynamic import), all quant files, f16 KV cache, speculative on-device
   greedy, load-time autotune (matvec shape; f32 / f16 / int8 `dot4I8Packed` prefill tiles), backend
   `auto | wasm | webgpu` + UI setting, tests in the installed Chrome, compare engines `llmwasm-webgpu`
   + `llamacpp-vulkan`, bench kit engine. Results (RDNA3 iGPU): `results/compare-2026-12-07-webgpu.md`,
   docs/technical-notes.md "WebGPU backend". Open: run the kit on the RTX 4090 laptop and the M4 Mac (Chrome + Safari;
   Windows: force the NVIDIA GPU for Chrome) → per-vendor numbers / tuning.
4. **M5 Qwen3.5**: 0.8B text → vision → 2B → 4B Q4 (design new kernels so both backends carry
   them: a WAT kernel + a WGSL `deq16`/`dot16`/int8-code function per new weight kind).
   - ~~0.8B text~~ — done (bd473ca, b2e9a90, c9b5fbe + bench/docs commit): arch `qwen35` (Gated DeltaNet
     + gated attention, partial RoPE) on wasm (`;;#if qwen35`, modules `llm-qwen35-q8|q4km5`) and WebGPU,
     Q5_K kind, `qwen35` pre-tokenizer + chat template, recurrent-state checkpoints for multi-turn reuse,
     catalog entries. Greedy 32/32 vs llama.cpp (Q8_0), PPL within 0.1 % / 0.5 %. Results:
     `results/compare-2026-12-07-qwen35.md`, `results/regimes-2026-12-07-qwen35.json`, docs/technical-notes.md "Qwen3.5 (M5)".
   - ~~vision~~ — done (7792adf wasm, 79393b0 WebGPU, bedfd97 UI + docs commit): mmproj (qwen3vl_merger)
     ViT encoder as a lazily loaded module (`vision.wat` linked into the worker pool, 4.5 KB; WGSL encoder),
     Q8_0 projector weights, Pillow-exact preprocessing, image tokens at `<|image_pad|>`, per-KV-slot M-RoPE
     rows, images in the prefix cache / checkpoints; composer attach / paste / drop, model ↔ mmproj pairing.
     Oracle: libmtmd b13041 (`scripts/oracle/`, `test/fixtures/vision-oracle.json`): identical image tokens
     and prompt ids, embeddings mean cosine ≥ 0.994 (wasm) / 0.999 (WebGPU), greedy "MEN WALK ON MOON" as
     llama.cpp. 768×768 image (576 tokens): encode 766 ms WebGPU / 1.6 s wasm (llama.cpp Vulkan 380 ms, CPU
     1.7 s); `results/compare-vision.md`, docs/technical-notes.md "Qwen3.5 vision". Review fixes: merged `attn_qkv_gate` /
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
     `results/compare-2026-12-07-qwen35-2b4b.md`; docs/technical-notes.md "Qwen3.5 XML tool calls", "Qwen3.5-2B and 4B".
   - ~~Arithmetic / dates / run_js (user requests)~~ — done (654e053, a07e269 + docs commit): `date_math` built-in
     (days between / add / weekday; DST- and leap-safe; results carry today's date), richer `current_time`, tool
     prompt v2 (no mental arithmetic, chain tools, get today's date first), `run_js` sandbox (browser: sandboxed
     opaque-origin iframe + CSP + worker; Node: worker_threads + vm; off by default, "Ask before running code"),
     11 final-answer arithmetic prompts in the eval with a pinned clock. "Days until New Year" now 25 on all 4
     models; arithmetic accuracy before → after: 0.8B 36 → 82%, 2B 55 → 100%, 4B 82 → 91% (100% with run_js),
     Qwen3-1.7B 27 → 64%. docs/technical-notes.md "Arithmetic and dates", "run_js (sandboxed JavaScript)". Open: a security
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
   docs/technical-notes.md "Multi-memory (models > 4 GiB)". **Next: M6.**
6. ~~M6 large MoE models: unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M~~ — done (e8580e2, 6463f4a, 4183bcd, b0e8fb6,
   3007f5f, 09b8d6c, 38c2ab7 + docs commit): arch qwen4exp (256-expert MoE top 8 + shared expert, hyper-connections
   4 × 2048, per-layer n-gram embeddings from an IQ4_NL table read row by row, Gated DeltaNet with sigmoid gate,
   QSA = dense at ctx <= 2048, MTP skipped) on **both backends**: f32 JS reference (= llama.cpp greedy), IQ4_XS / IQ4_NL
   (WAT all tiers + WGSL), split GGUF sources (Node siblings, file picker, HTTP Range per part, OPFS per part),
   picker entry + fit states (GPU first; CPU via 6 wasm memories; neither = not supported), Qwen4 chat template +
   XML tool calls, `tool-eval --backend webgpu`. Results (Ryzen AI 7 PRO 350 + 860M): decode 12.1 tok/s WebGPU /
   12.0 wasm (6 memories, 22.1 GiB) vs llama.cpp CPU 11.4 / Vulkan 11.8; prefill WebGPU 112 (expert-major MoE
   prefill; Vulkan 152), wasm 14–16 (token loop; llama.cpp CPU 68); load 24 s GPU / 28–30 s wasm; greedy = llama.cpp
   (24 tokens, code prompt) on both; PPL 1.042–1.047 GPU / 1.049 wasm vs llama-perplexity 1.0439 (memorized text,
   MoE near-ties); tool eval 24/24 + 11/11 arithmetic (Qwen3.5-4B: 24/24, 10/11). wllama / llm.asm N/A.
   `results/compare-2026-12-07-qwen4-summary.md`; docs/technical-notes.md "Qwen4-35B-A3B (M6)". The dev server's /api/models now
   lists subfolders (restart a running `serve.mjs`). **Next (M6 follow-ups)**: QSA indexer (ctx > 2048), batched
   wasm MoE prefill, ~~expert offload for 16 GB GPUs~~ (done, item 8), MTP speculative decoding, Qwen4 vision (mmproj 0.9 GB, ask before download); bench the 4090
   laptop and the M4 Max (128 GB) with the kit.
7. ~~Low-bit weights (user request: more unsloth UD files)~~ — done (2ee86e0 wasm, 1966811 + aff585b WebGPU, 6c7bea9 + 871bc0e picker,
   dd4011a bench, 8caf340 + 4e70922 run_js test robustness, + docs commit): **Q2_K and Q3_K** kinds (WAT relaxed / SIMD128 / scalar, 4-token prefill, repack, embedding, wmem; WGSL
   matvec / f32 · f16 · int8 matmul / embedding / repack; codes kept packed: 2-bit planes + a third-bit plane,
   2.625 / 3.5625 bits per weight in memory; unsigned (Q3_K: +4 biased) codes, no sign trick), **IQ4_NL** on both
   backends, and IQ4_XS / IQ4_NL / Q3_K / Q2_K / UD-Q4_K_XL files of Qwen3 and Qwen3.5 on per-model modules (new sets
   q2k / q3km / iq4 / iq4nl, q3km5 / iq45 / iq4nl5; own size budget). Dequant exact vs gguf-py; PPL within 0.0–0.9 %
   of llama-perplexity (CPU; Q2_K −2.1 %: llama.cpp's per-256 Q8_K activations; ours = llama.cpp Vulkan within
   0.25 %), greedy = llama.cpp Vulkan (24 tokens) on 9 files, WebGPU top-5 logits within 0.008 of the f32 reference.
   Picker: Q3_K / Q2_K / IQ4 names, UD files decided by the header (UD-Q4_K_XL runs; UD-Q2_K_XL / UD-Q3_K_XL have IQ2 /
   IQ3 codebook tensors -> rejected with that reason). IQ1 / IQ2 / IQ3 parked in docs/future-ideas.md. Results:
   `results/quant-2026-12-07-lowbit.md`; docs/technical-notes.md "Low-bit weights". **Next**: codebook quants (WebGPU first),
   per-256 activation scales for K-quant prefill.
8. ~~Expert offload (user request: Qwen4-35B-A3B on GPUs with less memory than its weights, e.g. the 16 GB RTX 4090
   laptop)~~ — done (7284e99 engine, 720dc4a UI, + docs commit): `createEngine({ gpu: { budgetBytes: 'auto' | bytes } })` +
   Settings → GPU memory budget; non-expert weights resident, a per-layer cache of expert slots on the GPU (LFU with
   decay), every expert copied to RAM in GPU layout (WebAssembly-memory slabs, mapped staging ring). Decode = stop and
   resume (indirect dispatches; a check kernel after each router stops the pass on a miss; upload; resume at that
   layer; windowed 4-layer command buffers); prefill = per-layer rounds over the cache slots. Chosen over a per-layer
   readback (Chrome: 2.3–2.9 ms per GPU → CPU round trip even idle, 6–14 ms in the forward; 41 syncs/token = 2.5–2.9
   tok/s) and over CPU cold experts (same round trip per layer; not built; llama.cpp Vulkan `-ncmoe 0/20/40`: tg 12.5 /
   10.9 / 8.9 here). Greedy 128/128 tokens and top-5 logits identical to the all-resident path at 16 / 12 / 8 GiB.
   iGPU (budget simulated): decode 9.7 / 6.9 tok/s at 16 GiB (hit 98.5% / 97.0%), 7.5 / 6.1 at 12 GiB, 3.4 / 4.0 at 8 GiB
   vs 12.7 all resident; 10–100 MB uploaded per token (≤ 6 ms at PCIe 16 GB/s: syncs, not bytes, dominate). Cache
   policy from routing traces (`scripts/expert-trace.mjs` + `offload-sim.mjs`): LRU ≈ LFU >> static hottest experts;
   pre-gating prefetch tried (5–13% of predictions used, off). Picker: "GPU + offload" fit with the RAM need (~21.8 GB),
   Not supported without the RAM; checked in the installed Chrome at 8 GB. Dense models unchanged (Qwen3-0.6B WebGPU
   105.9 → 106.1 tok/s). Results: `results/offload-2026-12-07.md` (+ `-a.json`, `-b.json`), `results/expert-trace-qwen4.json`; docs/technical-notes.md "Expert offload (MoE on smaller GPUs)".
   **Next**: measure on the RTX 4090 laptop (tune `segLayers` / `window`), file-backed cold experts to cut the RAM
   copies, M4 Max (no offload needed).
9. ~~Bench kit rebuild for the RTX 4090 laptop and the M4 (user request, after M6)~~ — done: machine profiles
   (`web/bench-kit-profiles.js`: minimal / 4090 / m4: model files with Hub sizes + sha256, models x engines, GPU
   budget 15 GB on the 4090, No limit on the M4, native backend + `--n-cpu-moe` 16 / 20 / 30), `scripts/get-models.mjs`
   (resumable Range downloads, size + GGUF magic checks, `--dry-run` / `--curl` / `--models-dir`), the kit page runs a
   profile's models in sequence with per-model result files rewritten after every step (resume after a crash; the
   engine that was running is skipped) and records the GPU budget + Qwen4 offload stats, `native-bench.mjs --machine`
   (model set, llama-bench pp128 / tg128 x 3, Qwen4 per `-ncmoe`), `kit-report.mjs` (models x backends x machines +
   this machine's compare / offload results as the reference column, SVG per model), `bench/RUNS.md` (run list),
   `test/kit.e2e.mjs` (unzip -> get-models dry run -> kit server with `--models-dir` -> headless installed Chrome:
   crash/resume + the minimal profile -> native-bench -> kit-report). **Next**: run it on the 4090 laptop. M4 Max done (2026-12-08): `results/kit-2026-12-08-m4-summary.md`, `results/kit-2026-12-08-m4.md` (+ SVGs), raw `results/kit-browser-m4-*.json` / `results/kit-native-m4-*.json`. Qwen4 update after QSA / MTP / image input (main `df05d0c`, MTP on and off): `results/kit-2026-12-08-m4-qwen4-summary.md`. QSA at 2K–16K on the M4: `results/qsa-depth-2026-12-08-m4.json`, summarized in `results/kit-2026-12-08-m4-qwen4-summary.md`. Qwen4 PLE rows as one multi-range request per decode token (`e02977a`; kit WebGPU decode 49.8 → 60.9 tok/s, wasm 39.3 → 50.6): `results/kit-2026-12-08-m4-ple-reads.md`. Opt-in Qwen4 PLE table on the GPU (`0885cb5`, `gpu.pleTable`, kit `pletable=1`: WebGPU decode 60.8 → 73.8 tok/s with MTP off, 56.9 → 65.5 with MTP on): `results/kit-2026-12-08-m4-ple-table.md`. Safari per-tab memory limit on the M4 (probe, `be2292c`): ~16 GB WebContent footprint (WebKit: 15 + 1 GB per page above 16 GB RAM, 7 + 1 GB otherwise): `results/kit-2026-12-08-m4-safari-memprobe.md`. Adaptive MTP (`6c9bf88`, default; `speculative: 'always'` to force): kit Qwen4 WebGPU 62.4 → 70.4 tok/s (drafting off where a cycle costs ≥ 2 steps), wasm kept drafting: `results/kit-2026-12-08-m4-mtp-adaptive.md`. Consolidated M4 run on one HEAD (`ece7e80`, full `m4` kit in Chrome / Safari / Firefox + same-session llama.cpp CPU / Metal): `results/kit-2026-12-08-m4-consolidated-summary.md`; Qwen4 WebGPU 73.2 vs Metal 72.7 tok/s.
10. ~~CPU prefill speed, step 1: 4-bit K-quant prefill (user request)~~ — done: K-quant matrices (Q2_K..Q6_K, IQ4_XS)
   take K-format activations (one int8 scale per 256 columns, llama.cpp's Q8_K granularity; `quantize_k`, chosen per call
   site from the consumer's segment kinds) and accumulate a superblock's block terms in integers (mins / offsets once per
   superblock): in-cache GEMM Q4_K 89.5 -> 105.6 GMAC/s, Q5_K 80 -> 94.5, Q6_K 71 -> 77 (1 thread); prefill +7..+20 %,
   0.57-0.73x -> 0.66-0.80x native llama.cpp (Qwen3-0.6B / Qwen3.5-0.8B / Qwen3-1.7B Q4_K_M, 4 / 8 / auto threads, 128 / 512
   tokens, same-session interleaved runs; `scripts/prefill-bench.mjs`, `results/prefill-2026-12-08-kquant.md`); decode
   unchanged; batched == token-by-token still bit-identical; PPL moved toward llama-perplexity on all 12 files checked;
   test tolerances vs the f32 reference raised (documented). Tried and dropped: i16 dot accumulation (V8 already emits
   vpdpbusd), in-loop pmaddwd mins, Q6_K bias at the superblock end. docs/technical-notes.md "K-quant prefill".
   **Next**: batched wasm MoE prefill for Qwen4 (step 2).
11. ~~CPU prefill speed, step 2: batched wasm MoE prefill for Qwen4-35B-A3B (user request)~~ — done (dc194b5, 77eb487 +
   docs commit): `$q4_batch` (layer-major over the batch: batched hc mixes, the dense batched attention / DeltaNet block,
   MoE with (token, slot) pairs grouped by expert so each picked expert is read once per batch, PLE layer per token with
   its rows prefetched during the previous batch); bit-identical to token-by-token decode. Prefill 14 -> 83-86 tok/s at
   128 tokens (1.24-1.30x llama.cpp CPU), 13 -> 70-71 at 512 (0.88-0.90x); TTFT 9.1 -> 1.5 s; decode unchanged;
   `results/prefill-2026-12-08-qwen4.md`. WebGPU's different first token on prompt-128 is a near-tie (f32 reference and
   WebGPU pick " each", int8-activation paths " these"). docs/technical-notes.md "Batched wasm MoE prefill".
   **Next**: batch the PLE projections; larger expert groups (256-token batches); Q6_K prefill kernel.
12. ~~Qwen4 extras, step A: QSA sparse attention (context > 2,048; user request)~~ — done (QSA commit): the indexer (raw f16
   keys per cell, pooled keys per block of 4, per-token scores + top-512-block selection + tail) on both backends exactly as
   llama.cpp b13041 (WebGPU: lazy `src/js/webgpu-qsa.js`, radix select -> cell bitmask read by masked attention kernels;
   wasm: SIMD scores, radix select, gathered sparse attention, batched prefill bit-identical to decode; f32 JS reference).
   Default ctx 2048 -> **16384** (UI estimates + picker text follow). Checks vs llama-perplexity `--kl-divergence-base`
   (`scripts/qsa-check.mjs`): top_k 16 stress test PPL 1.0121 / 1.0130 vs 1.0122 (KL 1-2e-3, dense 7-9e-3; fixture in
   `npm test`); 8K Beagle text (new `bench/ppl/beagle-ch1-3.txt`) PPL 9.79 WebGPU / 9.76 wasm vs 9.75 llama.cpp (dense
   9.79), KL at the same-algorithm floor (0.057-0.059). Decode at 16K: WebGPU 9.6 -> 11.0 tok/s, wasm 5.7 -> 10.7 (llama.cpp
   CPU 10.2, Vulkan 12.4); greedy at 8K = llama.cpp (WebGPU 32/32 tokens, wasm 30/32). `scripts/depth-bench.mjs`,
   `results/qsa-depth-2026-12-08.json`; docs/technical-notes.md "QSA sparse attention".
13. ~~Qwen4 extras, step B: MTP speculative decoding (user request)~~ — done (MTP commit): the nextn block (blk.40) as the
   draft model (k = 1: draft one token, verify [x, d] in one trunk forward, keep the longest matching prefix; sampling:
   standard speculative acceptance), catch-up of the block's KV after every trunk forward, state rollback via a snapshot
   slot. wasm: `mtp_batch` + per-row verification logits; WebGPU: `verify` mode (multi-token matvec / multi-query attention
   bit-identical to decode, row argmax) + `mtp` mode. On by default for Qwen4 (`speculative: 'mtp'`, +0.6 GB). Greedy
   128 tokens (`scripts/spec-bench.mjs`, `results/mtp-spec-2026-12-08.json`): WebGPU 13.6 / 13.2 / 12.8 -> 15.6 / 15.7 / 16.3
   tok/s (prose / chat / code, acceptance 75-83 %), wasm 11.3 / 11.3 / 11.5 -> 13.0 / 14.0 / 14.8 (68-90 %); outputs identical
   to plain greedy in all 6 runs; llama.cpp CPU 9.5-9.9 plain, 10.6-12.3 with MTP k = 1, 12.7-16.6 with k = 3. k = 2-3 by
   chaining: not worth it here (verification +25 ms per extra token, draft 12-16 ms). docs/technical-notes.md "MTP
   speculative decoding". **Next**: vision (step C).
14. ~~Qwen4 extras, step C: vision (user request)~~ — done (vision commit): Qwen4's mmproj (unsloth `mmproj-F16.gguf`,
   0.9 GB, `qwen3vl_merger` like Qwen3.5: 1152 dims, 27 blocks, heads of 72, FFN 4304 zero-padded to 4320 for Q8_0) on
   the existing wasm / WebGPU encoders; image rows + M-RoPE (also for the QSA indexer) + PLE image token id on the Qwen4
   paths of both backends; UI picker pairs Qwen4 with its projector (catalog / its models/ folder). vs llama.cpp
   (`scripts/vision-qwen4.mjs`, llama-server + libmtmd): prompt tokens identical on 4/4 images, encoder cosine 0.9998
   (WebGPU) / 0.9985 (wasm) mean on the synthetic images, newspaper greedy = llama.cpp CPU for 32/32 tokens on both
   backends (synthetic images part at near-ties; llama.cpp Vulkan leaves its CPU output at token 0 on 3/4 images).
   Newspaper (300 image tokens): encode 1.36 s / TTFT 3.9 s WebGPU, 6.8 / 15.6 s wasm, llama.cpp CPU TTFT 9.3 s, Vulkan
   3.0 s. `results/vision-qwen4-2026-12-08.json`, fixture `test/fixtures/vision-qwen4.json` (both backends in `npm test`);
   docs/technical-notes.md "Vision (image input)". **Next**: wasm encoder speed at this size (2× libmtmd CPU).
15. ~~M4 follow-ups on the AMD laptop (user request, 2026-12-08; board items a1 / b / d / `m4-gpu`)~~ — a1 Safari fit
   state (`f8514fb`): WebKit per-tab memory budget (6 GB default, `src/js/tab-memory.js`), picker "Doesn't fit in
   Safari" + override, engine refusal (`tabMemory`), Auto GPU budget capped, `web/safari-memory-probe.html`. b WebGPU
   readbacks: map poller (Firefox polled the device every 100 ms: decode 20.0 -> 107.3 tok/s for 0.6B, Chrome unchanged),
   opt-in multi-step decode (measured slower than 1 + 1 in flight once readbacks are fast), kit timer-bound flag;
   `results/readback-2026-12-08-*` (the Mac's Firefox 161: 0.6B 20.2 -> 315 tok/s). d storage quota preflight + actionable
   error + kit OPFS clean-up (`2568e2a`; the kit's `persist()` raced against 2 s). Safari limit text ~8-16 GB depending on
   RAM (budget stays 6 GB). P-amd-1: results name machines by the kit label, never the host name. `m4-gpu` kit profile
   (WebGPU subset + autotune picks + per-kernel profile; AMD baseline `results/kit-browser-amd-m4gpu-*`). docs/technical-notes.md "Safari (WebKit): per-tab memory
   limit", "Readbacks: polled devices (Firefox) and multi-step decode", "Storage quota (Firefox)". Mac checks: RUNS.md
   "Mac to-do". **Next**: Qwen4 wasm CPU decode vs llama.cpp (board, P2).
