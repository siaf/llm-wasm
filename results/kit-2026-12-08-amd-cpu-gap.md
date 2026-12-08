# CPU (wasm) gap on Qwen3.5 Q4_K_M / K-quant prefill: AMD measurement and profile (2026-12-08)

Board item (AMD, P2): the M4 consolidated run (`kit-2026-12-08-m4-consolidated-summary.md`) has llm.wasm CPU vs llama.cpp
CPU decode at 0.81× on Qwen3.5-4B Q4_K_M and 0.96× on 2B Q4_K_M, and prefill at 0.67–0.90× on all models except
Qwen3.5-0.8B and Qwen4. This file is the AMD measurement and profile. **Result: no code change.** On x86 the decode gap
doesn't exist, and the prefill gap is limited to the K-quant files. That gap is the per-thread matmul kernel rate,
already analyzed in [K-quant prefill](../docs/technical-notes.md#k-quant-prefill-integer-superblock-accumulation-k-format-activations).
The Gated DeltaNet path is 8 % of prefill time.

Machine: Ryzen AI 7 PRO 350 (8 cores / 16 threads, AVX-512 VNNI), 2× DDR5-5600, Windows; Chromium (Playwright bundled),
main `f4814aa`; llama.cpp b13041 CPU (`llama-bench`, its zen4 backend). Same session, interleaved.

## Same-session llm.wasm (CPU) vs llama.cpp CPU

`node scripts/prefill-bench.mjs --models …(6 files) --threads 8,auto --tokens 128,512 --runs 2 --decode 64`
([prefill-2026-12-08-amd-cpugap-base.md](prefill-2026-12-08-amd-cpugap-base.md) / `.json`). Median of 2 interleaved runs,
best of 2 per run, tok/s. Decode = 64 greedy steps after a 128-token prefill (llama.cpp: tg64).

| model | threads | prefill 128 | prefill 512 | decode | ratio prefill 128 / 512 / decode |
|---|---|---:|---:|---:|---|
| Qwen3.5-2B Q4_K_M | 8 | 254 vs 349 | 268 vs 347 | 30 vs 28 | 0.73× / 0.77× / **1.08×** |
| | auto | 270 vs 363 | 273 vs 354 | 32 vs 29 | 0.74× / 0.77× / **1.12×** |
| Qwen3.5-4B Q4_K_M | 8 | 102 vs 137 | 104 vs 141 | 15 vs 14 | 0.74× / 0.74× / **1.06×** |
| | auto | 108 vs 139 | 105 vs 140 | 15 vs 14 | 0.78× / 0.75× / **1.09×** |
| Qwen3.5-4B Q8_0 | 8 | 74 vs 68 | 77 vs 69 | 9.2 vs 8.8 | **1.09× / 1.12×** / 1.05× |
| | auto | 77 vs 68 | 80 vs 68 | 10.6 vs 9.2 | **1.13× / 1.17×** / 1.16× |
| Qwen3-1.7B Q4_K_M | 8 | 275 vs 377 | 276 vs 369 | 34 vs 36 | 0.73× / 0.75× / 0.96× |
| | auto | 271 vs 343 | 254 vs 354 | 36 vs 35 | 0.79× / 0.72× / 1.02× |
| Qwen3-0.6B Q8_0 | 8 | 521 vs 551 | 476 vs 495 | 57 vs 58 | 0.95× / 0.96× / 0.98× |
| | auto | 487 vs 523 | 477 vs 493 | 63 vs 55 | 0.93× / 0.97× / 1.15× |
| Qwen3.5-0.8B Q8_0 (control) | 8 | 445 vs 414 | 434 vs 400 | 47 vs 41 | 1.07× / 1.09× / 1.13× |
| | auto | 431 vs 381 | 424 vs 406 | 49 vs 45 | 1.13× / 1.05× / 1.10× |

- **Decode:** at or above llama.cpp on every file (0.96–1.16×), including Qwen3.5-4B Q4_K_M (1.06–1.09×). The M4's
  0.81× is therefore ARM-specific (see "For the Mac" below).
- **Prefill:** Q8_0 files are at 0.93–1.17×. The gap is the **K-quant files: 0.72–0.79×**, the same on Qwen3
  (1.7B) as on Qwen3.5 (2B / 4B). So it isn't the Gated DeltaNet / conv path.

## Where Qwen3.5-4B Q4_K_M prefill time goes

`node scripts/prefill-profile.mjs models/Qwen3.5-4B-Q4_K_M.gguf --threads 8|1` (llm-prof build, thread 0's ms per
phase; 128 tokens from an empty cache, after a warm-up). MACs per token: qkv (DeltaNet in-proj 12352 rows + attention
qkv 10240 rows, × 2560) 969 M, o (ssm_out / attn_output) 336 M, gate_up 1510 M, down 755 M; 3.57 GMAC per token.

| phase | 8 threads, ms | share | GMAC/s | 1 thread, ms | share | GMAC/s per thread |
|---|---:|---:|---:|---:|---:|---:|
| qkv (Q5_K in-proj / attn_qkv) | 299 | 24 % | 415 | 1412 | 24 % | 88 |
| DeltaNet units + attention ("attention") | 98 | 8 % | – | 466 | 8 % | – |
| o (Q5_K ssm_out / Q4_K attn_output) | 104 | 8 % | 413 | 521 | 9 % | 82 |
| gate_up (Q4_K) | 432 | 34 % | 447 | 2049 | 35 % | 94 |
| down (Q4_K / Q6_K) | 270 | 21 % | 358 | 1265 | 22 % | 76 |
| norms / quantize / serial, lm_head (last token) | 35 | 3 % | – | 118 | 2 % | – |
| barrier wait | 27 | 2 % | – | 1 | 0 % | – |
| **total** | 1265 (101 tok/s) | | | 5833 (21.9 tok/s) | | |

- **Matmuls are 87–90 % of prefill.** Single-threaded they run at 76–94 GMAC/s, close to the in-cache kernel rates
  (Q4_K 105.6, Q5_K 94.5, Q6_K 77.0 GMAC/s, `npm run bench:quants-kernels`). The remaining memory-system loss is
  ~10 %. 8 threads scale 4.6×. Load imbalance and barriers are 2 %.
- **The DeltaNet / conv path is 8 %.** That phase includes the 8 full-attention layers. Even if it were free,
  prefill would gain ≤ 8 %. A row-major loop interchange (each state row stays in L1 across a chunk of tokens;
  bit-identical arithmetic) would save about half of it, so ≤ 4 %, which is within this machine's run-to-run noise
  (± 5–15 % between runs here). Not worth a shared-WAT change in maintenance mode.
- **The kernel gap:** llama.cpp's Q4_K GEMM (repacked 8×8 interleave, 512-bit `vpdpbusd`) prefills Q4_K_M 2× faster
  than its own Q8_0 (137 vs 68 tok/s on 4B). llm.wasm's 128-bit relaxed dot gets 1.35× (105 vs 77). The ops around the
  dots were already removed in the K-format change (integer superblock accumulation), and the dots run near their
  128-bit issue limit. The rejected alternatives are listed in the technical notes. Closing the rest needs wider SIMD
  than wasm has.

**Per thread** (`--threads 1,8 --tokens 128 --runs 2 --reps 1`, [prefill-2026-12-08-amd-cpugap-scaling.md](prefill-2026-12-08-amd-cpugap-scaling.md);
the app UI's background processes made this run noisy, so ranges are wide):

| model | threads | llm.wasm | llama.cpp | ratio |
|---|---|---:|---:|---:|
| Qwen3.5-4B Q4_K_M | 1 | 19 (14–25; 20.0 / 21.9 in the profile runs) | 34 (33–35) | 0.57× (0.6–0.65× vs the profile runs) |
| | 8 | 85 (54–116) | 144 (123–165) | 0.59× |
| Qwen3.5-4B Q8_0 | 1 | 17 (17–18) | 20 (20–20) | 0.87× |
| | 8 | 64 (56–72) | 63 (50–75) | 1.02× |

Per thread, llama.cpp's Q4_K GEMM runs at ~120 GMAC/s against our ~88 (the matmul phases above). That's the kernel
gap. With 8 threads the cleaner run above gives 0.74–0.78× (this noisy run 0.59×). Q8_0 has no gap.

## For the Mac (ARM): the 0.81× decode on Qwen3.5-4B Q4_K_M

On AMD, decode is DRAM-bound, and llm.wasm is at 1.06–1.09× llama.cpp on the same file. On the M4, 53.5 tok/s × 2.5 GiB
≈ 140 GB/s of its 546 GB/s, so decode there is compute-bound per thread. One difference that only matters when
compute-bound: the 4-bit decode kernel (`mv_q4_k_relaxed`, 1 token) spends three unpack ops (`and`, `i16x8.shr_u`,
`and`) per two dots, with no token amortization. Q8_0 decode, which is at 1.00× on the M4, has none. If the Mac
profiles it (`--build llm-prof` decode, or `bench:quants-kernels` decode-in-cache on ARM), that's where to look.
That's a hypothesis, not a measured item.

## Proposal

Close with no code change: on x86 the decode gap doesn't exist, and the K-quant prefill gap (0.72–0.79×) is the
128-bit dot vs llama.cpp's 512-bit VNNI GEMM, with matmuls already near the in-cache kernel rate. The DeltaNet path is
too small (8 %) for a gain beyond noise.
