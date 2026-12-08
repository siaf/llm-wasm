# Qwen4 PLE table on the GPU (`gpu.pleTable`) on the M4 Max (2026-12-08)

The n-gram table is the per-layer (PLE) embedding table: 11.5 GB of IQ4_NL rows, 16 rows of 72 B per token.
Without the option, the CPU reads a token's 16 rows after that token is known, so the WebGPU backend can't chain the
next decode step on the device. That leaves ~1.4 ms of readback + CPU per token next to ~13.5 ms of GPU time
(pass-level timestamps, warm rows). With `gpu: { pleTable: true }`, the table is uploaded to the GPU at load. One
`pleGather` dispatch per step then hashes and gathers the rows on the device (`src/js/webgpu-ple.js`), and the
speculative next step stays on.

**Setup.**
- Apple M4 Max (40-core GPU, 128 GB), macOS 27.2, Chrome 158.
- Bench kit served by `scripts/serve.mjs` from the workspace: `?profile=m4&models=qwen4-35b-a3b-ud-q4_k_m&engines=llmwasm-webgpu&budget=none`.
- A = default, B = `&pletable=1`; one code revision, passes interleaved A1 B1 A2 B2, 3 runs each.
- Qwen4-35B-A3B UD-Q4_K_M, 128-token prompt, 128 greedy tokens, ctx 2048.

Raw data: `results/kit-browser-m4-pletable-{spec0,mtp}-{a,b}{1,2}-*.json`.

| MTP | decode tok/s A: median (min–max) | decode tok/s B | B / A | prefill tok/s A → B | load s A → B |
|---|---:|---:|---:|---:|---:|
| off (`spec=0`) | 60.8 (60.1–61.2) | **73.8** (72.8–75.1) | 1.21× | 430 → 410 | 9.9 → 14.7 |
| on (default) | 56.9 (54.9–59.2) | **65.5** (63.9–66.3) | 1.15× | 418 → 422 | 10.0 → 15.6 |

- **Comparison.** llama.cpp b13041 Metal in the same-day kit run decodes at 73.2 tok/s, with a non-speculative
  baseline (`results/kit-2026-12-08-m4-qwen4-summary.md`). With MTP on, decoding is still slower than plain
  decoding on this prompt (~68% draft acceptance); that is the MTP adaptive item.
- **Correctness.** Logits are bit-identical to the CPU row path (max |Δ| = 0 in a direct check, deep-equal at the fixture positions in the test). Greedy
  tokens are identical with MTP on and off. `test/webgpu.test.js` checks the kernel against the CPU reader on a
  synthetic table (EOS cuts, image tokens, history), and on the real model checks logits deep-equal to the CPU
  path plus speculative hits.
- **Cost.** +11.5 GB of GPU memory (35.2 GB total for Qwen4) and +5 s of load. Opt-in. Not used with expert
  offload, or when the table doesn't fit the GPU memory budget.
