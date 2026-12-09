# How good are the Qwen models on llm.wasm? Model-quality evals on the M4 Max (2026-12-08)

Method and how to rerun: [docs/evals.md](../docs/evals.md). All runs are on one Apple M4 Max with 128 GB. The
comparison engine is llama.cpp b13041 (`56354d960`). This is the leader's "Minimal" matrix:

- fidelity on every GGUF in the M4 profile;
- the lm-evaluation-harness task suite on Qwen4-35B-A3B UD-Q4_K_M, at about half the standard limits;
- a smoke suite on the two smallest models.

## 1. Fidelity: llm.wasm computes what llama.cpp computes

Each row compares next-token distributions position by position on the same token ids, against llama.cpp CPU
(`llama-perplexity -ngl 0 --kl-divergence-base`). The texts are `bench/ppl` at n_ctx 512, with the second half of each
chunk scored.

**Floor:** llama.cpp Metal (`-ngl 99`) against the same CPU base. Two correct kernel sets for one file differ by this
much: different accumulation order, and llama.cpp CPU quantizes activations to Q8_K for K-quants.

Cells are mean KL (nats) / top-1 agreement. The *Alice* rows are 2,805 positions and the *Beagle* rows 11,220, except
Qwen4 (2,805: 11 chunks).

| model (GGUF) | llm.wasm | Alice: llm.wasm | Alice: floor | Beagle: llm.wasm | Beagle: floor | PPL Beagle, llm.wasm / llama.cpp |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | wasm | 1.87e-3 / 96.9% | 1.57e-3 / 97.0% | 1.57e-3 / 97.6% | 1.42e-3 / 97.8% | 27.54 / 27.49 |
| Qwen3-1.7B Q8_0 | wasm | 4.54e-3 / 97.0% | 3.43e-3 / 97.1% | 1.67e-3 / 97.8% | 1.34e-3 / 98.2% | 19.56 / 19.44 |
| Qwen3-1.7B Q4_K_M | wasm | 2.45e-2 / 92.4% | 1.61e-2 / 93.9% | 1.07e-2 / 94.6% | 7.24e-3 / 95.5% | 19.74 / 19.62 |
| Qwen3.5-0.8B Q8_0 | wasm | 9.81e-4 / 98.0% | 7.82e-4 / 98.0% | 9.12e-4 / 98.2% | 7.20e-4 / 98.5% | 20.29 / 20.25 |
| Qwen3.5-2B Q4_K_M | wasm | 2.01e-2 / 93.9% | 1.58e-2 / 94.4% | 3.78e-3 / 96.2% | 3.21e-3 / 96.7% | 15.19 / 15.18 |
| Qwen3.5-4B Q4_K_M | wasm | 2.72e-2 / 95.2% | 2.54e-2 / 95.7% | 2.36e-3 / 97.2% | 2.41e-3 / 97.2% | 11.77 / 11.77 |
| Qwen3.5-4B Q8_0 | wasm | 6.18e-3 / 97.8% | 4.49e-3 / 98.3% | 5.49e-4 / 98.6% | 5.07e-4 / 98.7% | 11.63 / 11.63 |
| Qwen4-35B-A3B UD-Q4_K_M | wasm | 9.22e-3 / 99.4% | 4.59e-3 / 99.5% | 5.46e-2 / 90.4% | 5.34e-2 / 90.1% | 10.25 / 10.16 |
| Qwen4-35B-A3B UD-Q4_K_M | WebGPU (Chrome) | 6.00e-3 / 99.5% | (same) | 5.42e-2 / 91.0% | (same) | 10.35 / 10.16 |

**Fidelity verdict:**

- On every model and text, llm.wasm sits at llama.cpp's own floor. Its KL is 0.98–2.0× the Metal-vs-CPU KL, and
  1.0–1.5× on Beagle.
- Top-1 agreement is within 1.5 points of the floor (≤ 0.9 points on Beagle). Perplexity is within 1% of llama.cpp
  CPU; Qwen4 on Beagle is within 2%, the same distance as llama.cpp Metal.
- The ratio is largest on Alice for the larger models. Qwen3.5-4B and Qwen4 have nearly memorized that public-domain
  text (PPL 1.6–1.95 and 1.05), so a few confident tail tokens dominate the mean.
- Q4_K_M / UD-Q4_K_M rows have a higher floor than Q8_0 because of llama.cpp's Q8_K activations.
- Raw data: `results/eval-kl-2026-12-08-m4-*.json|md`.

## 2. Task benchmarks: Qwen4-35B-A3B UD-Q4_K_M

lm-evaluation-harness 0.4.13 ran the same tasks and prompts through both servers, under these settings:

- greedy decoding with thinking off (`reasoning_effort` off), using the GGUF chat template;
- the two servers' prompts byte-identical (checked);
- seed 1234;
- the first N docs per task.

The engines were llm.wasm WebGPU in Chrome and `llama-server -ngl 99` (Metal). Scores are accuracy in %, with
lm-eval's stderr.

| task (lm-eval name, shots) | docs | llm.wasm WebGPU | llama-server Metal | both right / only llm.wasm / only llama-server |
|---|---:|---:|---:|---:|
| GSM8K CoT (`gsm8k_cot_llama`, 8-shot), strict match | 125 | **96.0 ± 1.8** | 96.0 ± 1.8 | 119 / 1 / 1 |
| ARC-Challenge (`arc_challenge_chat`, 0-shot) | 125 | **96.8 ± 1.6** | 96.8 ± 1.6 | 121 / 0 / 0 |
| MMLU (`mmlu_llama`, 5-shot, 3 per subject) | 171 | **88.3 ± 2.5** | 88.3 ± 2.5 | 149 / 2 / 2 |
| IFEval prompt-level strict (instruction-level strict) | 75 | **84.0 ± 4.3** (89.1) | 80.0 ± 4.6 (86.6) | 58 / 5 / 2 |
| ARC-Challenge log-likelihood, acc_norm (0-shot, no template) | 125 | 63.2 ± 4.3 | n/a¹ | |
| HellaSwag log-likelihood, acc_norm (0-shot, no template) | 125 | 73.6 ± 4.0 | n/a¹ | |

- **Same quality as llama.cpp.** Over the 496 generative docs, the engines disagree on right / wrong for 13 docs:
  8 in llm.wasm's favour, 5 in llama-server's. Every task difference is within one stderr.
- **Why the answer text still differs.** Greedy decoding forks at near-ties, so byte-identical answers range from 3/75
  on long IFEval answers to 164/171 on short MMLU letters.
- **Log-likelihood tasks** score the raw continuation without a chat template. Chat-tuned models score lower there
  than when they generate an answer, so these numbers aren't comparable to the generative rows.
- **Wall time:**
  - llm.wasm WebGPU: 47 min, of which 19 min are log-likelihood. Each scored token crosses the CDP bridge with its
    full logits.
  - llama-server Metal: 19 min, generative tasks only.

¹ llama-server b13041 ignores `echo`, so it returns no prompt log-probs (see docs/evals.md). The fidelity table covers
that comparison directly.

## 3. Smoke suite on the small models (wasm CPU vs llama-server CPU)

These subsets are tiny, as the stderr shows. Treat them as a sanity check, not as model rankings.

| model | GSM8K CoT (20) | ARC chat (20) | MMLU 5-shot (57) | IFEval prompt strict (10) | ARC loglik acc_norm (20) |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0: llm.wasm / llama-server | 30.0 / 30.0 | 40.0 / 35.0 | 52.6 / 50.9 | 50.0 / 50.0 | 25.0 / n/a |
| Qwen3.5-0.8B Q8_0: llm.wasm / llama-server | 25.0 / 25.0 | 65.0 / 65.0 | 57.9 / 57.9 | 60.0 / 50.0 | 20.0 / n/a |

Across the 214 docs, the engines disagree on right / wrong for 3, all in llm.wasm's favour.
Details: `results/eval-2026-12-08-m4-qwen3-0.6b-q8_0.md`, `…-qwen3.5-0.8b-q8_0.md`.

## 4. Against vendor-published numbers

Rows use the vendors' closest non-thinking benchmarks. The vendor harnesses differ from ours:

- **Sampling.** Vendors sample at temperature 0.7, top-p 0.8, presence penalty 1.5; we decode greedily.
- **Prompts.** Vendors use their own prompts and full test sets; we use the lm-eval Llama-style prompts on subsets.
- **Benchmark versions.** MMLU-Redux is a re-annotated MMLU, not the same test set.

| model | benchmark (vendor, non-thinking) | vendor | ours, llm.wasm (llama-server) | comparable? |
|---|---|---:|---:|---|
| Qwen3-0.6B | IFEval strict prompt | 54.5 | 50.0 (50.0), n = 10 | yes, within noise (± 16.7) |
| Qwen3-0.6B | MMLU-Redux | 44.6 | MMLU 52.6 (50.9), n = 57 | loosely |
| Qwen3.5-0.8B | IFEval | 52.1 | 60.0 (50.0), n = 10 | yes, within noise (± 16.3) |
| Qwen3.5-0.8B | MMLU-Redux | 48.5 | MMLU 57.9 (57.9), n = 57 | loosely |
| Qwen4-35B-A3B | – | none comparable | GSM8K 96.0, ARC 96.8, MMLU 88.3, IFEval 84.0 | no |

Sources:

- Qwen3: the Qwen3 technical report, arXiv 2505.09388, Table 20 (non-thinking 0.6B / 1.7B).
- Qwen3.5: the Hugging Face model card of Qwen/Qwen3.5-0.8B, "Non-Thinking Mode" table.
- Qwen4: the card of Qwen/Qwen4-35B-A3B publishes only agentic, coding and professional-work suites (Terminal-Bench,
  APEX-Agents, Work360, …), all with thinking on. There is no published GSM8K / MMLU / IFEval number to set beside ours.

## Bottom line

- **Fidelity:** llm.wasm, in the browser engine on wasm CPU or WebGPU, is numerically indistinguishable from
  llama.cpp on the same GGUF. Its next-token distributions differ from llama.cpp CPU by about as much as llama.cpp
  Metal does.
- **Task scores:** they match llama-server within noise.
- **Qwen4-35B-A3B UD-Q4_K_M,** running in Chrome via WebGPU with thinking off, scores:
  - 96% on GSM8K (8-shot CoT);
  - 97% on ARC-Challenge;
  - 88% on MMLU (5-shot);
  - 84% on IFEval prompt-level strict.

  That is a strong general model at 73 tok/s decode on this machine.
- **The sub-1B models** do what their vendor numbers predict: around 50% IFEval and around 50–58% MMLU, and they are
  weak at multi-step math (25–30% GSM8K).
