# Model-quality evals, first pass on the M4 Max (2026-12-08)

How the evals work and how to run them: [docs/evals.md](../docs/evals.md). This first pass covers the small models only
(Qwen3-0.6B Q8_0, Qwen3.5-0.8B Q8_0), at light load: 6 threads, llama.cpp on the CPU. Heavy runs wait for the leader.

## Fidelity: llm.wasm vs llama.cpp on the same GGUF

KL(llama.cpp CPU || other), mean per position, and top-1 agreement. The texts are `bench/ppl` with n_ctx 512, the
second half of each chunk scored (2,805 + 11,220 positions). "Floor" is llama.cpp Metal against the same llama.cpp CPU
base: the spread between two correct kernel sets for the same file.

| model | text | llm.wasm (wasm) KL / top-1 | llama.cpp Metal (floor) KL / top-1 | PPL llm.wasm / llama.cpp CPU |
|---|---|---:|---:|---:|
| Qwen3-0.6B Q8_0 | alice | 1.87e-3 / 96.90% | 1.57e-3 / 97.00% | 23.07 / 23.04 |
| | beagle | 1.57e-3 / 97.59% | 1.42e-3 / 97.77% | 27.54 / 27.49 |
| Qwen3.5-0.8B Q8_0 | alice | 9.81e-4 / 97.97% | 7.82e-4 / 98.04% | 14.88 / 14.87 |
| | beagle | 9.12e-4 / 98.22% | 7.20e-4 / 98.51% | 20.29 / 20.25 |

- llm.wasm sits at the floor: KL within 1.1–1.3× of llama.cpp's own Metal-vs-CPU KL, and top-1 within 0.3 points.
- Perplexity is within 0.2%.
- Details: [eval-kl-…-qwen3-0.6b-q8_0.md](eval-kl-2026-12-08-m4-qwen3-0.6b-q8_0.md),
  [eval-kl-…-qwen3.5-0.8b-q8_0.md](eval-kl-2026-12-08-m4-qwen3.5-0.8b-q8_0.md).

## Task benchmarks (smoke suite): llm.wasm vs llama-server

Setup: lm-evaluation-harness 0.4.13, the same lm-eval tasks and limits through both servers, greedy, thinking off,
the GGUF chat template. Prompts were checked byte-identical between the two servers. llama-server b13041 ran with
`-ngl 0`. Accuracy is in %, with stderr where lm-eval reports it.

| model | task (first N docs) | llm.wasm | llama-server | same answer right / only one right |
|---|---|---:|---:|---:|
| Qwen3-0.6B | GSM8K CoT 8-shot (20) | 30.0 ± 10.5 | 30.0 ± 10.5 | 6 / 0 |
| | ARC-Challenge chat (20) | 40.0 ± 11.2 | 35.0 ± 10.9 | 7 / 1 |
| | MMLU 5-shot (1 per subject, 57) | 52.6 | 50.9 | 29 / 1 |
| | IFEval prompt strict (10) | 50.0 ± 16.7 | 50.0 ± 16.7 | 5 / 0 |
| | ARC-Challenge log-likelihood acc_norm (20) | 25.0 ± 9.9 | n/a (no `echo`) | |
| Qwen3.5-0.8B | GSM8K CoT 8-shot (20) | 25.0 ± 9.9 | 25.0 ± 9.9 | 5 / 0 |
| | ARC-Challenge chat (20) | 65.0 ± 10.9 | 65.0 ± 10.9 | 13 / 0 |
| | MMLU 5-shot (1 per subject, 57) | 57.9 | 57.9 | 33 / 0 |
| | IFEval prompt strict (10) | 60.0 ± 16.3 | 50.0 ± 16.7 | 5 / 1 |
| | ARC-Challenge log-likelihood acc_norm (20) | 20.0 ± 9.2 | n/a | |

- **Scores agree within noise.** Over the 214 scored chat docs, the engines disagree on right / wrong for 3 docs, all
  in llm.wasm's favour. These are greedy forks at near-ties, not systematic differences.
- **Greedy forks.** Long generations fork at near-ties. In one IFEval prompt, " realm" vs " land" differ by 0.05 nats
  on both engines, and the two engines pick different sides. Byte-identical answers: GSM8K 17/40, IFEval 2/20, MMLU
  and ARC 147/154.
- **Absolute numbers** are for small subsets of small models. The standard suite (below) gives usable stderr.
- Per-task tables: [eval-…-qwen3-0.6b-q8_0.md](eval-2026-12-08-m4-qwen3-0.6b-q8_0.md),
  [eval-…-qwen3.5-0.8b-q8_0.md](eval-2026-12-08-m4-qwen3.5-0.8b-q8_0.md).

Wall time per model for the smoke suite, at 6 threads: llm.wasm ~4 min, llama-server CPU ~2.5 min.
