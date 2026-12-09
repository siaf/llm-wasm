# Model-quality evals

How good are the Qwen models when they run on llm.wasm, and does llm.wasm match llama.cpp on the same GGUF? There are two
checks, and both reuse existing tooling.

1. **Fidelity vs llama.cpp** (`scripts/eval-kl.mjs`). This compares next-token distributions position by position on
   the same token ids, against `llama-perplexity --kl-divergence-base`. It reports KL divergence, top-1 agreement and
   perplexity, plus llama.cpp's own GPU-vs-CPU KL as the floor for "same model, different kernels". This shows the
   engine computes what llama.cpp computes. The task scores below then say how good the model is.
2. **Task benchmarks** (`scripts/eval-run.mjs`). These run [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
   tasks through an OpenAI-compatible llm.wasm endpoint (`scripts/eval-server.mjs`). The same tasks also run through
   llama.cpp's `llama-server` from the same release, with the same GGUF, chat template, greedy decoding and limits.

Results: `results/eval-<date>-<label>-<model>.json|md` and `results/eval-kl-<date>-<label>-<model>.json|md`. Summary of the
M4 runs (all GGUFs, Qwen4 task suite, vendor numbers): [eval-2026-12-08-m4-summary.md](../results/eval-2026-12-08-m4-summary.md). The older
quality checks are perplexity (`scripts/quant-bench.mjs`, `bench/ppl/`) and the tool-calling eval
(`scripts/tool-eval.mjs`, [technical notes](technical-notes.md#tool-calling--mcp-m35)).

## Setup (once)

```sh
npm ci && npm run build
node scripts/native-bench.mjs --machine m4 --quick       # fetches llama.cpp b13041 into tools/ (any --machine; Ctrl+C after the download is fine)
uv venv --python 3.12 tools/lm-eval-venv                 # or: python3.12 -m venv tools/lm-eval-venv
VIRTUAL_ENV=tools/lm-eval-venv uv pip install "lm_eval[api,ifeval]==0.4.13" langdetect immutabledict nltk
```

`tools/` is untracked. The scripts look for models in `models/`, or in `--models-dir`/`LLM_WASM_MODELS` where they take
it; see `scripts/get-models.mjs`. lm-eval downloads the task datasets from Hugging Face on first use. Set
`HF_DATASETS_CACHE` to keep them somewhere specific.

## Fidelity: KL divergence and top-1 agreement

```sh
node scripts/eval-kl.mjs --model models/Qwen3-0.6B-Q8_0.gguf --label m4                # both bench/ppl texts, n_ctx 512, wasm
node scripts/eval-kl.mjs --model models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --backend webgpu --texts bench/ppl/alice-ch1-2.txt
```

How it works:

- The base is llama.cpp on the CPU (`-ngl 0`). llm.wasm prefills the first half of each 512-token chunk, then runs every
  scored position through the decode path.
- KL is computed over the entries above the dump's 16-nat quantization floor (`scripts/lib/kl-base.mjs`).
  `llama-perplexity` counts every entry, so the floor row differs from ours by a negligible mass.
- A base file is n positions × vocab × 2 bytes, about 0.3 MB per position for Qwen3. It is deleted after the run
  unless you pass `--keep-base`. Use `--chunks N` to cap long texts.

## Task benchmarks: llm.wasm vs llama-server

```sh
node scripts/eval-run.mjs --model models/Qwen3-0.6B-Q8_0.gguf --suite smoke --label m4        # ~10 min on a 0.6B model
node scripts/eval-run.mjs --model models/Qwen3.5-2B-Q4_K_M.gguf --suite standard --label m4
node scripts/eval-run.mjs --model <gguf> --engines llmwasm --backend webgpu --tasks gsm8k_cot_llama:100   # one engine, WebGPU in Chrome
```

Every generative task runs through `local-chat-completions` with these settings:

- `--apply_chat_template --fewshot_as_multiturn`, using the GGUF's chat template:
  `src/js/tools-template.js` on our side, `llama-server --jinja` on llama.cpp's;
- thinking off (`enable_thinking: false`) and greedy decoding;
- seed 1234 and `num_concurrent=1`;
- `--limit` as lm-eval's first N documents per task (per subject for MMLU), with no shuffling.

Both servers render byte-identical prompts: compare `POST /apply-template` on the two servers. Few-shot multi-turn and
assistant-prefill prompts were checked.

| suite | task (lm-eval name) | what | docs | max new tokens |
|---|---|---|---:|---:|
| smoke / standard | `gsm8k_cot_llama` | grade-school math, 8-shot CoT, "The final answer is N" | 20 / 250 | 256 |
| | `arc_challenge_chat` | science multiple choice, 0-shot, answer letter | 20 / 250 | 100 |
| | `mmlu_llama` | knowledge, 57 subjects, 5-shot, answer letter | 1 / 5 per subject | 10 |
| | `ifeval` | instruction following (verifiable constraints) | 10 / 150 | 1280 |
| `--loglik` (llm.wasm only) | `arc_challenge` (+ `hellaswag` in standard) | log-likelihood multiple choice | 20 / 250 | – |

Notes:

- **`llama-server` and log-likelihood tasks.** `llama-server` (b13041) ignores `echo`, so it can't return prompt
  log-probs and can't run log-likelihood tasks. The fidelity check covers those numerics directly. Our
  `/v1/completions` supports `echo` + `logprobs`, and `/tokenize`, `/detokenize` and `/tokenizer_info` serve lm-eval's
  `tokenizer_backend=remote` without a Hugging Face tokenizer download.
- **Assistant prefill.** `llama-server` repeats an assistant prefill (lm-eval's `gen_prefix`, e.g. "The best answer
  is") at the start of its reply. vLLM, OpenAI and HF return only the continuation, and lm-eval scores the reply as is.
  `eval-run.mjs` puts a small proxy in front of `llama-server` that strips the repeat and sets
  `chat_template_kwargs.enable_thinking: false`. The count of stripped replies is in the report.
- **Identical responses.** "identical responses" in the report counts docs where both engines produced byte-identical
  text. Long greedy generations fork at near-ties: next-token log-probs differ by about 0.05 nats between any two
  kernel implementations, llama.cpp CPU vs Metal included. So the per-task score and its stderr is the measure, and
  the fidelity check is the precise one.
- **Code-execution tasks.** These (HumanEval, MBPP) are left out: they need a sandbox.

### The endpoint on its own

```sh
node scripts/eval-server.mjs --model models/Qwen3-0.6B-Q8_0.gguf --port 8090 [--backend webgpu] [--threads 6] [--ctx 8192]
lm_eval --model local-chat-completions --model_args base_url=http://127.0.0.1:8090/v1/chat/completions,model=q,num_concurrent=1 \
  --apply_chat_template --tasks gsm8k_cot_llama --limit 20
lm_eval --model local-completions --model_args base_url=http://127.0.0.1:8090/v1/completions,model=q,tokenizer_backend=remote,tokenized_requests=True \
  --tasks arc_challenge --limit 20
```

The server is a dev and eval tool. It handles one request at a time, has no auth, binds 127.0.0.1, and does no
streaming.
