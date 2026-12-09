# Tokenizer cost on the M4 Max: findings and recommendation (Part 1, 2026-12-09)

**Measured under heavy background CPU load.** Another project's `rustc` was running at about 1,160 % CPU for most of
the run. The 1-minute load average was 3.6–35.8 on 16 logical CPUs (median 19.7); only round 3 was partly quiet.
Absolute tokens/s are therefore pessimistic. The conclusions rest on ratios between engines measured in the same
rounds, and on shares of time to first token (TTFT) computed with prefill rates from the quiet-machine consolidated
run. The margin to the decision threshold is wide (below), so a quiet-machine rerun isn't needed for the decision; it
would only tighten the absolute numbers.

Full tables: [tokenizer-2026-12-09-m4-under-load.md](tokenizer-2026-12-09-m4-under-load.md) (raw:
`tokenizer-2026-12-09-m4-under-load.json`). Real-page breakdown: [html-2026-12-09-m4-static.md](html-2026-12-09-m4-static.md).
Tooling: `scripts/tokenizer-bench.mjs`, `web/tokenizer-bench.{html,js}`, `scripts/html-bench.mjs --engines static`.

## Recommendation

**WASM tokenizer: no.** No change to `src/js/tokenizer.js` is warranted for time to first token.

| decision criterion (from the assignment) | result | verdict |
|---|---|---|
| tokenization > ~5 % of TTFT at 4K–64K tokens | at most **0.86 %** (CJK, 64K, fastest model: Qwen3-0.6B WebGPU); prose / HTML / code 0.2–0.6 %; ≤ 0.35 % on Qwen3.5-2B and larger | no: at least 5.8× below the threshold, using load-inflated medians and short-prompt prefill rates (both overstate the share) |
| super-linear blow-ups | none on realistic content: µs per token stays flat or falls with size (pre-token cache hits). A single huge pre-token (`aaaa…`, letters without spaces, a long punctuation run) costs 2.2–3× more per token at 256K than at 1K. llama.cpp grows 1.1–1.7× on the same inputs and HF 1.6–1.8×. This is n·log n heap and memory behavior, not quadratic, and doesn't occur on extracted page text | no, but noted (see below) |
| main-thread jank | `encode()` runs on the UI thread (`web/app.js` imports `engine.js`). It is one long task of 30–120 ms at 64K tokens and 60–415 ms at 256K, depending on content and browser | minor: notable only at ≥ 64K tokens, where prefill then takes 13 s (Qwen3-0.6B) to minutes |

Optional, low priority, needs your approval (engine code). Neither change affects TTFT measurably:

1. **Tokenize off the main thread for long prompts.** A dedicated worker costs about the same as encoding on the
   main thread: Chrome round trip for 265K HTML tokens 79 ms, against 71 ms on the main thread. Worker start-up adds
   20–90 ms. This removes the 60–415 ms freeze at 256K. A cheaper alternative is to yield every ~16K tokens.
2. **Faster BPE inner loop in JS:** integer symbol ids and a typed-array heap instead of string concatenation and
   arrays per candidate. Expected effect: close most of the 2–3× gap on CJK and on pathological single pre-tokens.
   This matters only for adversarial input. The worst realistic case is a 1M-character whitespace run, about 1 s.

## Key results

### The JS tokenizer is as fast as native on realistic content

Ratios: Chrome's best time divided by the other tokenizer's best time on the same input (> 1 means JS is slower). All
inputs have the same token ids as llama.cpp.

| input | Chrome ÷ llama.cpp | Chrome ÷ HF tokenizers (Rust) | Chrome ÷ transformers.js (JS) |
|---|---|---|---|
| English prose, 1K → 256K | 1.62 → 0.84 | 0.85 → 0.59 | 0.85 → 0.21 |
| raw / minified / pretty HTML, 16K–256K | 0.68–1.14 | 0.40–0.75 | 0.17–0.43 |
| code, 16K–256K | 0.77–1.06 | 0.44–0.72 | 0.22–0.43 |
| JSON, 4K–256K | 0.58–0.74 | 0.20–0.33 | 0.04–0.16 |
| **CJK** (紅樓夢), 4K–256K | **2.6–3.0** | **2.1–2.6** | 0.5–3.0 |
| whitespace runs between words / one 1M-char run | 2.4–2.7 / 4.4–4.5 | 2.4–2.9 / 3.8–3.9 | 0.6–0.7 |
| `aaaa…` (one pre-token), 4K–256K | 2.5–3.5 | 2.5–3.2 | 0.6–0.7 |

- **Throughput on realistic content (prose, HTML, code, JSON):** 1–4 M tokens/s in every browser (best of N). Safari
  is fastest, then Chrome and Firefox. Firefox here is Playwright's Firefox 160 build; Chrome is Chrome 158
  (headless); Safari is Safari 27.2.
- **Why JS beats native from about 16K tokens:** the tokenizer's pre-token cache. llama.cpp and HF re-run BPE for
  repeated words.
- **transformers.js** is also JS, and it's 2–25× slower than ours at ≥ 64K tokens. On the code input it matches
  `<|im_end|>` text as a special token, so its ids differ there.
- **CJK** is the one realistic weak spot: 0.6–0.9 M tok/s, 2–3× slower than native. A Han clause is one pre-token of
  3-byte characters, so there are few cache hits and many merges.

### Tokenization share of TTFT

The table uses Chrome, the median cold encode under load, and the quiet-run prefill rates.

| input | tokens | tokenize ms | Qwen3-0.6B GPU (4864 tok/s) | Qwen3.5-0.8B GPU | Qwen3.5-2B GPU | Qwen3.5-4B GPU | Qwen4 GPU | Qwen3.5-0.8B CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prose ~16K | 16355 | 19.2 | 0.57 % | 0.49 % | 0.23 % | 0.10 % | 0.05 % | 0.20 % |
| HTML raw ~64K | 65526 | 29.7 | 0.22 % | 0.19 % | 0.09 % | 0.04 % | 0.02 % | 0.08 % |
| code ~64K | 66137 | 32.1 | 0.24 % | 0.20 % | 0.09 % | 0.04 % | 0.02 % | 0.08 % |
| CJK ~64K | 65531 | 117 | **0.86 %** | 0.74 % | 0.35 % | 0.15 % | 0.07 % | 0.31 % |

Every 4K–64K row is in the full report.

### Real pages: where the tokenize time goes

The breakdown below is the share of BPE time per page, measured with `scripts/html-bench.mjs --engines static`.

- **Whitespace runs** are 0–6 % of BPE time on raw, pretty-printed and extracted pages. The exceptions are raw MDN HTML
  (15 %) and the small raw product listing (27–28 %, under 1 ms). Pretty-printed HTML indentation adds only 2–6 %.
  The longest whitespace run on any page is 91 characters.
- **CJK** is 97 % of BPE time on the extracted Chinese Wikipedia page (15K tokens), but that is 18 ms in total.
- **Extraction is the biggest lever.** Raw HTML is 11K–860K tokens and tokenizes in 2–196 ms (Node, cold). The
  reader-mode text is 0.4K–78K tokens and tokenizes in 0.1–31 ms (Moby Dick, a whole book, 125 ms). This is Part 2's
  subject.

### Other costs

- **Tokenizer build at load** (`Tokenizer.fromGGUF`, 248k vocab): 14–21 ms in Chrome, 16–20 ms in Safari, 75–95 ms in
  Firefox, 21–25 ms in Node. Qwen3's 152k vocab: 6–42 ms. Reading the GGUF header takes another 43–69 ms. The "254 ms"
  previously noted for "header + tokenizer" is mostly fetching and parsing the header, not the tokenizer build.
- **Decode:** streaming costs 0.04–0.19 µs per token, so it is irrelevant at any decode speed.
- **Warm re-encode** (the same text again, e.g. a re-rendered chat history) costs 4–85 % of a cold encode, depending on how
  repetitive the text is.

## Method

- **Rounds:** 3 rounds; engines interleaved, with the order rotated each round.
- **Repetitions:** each JS cell is the median of 3 rounds × 5–9 cold runs (2 for runs over 5 s). The best of N is also
  reported.
- **Comparison tokenizers:**
  - llama.cpp b13041: `llama-server` `/tokenize` on CPU. Time is the round trip minus a 1-character request; it still
    includes JSON.
  - HF tokenizers 0.23.3: Python binding, BPE cache cleared for cold runs.
  - transformers.js 4.3.2.
- **Inputs:** cut to about 1K–256K tokens.
- **Load:** the 1-minute load average was logged per engine per round (table at the end of the full report).
