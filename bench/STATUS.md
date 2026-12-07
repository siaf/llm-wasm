# M3 benchmark status (resume notes)

Last updated: 2026-12-06 ~22:45 local, before the WSL reboot.

## Done (committed)
- `bench/prompts/prompt-128.txt`: the fixed raw prompt (= `DEFAULT_PROMPT`), exactly 128 tokens with our
  tokenizer AND with `llama-tokenize` (no BOS for Qwen3). `bench/prompts/prompt-short.txt`: short prompt
  for lifecycle TTFT.
- `@wllama/wllama` 4.0.0 devDependency (bundles llama.cpp b12637-0b51bb2; native llama.cpp is b13041).
- `scripts/lib/procmon.mjs`: process memory monitor (PowerShell loop: WorkingSet / private / exact
  PeakWorkingSet per process; tree mode for Chromium, name mode for native).
- `scripts/lib/common.mjs`: args, stats (median/min/max), server on a random port (never 8080),
  sizes/gzip, machine info, `waitForIdle` (waits for < 10% system CPU before each measurement).
- Engine adapters `scripts/lib/engines/`: `browser.mjs` (llmwasm + wllama, fresh Chromium per run,
  channel `chromium` = new headless, has measureUserAgentSpecificMemory), `llamacpp.mjs` (llama-bench
  -r 3 + monitored llama-completion run), `llmasm.mjs` (stub: "pending WSL2"; fill in `bench()`).
- Pages: `web/compare-common.js` (shared page API: benchLoad/benchRun/benchGenerate/benchMemory/
  benchStorage/benchUnload), `web/compare-llmwasm.html`, `web/compare-wllama.html`.
- `scripts/compare.mjs` (`npm run bench:compare`): interleaved runs, rotating engine order, JSON + .md
  to `results/compare-<UTC date>.json|.md` (these two patterns are un-ignored in .gitignore).
- npm test: 78/78 pass.

## Also done (2026-12-06 ~22:45)
- `scripts/lifecycle.mjs` (`npm run bench:lifecycle`): validated with 1 run at ctx 512 on Qwen3-0.6B
  AND Qwen3-1.7B (model-agnostic). Results in README "Model lifecycle" (labelled preliminary).
- README drafts: "Results (M3): comparison" (method + preliminary single runs, llm.asm "pending
  WSL2"), "Size (vs llm.asm)" (npm run size rows + wllama / llama.cpp), "Model lifecycle".

## Remaining (after the reboot, machine idle — these are the LONG runs)
1. Full comparison (~20 min):
   `$env:PATH="$PWD\tools\node;$env:PATH"; npm run bench:compare -- --runs 5`
   (old partial data in results/partial-compare-*.json and results/scratch-* can be deleted).
   Optional: add a post-run CPU check to flag runs disturbed by other apps.
2. Full lifecycle (~10 min for 0.6B): `npm run bench:lifecycle -- --runs 3` (ctx 4096,512 by default).
   Optionally the 1.7B too: `--models models/Qwen3-0.6B-Q8_0.gguf,models/Qwen3-1.7B-Q8_0.gguf`.
3. llm.asm under WSL2: clone + build github.com/alesha-pro/llm.asm, measure its binary size + what it
   includes (tokenizer? sampling? chat loop?), implement `scripts/lib/engines/llmasm.mjs`
   `probe()`/`bench()` (model via /mnt/c/..., peak RSS via `/usr/bin/time -v`), then add
   `--engines llmwasm,wllama,llamacpp,llmasm` to the compare run.
4. Replace the PRELIMINARY tables in README (comparison, lifecycle, llm.asm size row) with the medians,
   commit results/compare-*.json|md and results/lifecycle-*.json|md, finish the interpretation bullets
   and the top-3 gaps (prefill: 128-bit wasm SIMD vs AVX-512 VNNI; load: autotune on every load + Blob
   reads vs wllama's sync access handle; load-time peak memory).

## Numbers so far (indicative only, single runs, not final)
Qwen3-0.6B-Q8_0, 128-token raw prompt, greedy, Chromium 159, ctx 4096:

| engine | threads | prefill tok/s | decode tok/s | TTFT ms | load ms (from File / disk) | peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|
| llm.wasm | 1 | 104 | 53 | 1236 | 1353 | 1508 (renderer) |
| wllama 4.0.0 | 1 | 64 | 31 | 2043 | 1932 | 1347 (renderer) |
| llm.wasm | 4 | 343 | 67 | 373 | 1386 | 1511 |
| wllama 4.0.0 | 4 | 219 | 55 | 605 | 1952 | 1379 |
| llama.cpp b13041 (zen4 backend, AVX-512 VNNI) | 4 | 590 (llama-bench) | 77 | 310 | 291 (mmap, warm) | 1142 WS / 887 private |
| llama.cpp | 8 | 620 | 68 | 226 | 311 | 1143 |

Greedy text: llm.wasm and wllama identical for the first 32 tokens; llama.cpp identical too
(" the evolution of computing has led to the development of the Internet and the Internet of Things (IoT).\nAnswer:...").
Sizes: llm.wasm 90 KiB (34 KiB gz) wasm+JS; wllama 10.7 MiB (3.0 MiB gz); llama.cpp minimal 16.1 MiB.
