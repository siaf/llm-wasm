# M3 benchmark status (resume notes)

Last updated: 2026-12-06 ~22:20 local, before the WSL reboot.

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

## Remaining
0. (post-reboot) Part B validated once (0.6B, ctx 512, 1 run) — see numbers below. Still to do: validate
   once on Qwen3-1.7B small ctx (`node scripts/lifecycle.mjs --models models/Qwen3-1.7B-Q8_0.gguf --ctx 512 --runs 1 --out results/scratch-lifecycle-17.json`),
   README M3 drafts ("Results (M3): comparison", "Model lifecycle", "Size (vs llm.asm)" table with
   `npm run size` rows: wasm 11.2/4.3/3.8 KB, minimal runtime 49.2/19.6/17.8 KB, chat page 152.6/57.1/50.9 KB,
   llm.asm "~14.7 KB upstream", wllama/llama.cpp from the harness), then the long runs:
   `npm run bench:compare -- --runs 5` and `npm run bench:lifecycle -- --runs 3`.
   Also: measure llm.asm binary size + contents (tokenizer? sampling? chat loop?) under WSL2.
   Lifecycle 0.6B ctx 512 single run: llm.wasm File 2038 ms / first visit 4497 / OPFS after restart 2161 /
   reload 2835 ms (autotune ~0.55 s of each), TTFT 30 ms, renderer peak 1523 MiB, steady 1023, after dispose 259;
   wllama File 1889 / first 3627 / OPFS 798 / reload 616 ms, TTFT 90 ms, peak 1129, steady 977, after exit 975 (memory not returned);
   llama.cpp load 272 ms, TTFT 29 ms, peak WS 743 / private 490 MiB. OPFS = 610 MiB for both browser engines.
1. Full compare run (was interrupted after 2 configs): 
   `$env:PATH="$PWD\tools\node;$env:PATH"; npm run bench:compare -- --runs 5`
   (~20 min; machine must be idle; partial old data in results/partial-compare-*.json, ignore it).
   Optional idea: add a post-run CPU check to flag runs disturbed by other apps.
2. llm.asm in WSL2: clone + build github.com/alesha-pro/llm.asm inside WSL, implement
   `scripts/lib/engines/llmasm.mjs` `probe()`/`bench()` (model via /mnt/c/..., peak RSS via
   `/usr/bin/time -v`), then `--engines llmwasm,wllama,llamacpp,llmasm`.
3. Part B: write `scripts/lifecycle.mjs` (`npm run bench:lifecycle`, script entry already in
   package.json; flags --models --ctx 4096,512 --runs 3 --engines). Plan per engine x ctx x run:
   a) fresh browser, load from File (`page.setInputFiles('#file', model)`, `benchLoad({source:'file'})`),
      engine.info.timings breakdown, short-prompt TTFT (`benchGenerate` with prompt-short.txt),
      steady RSS (renderer + total, `browserMonitor()`), JS heap + `benchMemory({ua:true})`
      (launch with `extraArgs: ['--enable-blink-features=ForceEagerMeasureMemory']`), dispose -> RSS after GC;
   b) persistent profile (`launchBrowser({userDataDir: 'results/.profiles/<engine>'})`): `benchClearStorage`,
      `benchStorage` before/after `benchLoad({source: '/models/<file>'})` (download into OPFS) -> OPFS bytes,
      close; relaunch -> load from OPFS (time + breakdown), TTFT, then `benchUnload` + `benchLoad` again in
      the same page (reload time, RSS after dispose);
   c) native: `createLlamaCpp().load({model, ctx, promptFile: prompt-short})` (load ms, TTFT, peak WS/priv, buffer sizes).
   Cold page cache: not feasible (no admin rights: standby-list purge needs SeProfileSingleProcessPrivilege) — say so.
4. README: "Results (M3): comparison" + "Model lifecycle" sections (versions, commands, method, caveats,
   3–6 interpretation bullets), commit results/compare-*.json|md and lifecycle-*.json|md.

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
