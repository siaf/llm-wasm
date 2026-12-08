# Qwen4-35B-A3B on the M4 Max: update after QSA, MTP and image input

This run is an update to the [first M4 Max kit run](kit-2026-12-08-m4-summary.md), which measured main `ee78aac`. It uses the same bench kit with profile `m4`, model `qwen4-35b-a3b-ud-q4_k_m`, and GPU budget "No limit".

Since `ee78aac`, main added three Qwen4 features:
- `cfbef77`: QSA sparse attention, with a default context of 16K.
- `cd9203a`: MTP speculative decoding, on by default.
- `3342338`: image input.

This run measures main `df05d0c`. That revision also includes `96dcd30`, the kit's `spec=0` option, and a WebGPU fix: loading Qwen4 without the MTP block failed.

**How it was run**
- Browsers: Chrome 158 and Firefox 161, with MTP on (the default) and with `spec=0` (MTP off).
- Native: llama.cpp b13041 CPU (`-ngl 0`) and Metal (`-ngl 99`), re-run in the same session so the comparison is fair.
- Every pass ran alone on a quiet machine.
- Safari was skipped: its per-tab memory limit kills the Qwen4 page.

## Decode / prefill tok/s (128-token prompt, 128 greedy tokens)

| engine | MTP off | MTP on (default) | `ee78aac` run |
|---|---:|---:|---:|
| llm.wasm WebGPU · Chrome | **50.0** / 429 | 46.4 / 419 | 48.7 / 432 |
| llm.wasm (wasm CPU) · Chrome | **43.2** / 232 | 33.1 / 211 (runs: 39.1, 27.1) | 35.1 / 238 |
| llm.wasm (wasm CPU) · Firefox | 43.3 / 136 | 44.0 / 129 | 42.2 / 133 |
| llm.wasm WebGPU · Firefox | 10.0 / 321 | 8.6 / 320 | 10.0 / 320 |
| llama.cpp CPU (non-speculative) | 45.9 / 183 | – | 40.9 / 173 |
| llama.cpp Metal (non-speculative) | 73.2 / 869 | – | 71.3 / 852 |

Medians of 2 runs per browser engine, as in the kit. llama.cpp numbers are llama-bench pp128 / tg128, 3 reps.

- **Native drift:** llama.cpp CPU itself moved from 40.9 to 45.9 tok/s between the two sessions, with the same build. Compare engines within one session:
  - wasm CPU decode is now 0.94× llama.cpp CPU with MTP off, up from 0.86× in the `ee78aac` run.
  - wasm CPU prefill is 1.27× llama.cpp CPU (232 vs 183).
  - WebGPU decode is 0.68× Metal; WebGPU prefill is 0.49× Metal.
- **MTP doesn't speed up this benchmark on the M4 Max.**
  - On the kit's prompt, the draft acceptance rate is 68% (52 of 76 drafts). That was measured in Node, on wasm.
  - Speculative decoding gave the same tokens as plain decoding, but plain decode was faster: 49.1 vs 46.5 tok/s.
  - The repo's tests report a 92% acceptance rate on their repetitive code prompt; at that rate, WebGPU greedy went from 64 to 74 tok/s.
  - Chrome wasm with MTP was also unstable between the two runs: 39.1 and 27.1 tok/s.
- **QSA was not exercised:** the kit loads Qwen4 at ctx 2048, which is no more than the indexer's top_k of 2048. Attention is therefore dense, exactly as before. The new 16K default only applies when the caller passes no context.
- **Firefox WebGPU is still timer-bound** (about 10 tok/s), as in the first run.

## Correctness checked on ARM before the run

- **Full `npm test` on main `426d92c`:** 351 tests, 329 pass, 21 skip. The 1 failure is the WebGPU QSA top_k-16 stress test (mean |Δ log p| 0.0251 against a 0.014 bound). It is precision-sensitive on Metal; the QSA stages recomputed in JS from the GPU's own inputs match.
- **ARM-specific risks:** the new WAT adds no relaxed-SIMD instructions. The new descriptor, layer-record, QSA and MTP fields are all written explicitly or zero-filled.
- **Real Chrome, wasm CPU and WebGPU, at the defaults (ctx 16K, QSA, MTP):** MTP greedy output matches plain greedy output for 48 tokens after a 3,047-token prompt, past top_k, so sparse attention was active.
- **Image input:** the Qwen4 newspaper image prompt on wasm matches llama.cpp (333 prompt tokens, same greedy text). Node wasm and Chrome WebGPU image tests pass too.
- **Fixed on main (`df05d0c`):** WebGPU failed to load Qwen4 without the MTP block (`speculative: false`, expert offload, or `gpu.trace`) with "missing tensor output_norm.weight". `cd9203a` had attached the dense models' `output_norm` load to the MTP branch. This is a platform-neutral bug that would also break the 4090 profile's expert offload. A new WebGPU test covers it.

## Files

- `results/kit-2026-12-08-m4-qwen4.md` (MTP on) and `results/kit-2026-12-08-m4-qwen4-nomtp.md` (MTP off), each with its chart.
- Raw data: `results/kit-browser-m4q4-*.json` and `results/kit-native-m4q4-metal-*.json`.
  - The hostname is scrubbed.
  - The native run's label is set to `m4`, so kit-report puts it in the same machine column.

To regenerate: `node scripts/kit-report.mjs results/kit-browser-m4q4-{chrome,firefox}-qwen4*.json results/kit-native-m4q4-*.json --out results/kit-2026-12-08-m4-qwen4.md` (for MTP off: the `*-nomtp-*` browser files and `--out ...-nomtp.md`).

## QSA at long context (`results/qsa-depth-2026-12-08-m4.json`)

`node scripts/depth-bench.mjs --browser --spec 0 --llama cpu,metal`: the prompt is the first D tokens of the Beagle text, then 32 greedy tokens. Both llm.wasm backends ran in Chrome with the whole generate loop in the page, one engine per backend and mode, ctx 16,480, MTP off. llama.cpp b13041 used `llama-bench -d D -n 32`, CPU `-t 8` and Metal `-ngl 99`, in the same session.

| decode tok/s at depth | 2K | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| llm.wasm WebGPU, QSA | 56.3 | 54.6 | 53.2 | 51.9 |
| llm.wasm WebGPU, dense | 60.3 | 53.5 | 55.3 | 52.0 |
| llm.wasm wasm CPU, QSA | 37.6 | 35.3 | 35.2 | 34.9 |
| llm.wasm wasm CPU, dense | 38.7 | 30.1 | 23.0 | 14.7 |
| llama.cpp CPU (QSA) | 41.9 | 39.7 | 36.9 | 32.8 |
| llama.cpp Metal (QSA) | 67.8 | 71.7 | 70.9 | 66.8 |

- **wasm CPU:** QSA keeps decode almost flat, 37.6 to 34.9 tok/s, while dense attention falls to 14.7 at 16K (2.4× slower). With QSA, wasm matches llama.cpp CPU at 8K (35.2 vs 36.9) and beats it at 16K (34.9 vs 32.8).
- **WebGPU on Metal:** attention isn't the bottleneck up to 16K, so QSA and dense run at the same speed (about 52–56 tok/s). On the AMD iGPU, QSA was faster (9.6 vs 11.0 tok/s at 16K). The gap to llama.cpp Metal (67–72 tok/s) is the Qwen4 WebGPU decode item.
- **Prefill at 2K–16K:** WebGPU 342–444 tok/s; wasm 87–145 tok/s, lower than the 2K-context kit numbers because the engine is sized for ctx 16,480.
- **Greedy agreement with llama.cpp at 8K:** WebGPU with QSA matches llama.cpp for the whole generated text (131 characters); wasm with QSA for its first 122 characters. Dense attention diverges sooner (74 and 20 characters). At 4K every engine diverges within 4–11 characters, at a near-tie ("islands is" vs "islets is").
