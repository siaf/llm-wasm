# M4 Max benchmark summary: llm.wasm vs wllama vs llama.cpp

> **Qwen4 update** (main `df05d0c`: QSA, MTP, image input; MTP on and off; same-session llama.cpp): [kit-2026-12-08-m4-qwen4-summary.md](kit-2026-12-08-m4-qwen4-summary.md).

Run 2026-12-08 on main `ee78aac`, using the packed bench kit, profile `m4`, GPU budget "No limit". All tok/s values are medians:
- browser engines: of 3 runs (Qwen4: 2);
- llama.cpp: llama-bench pp128/tg128, 3 reps.

Each browser pass and the native pass ran one at a time, with nothing else running during benchmarks. Full tables are in [kit-2026-12-08-m4.md](kit-2026-12-08-m4.md), with one SVG chart per model; raw data: `results/kit-browser-m4-*.json` and `results/kit-native-m4-metal-*.json` (regenerate with `node scripts/kit-report.mjs results/kit-browser-m4-*.json results/kit-native-m4-*.json --out results/kit-2026-12-08-m4.md`).

**Setup**
- Machine: Apple M4 Max, 12P + 4E cores, 40-core GPU, 128 GB LPDDR5, macOS 27.2.1, on AC power.
- Browsers: Chrome 158, Safari 27.2, Firefox 161. Chrome and Firefox ran on fresh temporary profiles; Safari on its normal profile, launched with `open -a`, without WebDriver.
- Native: llama.cpp b13041 macOS arm64 Metal build. The `-ngl 0` row is genuinely CPU (Accelerate BLAS); disabling op offload or Metal gives the same prefill.
- llm.asm: not run. It is x86-only.

## llm.wasm vs the native and in-browser baselines (Chrome, decode / prefill tok/s)

| model | llm.wasm CPU | llama.cpp CPU | wasm ÷ CPU | llm.wasm WebGPU | llama.cpp Metal | WebGPU ÷ Metal | wllama |
|---|---:|---:|---|---:|---:|---|---:|
| Qwen3-0.6B Q8_0 | 335.0 / 2522 | 290.3 / 2769 | 1.15× / 0.91× | 308.6 / 4503 | 342.6 / 8639 | 0.90× / 0.52× | 160.0 / 491 |
| Qwen3.5-0.8B Q8_0 | 260.4 / 1780 | 199.0 / 1334 | 1.31× / 1.33× | 352.0 / 4300 | 275.2 / 6318 | 1.28× / 0.68× | 138.4 / 369 |
| Qwen3-1.7B Q4_K_M | 166.9 / 631 | 159.9 / 676 | 1.04× / 0.93× | 172.7 / 2027 | 244.0 / 3411 | 0.71× / 0.59× | 97.9 / 198 |
| Qwen3.5-2B Q4_K_M | 130.2 / 575 | 133.1 / 616 | 0.98× / 0.93× | 168.3 / 1943 | 200.9 / 3075 | 0.84× / 0.63× | – |
| Qwen3.5-4B Q4_K_M | 62.2 / 217 | 66.7 / 252 | 0.93× / 0.86× | 84.5 / 852 | 96.9 / 1297 | 0.87× / 0.66× | – |
| Qwen3.5-4B Q8_0 | 55.1 / 257 | 49.7 / 359 | 1.11× / 0.72× | 89.6 / 924 | 77.4 / 1365 | 1.16× / 0.68× | – |
| **Qwen4-35B-A3B UD-Q4_K_M** | 35.1 / 238 (Firefox: 42.2 / 133) | 40.9 / 173 | 0.86× / 1.38× | 48.7 / 432 | 71.3 / 852 | 0.68× / 0.51× | – |

The profile runs wllama only on the three small models.

- **CPU:** the llm.wasm wasm engine roughly matches native llama.cpp CPU decode on this M4 Max, at 0.86–1.31×. It beats wllama in the same browser by 1.7–2.1× on decode and 3.2–5.1× on prefill. Prefill is 0.72–0.93× of native for the dense models.
- **GPU:** llm.wasm WebGPU decode is 0.68–1.28× of llama.cpp Metal. Prefill is 0.51–0.68× of Metal.
- **Qwen4-35B-A3B:**
  - The 21.6 GiB model runs fully resident on WebGPU at 48.7 tok/s decode, with a 10 s load.
  - The wasm CPU engine runs it across 6 wasm memories at 35.1 tok/s in Chrome and 42.2 tok/s in Firefox, with a 36 s load in Chrome.
  - wasm CPU prefill beats llama.cpp CPU by 1.38× (238 vs 173 tok/s). It uses main's new batched MoE prefill.

## M4 Max vs the AMD reference

The AMD figures come from the report's reference column: Ryzen AI 7 PRO 350 + Radeon 860M, from `bench/kit-reference.json` / `scripts/compare.mjs`. Those runs used a similar prompt and token count, but a different harness and llama-completion timings. They are comparable in scale, not to the last percent.

| Chrome, decode / prefill tok/s | M4 Max | AMD | M4 ÷ AMD |
|---|---:|---:|---|
| Qwen3-0.6B Q8_0, llm.wasm CPU | 335.0 / 2522 | 69.3 / 632 | 4.8× / 4.0× |
| Qwen3-0.6B Q8_0, llm.wasm WebGPU | 308.6 / 4503 | 108.1 / 1594 | 2.9× / 2.8× |
| Qwen3-0.6B Q8_0, llama.cpp CPU | 290.3 / 2769 | 68.4 / 620 | 4.2× / 4.5× |
| Qwen3-0.6B Q8_0, wllama | 160.0 / 491 | 47.7 / 266 | 3.4× / 1.8× |
| Qwen4-35B-A3B, llm.wasm CPU | 35.1 / 238 | 12.1 / 16 | 2.9× / (n/a) |
| Qwen4-35B-A3B, llm.wasm WebGPU | 48.7 / 432 | 12.1 / 112 | 4.0× / 3.9× |
| Qwen4-35B-A3B, llama.cpp CPU | 40.9 / 173 | 11.6 / 68 | 3.5× / 2.5× |

The AMD Qwen4 wasm prefill figure (16 tok/s) predates main's batched MoE prefill (`dc194b5`), so the prefill ratio isn't comparable.

`docs/benchmark-report-v2.md` (AMD, 5-engine session) has llm.wasm v2 Qwen3-0.6B decode at 64.4 tok/s with 4 threads, vs llama.cpp 68.4 (0.94×), and prefill at 538–632 tok/s. On the M4 Max, llm.wasm's standing against native CPU is the same or better: 1.15× decode, 0.91× prefill. The ARM `relaxed_signed` (SDOT) path qualified and ran in both Chrome and Firefox.

## Per-browser findings

- **Chrome 158:** fully clean. All 7 models ran on every engine the profile includes.
- **Safari 27.2:**
  - Needed no human setup: WebGPU works without flags or remote automation.
  - llm.wasm WebGPU is on par with Chrome, e.g. Qwen3-0.6B at 320.6 / 3872.
  - Safari exposes no relaxed SIMD and no multi-memory. The wasm engine therefore runs the **SIMD128** tier, at about 0.2–0.5× of Chrome, and skips models over 4 GiB (Qwen3.5-4B Q8_0, Qwen4). RUNS.md expects these skips.
  - **Qwen4 on Safari WebGPU crashed the tab.** The system log shows `WebProcessProxy::didExceedActiveMemoryLimit … reason=ExceededMemoryLimit` once the WebContent footprint passed the active memory limit. That limit is ~16 GB on this 128 GB Mac (`results/kit-2026-12-08-m4-safari-memprobe.md`); Qwen4 WebGPU needs ~24 GB. An earlier version of this line said ~8 GB, misreading the log's 8192 MB notification threshold. The crash happened 3 times: the run, plus 2 in a retry (macOS unified log, `com.apple.WebKit:Process`). This is a Safari per-tab memory limit, so Qwen4 has no Safari result.
- **Firefox 161:**
  - wasm CPU is strong: `relaxed_signed`, multi-memory, best Qwen4 CPU decode at 42.2.
  - **WebGPU numbers are timer-bound, not compute-bound:**
    - Decode is exactly 20.2 tok/s with zero spread on every model from 0.6B to 4B (≈49.5 ms per token), and exactly 10.0 tok/s at depth and for Qwen4.
    - TTFT is exactly 200 or 400 ms.
    - That points to Firefox resolving GPU readbacks on a fixed polling interval. Treat Firefox WebGPU as unrepresentative.
  - Qwen3.5-4B Q8_0 first failed with `Quota exceeded`: Firefox's per-origin storage limit on a fresh profile, once the earlier models' copies (~6.8 GB) were already stored. I reran just that model on a fresh profile under the same label; the failed attempt is not included.

## Not covered and caveats

- No llm.asm baseline (x86-only).
- No CUDA or Vulkan on this Mac.
- Safari has no Qwen4 result, and no wasm result above 4 GiB.
- Firefox WebGPU numbers are timer-bound, as described above.
- Single machine and single session, so day-to-day drift is not measured. Native and browser numbers come from different harnesses (llama-bench vs the in-page generate loop).
