# Firefox on the M4 Max after AMD's b and d (2026-12-08): gate checks

Firefox 161 on macOS 27.2 (M4 Max). Bench kit served by `scripts/serve.mjs` from the workspace at `e87c5b8`, which
includes `f3d3064` (b) and `2568e2a` (d). Each kit run uses a fresh Firefox profile. That profile skips the first-run
welcome / terms-of-use modal (Firefox 161 shows it in a new profile, and it blocks an `auto=1` start) and preset
`dom.storageManager.prompt.testing*` prefs to answer the kit's `persist()` request (see the finding below).

## b: WebGPU readbacks (`mapPoller`)

`?profile=m4&models=qwen3-0.6b-q8_0,qwen3.5-0.8b-q8_0,qwen4-35b-a3b-ud-q4_k_m&engines=llmwasm-webgpu&regimes=0&vision=0`
(raw: `results/kit-browser-m4-firefox-poll-*.json`). Before = the M4 kit run earlier the same day
(`results/kit-browser-m4-firefox-*`, Firefox; Chrome from `results/kit-browser-m4-chrome-*`).

| model (llm.wasm WebGPU) | Firefox before: decode / prefill tok/s | Firefox after | Chrome (same day) | `info.gpu.mapPoll` |
|---|---:|---:|---:|---|
| Qwen3-0.6B Q8_0 | 20.2 / 644 (timer-bound) | **315–318** / 3361–4414 | 308–309 / 4502–4521 | enabled, probe 40.5 ms, poked 0.8 ms |
| Qwen3.5-0.8B Q8_0 | 20.2 / 642 (timer-bound) | **281–310** / 2763–3064 | 350–364 / 4290–4338 | enabled, probe 100 ms, poked 0.9 ms |
| Qwen4-35B-A3B UD-Q4_K_M | 10.0 / 320 (timer-bound) | **56–61** / 293–343 | 48–50 / 430–433 (before `e02977a`) | enabled, probe 92.9 ms, poked 0.9 ms |

No run is flagged timer-bound, and wall-clock decode matches the per-token rate. Qwen4 in Firefox now also uses the GPU PLE
table (budget "No limit") and adaptive MTP.

## d: storage quota

- **Kit clean-up.** The m4 profile's six OPFS-copied models (0.6B … Qwen3.5-4B Q8_0, ~11 GB together), with `persist()`
  **denied**: all complete, no `Quota exceeded`. The M4 run had failed at Qwen3.5-4B Q8_0 after ~6.8 GB. Raw:
  `results/kit-browser-m4-firefox-quota-nopersist-*.json`.
- **App preflight** (Playwright's Firefox, i.e. Gecko, fresh profile, no mocks): Qwen4 from Hugging Face → after 71 ms
  *"Not enough storage: this model needs 36 GB, this browser allows this site 11 GB. …"*, with the delete /
  persistent storage / local file actions. Usage was unchanged (nothing downloaded). **Grant persistent storage** →
  *"Persistent storage granted: the model fits now"*; quota 11 GB → 998 GB.

## Finding for the kit (d)

At Start the kit awaits `navigator.storage.persist()`. Firefox answers it with a permission prompt, so an unattended
`auto=1` run waits until someone clicks Allow / Block. Seen with a fresh profile. Racing it against a short timeout
would keep unattended runs going.
