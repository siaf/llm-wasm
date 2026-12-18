# Benchmark kit — run list

**From a clone of the repository, one command does all of this:** `npm run bench:kit -- --label <name>`
([instructions](https://github.com/siaf/llm-wasm/blob/main/docs/independent-benchmarks.md)). The steps below are for the kit zip
(`npm run pack:bench`), or for other browsers; in a clone, run `npm run build` first and start the server with `npm run serve`.

What to run on each machine, in order. Everything writes into `results/` of the kit folder; at the end send back
**all `results/kit-*.json` files** (browser + native). Machine info (CPU, cores, RAM, GPU, OS, power, browser UA,
WebGPU adapter, GPU memory budget, expert-offload stats) is recorded automatically; the files name the machine by its
machine label (`machine=` / `--label`), never by its host name.

Every machine: Node 18+ (22 recommended), plugged in, power mode "Best performance", other apps closed, the bench tab
in the foreground (a background tab is throttled). The browser page saves each model's results after every step:
if a browser crashes or the page is reloaded, reopen the same URL and press **Start** again — it resumes (an engine
that was running when the page died is skipped for that model and recorded as crashed). Re-run one model from scratch
with `&models=<model id>&resume=0`.

| profile | models (browser) | download | per browser | native |
|---|---|---:|---:|---:|
| `minimal` (any machine) | Qwen3-0.6B Q8_0, Qwen3.5-0.8B Q8_0 (+ vision, mmproj F16) | 1.66 GB | ~10–15 min | ~10 min |
| `4090` (Intel + RTX 4090 laptop, 16 GB VRAM) | minimal + Qwen3-1.7B Q4_K_M, Qwen3.5-2B / 4B Q4_K_M, Qwen3.5-4B Q8_0, **Qwen4-35B-A3B UD-Q4_K_M** | 46.45 GB | ~40–50 min | ~20–30 min |
| `m4` (Apple M4, ~128 GB) | same as 4090 | 46.45 GB | ~40–50 min (Safari less: no multi-memory) | ~15–25 min |
| `strix-halo` (AMD Ryzen AI Max, 64–128 GB) | same as 4090 | 46.45 GB | ~40–50 min (estimated) | ~15–25 min (Vulkan) |
| `m4-gpu` (any GPU; for the M4's WebGPU tuning) | Qwen3-0.6B Q8_0, Qwen3.5-0.8B Q8_0, Qwen4-35B-A3B — **llm.wasm WebGPU only**, + autotune picks + per-kernel GPU profile | 36.64 GB (subset of `m4`) | ~10 min | – |

Model ids: `qwen3-0.6b-q8_0`, `qwen3.5-0.8b-q8_0`, `qwen3-1.7b-q4_k_m`, `qwen3.5-2b-q4_k_m`, `qwen3.5-4b-q4_k_m`,
`qwen3.5-4b-q8_0`, `qwen4-35b-a3b-ud-q4_k_m`. Per model and browser the page runs llm.wasm on the **wasm CPU** engine
(threads auto) and on **WebGPU**, plus wllama on the three small models; 3 interleaved runs (Qwen4: 2), 128-token
prompt, 128 greedy tokens. Qwen3-0.6B Q8_0 is the cross-machine baseline (all engines at threads 1 / 4 / 8 / auto,
prefill sweep 32–2048, decode at depth 2K / 8K, in-cache kernels); Qwen3.5-0.8B adds an image-encode step (768×768,
576 image tokens) on both llm.wasm backends.

## Intel + RTX 4090 laptop (Windows) — profile `4090`

1. Unzip the kit, open a terminal in its folder.
2. Models (46.45 GB; resumable — rerun the same command after an interruption):
   ```
   node scripts/get-models.mjs --machine 4090 --dry-run
   node scripts/get-models.mjs --machine 4090
   ```
   Disk: ~47 GB for the models + ~14 GB per browser for its OPFS copies of the smaller models (Qwen4 is read from
   the kit server, not copied). Qwen4-35B-A3B needs **≥ 32 GB of RAM** (the WebGPU expert offload keeps a RAM copy of
   every expert: ~22 GB); its wasm CPU run needs ≥ 36 GB and is skipped automatically below that.
3. **Force the NVIDIA GPU for both browsers**: Windows Settings → System → Display → Graphics → add
   `chrome.exe` and `msedge.exe` (Browse… → `C:\Program Files\Google\Chrome\Application\chrome.exe`,
   `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`) → Options → **High performance** (NVIDIA GeForce
   RTX 4090 Laptop GPU) → Save. Quit both browsers completely (also from the tray) and restart them. The kit page
   warns when WebGPU is not on the NVIDIA adapter.
4. Start the kit server: `start-bench.cmd` (port 8080; another port: `start-bench.cmd 8090`). Keep it open.
5. **Chrome**: open <http://localhost:8080/web/bench-kit.html?profile=4090>. Check: profile `4090`, GPU memory budget
   **15 GB** (preselected: WebGPU reports no memory size and Auto assumes 8 GB for NVIDIA; 15 GB = the 16 GB card minus
   the desktop's share), run label `4090-chrome`, the plan lists every model as `pending` (missing files say so).
   Press **Start**. ~40–50 min (Qwen4 alone ~10–15 min: each load reads 22+ GB).
6. **Edge**: the same URL in Edge (label `4090-edge`), Start. ~40–50 min.
7. **Native llama.cpp** (CUDA 12.4 build of b13041 + runtime DLLs, ~770 MB, downloaded once into `tools/`):
   ```
   node scripts/native-bench.mjs --machine 4090 --label 4090
   ```
   Per model llama-bench pp128 / tg128, 3 reps, CPU (`-ngl 0`) and all layers on the GPU (`-ngl 99`); the baseline
   model also threads 1/4/8/auto, prefill sweep, depth and batched decode. Qwen4 runs once per `--n-cpu-moe` 16, 20,
   30 (llama.cpp `-ncmoe`: the experts of the first n layers stay in RAM, 0.47–0.59 GB per layer; all on the GPU needs
   ~23 GB > 16 GB; 16 → ~15.4 GB is the tightest that may fit, 20 → ~13.4 GB, 30 → ~8.5 GB); a configuration that
   doesn't fit fails on its own and is recorded. ~20–30 min. Optional, for the WebGPU-vs-native comparison on the
   same API family: `node scripts/native-bench.mjs --machine 4090 --label 4090 --backend vulkan --quick`.
8. Optional preview: `node scripts/kit-report.mjs` → `results/kit-report.md` (+ SVG charts).
9. Send back `results/kit-*.json`, e.g. `Compress-Archive results\kit-*.json kit-results-4090.zip`.

## Apple M4, ~128 GB (macOS) — profile `m4`

1. Unzip the kit, open Terminal in its folder (`chmod +x *.sh` if the zip tool dropped the flags).
2. Models (46.45 GB, resumable): `node scripts/get-models.mjs --machine m4 --dry-run`, then without `--dry-run`.
3. Start the kit server: `./start-bench.sh` (port 8080; another port: `./start-bench.sh 8090`).
4. **Safari 26**: open <http://localhost:8080/web/bench-kit.html?profile=m4>, Start (label `m4-safari`). Safari has
   no WebAssembly multi-memory: the wasm engine is skipped for Qwen3.5-4B Q8_0 and Qwen4 (WebGPU runs them). ~30–40 min.
5. **Chrome**: same URL (label `m4-chrome`). ~40–50 min.
6. **Firefox**: same URL (label `m4-firefox`). If Firefox exposes no WebGPU adapter, the WebGPU engine is skipped
   (the page says so). ~40–50 min.
   GPU memory budget: **No limit** (preselected; unified memory, no expert offload: Qwen4 is fully resident).
7. **Native llama.cpp** (Metal build of b13041, ~17 MB): `node scripts/native-bench.mjs --machine m4 --label m4`
   (CPU `-ngl 0` and Metal `-ngl 99` per model; Qwen4 all on the GPU). ~15–25 min.
8. Send back `results/kit-*.json`, e.g. `zip kit-results-m4.zip results/kit-*.json`.

### Mac to-do: follow-ups of the M4 Max run (2026-12-08)

Same kit folder, `./start-bench.sh` running; send back the new `results/kit-*.json` files.

1. ~~**Safari per-tab memory limit**~~ — done 2026-12-08 by the Mac: ~16 GB on the 128 GB M4 Max (WebKit: 15 + 1 GB per page
   above 16 GB of RAM, else 7 + 1 GB), `results/kit-2026-12-08-m4-safari-memprobe.md`. The default Safari budget stays 6 GB
   (Safari doesn't tell the page its RAM size). To re-measure: the probe's slow setting (128 MB steps, 1 s pause),
   `?mode=gpu|wasm|mixed&start=1`.
2. ~~**Firefox WebGPU readbacks**~~ — done 2026-12-08 by the Mac (`results/kit-2026-12-08-m4-firefox-checks.md`): Firefox 161
   decode 20.2 → 315–318 tok/s (0.6B), 281–310 (0.8B), Qwen4 10.0 → 56–61; no run flagged timer-bound.
3. ~~**Firefox storage quota**~~ — done 2026-12-08 by the Mac (same file): the `m4` profile's six OPFS models finish in a
   fresh profile with `persist()` denied; the app's preflight refuses Qwen4 (36 GB vs 11 GB) at once, persistent storage →
   998 GB. The kit's `persist()` is now raced against 2 s, so an unanswered prompt no longer stalls `auto=1` runs.
4. **`m4-gpu` profile (~10 min per browser).** After a WebGPU tuning change (or to get a baseline):
   <http://localhost:8080/web/bench-kit.html?profile=m4-gpu> in Chrome (label `m4gpu-chrome-<sha>`), optionally Safari
   / Firefox. Per model: decode / prefill (3 runs; Qwen4 2), Qwen3-0.6B's prefill sweep and decode at depth, the
   autotune's picks (`engines.llmwasm-webgpu.gpu.tuning`: matvec wg × threads per row, matmul tile) and a per-kernel GPU
   time breakdown (`gpuProfile`: prefill of 128 tokens and 32 decode steps, ms per kernel group; needs `timestamp-query`
   — Safari may not have it). Send back `results/kit-browser-m4gpu-*.json`; compare two SHAs with
   `node scripts/kit-report.mjs results/kit-browser-m4gpu-*.json`.

## Any other machine — profile `minimal`

`node scripts/get-models.mjs --machine minimal` (1.66 GB), start the server, open
<http://localhost:8080/web/bench-kit.html?profile=minimal> in each browser, then
`node scripts/native-bench.mjs --machine minimal --label <name>` (CPU build; `--backend cuda|vulkan|metal` for a GPU).
A custom model: profile `custom` (any `/models/...` URL, engines, threads, runs).

## Options

- `get-models.mjs`: `--curl` prints resumable curl commands instead; `--models-dir <dir>` keeps the models elsewhere
  (then start the server with `start-bench.cmd 8080 --models-dir <dir>` / `./start-bench.sh 8080 --models-dir <dir>`
  and pass `--models-dir <dir>` to native-bench); `--only` / `--skip <model ids>`; `--verify [--sha256]` checks files.
- Page URL parameters: `profile`, `machine` (machine label), `label` (run label), `budget` (`auto` | `none` | GB),
  `models` (ids, comma-separated), `runs`, `threads`, `regimes=0`, `vision=0`, `resume=0`, `auto=1` (start at once),
  `spec=0` (llm.wasm without speculative decoding: Qwen4's MTP draft is on by default), `pletable=1` | `0` (llm.wasm WebGPU with
  Qwen4's n-gram table on the GPU or not, `gpu.pleTable`; default `auto`: on when it fits a known budget, e.g. `m4`).
- `native-bench.mjs`: `--models <ids>`, `--n-cpu-moe 16,20,30`, `--backend cpu|cuda|cuda13|vulkan|metal`, `--quick`
  (1 rep, no depth / batched runs), `--reps n`.
