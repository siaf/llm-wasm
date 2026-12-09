# Model lifecycle on the M4 Max (2026-12-09): load time, TTFT and memory, llm.wasm vs llama.cpp

Data: `results/lifecycle-2026-12-09-m4.md` (+ `.json`). Command: `LLAMA_CPP_DIR=… node scripts/lifecycle.mjs --models
models/Qwen3-0.6B-Q8_0.gguf,models/Qwen3-1.7B-Q4_K_M.gguf,models/Qwen3.5-4B-Q4_K_M.gguf --ctx 4096 --runs 3 --engines
llmwasm,llmwasm-webgpu,wllama,llamacpp,llamacpp-metal`.

**Setup.**
- Apple M4 Max (128 GB), macOS 27.2, main `358a983`.
- Browsers: Chrome 158 (llm.wasm WebGPU), Playwright's Chromium (llm.wasm CPU, wllama 4.0.0).
- Native: llama.cpp b13041, `-ngl 0` (CPU) and `-ngl 99` (Metal).
- 3 runs, engines interleaved; medians below.
- The 1-min load average at each run's start was 1.8–3.9, with no foreign heavy jobs (watched for rustc and other
  projects' node jobs).
- Every load has the model in the OS page cache: evicting it needs `sudo purge`.

**What the columns mean.**
- *File*: a fresh browser loading the model from a local File, or llama.cpp's own load.
- *OPFS*: a browser restart, then a load from the OPFS copy.
- *TTFT*: the first token of a short raw prompt right after loading.
- *Memory*: macOS `phys_footprint` (Activity Monitor's "Memory").
  - Browsers: the renderer's peak, plus Chrome's GPU process for WebGPU, where the weights live.
  - llama.cpp: `/usr/bin/time -l` "peak memory footprint".
  - llama.cpp maps the GGUF file (mmap). Clean file-backed pages, including Metal's no-copy buffers over that
    mapping, don't count in the footprint. Its max RSS, which does count them, is in parentheses.

| | Qwen3-0.6B Q8_0 (610 MiB) | Qwen3-1.7B Q4_K_M (1056 MiB) | Qwen3.5-4B Q4_K_M (2614 MiB) |
|---|---:|---:|---:|
| **Load from File, s** | | | |
| llm.wasm CPU | 0.45 | 0.72 | 1.90 |
| llm.wasm WebGPU | 0.57 | 0.87 | 1.66 |
| wllama | 0.70 | 0.87 | 2.15 |
| llama.cpp CPU | 0.40 | 0.61 | 1.53 |
| llama.cpp Metal | 0.09 | 0.11 | 0.18 |
| **Load from OPFS after a browser restart, s** | | | |
| llm.wasm CPU / WebGPU | 0.27 / 0.27 | 0.36 / 0.34 | 0.89 / 0.89 |
| wllama | 0.43 | 0.48 | 1.23 |
| **TTFT, ms** | | | |
| llm.wasm CPU / WebGPU | 11 / 20 | 29 / 36 | 55 / 85 |
| wllama | 39 | 77 | 212 |
| llama.cpp CPU / Metal | 7 / 7 | 22 / 19 | 50 / 23 |
| **Peak memory, GiB** | | | |
| llm.wasm CPU (renderer) | 1.51 | 2.40 | 4.31 |
| llm.wasm WebGPU (renderer + GPU process) | 0.54 + 1.74 | 0.56 + 2.21 | 0.73 + 3.67 |
| wllama (renderer) | 1.45 | 2.00 | 3.30 |
| llama.cpp CPU (max RSS) | 1.26 (1.76) | 1.70 (2.63) | 2.83 (5.44) |
| llama.cpp Metal (max RSS) | 0.69 (1.18) | 0.69 (1.62) | 0.46 (2.90) |
| **Renderer after dispose + GC, GiB** | | | |
| llm.wasm CPU / WebGPU | 0.43 / 0.53 | 0.43 / 0.54 | 0.48 / 0.60 |
| wllama | 1.63 | 2.07 | 3.41 |

**Findings**
- **Load.**
  - In the browser, llm.wasm is the fastest: 0.45–1.9 s from a File and 0.27–0.89 s from OPFS, against wllama's
    0.70–2.15 s and 0.43–1.23 s.
  - llama.cpp CPU is 10–20 % faster from a warm file.
  - llama.cpp Metal is 5–10× faster, because it maps the file instead of copying the weights.
  - The llm.wasm CPU breakdown is in the data file. About a third to a half of the File time is autotune (thread
    tune, 0.16–1.0 s), which is cached and skipped on the OPFS load.
- **TTFT.** llm.wasm CPU is about 1.1–1.6× llama.cpp CPU and 2.4–3.9× faster than wllama. On the 4B, WebGPU is
  85 ms against Metal's 23 ms.
- **Memory.**
  - llm.wasm CPU peaks above its steady state (4B: 4.31 GiB peak against 3.18 GiB steady footprint). The difference
    is the load-time transient while weights stream in and are repacked.
  - Steady llm.wasm CPU memory equals its wasm memory plus a ~0.3 GiB page baseline. It is comparable to llama.cpp
    CPU's max RSS: 4B 3.4 GiB steady RSS against 5.4 GiB.
  - WebGPU keeps the weights in Chrome's GPU process, so the renderer stays at about 0.5–0.7 GiB.
- **Dispose.** llm.wasm returns the renderer to the page baseline (about 0.45 GiB). wllama keeps its memory after
  `exit()`: 1.6–3.4 GiB until the page is closed.
