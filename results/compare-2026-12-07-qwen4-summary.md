### Qwen4-35B-A3B UD-Q4_K_M (M6) — engine comparison, 2026-12-07

Machine: AMD Ryzen AI 7 PRO 350 (8 cores / 16 threads) + Radeon 860M iGPU (shares the 64 GB of DDR5-5600 SO-DIMM; 55.6 GiB visible to Windows, 8 GiB reserved for the iGPU), Windows 11.
Model: unsloth/Qwen4-35B-A3B-GGUF `UD-Q4_K_M` (2 parts, 33.6 GiB; part 2 is the 10.7 GB IQ4_NL n-gram table, read
row by row). Prompt `bench/prompts/prompt-128.txt` (128 tokens, raw, greedy), 128 generated tokens, ctx 2048,
3 interleaved runs, median (min–max). Sources:
- llm.wasm (wasm) rows: `compare-2026-12-07-qwen4-wasm.md` (after the 128 MB loader slabs, 725e6a4);
- llm.wasm WebGPU: `compare-2026-12-07-qwen4-webgpu.md` (after the expert-major MoE prefill, 2d15c73);
- llama.cpp CPU / Vulkan rows (b13041): `compare-2026-12-07-qwen4.md` (that file's llm.wasm rows are the earlier code:
  wasm load 58–77 s, WebGPU prefill 59 tok/s).

| engine | threads (used) | decode tok/s | prefill tok/s | TTFT ms | load ms | peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|
| **llm.wasm** (wasm, 6 memories) | 4 | 11.5 (11.4–12.0) | 16 (15–16) | 8209 | 30086 (27480–30240) | 23252 |
| **llm.wasm** (wasm, 6 memories) | auto (3 / 8) | **12.0** (12.0–12.2) | 14 | 9152 | 39200 (incl. 14 s thread tune) | 23315 |
| **llm.wasm WebGPU** | gpu | **12.1** (12.1–12.2) | **112** (112–113) | 1138 | 23586 | 2507 |
| llama.cpp CPU (native) | 4 | 11.6 (11.1–12.1) | 55 (52–62) | 2497 | 6541 | 23821 (8341 private) |
| llama.cpp CPU (native) | auto (8) | 11.4 (11.3–11.4) | 68 (64–69) | 2298 | 6491 | 23822 (8343 private) |
| llama.cpp Vulkan (native, -ngl 99) | gpu | 11.8 (11.6–12.4) | 152 (149–153) | 915 | 18428 | 31164 |
| wllama | — | N/A | | | | |
| llm.asm | — | N/A | | | | |

- **Decode is on par** on every engine (11.4–12.1 tok/s): ~2.9 GiB of weights per token (8 of 256 experts per layer
  = 0.6 GiB + 1.7 GiB of attention / DeltaNet / hyper-connection / router / n-gram matrices + the shared experts +
  the 0.5 GB Q8_0 lm_head) ≈ 35 GB/s on this machine's shared memory, for the CPU and the iGPU alike.
- **Prefill**: WebGPU 112 tok/s = 0.74× llama.cpp Vulkan, 1.6–2× llama.cpp CPU. The wasm path prefills with its
  decode program token by token (14–16 tok/s, 0.25× llama.cpp CPU): no batched MoE / hyper-connection program in WAT
  yet.
- **Load**: llama.cpp mmaps a warm file (6.5 s); llm.wasm copies and repacks 22 GB into wasm memories (28–30 s) or
  GPU buffers (24 s). Peak RSS: the wasm renderer holds the weights (23.3 GB); WebGPU keeps them in GPU allocations
  (the renderer stays at 2.5 GB); llama.cpp's RSS counts mapped file pages (8.3 GB private).
- **Greedy outputs** (64 tokens): every pair of engines diverges between generated tokens 12 and 20 — including
  llama.cpp CPU vs llama.cpp Vulkan (token 12): MoE top-8 routing near-ties make any numeric difference visible.
  All outputs are coherent continuations.
- **wllama: N/A** — wasm32 with one memory (4 GiB max; the model needs 22 GB) and its llama.cpp has no qwen4exp.
  **llm.asm: N/A** — Qwen3 dense models only.
