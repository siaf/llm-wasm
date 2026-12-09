# Sustained and long generation on the M4 Max (2026-12-09)

Data: `results/sustained-2026-12-09-m4.md` (+ `.json`). Command: `LLAMA_CPP_DIR=… caffeinate -dimsu node scripts/sustained.mjs
--tokens 2048 --runs 5 --window 256 --label m4`.

**Setup.**
- Apple M4 Max (128 GB), macOS 27.2, AC power, High Power Mode, main `7beada1`.
- Engines: llm.wasm CPU and WebGPU in Chrome 158; llama.cpp b13041 `llama-bench tg2048 -r 5`, CPU `-ngl 0` and Metal
  `-ngl 99`.
- Each engine block: 2048 greedy tokens after a 128-token prompt, 5 times back to back in one loaded engine; speculative
  decoding off.
- Foreign-CPU gate: a block started only after 60 s with no foreign process above 20 % CPU, and was rerun (up to 2
  retries) if one passed it during the block. macOS daemons (duetexpertd, mds_stores, Siri, airportd, launchd) tripped
  it 15 times. 3 blocks used up their retries on brief, mild hits and are flagged "contended". Their numbers match the
  consolidated run and the neighbouring rows.
- `pmset -g therm` reported no thermal or performance warning at any point.

**Method note.** Keep the display awake. An earlier attempt the same day ran after the user had been idle for about an
hour, with no display-awake assertion. llm.wasm in the headed Chrome window then ran at about half speed: 0.6B CPU
94–103 against 236 tok/s, WebGPU 166–170 against 298. This run held `caffeinate -dimsu` and logged the display
assertion and input idle time per block.

| model | engine | decode tok/s over 2048 tokens, median of 5 | llama.cpp, same machine | ratio | last / first run | within a run: last / first 256-token window |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | CPU | 236.0 | 169.1 | 1.40× | 0.93 | 0.62–0.65 |
| Qwen3-0.6B Q8_0 | WebGPU vs Metal | 297.5 | 328.8 | 0.90× | 0.96 | 0.82–0.95 |
| Qwen3.5-4B Q4_K_M | CPU | 59.4 | 62.4 | 0.95× | 0.94 | 0.86–0.90 |
| Qwen3.5-4B Q4_K_M | WebGPU vs Metal | 77.2 (contended) | 98.6 | 0.78× | 0.94 | 0.92–0.99 |
| Qwen4-35B-A3B UD-Q4_K_M | CPU | 46.4 (contended) | 44.1 (contended) | 1.05× | 1.06 | 0.82–1.00 |
| Qwen4-35B-A3B UD-Q4_K_M | WebGPU vs Metal | 70.9 | 70.8 | 1.00× | 0.99 | 0.96–1.03 |

**Findings**
- **No thermal throttling.** Back to back, llm.wasm keeps 93–106 % of its first run's throughput, and llama.cpp
  87.5–100 %. The largest drop is llama.cpp Metal on Qwen3.5-4B, 106 → 93 tok/s.
- **Long generations.** Over 2048 tokens llm.wasm stays at 0.9–1.4× llama.cpp CPU and 0.78–1.0× Metal, the same as
  the 128-token kit numbers. Qwen4 WebGPU equals Metal at 70.9 vs 70.8 tok/s.
- **Decode slows as the context grows.**
  - Qwen3-0.6B on the CPU loses about 35 % between the first and last 256 tokens: attention over up to 2K keys
    dominates a model this small.
  - WebGPU loses 5–18 %.
  - Qwen3.5-4B and Qwen4 lose 0–18 %; most of their layers are recurrent or sparse (QSA), so their cost hardly grows.
