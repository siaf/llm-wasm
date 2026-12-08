# Safari per-tab memory limit on the M4 Max (2026-12-08)

**Result.** Safari 27.2 on this 128 GB M4 Max closes a tab when its WebContent process passes **~16 GB** of physical
footprint. GPU buffers and wasm memory count alike.

The limit is not a constant across Macs. WebKit's `MemoryPressureHandler` (Source/WTF/wtf/MemoryPressureHandler.cpp)
gives an active (visible) process 15 GB on a 64-bit Mac with more than 16 GB of RAM, else 7 GB, plus 1 GB per page
in the process: ~16 GB here and ~8 GB on a Mac with ≤ 16 GB of RAM. Safari can't read the RAM size: no
`navigator.deviceMemory`. So llm.wasm's default Safari budget, `SAFARI_BUDGET_GB = 6` (75 % of 8 GB), stays the safe
default for every Mac. On this Mac the probe's **Use as the Safari budget** gives ~12–13 GB.

**Method.**
- `web/safari-memory-probe.html` in Safari, launched unattended with `open -a Safari
  'http://localhost:8080/web/safari-memory-probe.html?mode=<gpu|wasm|mixed>&start=1&label=…'`. The auto-start was
  added for this run (`be2292c`); it never restarts after a crash-reload.
- The page allocates in steps and saves each step to the kit server before the next one. The raw data is in
  `results/kit-browser-m4-safari-memprobe-*.json`.
- The footprint at the kill is from the macOS unified log (`com.apple.WebKit:PerformanceLogging`: the last
  `WebContent[pid] phys_footprint_mb` before `WebProcessProxy::didExceedActiveMemoryLimit … reason=ExceededMemoryLimit`).

| run | step / pause | allocated when killed | WebContent footprint at the kill |
|---|---|---:|---:|
| GPU buffers only | 256 MB / 300 ms | 17.75 GB | 18,301 MB |
| WebAssembly memory only | 256 MB / 300 ms | 22.75 GB | 23,353 MB |
| mixed (alternating) | 256 MB / 300 ms | 19.25 GB | 19,762 MB |
| GPU buffers only, slow | 128 MB / 1 s | **17.25 GB** | **17,709 MB** |

- **The check is periodic.** WebKit samples the footprint, so a page that grows quickly overshoots the limit: the
  fast runs were killed 1.5–7 GB past ~16 GB. A second fast pass (pseudo-random fills, local experiment, not
  committed) was killed at 17.2–31.3 GB footprints. A slow pass of that variant was killed at 16.9 GB.
- **The lower bound is what counts.** The slow passes and the smallest fast kill agree on ~16.5–17 GB, i.e. 16 GB
  plus the check's lag. That matches WebKit's 15 + 1 GB.
- **Compression doesn't matter.** Constant and pseudo-random fills give the same limit: the footprint counts the
  pages either way.
- **Consequence for the probe.** "Smallest maximum × 0.75" is sound only with the slow setting; the fast defaults
  overshoot and can suggest too much. Here: fast runs → 13 GB, slow run → 12.5 GB, WebKit formula → 12 GB.
