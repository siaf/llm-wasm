# Cross-machine coordination

The plan and work board for the machines that optimize and verify llm.wasm on `main` at the same time. Kept apart from
[STATUS.md](STATUS.md) to avoid merge conflicts. Every machine pulls and re-reads this file before starting an item and
before every push.

## Machines

| machine | arch | GPU / WebGPU | role |
|---|---|---|---|
| **AMD laptop**: Ryzen AI 7 PRO 350 | x86-64, AVX-512 | Radeon 860M iGPU (Vulkan) | main development, x86 performance |
| **M4 Max Mac**: Apple M4 Max, 128 GB | ARM64 (relaxed-dot probe `signed`, `relaxed_signed` kernel) | 40-core GPU (Metal) | ARM correctness, Apple / Metal tuning, Safari |
| Intel + RTX 4090 laptop (later) | x86-64 | RTX 4090 Laptop, 16 GB (Vulkan / D3D12) | profile `4090` (expert offload) |

## Ownership (user-approved)

- **Mac:**
  - Apple / Metal-specific WebGPU tuning (WebGPU prefill, Qwen4 WebGPU decode), selected by adapter detection or the
    load-time autotune so other GPUs keep their current paths;
  - adaptive or automatic-off MTP speculative decoding;
  - Safari's automatic thread choice;
  - ARM correctness.
- **AMD:** the shared wasm CPU kernels (`src/wat/*.wat`, `scripts/gen-kernels.mjs`) and x86 performance. The Mac does not
  change shared WAT kernels for performance; ARM correctness fixes stay platform-neutral.
- **Shared WGSL / JS** (`src/js/webgpu*.js`, `engine.js`, `model.js`, ...): minimal commits, and the commit message states
  the expected impact on the other machines.

## Work board

| item | owner | status | commit | notes |
|---|---|---|---|---|
| ARM correctness: descriptor, layer records, qualification scratch zeroed | Mac | done | `3d234fe`, `778d2f2`, `182a6e5` | dirty arena memory on ARM after `qualifySignedKernel` |
| Safari OPFS download (`write(view)` writes the whole buffer) | Mac | done | `ee78aac` | |
| WebGPU Qwen4 without the MTP block (`output_norm`) | Mac | done | `df05d0c` | also affected expert offload (4090) |
| QSA top_k 16 WebGPU test on Metal | Mac | done | `22ffb0f` | second reference: llama.cpp Metal dump; same bounds |
| QSA long-context benchmark (Qwen4 at 2K–16K, QSA on / off, Chrome wasm + WebGPU, llama.cpp CPU + Metal) | Mac | in progress | | `scripts/depth-bench.mjs --browser --spec 0`, metal kind |
| WebGPU prefill on Metal (0.5–0.7× llama.cpp Metal) | Mac | claimed | | profile first; adapter- / autotune-selected |
| Qwen4 WebGPU decode on Metal (50 vs 73 tok/s) | Mac | claimed | | |
| MTP adaptive / auto-off at low acceptance | Mac | claimed | | 68 % acceptance on the kit prompt is slower than plain decoding |
| Safari automatic thread choice | Mac | claimed | | |
| a1: Safari fit state + Auto cap (models whose GPU + wasm footprint exceeds Safari's per-tab limit marked "Doesn't fit in Safari"; Auto budget capped; `web/safari-memory-probe.html`) | AMD | in progress | | picker / `gpu-memory.js` / `models.js`; the Mac measures the real limit with the probe page (row below) |
| b: Firefox WebGPU decode per readback (20.2 tok/s timer-bound): cheap wait-pattern check, then N greedy steps per readback (token id kept on the GPU), GPU sampler later | AMD | claimed | | shared WebGPU decode loop (`webgpu.js` generate path); vendor-neutral, keeps per-token readback for constrained decoding; will state Mac impact in the commit |
| d: Firefox storage quota preflight + clear error (estimate() check, persist(), "delete other models" / "load a local file instead") | AMD | claimed | | `model-cache.js`, picker / app UI |
| `?profile=m4-gpu` bench-kit subset (~10 min, WebGPU only: Qwen3-0.6B, Qwen3.5-0.8B, Qwen4) + "Mac to-do" list in `bench/RUNS.md` | AMD | claimed | | for the Mac to validate WebGPU tuning; the Mac can change the model list |
| Fused Qwen4 MoE decode dispatch (8 experts + shared expert in one dispatch per layer) | AMD offer | not started | | overlaps the Mac's "Qwen4 WebGPU decode on Metal" claim: **Mac decides** — AMD does it vendor-neutral if the Mac hands it over, else skipped |
| Subgroup reductions (matvec / softmax / norms) where `subgroups` is available | unassigned | | | overlaps the Mac's Metal tuning; AMD can measure on the Radeon iGPU if the Mac wants |
| Suggested for the Mac (unclaimed until confirmed): subgroup-matrix experiment (`chromium-experimental-subgroup-matrix`) | Mac? | suggested | | |
| Suggested for the Mac: measure Safari's per-tab memory limit with `web/safari-memory-probe.html` (sets the Safari budget constant of a1) | Mac? | suggested | | ~1 h, after a1 lands |
| Suggested for the Mac: Firefox-on-Mac checks (WebGPU decode after b, quota after d) | Mac? | suggested | | after b / d land |

## Protocol

1. `git pull --ff-only` before starting an item and before every push.
2. Claim an item by committing a board update (owner + `claimed`) before starting it. Respect the other machine's claims.
3. Fast-forward pushes only; never force-push `main`. Rebase local work. On a conflict in the other machine's area,
   stop and ask instead of resolving it in a way that drops their changes.
4. Each machine runs the full `npm test` before pushing.
5. Shared kernel changes need cross-architecture verification: the Mac checks ARM and x86 V8 under Rosetta 2 (no AVX,
   no FMA); AMD checks native x86.
6. Benchmarks are same-session A/B (before / after, repeated runs) and go to `results/` under the existing naming
   (`results/<kind>-<date>-*.json|md`, `.gitignore` allow-list).
7. Mark items `done` with their commit SHA.
8. A correctness failure on the other machine's architecture gets a new board row, not a silent fix in their area,
   unless the bug is platform-neutral.
9. Commits use the GitHub noreply identity of the repository owner (as on `main`); no pull requests.
10. Short form: pull before starting; claim an item by pushing this file first; never edit the other side's
    in-progress files; small commits; rebase, never force-push.
