# Cross-machine coordination

Roles, lanes, backlog and per-machine status for the machines that optimize and verify llm.wasm on `main` at the same
time. Kept apart from [STATUS.md](STATUS.md) to avoid merge conflicts; kit profiles are in [RUNS.md](RUNS.md). Pull and
re-read this file before starting an item and before every push.

**Roadmap status:** maintenance mode (user direction). New items need evidence of a meaningful user-facing gain;
optional experiments are parked (see Parked under the backlog).

## Roles

- **Leader:** the Mac-hosted coordinator session, for now. Owns the backlog, assignments, priorities, acceptance and
  conflict resolution. A board-keeper session applies its decisions here and makes mechanical updates (done SHAs,
  verification rows, formatting); it never assigns or reprioritizes on its own.
- **Workers:** one session per machine. Work only on backlog items assigned to your machine. Ask questions and propose
  items in your own section; don't self-assign without the leader's approval.
  **Exception:** an urgent, platform-neutral correctness fix with a regression test may land at once; add a backlog row
  with its SHA in the same push.

| part of this file | edited by |
|---|---|
| Roles, lanes, gate, protocol; backlog rows, machine, priority | leader (via the board keeper) |
| a machine's section | that machine's worker |
| status and commit / results of a backlog row | the machine it is assigned to |
| a column of the verification table | the verifying machine |

## Machines and lanes

Shared WGSL / JS (`src/js/webgpu*.js`, `engine.js`, `model.js`, ...): minimal commits, and the commit message states the
expected impact on the other machines. Vendor-specific tuning is selected by adapter detection or the load-time
autotune, so other GPUs keep their current paths.

### AMD laptop

- **Hardware:** Ryzen AI 7 PRO 350, x86-64 with AVX-512; Radeon 860M iGPU (Vulkan / D3D12 WebGPU); Windows + WSL2.
- **Owns:** the shared wasm CPU kernels (`src/wat/*.wat`, `scripts/gen-kernels.mjs`) and x86 AVX-512 performance;
  Radeon / Vulkan WebGPU checks; native x86 verification of shared-kernel changes.
- **Status:** done: P-amd-1 (`92c26fd`), Safari limit text (`0890ffd`), kit `persist()` race + `m4-gpu` (`c0397a3`), best settings AMD (`d17c643`), UI HF-search test (`0d3fde9`), `run_js` flaky test (`37759d3`); done, verifying: a1 / b / d, P-amd-2 (`077743c`, Mac: real Safari). Full `npm test` at `0892b94`: 454 pass / 0 fail / 1 skip. Optional P3s done: `exp/subgroup-matvec` on the Radeon (no gain, don't land), subgroup-matrix (not offered on D3D12). CPU gap on Qwen3.5 Q4_K_M / K-quant prefill (P2, `636870c`): closed by the leader, no code change. In progress: Safari picker fix (P2); next: docs consistency (P3).
- **Questions for the leader:** none.
- **Proposals:** none open (P-amd-2 approved, P3 in the backlog).

### M4 Max Mac

- **Hardware:** Apple M4 Max, 128 GB unified memory; ARM64 (relaxed-dot probe `signed`, `relaxed_signed` kernel); 40-core
  GPU (Metal WebGPU); Chrome, Safari 27, Firefox; x86 V8 under Rosetta 2 (no AVX, no FMA). Also hosts the leader.
- **Owns:** Apple / Metal WebGPU tuning chosen by adapter detection or autotune (WebGPU prefill, Qwen4 WebGPU decode);
  adaptive or auto-off MTP; Safari (automatic thread choice, the Qwen4 per-tab memory limit); ARM correctness and
  verification. Doesn't change shared WAT kernels for performance.
- **Status:** done today: D3D12 fix, MTP adaptive (+ deterministic tests `4f936b4`), Firefox checks, best settings guide, Qwen4 GPU-table hint, prefill autotune bm32, Safari threads, consolidated M4 run (`4c362b9`). Subgroup reductions (branch `exp/subgroup-matvec`) and the subgroup-matrix experiment done, measurement only. Largest Qwen4 on 128 GB (`e687ed8`), n-gram table check + Q5_1 (`b4e420f`), P-amd-2 Safari gate (`254b68e`). ARM verification: main through `78aca53` (no WAT / WGSL changes since `89ef758`; AMD code commits covered by the full ARM `npm test` 357 / 0). Queue empty: idle.
- **Questions for the leader:** none.
- **Proposals:** none open (P-mac-1 approved, in the backlog).

### Intel + RTX 4090 laptop (joining soon)

- **Hardware:** Windows; Intel mobile x86-64, assumed AVX2 without AVX-512 / VNNI until this section reports the actual
  CPU features; RTX 4090 Laptop GPU, 16 GB VRAM (D3D12 / Vulkan WebGPU); Chrome + Edge.
- **Reported features:** to fill in (CPU model, AVX2 / AVX-VNNI / AVX-512, cores, RAM; GPU driver; WebGPU adapter and
  features per browser; `npm test` result and SHA).
- **Owns:** the `4090` kit profile (Chrome + Edge, native llama.cpp CUDA and Vulkan); x86 AVX2-only verification (V8 may
  lower relaxed SIMD differently without AVX-512 / VNNI); NVIDIA WebGPU (D3D12) tuning; Qwen4 expert offload at a
  16 GB VRAM budget.
- **Status:** not joined yet.
- **Questions for the leader:** none.
- **Proposals:** none.

## Cross-architecture acceptance gate

A change to shared WAT (`src/wat/`, generated kernels), WGSL or JS hot paths counts as **done** only after the other
architectures verify it, each at that SHA or later: `npm test`, plus the targeted test or bench for the change.

| verifier | checks |
|---|---|
| Mac | ARM64, and x86 V8 under Rosetta 2 (no AVX, no FMA) |
| AMD | native x86 with AVX-512 |
| Intel (once joined) | x86 AVX2 without AVX-512, and NVIDIA WebGPU |

Until then the backlog row reads `done, verifying`. Each verification goes in the table below (machine, SHA tested).
Performance claims need same-session A/B data under `results/` (`results/<kind>-<date>-*.json|md`, `.gitignore`
allow-list).

| change | SHA | Mac (ARM + Rosetta) | AMD (AVX-512) | Intel (AVX2 + NVIDIA) |
|---|---|---|---|---|
| ARM correctness: descriptor, layer records, qualification scratch (`model.js`, `features.js`) | `3d234fe`, `778d2f2`, `182a6e5` | author | ✓ at `ee78aac`: `npm test` 425 / 0 fail; relaxed-dot `unsigned-b`; CPU + WebGPU A/B within noise | pending (after join) |
| MTP adaptive speculative decoding (`speculative.js`, `engine.js` option); stall-robust estimates; deterministic mock tests | `6c9bf88`, `5f5133e`, `4f936b4` | author: ARM `npm test` 373 / 0 fail; mock-backend policy tests now on an injected clock (`4f936b4`: 10 / 10 under a 16-process CPU burn); Qwen4 wasm + WebGPU: adaptive greedy = plain | ✓ at `40831fd`: Qwen4 adaptive keeps MTP where faster (wasm 13.6 vs 12.0 tok/s off, WebGPU 13.1 → 14.4), tokens identical; `npm test`: the WebGPU-like adaptive mock test failed once under full-suite load (`drafts 91`; wall-clock spin margin 5 vs 4 ms), passes 5 / 5 alone (`results/kit-2026-12-08-amd-gate-mtp-tiles.md`). `5f5133e` at `7a85ea6`: `npm test` 448 / 2 fail, both under full-suite load: the new "occasional stalls … do not switch drafting off" test (`speculative.test.js:57`, passes 5 / 5 alone, 0 / 6 under a 16-process CPU burn) and a UI HF-search timeout (passes alone). The adaptive mock tests fail under the full AMD suite in 2 of 2 runs: Mac, please make them clock-independent (injected timings). Leader: Mac P1 (backlog); until it lands AMD treats these two tests as known flaky, not blocking its pushes; pending: `4f936b4` (injected-clock mock tests, AMD P1 gate sweep); `4f936b4` at `aa7a3f0`: `npm test` 453 / 0 fail; `speculative.test.js` 10 / 10 under a 16-process CPU burn | pending (after join) |
| Thread autotune: pools ≤ 8 try all of the pool for decode (`engine.js` tuneCandidates, tune cache v3) + WebGPU tune cache v3 | `e3ff671`, `fe63afe` | author: ARM `npm test`; unit test; Safari A/B +65 % decode | ✓ at `7a85ea6`: `tuneCandidates(16)` = the old candidates (decode 1–8, prefill 8 / 12 / 16), so 16-thread pools are unchanged by construction; `npm test` as in the row above | pending (after join): an 8-thread browser picks the faster count |
| WebGPU prefill autotune candidate f16 32×64×32 (`webgpu.js` mmC) | `1d84b4b` | author: ARM `npm test` 370 / 0 fail; M4 picks it for Qwen3-0.6B Q8_0 only | ✓ at `40831fd`: Radeon keeps int8 64×128×32 (f16 32×64×32 not picked); prefill unchanged (0.6B pp128 1721 → 1692, pp512 1587 → 1597; 0.8B 1363 → 1363, 1454 → 1438); re-check at `aa7a3f0` (tune cache v3, fresh profile, 2 passes): same pick (int8 64×128×32), prefill 0.6B pp128 1711–1713, pp512 1580–1617; 0.8B 1358–1377, 1467–1474 | pending (after join) |
| `gpu.pleTable` D3D12 fix (explicit false first, device-derived buffer cap) | `c7fb645` | author: ARM `npm test` 369 / 0 fail; 6-buffer kernel test; Qwen4 at 2 GiB binding: deep-equal | ✓ at `e87c5b8`: `npm test` 446 / 0 fail (the pleTable test passes); Qwen4 `pleTable: true` on the 860M (D3D12): 6 buffers, decode 13.2 → 16.0 tok/s, greedy identical (`results/kit-2026-12-08-amd-ple-table.md`) | pending (after join) |
| `gpu.pleTable` default `'auto'` (`webgpu-ple.js` pleTableDecision, `webgpu.js` budgetKnown) | `2951a52` | author: ARM `npm test` 360 / 0 fail; decision unit test; M4 Chrome: No limit → on, 15 GB → offload, off, Auto (unified) → off | ✓ at `e87c5b8`: decision unit test passes; app default (Auto) → off ("GPU memory size unknown"); "No limit" → on (6 buffers); table-off decode unchanged vs `89ef758` | pending: auto off under the 15 GB budget (expert offload); `pleGather` kernel test |
| Qwen4 PLE table on the GPU, opt-in `gpu.pleTable` (`webgpu-ple.js` lazy, `webgpu.js` step / speculate condition, `engine.js` option) | `0885cb5` | author: ARM `npm test` 359 / 0 fail; kernel test = CPU reader (synthetic, 4 buffers); Qwen4 logits deep-equal | ✓ at `e87c5b8`: `pleGather` kernel test passes on the Radeon (D3D12); Qwen4 logits test passes after `c7fb645` | pending (after join) |
| PLE rows: one multi-range HTTP request per decode token (`model.js` httpSource / multiSource `readMany`, `ple.js`, `scripts/serve.mjs`) | `e02977a` | author: ARM `npm test` 357 / 0 fail; Rosetta `ple-reads` 6 / 0; Chrome / Firefox / WebKit reads identical | ✓ at `89ef758`: `npm test` 435 / 0 fail (`ple-reads` incl.); Qwen4 kit A/B decode WebGPU (860M) 10.5 → 12.7 tok/s, wasm 11.0 → 12.5; prefill unchanged (`results/kit-2026-12-08-amd-ple-reads.md`) | pending (after join) |
| WebGPU Qwen4 without the MTP block (`webgpu.js`) | `df05d0c` | author | ✓ at `22ffb0f`: `npm test` 430 / 0 fail | pending (after join; expert offload) |
| a1: Safari fit state, load-time tab-memory check (`engine.js`, `tab-memory.js`, `gpu-memory.js`, `models.js`) | `f8514fb` | ✓ ARM `npm test` at `0d8e1ad` (357 / 0 fail); ✓ Safari 27.2: Qwen4 refused ("Doesn't fit in Safari", no tab crash), probe run (`results/kit-2026-12-08-m4-safari-memprobe.md`) | author | pending (after join) |
| b: WebGPU readbacks poke polled devices (`mapPoller`, `gpu.mapPoll` auto), opt-in multi-step greedy decode (`webgpu.js`, `webgpu-offload.js`, `engine.js`), kit timer-bound flag | `f3d3064` | ✓ ARM `npm test` at `c7fb645` (369 / 0 fail), Rosetta related unit tests 15 / 0; Firefox 161 on the Mac: decode 0.6B 20.2 → 315–318, 0.8B 20.2 → 281–310, Qwen4 10.0 → 56–61 tok/s, never timer-bound, `mapPoll` on (probe 40–100 ms, poked ~0.9 ms); Chrome on Metal unchanged (`results/kit-2026-12-08-m4-firefox-checks.md`) | author | pending (after join): Chrome + Edge on NVIDIA unchanged, expert-offload maps |
| d: storage quota preflight + quota error (`storage-quota.js`, `model-cache.js`, app UI, kit OPFS clean-up) | `2568e2a` | ✓ ARM `npm test` at `c7fb645`, Rosetta `model-cache` tests; kit in Firefox 161 with `persist()` denied: the six OPFS models (~11 GB) complete, no `Quota exceeded`; app preflight (Gecko, Qwen4 from HF): "needs 36 GB, this browser allows this site 11 GB" in 71 ms, nothing written, Grant → fits (11 → 998 GB). Finding: the kit's `persist()` prompt blocks unattended `auto=1` runs in a fresh Firefox profile (suggest a timeout race) | author | pending (after join) |
| P-amd-2: RAM-dependent Safari budget (`tab-memory.js`, Settings "Mac memory (RAM)", `models.js`) | `077743c` | ✓ at `36f67b0`, real Safari 27.2 on the 128 GB M4 Max, fresh origin per pass (`.ab` harness page: `tabMemoryLimit`, picker `fitState`, `createEngine` WebGPU from HTTP ranges): default → 6 GiB: Qwen3-14B Q6_K (needs ~12.4 GB) refused with tab-memory, Qwen3.5-4B Q8_0 loads (87 tok/s); Mac RAM 128 → 12 GiB ("Mac RAM 128 GB: set by you", limit "~16 GB with 128 GB of RAM"): the 14B loads and generates on WebGPU (13.9 tok/s, tab survives, WebContent peak ~12 GB), Qwen4 refused with the new text; RAM 128 + measured 10 → measured wins, 14B refused. Finding (reported to the leader): the picker's `fitState` marks dense models over 4 GB 'bad' ("lacks multi-memory") in Safari before the tab check, so they stay unselectable there although WebGPU runs them | author: unit + UI tests (Safari UA) | n/a (WebKit only) |
| Qwen4 n-gram table type check in the header phase (`ple.js` checkPleTable, `engine.js`) + Q5_1 row dequantization (`quants-ref.js`) | `b4e420f` | author: ARM `npm test` 357 / 0 fail; Rosetta x86: `test/ple-reads.test.js` + the Q5_1 / IQ4 oracle tests pass; UD-Q5_K_XL on M4 Chrome WebGPU + wasm vs llama.cpp | ✓ at `e445609`: `ple-reads` 9 / 0, Q5_1 oracle (`qwen4.test.js`) 1 / 0, size OK; full `npm test` 454 pass / 1 fail / 1 cancelled, both unrelated load timeouts in a slow run (820 s: OPFS abort/resume at 120 s, picker screenshots), each passes alone | pending: same |

## Backlog

Status: `proposed` (awaiting the leader) · `assigned` · `claimed` (taken before the leader model; stands unless the
leader reassigns) · `in progress` · `done, verifying` · `done` · `declined`. Priority: P1 now, P2 next, P3 later, `—` not set.

| item | machine | pri | status | commit / results | notes |
|---|---|---|---|---|---|
| Adaptive-MTP mock tests clock-independent (`speculative.test.js`): inject timings or a fake clock instead of wall time | Mac | P1 | done, verifying | `4f936b4` |
| `gpu.pleTable` on D3D12: AMD's `npm test` fails ("gpu.pleTable: logits identical …"): D3D12's 2 GiB binding limit → 6 chunks > max 4, checked before the mode | Mac | P1 | done, verifying | `c7fb645` | done: explicit `false` reported first; table-buffer cap = `maxStorageBuffersPerShaderStage` − 3 (the backend requests ≤ 10: up to 7 buffers, D3D12 needs 6); tests: unit (2 GiB limit simulated), kernel test over 6 buffers; M4: Qwen4 with `gpu.maxBinding` 2 GiB → 6 buffers, logits deep-equal, 72 tok/s. AMD: please rerun. Assignment: check the explicit mode before capability limits (`false` → "gpu.pleTable: false"); replace the hard max of 4 chunks with a device-derived limit (`maxStorageBuffersPerShaderStage` minus the kernel's other bindings) if small, else keep 4 and record the reason in `engine.info` and docs. Low practical impact (Qwen4 only; the 4090 offloads). Gate: AMD re-verifies |
| P-mac-1: `gpu.pleTable` default `'auto'` for Qwen4 WebGPU: on only when the full GPU footprint, including the 11.5 GB table, fits the budget with headroom; never with expert offload or in Safari; explicit settings win | Mac | P2 | done, verifying | `2951a52` | leader-approved; builds on `0885cb5`. Auto needs a known budget: explicit `gpu.budgetBytes` (incl. "No limit") or a size estimate; unified / unknown estimates stay off (app default on Macs and the AMD 860M), 10 % headroom. Leader: keep auto conservative — with the app's default Auto budget it stays off when the GPU size is unknown (unified memory, AMD); nothing guessed from `navigator.deviceMemory`. M4: kit `m4` (No limit) on, 15 GB budget → offload, off. Gate: AMD and Intel verify that auto stays off where the table doesn't fit (`engine.info.gpu.pleTable.reason`) |
| WebGPU prefill tiles bk64 and bm32 as load-time autotune candidates (each device picks them only when they measure faster) | Mac | P3 | done, verifying | `1d84b4b` | bm32 added (`1d84b4b`, +6.3 % on Qwen3-0.6B prefill); bk64 not added: no clear same-session win, and autotune would choose it on 2B / 4B without evidence (leader accepted). Data in `results/prefill-2026-12-08-m4-webgpu.md`. Gate: AMD / Intel check the pick and prefill; Mac order 2 (leader) |
| MTP adaptive / auto-off at low acceptance | Mac | P2 | done, verifying | `6c9bf88`, `results/kit-2026-12-08-m4-mtp-adaptive.md`, `5f5133e` (stall-robust estimates) | finished before the leader's reorder (tested and committed when the P1 arrived; pushed with the P1 fix). Adaptive by default (`generate({ speculative: 'always' })` drafts every step): ms per token of both modes, plain probes with backoff, drafting stops once a cycle costs ≥ 2 plain steps. Kit A/B (always → adaptive): WebGPU 62.4 → 70.4 tok/s (= MTP off: with the GPU PLE table a cycle costs ~2.2 steps), wasm 49 → 53 (noisy; drafting kept, it wins on wasm); identical tokens |
| Safari automatic thread choice | Mac | P3 | done, verifying | `e3ff671`, `results/kit-2026-12-08-m4-safari-threads.md` | Safari reports 8 threads on the 16-core M4 and its SIMD128 decode is compute-bound; the autotune stopped at half the pool (4). Pools ≤ 8 now also try 6 / 8: Safari Qwen3-0.6B decode 119–124 → 193–209, 1.7B 34–36 → 59–60 tok/s (same-session A/B, fresh tuning per pass). Tune cache v3. Also `fe63afe`: WebGPU tune cache v3 so the bm32 candidate gets measured. Gate: AMD / Intel no change at 16 threads; 8-thread machines may pick 6 / 8 |
| a1: Safari fit state + Auto cap (models whose GPU + wasm footprint exceeds Safari's per-tab limit marked "Doesn't fit in Safari"; Auto budget capped; `web/safari-memory-probe.html`) | AMD | P1 | done, verifying | `f8514fb` (+ `d7ab439`: Qwen4 wasm test timeout covers the heavy-lock wait) | picker / `gpu-memory.js` / `models.js`; the Mac measures the real limit with the probe page. Mac: probe auto-start `?mode=…&start=1` added to the a1 page (`be2292c`; leader confirmed the approval: minimal, harness-only, avoids changing a Safari security setting; not a lane violation). Measured limit ~16 GB on the 128 GB M4 (WebKit: 15 + 1 GB per page above 16 GB RAM, 7 + 1 GB otherwise), not ~8 GB: suggest AMD fix the `tab-memory.js` comment and the "~8 GB" text (`SAFARI_TAB_LIMIT_GB`: "~8–16 GB depending on the Mac's RAM"); keep the default budget at 6 GB (Safari can't read the RAM size) |
| P-amd-2: RAM-dependent Safari budget (WebKit: 15 + 1 GB per page above 16 GB of RAM, else 7 + 1 GB) → 12 GB on Macs with > 16 GB | AMD | P3 | done, verifying | `077743c`: Settings → "Mac memory (RAM)" (WebKit only) → 12 GB above 16 GB of RAM, else 6 GB; probe-measured budget still wins; texts say "Mac RAM 128 GB: set by you"; unit + UI tests (Safari UA) | leader-approved: only when the RAM size is measured or user-set, else the 6 GB default; the UI says where the value comes from (e.g. "Mac RAM: set by you"); ≥ 4 GB headroom below the kill threshold (probe overshoot 17–23 GB). Gate: the Mac verifies in real Safari with the probe page and a model just under the budget |
| Safari picker: dense models > 4 GB marked 'bad' (`web/models.js` fitState: "one WebAssembly memory … lacks multi-memory") before the tab-budget check, and `picker.js:153` disables Use: Qwen3.5-4B Q8_0 and Qwen3-14B Q6_K can't be picked though Safari runs them on WebGPU (87 / 14 tok/s); P-amd-2's 12 GB budget has no effect for dense models. Fix: with WebGPU available, treat them as GPU-runnable (tab-budget check) instead of 'bad' | AMD | P2 | in progress | | found by the Mac's P-amd-2 gate (`254b68e`). Gate: the Mac verifies in Safari |
| Docs consistency: confirm the AMD laptop's RAM (report v1: 64 GB DDR5 SO-DIMM; Qwen4 summary: 56 GB LPDDR5X); refresh the stale AMD reference column in the M4 consolidated report (best-of across sessions, e.g. 69.3 vs 64.4); replace or remove the ~47 Dec 6–7 SHAs cited in docs that don't resolve on main (history rewritten before publishing), where practical | AMD | P3 | assigned | | found by the white paper draft |
| b: Firefox WebGPU decode per readback (20.2 tok/s timer-bound): cheap wait-pattern check, then N greedy steps per readback (token id kept on the GPU), GPU sampler later | AMD | P2 | done, verifying | `f3d3064`: Firefox 20.0 → 107.3 tok/s (0.6B), 20.0 → 82.3 (0.8B), Chrome unchanged; `results/readback-2026-12-08-*` | shared WebGPU decode loop (`webgpu.js` generate path); vendor-neutral, keeps per-token readback for constrained decoding; states Mac impact in the commit; gate applies. Also the kit: record wall-clock decode alongside, so timer-bound numbers (exactly 20.2 / 10.0 tok/s in Firefox) are flagged |
| d: Firefox storage quota preflight + clear error (estimate() check, persist(), "delete other models" / "load a local file instead") | AMD | P2 | done, verifying | `2568e2a`: preflight (estimate() vs size + margin) before any byte is written, "needs X GB, this browser allows Y" + delete / persist / local file; kit persist() + OPFS clean-up | `model-cache.js`, picker / app UI. Also the kit: OPFS `Quota exceeded` in Firefox after ~6.8 GB; request `persist()` or drop the OPFS copies of finished models between kit models |
| i1: report CPU features (AVX2 / AVX-VNNI / AVX-512) and run `npm test` | Intel | P1 | assigned | | first; fills the Intel section; P-amd-1 landed (`92c26fd`): i2 unblocked; pull first |
| i2: `4090` kit profile: Chrome + Edge, native llama.cpp CUDA and Vulkan | Intel | P1 | assigned | | after i1; [RUNS.md](RUNS.md); P-amd-1 landed (`92c26fd`): i2 unblocked; pull first |
| i3: AVX2 relaxed-SIMD correctness (kernel tests, relaxed-dot probe result without AVX-512 / VNNI) | Intel | P1 | assigned | | after i1 |
| i4: Qwen4 expert offload benchmark at a 15 GB budget | Intel | P2 | assigned | | after i2 |
| i5: Best settings guide: review and extend the Intel / 4090 section | Intel | P3 | assigned | | after i2 and the Mac's version |
| Fused Qwen4 MoE decode dispatch (8 experts + shared expert in one dispatch per layer) | AMD offer | — | declined | | resolved (leader): folded into the Mac's Qwen4 WebGPU decode item, one owner for that path |
| Qwen4 n-gram table type: validate at load (fail early with a clear error) + Q5_1 in `dequantRow` so UD-Q5_K_XL runs | Mac | P2 | done, verifying | `b4e420f` | header-phase `checkPleTable` (163 ms instead of a 23–43 GB load) + Q5_1 `dequantRow` (gguf-py oracle fixture); UD-Q5_K_XL smoke vs llama.cpp Metal: WebGPU 141/144, wasm 137/144 (`results/quant-2026-12-08-m4-qwen4-largest.md` follow-up). GPU Q8_0 table parked in `docs/future-ideas.md` (leader). Gate: AMD and Intel |
| Model-quality evals: OpenAI-compatible llm.wasm eval endpoint; lm-evaluation-harness tasks (e.g. GSM8K, MMLU-Pro subset, IFEval) against llm.wasm and llama-server; KL divergence / top-1 agreement vs llama.cpp | Mac (session "Qwen quality evals") | P2 | in progress: Minimal matrix running (fidelity on all models + Qwen4 tasks at half limits); Core / All deferred (user) | `c6f90d1`, `results/eval-2026-12-08-m4-summary.md` | Mac lane, owned by a separate Mac session, which adds or updates this row. Heavy runs sequenced by the leader after "Largest Qwen4 on 128 GB" (row above). How to run: [docs/evals.md](../docs/evals.md). Qwen3-0.6B / Qwen3.5-0.8B: KL to llama.cpp at its own Metal-vs-CPU floor (1.1–1.3×, top-1 ≥ 96.9 %); lm-eval smoke scores equal within noise |
| White paper on our benchmarking and progress (draft for user review first) | Mac (session "White paper") | P2 | assigned |  | Mac lane, owned by a separate Mac session, which updates this row; doc fix-ups include the README module size range ("23–64 KB" vs the Qwen4 module at 75.1 KB) |
| Measurement gaps (user-approved): (1) WebLLM / transformers.js comparison; (2) Mac memory footprint and load time, incl. darwin support in `procmon.mjs`; (4) sustained and long-generation runs | Mac | P2 | assigned | | after the eval finishes |
| Tokenizer and large-HTML pages (user request): (1) JS tokenizer cost: encode throughput up to ~256K tokens, super-linear checks, share of TTFT, main-thread blocking, vs llama.cpp and HF tokenizers; (2) large-HTML use cases from `docs/future-ideas.md`: gist, Q&A, JSON extraction on 50 KB–2 MB pages; extraction → tokenize → prefill → TTFT breakdown across models and backends, plus llama.cpp TTFT | Mac (session "Tokenizer and HTML pages") | P2 | assigned | | Mac lane, owned by a separate Mac session, which updates this row. A WASM or faster-JS tokenizer only with evidence and leader approval (shared engine code: gate applies). Measurement windows sequenced by the leader after the running eval |
| Browser-agent readiness (Qwen4): audit llm.wasm's capabilities for an embedding browser host; agent benchmark (BrowserGym / MiniWoB++, accessibility-tree observations) with Qwen4 via llm.wasm vs llama-server: success rate, per-step latency, failure taxonomy | Mac (session "Browser agent readiness") | P2 | assigned | | Mac lane, owned by a separate Mac session, which updates this row. Measurement windows sequenced by the leader |
| Test robustness: without a local `models/Qwen3-0.6B-Q8_0.gguf`, 3 tests in `test/ui.test.js` fail instead of skipping (line 196 hard-codes the `/models/` settings key although it computes `localModel`); skip cleanly when the asset is missing and use the computed path | Mac | P3 | assigned | | found by the White paper session at `c75187d`; also fails on a clean `29fdcbe` |
| Subgroup-matrix experiment (`chromium-experimental-subgroup-matrix`) | Mac | P3 | done, measurement only; leader accepted: revisit when Chrome ships subgroup-matrix without the flag | `results/subgroup-matrix-2026-12-08-m4.md`, `scripts/gpu-sgmat-bench.mjs` | Metal offers 8×8×8 f32→f32 and f16→f16 only (mixed f16→f32 rejected); best f32 tiles +10–54 % TFLOPS over the autotuned prefill matmul; est. prefill 0.62–0.63× → 0.74–0.80× of Metal; needs `--enable-unsafe-webgpu` today |

### Parked (optional experiments and roadmap gaps without an owner; maintenance mode)

Items the user may revisit later; not scheduled.

| item | machine | notes |
|---|---|---|
| Optional: measure `exp/subgroup-matvec` on the Radeon (wave32 / 64) and NVIDIA, same-session A/B; propose landing only if autotune picks it with a clear gain on that GPU | AMD, Intel | `results/subgroup-matvec-2026-12-08-amd.md`: Radeon (subgroups 32–64): autotune picks add / xor in 3 of 6 loads, decode within noise (0.6B 105 vs 102–106, 0.8B 86–88 both, Qwen4 15.9–16.0 both): don't land; Intel after i2; from the Mac's subgroup reductions (done, no code change on Metal); AMD: no gain on the Radeon, don't land; Intel half optional (leader) |
| Optional: run `scripts/gpu-sgmat-bench.mjs` (Chrome `--enable-unsafe-webgpu`) on Vulkan / D3D12: does the adapter offer mixed f16→f32 subgroup-matrix, and what does it gain over the autotuned prefill matmul; measurement only | AMD, Intel | `results/subgroup-matrix-2026-12-08-amd.md`: not offered on the Radeon (Chrome 158 D3D12, `--enable-unsafe-webgpu`; Vulkan flags tried): no configs; Intel after i2; script landed (`4a338b8`, `results/subgroup-matrix-2026-12-08-m4.md`); AMD: D3D12 doesn't offer subgroup-matrix; Intel half optional (leader) |
| Auto picks the measured best setup per model and device (e.g. CPU vs WebGPU decode for tiny models, the GPU table on unified memory) | — | proposal, optional (user); leader to assign |
| Energy efficiency: tokens per joule (`powermetrics` on the Mac) | — | measurement gap (3), roadmap, no owner yet |
| Low-end and mobile devices | — | measurement gap (5), roadmap; needs user hardware |
| Quality per quantization (Qwen4 Q4 vs Q8 tasks) | — | measurement gap (6), roadmap, no owner yet |
| ARM CPU decode gap: Qwen3.5-4B Q4_K_M CPU 0.81× llama.cpp CPU on the M4 (x86: 1.06–1.09×) | — | parked (leader): on Macs the recommended path is WebGPU (90.3 vs Metal 94.2), so little user-facing impact; a fix would touch shared WAT. AMD's hypothesis: compute-bound 4-bit decode unpack on ARM (3 ops per 2 dots), `results/kit-2026-12-08-amd-cpu-gap.md`. Pick up if ARM CPU decode matters (e.g. a Safari CPU path, ARM laptops without good WebGPU) |
| Benchmark statistical rigor: 5–10 interleaved runs per engine with warm-ups and cool-downs; each model's ratio as median with a 95 % bootstrap CI; A/A tests for the noise floor; a geometric-mean ratio per backend next to the per-model tables | — | roadmap (user: revisit later), no owner. Why: llama.cpp drifts across sessions (AMD decode ~12 %, AMD WSL2 prefill up to 35 %; M4 llama.cpp CPU Qwen4 decode 45.9 → 32.4 tok/s, −29 % within one day), so only same-session comparisons are trusted. Cost: ~3× benchmark time per machine |

### Done

| item | machine | commit | notes |
|---|---|---|---|
| ARM correctness: descriptor, layer records, qualification scratch zeroed | Mac | `3d234fe`, `778d2f2`, `182a6e5` | dirty arena memory on ARM after `qualifySignedKernel`; AMD verified, Intel pending |
| Safari OPFS download (`write(view)` writes the whole buffer) | Mac | `ee78aac` | |
| WebGPU Qwen4 without the MTP block (`output_norm`) | Mac | `df05d0c` | also affected expert offload (4090); AMD verified, Intel pending |
| QSA top_k 16 WebGPU test on Metal | Mac | `22ffb0f` | second reference: llama.cpp Metal dump; same bounds |
| Qwen4 WebGPU decode on Metal (50 vs 73 tok/s) | Mac | `e02977a`, `0885cb5` / `2951a52`; `results/kit-2026-12-08-m4-ple-reads.md`, `results/kit-2026-12-08-m4-ple-table.md` | leader accepted: 49.8 → 73.8 tok/s with the GPU table, = llama.cpp Metal 73.2. Fused MoE dispatch not pursued: the profile showed < 0.2 ms per token. Gate rows for the commits above stay open |
| Firefox-on-Mac checks (WebGPU decode after b, quota after d) + the Mac's gate verification of `f3d3064` and `2568e2a` | Mac | `e44c772`, `results/kit-2026-12-08-m4-firefox-checks.md` | b: Firefox WebGPU decode 20.2 → ~316 tok/s (0.6B), Qwen4 10 → 56–61, not timer-bound. d: no quota error over ~11 GB of OPFS models with `persist()` denied; preflight correct. Finding for AMD (kit): `persist()` prompt blocks unattended runs in a fresh Firefox profile (also Firefox 161's first-run modal, a harness issue) |
| Best settings guide (`docs/`, linked from the README): recommended backend, threads, GPU budget, `pleTable`, offload, speculative mode and ctx / QSA per machine class and model, split by prefill / decode / long context; each row cites a `results/` file and the llama.cpp comparison and gives the UI and API settings | Mac | `277facd`, `docs/best-settings.md` | M4 section measured; AMD section drafted from AMD's results (status per row; MTP and `pleTable` on the 860M marked expected); Intel / 4090 section expected only. AMD and Intel: review and extend your sections (backlog rows) |
| Qwen4 GPU-table hint: on an Apple / unified-memory adapter with the Auto budget, the UI shows one line: setting the GPU memory budget to "No limit" (or a size) enables the GPU table for ~20 % faster decode | Mac | `e8a44ee` | Settings budget hint for Qwen4 (loaded or selected) with Auto on a size-less unified GPU; UI test; follows P-mac-1 (`2951a52`), which keeps auto off there; Mac order 1 (leader) |
| P-amd-1: no real hostnames in results: the kit's `serve.mjs` results writer, `native-bench.mjs`, `kit-report.mjs` and anything else that writes a hostname (incl. the native results JSON) use the kit's `machine` label | AMD | `92c26fd`: `describeMachine({ label })`, serve.mjs writer / `/api/machine`, native-bench; guard test (no host name in tracked files; every result's `machine.hostname` = its label) | privacy; must land before Intel's first kit run (i2). `test/no-local-paths.test.js` fails on any hostname-like field that differs from the machine label |
| Consolidated M4 Max re-run: full `m4` kit + same-session native llama.cpp on one HEAD; updates the M4 section of `docs/best-settings.md` | Mac | `4c362b9`, `results/kit-2026-12-08-m4-consolidated-summary.md` | HEAD `ece7e80`; Chrome (2 passes), Safari, Firefox, llama.cpp CPU + Metal. Chrome decode: WebGPU 0.76–1.33× Metal (Qwen4 73.2 vs 72.7), CPU 0.81–1.33× llama.cpp CPU; prefill WebGPU 0.46–0.66× Metal. Guide M4 section + README M4 line updated |
| Safari limit text: `tab-memory.js` comment and `SAFARI_TAB_LIMIT_GB` text "~8 GB" → "~8–16 GB depending on RAM"; keep the 6 GB default budget | AMD | `0890ffd` (text only; the RAM-dependent budget formula: proposal P-amd-2) | from the Mac's probe (`198328e`, `results/kit-2026-12-08-m4-safari-memprobe.md`) |
| Kit: race `navigator.storage.persist()` against a ~2 s timeout at Start and continue without persistence (Firefox's permission prompt stalls unattended `auto=1` runs in fresh profiles) | AMD | `c0397a3`; the quota test (`0ece563`): per-phase deadlines + timings, 120 s; full suite at `d17c643`: passes, phases preflight 30 ms / write-error 10.1 s (0.4 s alone: I/O contention, no hang - the test never calls persist()) | evidence: `results/kit-2026-12-08-m4-firefox-checks.md` (`e44c772`) |
| `?profile=m4-gpu` bench-kit subset (~10 min, WebGPU only: Qwen3-0.6B, Qwen3.5-0.8B, Qwen4) + "Mac to-do" list in `bench/RUNS.md` | AMD | `c0397a3`: + autotune picks + per-kernel GPU profile; 5.5 min on AMD, baseline `results/kit-browser-amd-m4gpu-*` | for the Mac to validate WebGPU tuning; the Mac can change the model list |
| Best settings guide: review and extend the AMD section | AMD | `d17c643`: Qwen4 GPU n-gram table 13.2 → 16.0 (+24 s load), CPU-only Qwen4 row, Firefox, m4-gpu baseline | after the Mac's version lands |
| Subgroup reductions (matvec / softmax / norms) where `subgroups` is available | Mac | — (no code change; leader accepted); patch on branch `exp/subgroup-matvec` (`11c160d`), findings note `results/subgroup-matvec-2026-12-08-m4.md` (`421a4db`) | done, no code change: no clear win on Metal against the autotuned baseline (the earlier +3–6 % was against the untuned default) |
| Qwen4 wasm CPU decode vs llama.cpp (0.94× on the M4) | AMD | — (no code change; leader accepted); `results/kit-2026-12-08-amd-qwen4-wasm-decode.md`: same session wasm 12.3 (Auto: 2 decode threads) vs llama.cpp CPU 11.5–11.7 = 1.05–1.07×; the M4's 0.94× predates `e02977a` (M4 wasm 50.6 vs 45.9) | done, no code change: AMD same-session 1.05–1.07× llama.cpp CPU; M4 consolidated run 47.4 vs 35.7 ≈ 1.33× |
| UI HF-search test timeout (flaky under full-suite load): make it deterministic (mock the HF API or skip offline); if it is meant as a live-network test, label it so and exclude it from the push gate | AMD | `0d3fde9`: its HF traffic was already stubbed (fixed outcome); it hit Playwright's 30 s default waiting on one-at-a-time header checks under load (14 s alone): 120 s per wait, 240 s per test | from AMD's `npm test` at `7a85ea6` |
| Clear AMD's gate column: verify on native x86 AVX-512 every row still pending for AMD (now: `4f936b4` MTP injected-clock tests; `1d84b4b` re-check at HEAD; any newer Mac commits) and record each result with the SHA tested | AMD | `495e40a`; `aa7a3f0`: `4f936b4` and `1d84b4b` signed; every AMD gate cell signed (author rows excepted); newer Mac commit `c6f90d1` (evals tooling) covered by the full `npm test` (453 / 0) | leader |
| Largest Qwen4 on 128 GB | Mac | `e687ed8`, `results/quant-2026-12-08-m4-qwen4-largest.md` (+ `.json`) | leader accepted: Q8_0 (60 GB) is the largest that runs, on WebGPU and wasm (UD-Q8_K_XL too); not limited by wasm; the limits are RAM and the supported kernel types. Proposals: n-gram type check + Q5_1 approved (backlog); GPU n-gram table for Q8_0 declined (future idea, not a board item) |
| Flaky `run_js` "Uncaught 42" test: hits the 2 s sandbox timeout under full-suite load; make it robust without weakening the sandbox timeout (e.g. a longer timeout for that test, or measure from sandbox start) | AMD | `37759d3`: the time limit is armed when the child reports it starts the code (was: at the spawn, 2 s + 2 s allowance, so a > 4 s process start under load timed out); the start has its own 30 s deadline; limit unchanged; new timer test; full `npm test` 454 / 0 fail / 1 skip | from AMD's `npm test` at `077743c` (passes alone) |
| P-amd-2 gate: real Safari with the probe page and a model just under the budget (`077743c`) | Mac | `254b68e`; verified at `36f67b0` (verification table) | after "Largest Qwen4 on 128 GB"; record in the verification table; finding → AMD P2 picker fix |
| CPU (wasm) gap on Qwen3.5 Q4_K_M and K-quant prefill (shared WAT) | AMD | — (no code change; leader accepted); `636870c`, `results/kit-2026-12-08-amd-cpu-gap.md`: same session vs llama.cpp CPU on AMD: decode 0.96–1.16× on all 6 files (Qwen3.5-4B Q4_K_M 1.06–1.09×: the M4's 0.81× is ARM-specific; hypothesis for the Mac: compute-bound 4-bit decode unpack, 3 ops per 2 dots); prefill Q8_0 0.93–1.17×, K-quant 0.72–0.79× on Qwen3 1.7B as on Qwen3.5 2B / 4B (not DeltaNet). Profile 4B Q4_K_M: matmuls 87–90 % at 76–94 GMAC/s per thread (near in-cache kernel rates), DeltaNet + attention 8 % (a loop interchange would save ≤ 4 %, within noise), barriers 2 %; the gap is llama.cpp's 512-bit VNNI Q4_K GEMM (~120 vs ~88 GMAC/s per thread) | done, no code change: x86 decode 0.96–1.16× llama.cpp CPU; K-quant prefill 0.72–0.79× is a fundamental limit (WebAssembly 128-bit SIMD vs llama.cpp's 512-bit VNNI), recorded in `docs/best-settings.md` Notes. ARM decode gap parked |
| WebGPU prefill on Metal (0.5–0.7× llama.cpp Metal) | Mac | `results/prefill-2026-12-08-m4-webgpu.md` (+ `.json`, `scripts/gpu-prefill-sweep.mjs`; no code change, leader accepted) | done, no code change: the gap is fundamental under default WebGPU, with no matrix hardware access; matmuls 88–96 % of prefill GPU time at 3.6–8.3 TFLOPS (0.60–0.66× of llama.cpp Metal pp128), best option-selectable tile ≤ +6 % on one model only (`chromium-experimental-subgroup-matrix` needs `--enable-unsafe-webgpu`); tile sweeps (bm32, register tiles, f16 partial sums, bk64) ≤ 3–11 %, none a clear win → subgroup-matrix experiment stays P3 (needs `--enable-unsafe-webgpu` until Chrome ships it) |
| Measure Safari's per-tab memory limit with `web/safari-memory-probe.html` (sets a1's Safari budget constant) | Mac | `be2292c`, `results/kit-2026-12-08-m4-safari-memprobe.md` | ~16 GB WebContent footprint on the 128 GB M4 (slow probe: killed at 17.7 GB, the check samples periodically; fast runs overshoot to 18–23 GB). It matches WebKit's MemoryPressureHandler: 15 + 1 GB per page above 16 GB RAM, 7 + 1 GB otherwise, so the 6 GB default stays right for small Macs and the probe's "Use as the Safari budget" gives ~12–13 GB here. My earlier "~8 GB" (kit summary) misread a notification threshold; corrected |
| QSA long-context benchmark (Qwen4 at 2K–16K, QSA on / off, Chrome wasm + WebGPU, llama.cpp CPU + Metal) | Mac | `1ea504a`, `results/qsa-depth-2026-12-08-m4.json` | wasm: QSA flat 37.6→34.9 tok/s (dense 14.7 at 16K), ≥ llama.cpp CPU at 16K; WebGPU: QSA = dense on Metal (~52–56), llama.cpp Metal 67–72 |
| Verify the two pending gate rows (`3d234fe` / `778d2f2` / `182a6e5`, `df05d0c`) on native x86 AVX-512 | AMD | `db75a50` | tested at `ee78aac`, `22ffb0f`; recorded in the verification table |
| AMD in-flight items listed | AMD | `db75a50` | rows a1, b, d, `m4-gpu`; nothing else in flight |

## Protocol

1. `git pull --ff-only` before starting an item, before editing this file and before every push.
2. Work only on items assigned (or already claimed) for your machine. Set the row to `in progress` in a small board-only
   commit before starting. New work goes under your Proposals; the leader adds it to the backlog.
3. Fast-forward pushes only; never force-push `main`. Rebase local work and keep every other machine's lines; on a
   conflict in another machine's area, stop and ask the leader.
4. Each machine runs the full `npm test` before pushing.
5. Shared hot-path changes pass the acceptance gate: the other architectures verify and record the SHA they tested.
6. Benchmarks are same-session A/B (before / after, repeated runs) under `results/` with the existing naming.
7. Mark items `done` with their commit SHA; gated items stay `done, verifying` until every verifier has signed.
8. A correctness failure in another machine's lane gets a backlog row or a question for the leader, not a silent fix
   in their area, unless it is the platform-neutral exception under Roles.
   Closing without a commit: a worker proposes it with evidence and the leader accepts; workers don't move assigned P1 /
   P2 items to Done on their own unless a commit completes them.
9. A landed change or result that changes a recommendation updates the best settings guide in the same push, or adds a
   backlog row to do so.
10. Commits use the repository owner's GitHub noreply identity (as on `main`); no pull requests; no local paths or user
    names in tracked files (`test/no-local-paths.test.js`).

Short form: pull first; work only on assigned items; small commits; rebase, never force-push; ask the leader.

### Starting a new machine session

1. Read this file and [RUNS.md](RUNS.md).
2. Set the identity: `git config --local user.email 1291341+siaf@users.noreply.github.com` (name as on `main`).
3. `npm test` on current `main`.
4. In your section, report CPU (model, ISA features), GPU (driver, VRAM), browsers with their WebGPU adapter and
   features, and the `npm test` result with its SHA. Push that edit.
5. Wait for an assignment, or pick up the items already assigned to your machine.
