# AMD gate: adaptive MTP (`6c9bf88`) and the f16 32×64×32 prefill autotune candidate (`1d84b4b`) (2026-12-08)

Ryzen AI 7 PRO 350 (AVX-512), 56 GB RAM, Radeon 860M (RDNA 3, Chrome 158 on D3D12). Tested at `40831fd`.

**`npm test` at `40831fd`:** 446 pass / 2 fail / 1 skipped. Both failures are timing tests under full-suite load. Run
alone, each passes 5 of 5:
- "adaptive MTP: same tokens; stops drafting when a cycle costs >= 2 plain steps (WebGPU-like)"
  (`test/speculative.test.js`): `drafts 91`. The mock backend's costs are wall-clock busy-waits with a narrow margin
  (cycle 5 ms vs 2 × 2 ms plain), so preemption under load can make drafting look affordable;
- `run_js (Node)` (known load-sensitive flake).

**`1d84b4b`, prefill autotune:** a fresh browser profile per load, so autotune always runs. Pick from the
`llm-wasm:gputune:v2` cache entry; prefill tok/s is the median of 5 `prefillIds` per length, from passes A1 B1 A2 B2 B3 A3
(A = `5481228`, the parent).

| model | autotune pick, A and B (Radeon) | pp128 A → B | pp512 A → B |
|---|---|---:|---:|
| Qwen3-0.6B Q8_0 | int8 `dot4I8Packed` 64×128×32 (the new f16 32×64×32 not picked) | 1721 → 1692 | 1587 → 1597 |
| Qwen3.5-0.8B Q8_0 | int8 64×128×32 | 1363 → 1363 | 1454 → 1438 |

No regression; the differences are within run-to-run noise. The Radeon keeps its int8 tiles.

**`6c9bf88`, adaptive MTP:** Qwen4-35B-A3B UD-Q4_K_M from a `/models/` URL, a 160-token greedy generation after an
8-token warm-up, ctx 2048, the app's default GPU budget (GPU table off).

| backend | default (adaptive) | `speculative: false` | adaptive stats | tokens |
|---|---:|---:|---|---|
| wasm (auto threads) | **13.6** tok/s | 12.0 | mode `mtp`, accept 83 %, 4 switches; mtp 71.7 vs plain 86.1 ms/token | identical |
| WebGPU (860M) | **14.4** tok/s | 13.1 | mode `mtp`, accept 85 %, 4 switches; mtp 64.1 vs plain 79.1 ms/token | identical |

Adaptive keeps drafting where it is faster on both backends here, and the greedy tokens equal plain decoding.
