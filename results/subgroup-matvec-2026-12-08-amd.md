# exp/subgroup-matvec on the Radeon 860M (AMD Ryzen AI 7 PRO 350, 2026-12-08): no clear gain, not landed

Same-session A/B of the Mac's branch `exp/subgroup-matvec` (`11c160d`: subgroup reductions 'add' / 'xor' as decode-matvec
autotune candidates) against its parent `079f509` (A), so only the patch differs. Chrome 158, D3D12, Radeon 860M (RDNA 3):
`subgroups` and `subgroup-size-control` offered, subgroup size 32–64. Bench kit `?profile=m4-gpu&regimes=0`, budget "No
limit", each pass in a fresh browser (fresh autotune), passes A1 B1 B2 A2; decode tok/s median of 3 runs (Qwen4: 2),
128 greedy tokens. Raw: `results/kit-browser-amd-sg-{a1,b1,b2,a2}-*.json`.

| model | A1 | B1 (autotune pick) | B2 (autotune pick) | A2 |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 105.5 (256×64 tree) | 106.3 (256×64 **add**) | 102.0 (64×64 tree) | 105.2 (256×64 tree) |
| Qwen3.5-0.8B Q8_0 | 87.5 (256×64 tree) | 86.0 (256×64 tree) | 87.0 (256×64 **add**) | 86.4 (256×64 tree) |
| Qwen4-35B-A3B UD-Q4_K_M | 15.9 (128×32 tree) | 15.9 (256×32 tree) | 16.0 (128×32 **xor**) | 15.9 (128×32 tree) |

- The autotune picks a subgroup variant in 3 of 6 loads, but never with a gain beyond the run-to-run spread (±1–2 %);
  its picks flip between loads (the candidates are within its 3 % keep-the-default margin of each other).
- Prefill unchanged (1543–1618 / 1222–1255 / 116–118 tok/s).
- Same as on the M4 (`results/subgroup-matvec-2026-12-08-m4.md`): decode is bandwidth-bound, the reduction is not the
  bottleneck. Recommendation: don't land; keep the branch for NVIDIA (Intel laptop) if wanted.
