# Subgroup reductions in the WebGPU decode matvec on the M4 Max (2026-12-08): not landed

**Outcome:** no clear win on Metal. The leader accepted not landing it on main. The code is on branch
`exp/subgroup-matvec` (`11c160d`), for measurements on other GPUs: Radeon wave32/64, NVIDIA 32, Intel 8–32.

**What was tried.** The decode matvec reduces each row's partial sums through a workgroup-memory tree. Two variants
for adapters with the `subgroups` feature, as load-time autotune candidates:
- **'add'** (threads per row ≥ max subgroup size): `subgroupAdd` per subgroup, then the row's subgroup sums in order.
- **'xor'** (threads per row ≤ min subgroup size): a `subgroupShuffleXor` butterfly inside each row, with no barriers.

Both are correct: Chrome test against the tree (mutation-checked), and greedy ids identical in every run below.

**Baseline correction.** A first prototype measured 'add' against the matvec's untuned default (256 threads, 64 per
row): Qwen3-0.6B +6 %, Qwen3.5-4B +3 %. The engine, though, autotunes the matvec config at load, and on Metal it picks
16 threads per row, which already performs about as well. The comparison that counts is against that autotuned
config.

**Same-session A/B, Chrome 158**, decode tok/s, 3 generations of 128 tokens per load:

1. Autotune with vs without the candidates (A = main, B = branch, fresh autotune, A1 B1 A2 B2). The autotune
   **never picked a subgroup variant** (`info.gpu.kernels.matvec`).

   | model | A (main) | B (branch) |
   |---|---:|---:|
   | Qwen3-0.6B Q8_0 | 337–348 | 337–362 |
   | Qwen3-1.7B Q4_K_M | 178–190 | 176–196 |
   | Qwen3.5-4B Q4_K_M | 82–90 | 77–91 |
   | Qwen4-35B-A3B UD-Q4_K_M | 69–76 | 70–73 |

2. Fixed configs, tree vs 'xor', interleaved twice:

   | model | 128×16 tree → xor | 64×16 tree → xor |
   |---|---|---|
   | Qwen3-0.6B Q8_0 | 331–340 → 340–372 (+2–6 %) | 337–364 → 345–348 (mixed) |
   | Qwen3.5-4B Q4_K_M | 80–88 → 72–89 (no gain) | 81–88 → 77–88 (no gain) |

**Cost if landed:** ~6 more autotune candidates per uncached load, ~0.5 KB of WGSL / JS, and a tune-cache bump.
