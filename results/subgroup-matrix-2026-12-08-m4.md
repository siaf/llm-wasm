# Subgroup-matrix GEMM on the M4 Max (2026-12-08): measurement only

**Outcome:** matrix units could close part of the WebGPU prefill gap: an estimated 0.62–0.63× → 0.74–0.80× of
llama.cpp Metal. Today it needs Chrome's `--enable-unsafe-webgpu`; Safari and Firefox don't expose it. Not
implemented (leader accepted). Revisit when Chrome ships `subgroup-matrix` without the flag.

**Setup.**
- Apple M4 Max (40-core GPU), Chrome 158 with `--enable-unsafe-webgpu`, main at `421a4db`. Another app was running
  on the machine.
- `node scripts/gpu-sgmat-bench.mjs` (defaults: 2 runs, minimum TFLOPS per cell). Shapes are C = A·B with M = 128
  tokens and the projection shapes of Qwen3-0.6B and 1.7B. Inputs are plain f32; there is no dequantization.
- Baseline: the production autotuned prefill matmul, measured in the same session with
  `node scripts/gpu-prefill-sweep.mjs --configs '[null]'`. It uses timestamp queries, and its TFLOPS include
  dequantization into f16 tiles with f32 accumulation.

**Adapter.**
- Features: `chromium-experimental-subgroup-matrix`, `subgroups` (size 32), `shader-f16`.
- Configs: 8×8×8 **f32→f32** and **f16→f16**.
- f16 inputs with an f32 result fail: "Mixed precision subgroup matrix multiply is not supported by the device"
  (Dawn's MSL writer). llama.cpp Metal uses half × half → float, so that path isn't available here.
- WGSL in Chrome 158: `subgroupMatrixLoad<subgroup_matrix_left<f32,8,8>, row_major>(&buf, offset, stride)`, with the
  majorness as a template argument (the bool argument is deprecated). Offsets must be subgroup-uniform, so a
  workgroup with several subgroups needs `@builtin(subgroup_id)` (the `subgroup_id` and `subgroup_uniformity`
  language features).

**TFLOPS**

| projection (N × K) | production (autotuned) | best subgroup-matrix f32 | variant | gain |
|---|---:|---:|---|---:|
| 0.6B qkv 4096 × 1024 | 6.26 | 7.72 | 64×64 direct | +23 % |
| 0.6B o 1024 × 2048 | 4.65 | 5.77 | 32×32 staged | +24 % |
| 0.6B gate_up 6144 × 1024 | 5.98 | 9.20 | 64×64 direct | +54 % |
| 0.6B down 1024 × 3072 | 4.80 | 5.88 | 32×32 staged | +23 % |
| 1.7B qkv 4096 × 2048 | 5.73 | 7.87 | 64×64 direct | +37 % |
| 1.7B o 2048 × 2048 | 5.55 | 7.26 | 64×64 direct | +31 % |
| 1.7B gate_up 12288 × 2048 | 7.76 | 8.53 | 64×64 direct | +10 % |
| 1.7B down 2048 × 6144 | 5.62 | 7.11 | 64×64 direct | +27 % |

"Staged" means the A and B tiles go through workgroup memory, which is where a quantized kernel would dequantize.

- **Accuracy:**
  - f32: relative error about 1e-6, the same as scalar f32.
  - f16→f16: up to about the f32 speed (5.1–9.5 TFLOPS), but it accumulates in f16, giving a relative error of
    0.5–3.2 % at K = 1024–6144. That is unusable for inference.
- **Scalar baseline:** a scalar register-tiled kernel in the same script reaches 2.2–5.3 TFLOPS. The production kernel
  is already well above it.

**Estimate, an upper bound** (it ignores dequantization cost inside the kernel; projections weighted by their time):
- Qwen3-0.6B: matmul time −25 %, prefill ~1.28× (5421 → ~6950 tok/s, 0.63× → ~0.80× of Metal pp128 8659).
- Qwen3-1.7B: matmul time −17 %, prefill ~1.19× (2108 → ~2510 tok/s, 0.62× → ~0.74× of Metal 3388).

Metal pp128 comes from `results/kit-2026-12-08-m4-consolidated-summary.md`.

**When it ships.** Add a feature-gated, autotune-selected prefill matmul: dequantize into an f32 workgroup tile, then
8×8 multiply-accumulate. Pick 64×64 direct-style tiles for wide matrices and 32×32 staged tiles for narrow ones. Other
vendors expose other configs: Vulkan cooperative matrix usually offers f16→f32. The optional AMD / Intel board row
runs this script there.
