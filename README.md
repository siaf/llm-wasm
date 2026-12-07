# llm.wasm

A WebAssembly port of the [llm.asm](https://github.com/alesha-pro/llm.asm) design: hand-written
WAT kernels for Q8_0 LLM inference (Qwen3-0.6B) in the browser. No C, no Rust, no Emscripten:
`src/wat/llm.wat` is the whole compute module (**4 KB** of wasm).

Milestone 1 (this): the go/no-go gate — a fast Q8_0 matrix-vector kernel, threading primitives
and honest numbers. Milestone 2 builds the forward pass on top of them.

## Build / test / bench

Portable Node lives in `tools/node` (prefix PowerShell commands with
`$env:PATH="$PWD\tools\node;$env:PATH";`).

```
npm run build        # src/wat/*.wat -> dist/*.wasm (wabt CLI, 6 variants of llm.wat)
npm test             # build + node:test (kernels vs JS reference, threads, races)
npm run bench        # headless Chromium via Playwright, COOP/COEP server -> results/bench-chromium.json
npm run bench:node   # same bench in Node (worker_threads) -> results/bench-node.json
npm run serve        # http://localhost:8080/web/bench.html (Run button)
```

## Architecture

**Weights: "Q8_0x4".** GGUF Q8_0 blocks (f16 scale + 32 int8, 34 B, unaligned) are repacked at
load time (`repackQ8_0` in `src/js/q8.js`): int8 `q` (16-byte aligned, clamped to [-127,127]) and
f32 scales `s`, with rows padded to a multiple of 4 and **interleaved in groups of 4 rows per
32-column block** (`q(r,b) = q + (r>>2)*4*cols + b*128 + (r&3)*32`, scales likewise 4 per block).
A 4-row group is then one sequential stream; with plain row-major rows the kernel reads four
1 KB streams at once and only reached 23 GB/s from DRAM on one core instead of 38–45 GB/s.

**Activations** are quantized once per matvec (`quantize_q8`, SIMD): per 32-block `d = amax/127`,
`xq = nearest(x/d)` — bit-exact with the JS reference. `y[r] = Σ_b s(r,b)·xs[b]·dot_i32(q(r,b), xq_b)`.

**Kernels** (4 rows per pass sharing the x loads; i32x4 per-block dot → f32 → lane-wise
accumulate with `ws·xs` (`v128.load32_splat`), horizontal sums once per row):

| variant | int8 dot | where |
|---|---|---|
| `relaxed` (default) | `i32x4.relaxed_dot_i8x16_i7x16_add_s(sign(x)·w, \|x\|)` — the llama.cpp / `vpmaddubsw` sign trick; `sign(x)·w = (w^m)-m`, `\|x\|`, `m` hoisted per block | any engine with relaxed SIMD |
| `relaxed_signed` | `relaxed_dot(w, x)` directly | only where relaxed dot is signed×signed (ARM SDOT) |
| `simd` | widen i8→i16 (`extend_low/high`), `i32x4.dot_i16x8_s` | SIMD128 without relaxed |
| `scalar` | i32 multiply-add | reference / no-SIMD |

*x86 vs ARM.* `relaxed_dot_i8x16_i7x16` is only deterministic when every lane of operand b is in
[0,127]. V8 on x86 lowers it to `pmaddubsw` (b unsigned, i16 saturation) or `vpdpbusd`
(AVX-VNNI); ARM uses `sdot` (both signed). The sign trick keeps b = |x| ∈ [0,127], so it is
exact everywhere. `features.js` probes the semantics at load time with lanes whose high bit is
set → `'signed'` / `'unsigned-b'` / `'other'`; `relaxed_signed` is enabled only if the probe says
`'signed'`, it matches the scalar kernel bit-for-bit on a random matrix, **and** it wins a
micro-bench. On this x86 machine: probe = `unsigned-b` → rejected (and a test proves it is wrong here).

**Builds.** `scripts/build.mjs` preprocesses `;;#if simd|relaxed|shared` and emits
`llm.wasm` (simd+relaxed+shared, 4071 B), `llm-simd.wasm` (2945 B), `llm-scalar.wasm` (1608 B)
and `-st` twins (non-shared memory) for pages that are not `crossOriginIsolated`: they run
single-threaded on the main thread with the same entry points (barrier = no-op).
`wasmBuildName(features)` picks one; missing kernels are `unreachable` stubs.

**Threads (llm.asm SMP style).** JS owns one (shared) `WebAssembly.Memory` and a bump
allocator (`alloc.js`); `pool.js` spawns N module Workers (or Node `worker_threads`) that
instantiate the same compiled module on the same memory. Every worker calls the same WAT entry
with its `tid`; they synchronise only through a 512-byte control block in shared memory, the
main thread never blocks.
- *Barrier*: generation counter. Arrive with `i32.atomic.rmw.add`; the last arriver resets the
  count and the work counter, bumps the generation and `memory.atomic.notify`s only if someone
  sleeps. Others spin on `i32.atomic.load` for `ctl+256` iterations (default 4M ≈ 1–2 ms),
  then `memory.atomic.wait32`. Measured cost in Chromium: 0.1 µs (2t) … 1.5 µs (16t). A short
  spin (100k) made 8–16 threads fall asleep and pay ~50 µs wake-ups per matvec.
- *Row split*: `chunk == 0` → static even split over 4-row groups; `chunk > 0` → dynamic: each
  thread loops `start = atomic.rmw.add(ctl+128, chunk)` until `start >= rows` (for P/E-core
  machines). The barrier's last arriver resets the counter, so back-to-back phases are race-free.
- Rows are always computed by the same code in the same order → results are **bit-identical for
  any thread count and split mode** (tested, plus a 2000-iteration race stress test).
- *Auto-tune*: `pool.autotune(measure)` tries 1,2,4,6,…,hardwareConcurrency and keeps the fastest.

## Results

AMD Ryzen AI 7 PRO 350 (4 Zen 5 + 4 Zen 5c, 16 threads), 2× DDR5-5600 SO-DIMM
(**89.6 GB/s theoretical**), Windows; headless Chromium 159.0.8154.33 (Playwright), 2026-12-06.
Probe: relaxed dot = `unsigned-b` (x86), kernel = `relaxed`, `crossOriginIsolated` = true.
Weights stream from DRAM (each config cycles through ≥160 MB of matrices). GB/s = weight bytes
(int8 + f32 scales) / time; time includes quantizing x and two barriers per matvec.

**Ceiling:** pure v128 read of 160 MB in wasm: 49.8 GB/s (1t), **60.3 GB/s best (6t)** ≈ 67% of
theoretical. In-L3 single-thread compute rate: relaxed ≈ 58 GB/s, simd ≈ 35 GB/s, scalar ≈ 4 GB/s.

ms per matvec (GB/s):

| kernel, threads | q 2048×1024 | gate 3072×1024 | down 1024×3072 | lm_head 151936×1024 | est. decode |
|---|---|---|---|---|---|
| relaxed 1t | 0.056 (42) | 0.081 (44) | 0.078 (46) | 3.76 (47) | 15.1 ms → 66 tok/s |
| relaxed 2t static | 0.042 (56) | 0.062 (57) | 0.062 (57) | 3.02 (58) | **11.8 ms → 85 tok/s** |
| relaxed 4t static (autotuned) | 0.043 (55) | 0.061 (58) | 0.064 (56) | 2.93 (60) | 11.9 ms → 84 tok/s |
| relaxed 4t dynamic (chunk 256) | 0.045 (53) | 0.063 (57) | 0.064 (55) | 3.17 (55) | 12.3 ms → 81 tok/s |
| relaxed 8t dynamic | 0.057 (41) | 0.084 (42) | 0.082 (43) | 3.22 (54) | 15.1 ms → 66 tok/s |
| relaxed 16t static | 0.121 (20) | 0.239 (15) | 0.186 (19) | 4.65 (38) | 35.9 ms → 28 tok/s |
| simd 1t | 0.076 (31) | 0.112 (32) | 0.115 (31) | 5.59 (31) | 21.4 ms → 47 tok/s |
| simd 2t static | 0.043 (55) | 0.065 (55) | 0.063 (56) | 3.09 (57) | 12.2 ms → 82 tok/s |
| scalar 1t | 0.58 (4.1) | 0.86 (4.1) | 0.89 (4.0) | 42.5 (4.1) | 164 ms → 6 tok/s |
| scalar 4t static | 0.156 (15) | 0.248 (14) | 0.250 (14) | 12.8 (14) | 48 ms → 21 tok/s |
| JS baseline 1t | 1.53 (1.5) | 2.25 (1.6) | 2.24 (1.6) | 113 (1.5) | 429 ms → 2.3 tok/s |

Est. decode = 28 × (q+k+v+o+gate+up+down) + lm_head = 670 MB of weights per token; it ignores
attention, norms, RoPE and activations, so it is an upper bound for M2. Full tables (k, v, o, up,
all thread counts) are printed by `npm run bench`.

Takeaways
- Matvec is memory-bound: 2 threads already reach ~57 GB/s, i.e. the wasm read ceiling. More
  threads only add contention (≥8 threads are slower, 16 threads much slower: SMT siblings and
  Zen 5c cores). Dynamic chunking costs ~2–5% here (homogeneous enough); it is the hedge for
  P/E-core machines (Apple M-series), where `hardwareConcurrency` counts both kinds.
- relaxed vs simd: 1.4× single-threaded (1.65× in-cache); equal once bandwidth-bound.
- Node 22 (V8 12.4) is slower: relaxed 1t 31 GB/s, best decode estimate 64 tok/s (simd 2t);
  Chromium's V8 lowers the relaxed dot much better: the x86-only variant that saturates under
  `pmaddubsw` computed exactly there, i.e. it uses non-saturating `vpdpbusd` (AVX-VNNI).
- Kernel variants tried are listed at the top of `src/wat/llm.wat` (scale broadcast styles,
  i16 split-sign dots, an x86-only `w^0x80` VNNI variant: +6% but wrong under `pmaddubsw`, inline
  scales). The interleaved layout was the big win (single-thread relaxed from DRAM ~21 → ~44 GB/s).

## Layout

```
src/wat/llm.wat      kernels, barrier, matvec_mt, bench entry points (exports documented at top)
src/js/features.js   feature probes (embedded bytes, see scripts/gen-probes.mjs), relaxed-dot probe, kernel choice
src/js/runtime.js    one-call setup: build choice, memory, arena, control block, pool, kernel
src/js/pool.js       worker pool + thread auto-tune;  src/js/worker.js  worker side
src/js/alloc.js      bump allocator / memory;  src/js/q8.js  repack, JS reference + baseline
src/js/bench.js      bench (browser + Node);  web/bench.html  bench page
scripts/bench.mjs    Playwright driver;  scripts/bench-node.mjs  Node driver
```
