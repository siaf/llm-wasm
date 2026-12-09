# Largest Qwen4 on the M4 Max, 128 GB (2026-12-08)

**Answer.** The largest Qwen4 that runs is **Q8_0** (60 GB of files). **UD-Q8_K_XL** (62 GB) runs as well. Both work
in Chrome on **WebGPU** and on the **wasm CPU** backend, and they match llama.cpp in teacher-forced checks.
- WASM is not the limit. Multi-memory spreads the weights over 4 GiB memories: Q8_0 uses 10 of them, and Chrome
  reserved 125 before refusing.
- What limits quality is kernel type support. What limits size is RAM and the GPU working set.
- BF16 (113 GB) is not worth running:
  - WebGPU stores BF16 matrices as f32. The main weights alone would need about 180 GB, more than the working set.
  - wasm re-quantizes BF16 to Q8_0, so it would only reproduce Q8_0, after a 113 GB download.
- Recommended high-precision setup: **Q8_0 on WebGPU with budget "No limit"**. It decodes at about the speed of
  UD-Q4_K_M (smoke run: 68 vs 72 tok/s) and needs a 37 GB GPU footprint.
- Safari runs no Qwen4 quant. It has no multi-memory and caps a tab at about 16 GB
  (`results/kit-2026-12-08-m4-safari-memprobe.md`).

The only open-weight Qwen4 is Qwen4-35B-A3B. "Largest" therefore means its highest-precision quant
(unsloth/Qwen4-35B-A3B-GGUF).

## Limits per backend (this Mac, Chrome 158)

| backend | limit | measured | binding? |
|---|---|---|---|
| wasm CPU | 4 GiB per wasm32 memory; weights spread over N memories (`planMemory` `'auto'`, `runtime.js` `addWeightMemories`). The code has no cap on N; the kernel table grows by one stride per memory | Chrome reserved **125** shared 4 GiB memories (500 GiB of address space) before "could not allocate memory" | no. Q8_0 needs 10 memories (37 GB renderer peak). Physical RAM binds first |
| wasm CPU | memory 0 holds the token embedding, KV cache, recurrent states and scratch, at most 4 GiB | Q8_0 at ctx 16K: memory 0 is 3.93 GiB (weights fill its remainder) | only for very long contexts (KV) |
| wasm CPU | Memory64 (not used by llm.wasm, which is wasm32 + multi-memory) | Chrome 158 caps one memory64 at **16 GiB** (262144 pages: "above the upper bound 262144" at 17 GiB) | no: a Memory64 build would still need several memories for Q8_0 (37 GB) |
| wasm CPU | quant kernels: the Qwen4 build `llm-qwen4exp-q4x` has the Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS kernels; F32 / F16 / BF16 matrices are re-quantized to Q8_0 | — | yes, for precision: nothing above Q8_0 |
| WebGPU (Metal) | `maxBufferSize` = `maxStorageBufferBindingSize` = 4 GiB − 4 per buffer (weights are chunked) | Dawn created **104 GiB** of 2 GiB buffers without an error (backing committed lazily). Metal `recommendedMaxWorkingSetSize` 115.4 GB (107.5 GiB), `maxBufferLength` 86.6 GB | the working set (~100 GiB in practice, shared with everything else in RAM). Q8_0 needs 37 GB; UD-Q8_K_XL 44 GB |
| WebGPU | BF16 / F16 / F32 matrices are stored as f32 (4 bytes per weight) | UD-Q8_K_XL's 45 BF16 `attn_qkv_gate` matrices: +7 GB and −35 % decode vs Q8_0 | yes, for BF16 models (about 180 GB) |
| WebGPU | GPU n-gram (PLE) table (`gpu.pleTable`, `webgpu-ple.js`): IQ4_NL tables only | Q6_K / Q8_0 tables (Q8_0, 21.8 GB) stay on the CPU path ("not an IQ4_NL table") | not for size; costs decode speed (see proposals) |
| both | PLE table types read by the CPU path (`ple.js`, `quants-ref.js` `dequantRow`): F32, F16, BF16, Q8_0, Q4_0, Q4_1, the K-quants, IQ4_NL, IQ4_XS | **UD-Q5_K_XL** stores the table as **Q5_1**. The model loaded (the plan skips the table), then the first token failed with "dequantRow: unsupported type Q5_1" (reproduced with the real header and a few HTTP range reads) | was, for UD-Q5_K_XL: **fixed** in the follow-up below |
| Safari | no WebAssembly multi-memory (wasm limited to one 4 GiB memory); tab killed above ~16 GB | — | yes: no Qwen4 quant fits |

## Tested quants (Chrome 158)

Setup:
- Models are served over HTTP by `scripts/serve.mjs`; main at `4a338b8`; ctx 16K (QSA default).
- WebGPU runs with `gpu.budgetBytes: Infinity` ("No limit"); wasm with threads Auto.

Correctness method:
- Oracle: llama.cpp b13041 `llama-server` greedy output (`temperature 0`, `ignore_eos`) on Metal (`-ngl 99`) and on
  the CPU (`-ngl 0 --device none`), for 3 prompts × 48 tokens.
- llm.wasm is **teacher-forced** on each oracle sequence. The tables report its top-1 agreement (end-of-generation
  tokens masked, as llama.cpp does under `ignore_eos`) and the largest logit gap where it differs.
- llama.cpp's own CPU and Metal outputs diverge at tokens 4–12 on two of the prompts, so exact greedy match is not
  the criterion; near-ties are expected.

Smoke numbers:
- `bench/prompts/prompt-128.txt`, 128 tokens, best of 2 runs; **not a benchmark**.
- Peak = `phys_footprint_peak` of the Chrome GPU process (WebGPU) or renderer (wasm).
- Raw: `results/quant-2026-12-08-m4-qwen4-largest.json`.

| quant | file GB | backend | loads | teacher-forced vs llama.cpp Metal (top-1, max gap) | vs llama.cpp CPU (top-1, max gap) | prefill pp128 | decode tok/s, MTP off / adaptive | peak GB | load s |
|---|---:|---|---|---|---|---:|---:|---:|---:|
| UD-Q4_K_M (baseline) | 35.2 | WebGPU | yes, PLE table on GPU | 143/144, 0.004 | 137/144, 6.24 | 415 | 72.5 / 68.8 | 34 | 35 |
| UD-Q4_K_M (baseline) | 35.2 | wasm | yes, 7 memories | 135/144, 1.20 | 137/144, 3.39 | 225 | 50.4 / 46.2 | 24 | 27 |
| UD-Q6_K | 50.9 | WebGPU | yes, PLE on CPU | **144/144** | 141/144, 0.37 | 365 | 59.5 / 60.4 | 29 | 15 |
| UD-Q6_K | 50.9 | wasm | yes, 8 memories | 135/144, 1.84 | 138/144, 0.31 | 171 | 49.7 / 49.9 | 28 | 39 |
| **Q8_0** | 60.0 | WebGPU | yes, PLE on CPU | 140/144, 0.24 | 138/144, 1.24 | 415 | **68.1 / 68.8** | **37** | 38 |
| **Q8_0** | 60.0 | wasm | yes, 10 memories | 136/144, 0.35 | 138/144, 0.83 | 265 | 49.6 / 45.1 | 37 | 39 |
| UD-Q8_K_XL | 62.3 | WebGPU | yes, BF16 → f32 on GPU | **144/144** | 138/144, 0.56 | 312 | 43.3 / 49.7 | 44 | 41 |
| UD-Q8_K_XL | 62.3 | wasm | yes, BF16 → Q8_0 | 136/144, 0.83 | 133/144, 0.94 | 212 | 45.6 / 44.2 | 37 | 77 |

**Correctness**
- Every run also met these checks:
  - adaptive-MTP greedy = plain greedy on all 3 prompts;
  - the files' SHA-256 matches the Hugging Face LFS ids.
- WebGPU keeps float activations: against llama.cpp Metal it agrees on 140–144 of 144 tokens with gaps ≤ 0.24.
- wasm quantizes activations to int8, as in `test/qwen4.test.js` (top-5 logit tolerance 2): gaps ≤ 1.84, every
  quant in the same range as the UD-Q4_K_M baseline.
- The larger vs-CPU gaps on UD-Q4_K_M (6.2 for WebGPU, 3.4 for wasm, both on llama.cpp CPU's own token path) come
  from llama.cpp CPU, which also quantizes activations: WebGPU agrees with Metal there to 0.004. Metal is the tighter
  reference.

**Speed**
- On WebGPU, Q8_0 decodes about as fast as UD-Q4_K_M, even though its n-gram table is read on the CPU.
- UD-Q6_K is slower (Q6_K matvecs).
- UD-Q8_K_XL is the slowest: its BF16 attention matrices are stored as f32 on the GPU.
- On wasm, all quants decode at about 45–50 tok/s.

**Disk.** The Q6_K, Q8_0 and UD-Q8_K_XL shards 2 are byte-identical: the Q8_0 n-gram table, LFS id `537fac73…`.
One 21.8 GB download serves all three.

## Not run

- **BF16** (113 GB): no gain on either backend, as explained above.
- **UD-Q5_K_XL** (43 GB): failed at the first token (Q5_1 n-gram table). Fixed and tested in the follow-up below.
- **Smaller UD quants** (IQ1–IQ3, Q2_K / Q3_K XL): use matrix types outside the Qwen4 wasm build. Out of scope for
  "largest".
- **Qwen3.8-Flash-Next** (125B-A6B, about 180B stored, 512 experts): a new architecture, not implemented. Size
  arithmetic only:
  - At 8 bits (about 190 GB) or 4.5 bits (about 100 GB) it would not fit the ~100 GiB GPU working set next to
    everything else.
  - At about 3.5 bits (about 80 GB) it would fit the GPU budget and RAM, if an n-gram table of that size stays on the
    CPU path. wasm would need about 20 memories, which is within Chrome's reservations.

## Proposed changes (not made)

1. **Fail early on an unsupported n-gram table type.** Validate `per_layer_token_embd` at load time, in the header
   phase on both backends, so a load doesn't run 43 GB before the first token fails. Optionally add `Q5_1` to
   `dequantRow` (about 10 lines, CPU path only), which would make UD-Q5_K_XL run on both backends. Platform-neutral
   JS with a regression test.
2. **GPU n-gram table for Q8_0 tables** (`webgpu-ple.js`): extend `pleGather` from IQ4_NL to Q8_0, with an auto
   footprint check. On UD-Q4_K_M the GPU table gave +21 % decode (60.8 → 73.8, `results/kit-2026-12-08-m4-ple-table.md`).
   For Q8_0 / Q6_K it would add 21.8 GB on the GPU: 59 GB total, within the budget.

## Follow-up (same day): n-gram table type check and Q5_1 (leader-approved proposal 1)

**The change.**
- `checkPleTable` (`src/js/ple.js`) runs while `engine.js` reads the header, for both backends. An unsupported table
  type now fails in about 0.2 s, naming the type and listing the supported ones, instead of after loading 23–43 GB.
  Verified with the local UD-Q4_K_M after removing IQ4_NL from the supported set: it failed after 163 ms, before
  any load phase.
- `dequantRow` reads Q5_1.
- Tests:
  - `test/qwen4.test.js`: 5 real rows of the UD-Q5_K_XL table against gguf-py,
    `test/fixtures/q51-dequant-oracle.json`. A mutated high-bit index fails it.
  - `test/ple-reads.test.js`: the type check, and a Q5_1 table read through the PLE reader.

**UD-Q5_K_XL results** (43.2 GB, SHA-256 matches; same method as above):

| quant | file GB | backend | loads | teacher-forced vs llama.cpp Metal (top-1, max gap) | vs llama.cpp CPU (top-1, max gap) | prefill pp128 | decode tok/s, MTP off / adaptive | peak GB | load s |
|---|---:|---|---|---|---|---:|---:|---:|---:|
| UD-Q5_K_XL | 43.2 | WebGPU | yes, PLE on CPU | 141/144, 0.43 | 139/144, 0.43 | 323 | 55.9 / 55.4 | 27 | 16 |
| UD-Q5_K_XL | 43.2 | wasm | yes, 8 memories | 137/144, 0.60 | 136/144, 0.27 | 172 | 40.6 / 41.8 | 27 | 40 |

## Files used (deleted from the M4 after the runs; re-download and verify)

The runs above used these files, from `unsloth/Qwen4-35B-A3B-GGUF` (`https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/<path>`) unless
the path names another repo. After a download, `shasum -a 256 <file>` must print the SHA-256 below (it is also Hugging Face's
LFS id). Shard 2 is the same file (the Q8_0 n-gram table) in Q8_0, UD-Q6_K and UD-Q8_K_XL. UD-Q4_K_M stays on the machine.

| file | bytes | SHA-256 |
|---|---:|---|
| `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` | 38,232,743,776 | `6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04` |
| `Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf` | 27,838,636,640 | `22db74d363c3e30d1c5d6aee2a73cecbf845cb4d072119bafe2b942cd26639a3` |
| `UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf` | 15,360,344,256 | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| `UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf` | 29,186,981,984 | `7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a` |
| `UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | 40,530,169,952 | `30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8` |
| `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `Qwen/Qwen3-14B-GGUF:Qwen3-14B-Q6_K.gguf` | 12,121,937,248 | `ec1f1d1421d7636a23e17645cac6fda39ee4b5f1f11e42eb09238089705ef699` |
