# Browser-agent benchmark (BrowserGym MiniWoB++)

Harness smoke test on the M4 Max (Chrome 158 WebGPU; llama.cpp b13041 Metal), Qwen3-0.6B Q8_0, 3 tasks x 2 seeds. The machine was shared with a running eval (load average ~18): timings are indicative only. How to run: docs/agent-readiness.md.

Settings: greedy, tool_choice required, thinking off, one action per step, max 10 steps, seeds 0..1. Medians unless noted.

## Success rate by task family

| run | engine / backend | obs | history | click | form | multi-click | all |
|---|---|---|---|---:|---:|---:|---:|
| smoke-0.6b-webgpu | Qwen3-0.6B-Q8_0 · webgpu | axtree | last | 100% (2) | 0% (2) | 0% (2) | **33%** (6) |
| smoke-0.6b-webgpu-enum | Qwen3-0.6B-Q8_0 · webgpu | axtree + bid enum | last | 100% (2) | 0% (2) | 0% (2) | **33%** (6) |
| smoke-0.6b-webgpu-free | Qwen3-0.6B-Q8_0 · webgpu | axtree (unconstrained) | last | 100% (2) | 0% (2) | 0% (2) | **33%** (6) |
| smoke-0.6b-webgpu-append | Qwen3-0.6B-Q8_0 · webgpu | axtree | append | 100% (2) | 0% (2) | 50% (2) | **50%** (6) |
| smoke-0.6b-llama-metal | Qwen3-0.6B-Q8_0 · llama-gpu | axtree | last | 100% (2) | 0% (2) | 0% (2) | **33%** (6) |

## Time per step and per episode

| run | steps / episode | episode s (successful) | step s (p90) | prompt tok | prefilled tok | cached % | tokenize ms | prefill ms | prefill tok/s | img encode ms | TTFT ms | decode ms | gen tok | decode tok/s | mask ms | slow steps | peak RSS GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke-0.6b-webgpu | 4.0 | 1.2 | 0.22 (0.29) | 782 | 138 | 78 | 0.3 | 73 | 2,122 | – | 73 | 137 | 24 | 165.7 | 4.3 | 0 / 26 | 1.3 |
| smoke-0.6b-webgpu-enum | 5.0 | 1.1 | 0.21 (0.25) | 802 | 138 | 81 | 0.2 | 78 | 1,780 | – | 79 | 108 | 18 | 168.5 | 2.7 | 0 / 28 | 1.2 |
| smoke-0.6b-webgpu-free | 4.0 | 1.0 | 0.20 (0.25) | 782 | 138 | 81 | 0.2 | 83 | 1,639 | – | 83 | 113 | 24 | 205.4 | 0.0 | 0 / 26 | 1.2 |
| smoke-0.6b-webgpu-append | 2.0 | 1.0 | 0.24 (0.31) | 818 | 151 | 83 | 0.2 | 79 | 1,619 | – | 79 | 136 | 24 | 175.0 | 2.7 | 0 / 14 | 1.2 |
| smoke-0.6b-llama-metal | 4.0 | 1.0 | 0.42 (0.71) | 782 | 138 | 78 | – | 32 | 4,407 | – | 32 | 392 | 80 | 202.2 | – | 0 / 26 | 1.8 |

Slow step: > 5 s per model request. Memory: peak resident set of the engine's process tree (Chrome or llama-server), sampled every 0.5 s.

## Failures

Episode outcome (failed episodes) and step-level errors (all steps). "id normalized": the model wrote the id with its bracket or role (`[13] button 'no'`); the harness used the id.

| run | wrong_element | max_steps | loop | context_overflow | early_stop | other | harness_error | server_error | step: invalid_action | step: hallucinated_id | step: action_error | step: loop | step: early_stop | step: context_overflow | step: server_error | step: id normalized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke-0.6b-webgpu | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 8 | 0 | 0 | 0 | 10 |
| smoke-0.6b-webgpu-enum | 1 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 6 | 0 | 0 | 0 | 0 |
| smoke-0.6b-webgpu-free | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 8 | 0 | 0 | 0 | 10 |
| smoke-0.6b-webgpu-append | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 10 |
| smoke-0.6b-llama-metal | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 8 | 0 | 0 | 0 | 10 |

## Outcome agreement between runs (same task and seed)

| run A | run B | episodes | same outcome | both succeed | only A | only B | same first action |
|---|---|---:|---:|---:|---:|---:|---:|
| smoke-0.6b-webgpu | smoke-0.6b-webgpu-enum | 6 | 100% | 2 | 0 | 0 | 83% |
| smoke-0.6b-webgpu | smoke-0.6b-webgpu-free | 6 | 100% | 2 | 0 | 0 | 100% |
| smoke-0.6b-webgpu | smoke-0.6b-webgpu-append | 6 | 83% | 2 | 0 | 1 | 67% |
| smoke-0.6b-webgpu | smoke-0.6b-llama-metal | 6 | 100% | 2 | 0 | 0 | 100% |
| smoke-0.6b-webgpu-enum | smoke-0.6b-webgpu-free | 6 | 100% | 2 | 0 | 0 | 83% |
| smoke-0.6b-webgpu-enum | smoke-0.6b-webgpu-append | 6 | 83% | 2 | 0 | 1 | 83% |
| smoke-0.6b-webgpu-enum | smoke-0.6b-llama-metal | 6 | 100% | 2 | 0 | 0 | 83% |
| smoke-0.6b-webgpu-free | smoke-0.6b-webgpu-append | 6 | 83% | 2 | 0 | 1 | 67% |
| smoke-0.6b-webgpu-free | smoke-0.6b-llama-metal | 6 | 100% | 2 | 0 | 0 | 100% |
| smoke-0.6b-webgpu-append | smoke-0.6b-llama-metal | 6 | 83% | 2 | 1 | 0 | 67% |

## Runs

- `agent-2026-12-08-m4-smoke-0.6b-webgpu.json` (2026-12-08T18:22:34): {"engine": "llm.wasm", "backend": "webgpu", "model": "Qwen3-0.6B-Q8_0", "ctx": 8192, "loadMs": 1161.8849999904633, "build": "webgpu", "speculative": false}
- `agent-2026-12-08-m4-smoke-0.6b-webgpu-enum.json` (2026-12-08T18:23:09): {"engine": "llm.wasm", "backend": "webgpu", "model": "Qwen3-0.6B-Q8_0", "ctx": 8192, "loadMs": 1161.8849999904633, "build": "webgpu", "speculative": false}
- `agent-2026-12-08-m4-smoke-0.6b-webgpu-free.json` (2026-12-08T18:23:46): {"engine": "llm.wasm", "backend": "webgpu", "model": "Qwen3-0.6B-Q8_0", "ctx": 8192, "loadMs": 1161.8849999904633, "build": "webgpu", "speculative": false}
- `agent-2026-12-08-m4-smoke-0.6b-webgpu-append.json` (2026-12-08T18:24:17): {"engine": "llm.wasm", "backend": "webgpu", "model": "Qwen3-0.6B-Q8_0", "ctx": 8192, "loadMs": 1161.8849999904633, "build": "webgpu", "speculative": false}
- `agent-2026-12-08-m4-smoke-0.6b-llama-metal.json` (2026-12-08T18:24:43): {"engine": "llama.cpp llama-server", "backend": "llama-gpu", "model": "Qwen3-0.6B-Q8_0", "version": "b13041 56354d960", "ctx": 8192, "loadMs": 1014.507583, "ngl": 99}
