### WebGPU readbacks, firefox (2026-12-08, 3 runs, 128 greedy tokens, prompt-128)

Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:160.0) Gecko/20100101 Firefox/160.0

| model | variant | map poll (probe) | greedy | decode tok/s (engine) | decode tok/s (wall clock) | prefill tok/s | TTFT ms | greedy = first variant |
|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b-q8_0 | base | off (– ms) | on-device argmax, speculative next step | 20.0 (20.0–20.1) | 20.0 (20.0–20.1) | 693 | 187 | yes |
| qwen3-0.6b-q8_0 | auto | on (100.6 ms) | on-device argmax, speculative next step | 107.3 (106.4–107.4) | 106.9 (106.0–107.0) | 1381 | 94 | yes |
| qwen3.5-0.8b-q8_0 | base | off (– ms) | on-device argmax, speculative next step | 20.0 (20.0–20.1) | 20.0 (20.0–20.1) | 615 | 209 | yes |
| qwen3.5-0.8b-q8_0 | auto | on (100.9 ms) | on-device argmax, speculative next step | 82.3 (81.8–82.5) | 81.9 (81.5–82.2) | 1066 | 122 | yes |
