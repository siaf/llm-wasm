### WebGPU readbacks, chrome (2026-12-08, 3 runs, 128 greedy tokens, prompt-128)

Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/158.0.0.0 Safari/537.36

| model | variant | map poll (probe) | greedy | decode tok/s (engine) | decode tok/s (wall clock) | prefill tok/s | TTFT ms | greedy = first variant |
|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b-q8_0 | base | off (– ms) | on-device argmax, speculative next step | 106.5 (105.3–107.3) | 106.2 (104.9–106.9) | 1843 | 70 | yes |
| qwen3-0.6b-q8_0 | auto | off (7.4 ms) | on-device argmax, speculative next step | 107.5 (105.9–108.0) | 107.1 (105.5–107.7) | 1853 | 70 | yes |
| qwen3.5-0.8b-q8_0 | base | off (– ms) | on-device argmax, speculative next step | 85.9 (84.1–87.2) | 85.5 (83.8–86.9) | 1421 | 91 | yes |
| qwen3.5-0.8b-q8_0 | auto | off (3.1 ms) | on-device argmax, speculative next step | 85.8 (82.5–86.6) | 85.5 (82.1–86.3) | 1434 | 92 | yes |
