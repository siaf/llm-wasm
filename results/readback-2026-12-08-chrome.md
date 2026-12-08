### WebGPU readbacks, chrome (2026-12-08, 3 runs, 128 greedy tokens, prompt-128)

Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/158.0.0.0 Safari/537.36

| model | variant | map poll (probe) | greedy | decode tok/s (engine) | decode tok/s (wall clock) | prefill tok/s | TTFT ms | greedy = first variant |
|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b-q8_0 | base | off (– ms) | on-device argmax, speculative next step | 106.8 (105.7–107.0) | 106.5 (105.3–106.6) | 1803 | 72 | yes |
| qwen3-0.6b-q8_0 | s4 | off (– ms) | on-device argmax, 4 steps per readback | 95.2 (93.0–96.5) | 95.1 (92.9–96.4) | 1763 | 74 | yes |
| qwen3-0.6b-q8_0 | s8 | off (– ms) | on-device argmax, 8 steps per readback | 100.1 (98.8–100.4) | 100.0 (98.7–100.3) | 1834 | 72 | yes |
| qwen3-0.6b-q8_0 | s16 | off (– ms) | on-device argmax, 16 steps per readback | 103.6 (102.6–103.7) | 103.6 (102.5–103.6) | 1789 | 73 | yes |
| qwen3-0.6b-q8_0 | poll | on (– ms) | on-device argmax, speculative next step | 84.5 (83.4–84.8) | 84.4 (83.3–84.7) | 1754 | 73 | yes |
| qwen3-0.6b-q8_0 | auto | off (3.9 ms) | on-device argmax, speculative next step | 105.7 (104.9–106.5) | 105.3 (104.6–106.1) | 1606 | 80 | yes |
| qwen3.5-0.8b-q8_0 | base | off (– ms) | on-device argmax, speculative next step | 85.3 (85.0–85.7) | 85.1 (84.6–85.5) | 1330 | 98 | yes |
| qwen3.5-0.8b-q8_0 | s4 | off (– ms) | on-device argmax, 4 steps per readback | 80.0 (76.6–81.1) | 79.9 (76.5–81.1) | 1355 | 95 | yes |
| qwen3.5-0.8b-q8_0 | s8 | off (– ms) | on-device argmax, 8 steps per readback | 81.8 (81.5–82.3) | 81.7 (81.5–82.3) | 1396 | 92 | yes |
| qwen3.5-0.8b-q8_0 | s16 | off (– ms) | on-device argmax, 16 steps per readback | 82.5 (81.9–83.9) | 82.5 (81.9–83.8) | 1407 | 91 | yes |
| qwen3.5-0.8b-q8_0 | poll | on (– ms) | on-device argmax, speculative next step | 68.6 (67.5–69.0) | 68.6 (67.4–68.9) | 1353 | 95 | yes |
| qwen3.5-0.8b-q8_0 | auto | off (3 ms) | on-device argmax, speculative next step | 84.9 (84.8–85.0) | 84.6 (84.5–84.7) | 1110 | 117 | yes |
