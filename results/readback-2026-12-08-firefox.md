### WebGPU readbacks, firefox (2026-12-08, 3 runs, 128 greedy tokens, prompt-128)

Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:160.0) Gecko/20100101 Firefox/160.0

| model | variant | map poll (probe) | greedy | decode tok/s (engine) | decode tok/s (wall clock) | prefill tok/s | TTFT ms | greedy = first variant |
|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b-q8_0 | base | off (– ms) | on-device argmax, speculative next step | 20.0 (19.7–20.0) | 20.0 (19.7–20.0) | 1089 | 118 | yes |
| qwen3-0.6b-q8_0 | poll | on (– ms) | on-device argmax, speculative next step | 105.7 (104.3–105.8) | 105.0 (103.6–105.4) | 1310 | 98 | yes |
| qwen3-0.6b-q8_0 | poll+s4 | on (– ms) | on-device argmax, 4 steps per readback | 93.2 (93.1–93.9) | 93.0 (92.9–93.8) | 1230 | 104 | yes |
| qwen3-0.6b-q8_0 | poll+s8 | on (– ms) | on-device argmax, 8 steps per readback | 97.0 (95.1–97.5) | 96.9 (95.0–97.3) | 1251 | 104 | yes |
| qwen3-0.6b-q8_0 | poll+s16 | on (– ms) | on-device argmax, 16 steps per readback | 98.7 (97.3–101.6) | 98.6 (97.2–101.4) | 1254 | 102 | yes |
| qwen3-0.6b-q8_0 | s8 | off (– ms) | on-device argmax, 8 steps per readback | 79.0 (78.9–79.1) | 78.9 (78.8–79.0) | 800 | 160 | yes |
| qwen3-0.6b-q8_0 | auto | on (68 ms) | on-device argmax, 8 steps per readback | 96.5 (95.7–99.1) | 96.3 (95.5–99.0) | 1316 | 97 | yes |
| qwen3.5-0.8b-q8_0 | base | off (– ms) | on-device argmax, speculative next step | 20.1 (20.0–20.1) | 20.0 (20.0–20.0) | 786 | 165 | yes |
| qwen3.5-0.8b-q8_0 | poll | on (– ms) | on-device argmax, speculative next step | 81.6 (81.1–82.2) | 81.3 (80.7–81.8) | 1023 | 126 | yes |
| qwen3.5-0.8b-q8_0 | poll+s4 | on (– ms) | on-device argmax, 4 steps per readback | 75.9 (74.1–76.3) | 75.7 (74.0–76.2) | 1020 | 127 | yes |
| qwen3.5-0.8b-q8_0 | poll+s8 | on (– ms) | on-device argmax, 8 steps per readback | 77.7 (75.8–78.3) | 77.6 (75.7–78.2) | 1033 | 124 | yes |
| qwen3.5-0.8b-q8_0 | poll+s16 | on (– ms) | on-device argmax, 16 steps per readback | 77.7 (76.7–78.9) | 77.6 (76.6–78.8) | 1016 | 128 | yes |
| qwen3.5-0.8b-q8_0 | s8 | off (– ms) | on-device argmax, 8 steps per readback | 66.5 (63.2–74.4) | 66.4 (63.1–74.3) | 917 | 141 | yes |
| qwen3.5-0.8b-q8_0 | auto | on (37.4 ms) | on-device argmax, 8 steps per readback | 75.2 (73.5–75.9) | 75.1 (73.4–75.8) | 1055 | 122 | yes |
