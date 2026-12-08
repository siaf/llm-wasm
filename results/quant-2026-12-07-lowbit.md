# Quantization comparison (2026-12-07)

Machine: AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (16 logical CPUs), 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300; Node v22.23.5.
Speed: Chromium (fresh browser per run, model from a local File), `prompt-128.txt` (raw, 128 tokens), 128 greedy tokens, EOS ignored, ctx 4096, median of 3 runs (min–max), threads 4 / auto / gpu (auto = autotuned; used decode/prefill threads in the JSON; gpu = the WebGPU backend in the installed Chrome, adapter amd rdna-3). Peak = the Chromium renderer's peak working set; wasm = the engine's wasm memory (weights + KV cache at ctx 4096 + scratch). PPL: `alice-ch1-2.txt` (Alice in Wonderland ch. I–II, public domain), n_ctx 512, second half of each chunk scored, as llama-perplexity; ours in Node, llama.cpp = its llama-perplexity on the same file. Tools: scripts/tool-eval.mjs, 24 prompts, constrained, thinking off, tool system prompt (selection / args accuracy).

| model | quant | file MiB | wasm module | weights in memory MiB | wasm memory MiB | renderer peak MiB | prefill tok/s 4 / auto / gpu | decode tok/s 4 / auto / gpu | PPL (ours) | PPL (llama.cpp) | tools: selection / args |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | Q8_0 | 610 | `llm-qwen3-q8` (23.1 KB) | 604 | 1066 | 1577 (1576–1580) | 453 (452–465) / 630 (625–662) / 1760 (1573–1790) | 65.4 (64.9–73.5) / 65.0 (64.5–69.1) / 107.3 (105.2–107.5) | 23.073 ± 1.27 | 23.005 ± 1.27 | – |
| Qwen3-0.6B | Q4_K_M | 378 | `llm-qwen3-q4km` (31.8 KB) | 378 | 841 | 1117 (1116–1119) | 519 (470–549) / 728 (703–752) / 1730 (1725–1871) | 95.5 (91.8–95.6) / 91.1 (90.2–94.7) / 133.2 (128.1–135.8) | 24.601 ± 1.37 | 24.741 ± 1.38 | – |
| Qwen3-0.6B | UD-Q4_K_XL | 387 | `llm-qwen3-iq4` (49.4 KB) | 386 | 848 | 1132 (1132–1135) | 481 (479–500) / 713 (630–723) / 1789 (1741–1917) | 92.3 (89.0–92.8) / 91.2 (89.3–92.8) / 125.5 (121.7–127.7) | 23.573 ± 1.29 | 23.775 ± 1.31 | – |
| Qwen3-0.6B | IQ4_XS | 351 | `llm-qwen3-iq4` (49.4 KB) | 348 | 811 | 1062 (1061–1062) | 339 (338–341) / 490 (489–521) / 1687 (1658–1745) | 94.0 (92.0–95.3) / 94.1 (92.9–96.8) / 133.4 (129.0–140.8) | 25.226 ± 1.41 | 25.442 ± 1.42 | – |
| Qwen3-0.6B | IQ4_NL | 364 | `llm-qwen3-iq4nl` (30.3 KB) | 358 | 821 | 1082 (1082–1086) | 349 (333–366) / 516 (449–542) / 1598 (1582–1644) | 94.6 (92.4–97.0) / 91.4 (91.1–97.2) / 128.3 (126.7–128.7) | 25.511 ± 1.43 | 25.523 ± 1.43 | – |
| Qwen3-0.6B | Q3_K_M | 331 | `llm-qwen3-q3km` (50.3 KB) | 332 | 794 | 1023 (1023–1025) | 476 (475–486) / 650 (648–673) / 1789 (1761–1834) | 99.6 (95.4–104.8) / 99.8 (98.7–101.7) / 121.8 (118.2–128.0) | 27.094 ± 1.48 | 27.196 ± 1.49 | – |
| Qwen3-0.6B | Q2_K | 283 | `llm-qwen3-q2k` (42.3 KB) | 279 | 742 | 922 (922–926) | 455 (446–462) / 619 (598–661) / 1792 (1592–2004) | 110.5 (108.1–115.4) / 108.8 (106.8–111.8) / 136.9 (129.2–146.9) | 42.729 ± 2.41 | 43.634 ± 2.47 | – |
| Qwen3.5-0.8B | Q8_0 | 774 | `llm-qwen35-q8` (25.8 KB) | 764 | 989 | 1918 (1917–1921) | 357 (348–390) / 531 (473–546) / 1291 (1255–1316) | 52.4 (52.3–55.2) / 55.2 (48.8–59.1) / 84.8 (84.2–87.5) | 14.877 ± 0.71 | 14.859 ± 0.71 | – |
| Qwen3.5-0.8B | Q4_K_M | 508 | `llm-qwen35-q4km5` (52.2 KB) | 504 | 729 | 1392 (1391–1394) | 409 (390–443) / 562 (510–574) / 1377 (1225–1395) | 75.5 (73.2–76.6) / 74.6 (72.6–75.2) / 95.4 (93.6–99.3) | 15.473 ± 0.74 | 15.557 ± 0.74 | – |
| Qwen3.5-0.8B | UD-Q4_K_XL | 533 | `llm-qwen35-iq45` (60.5 KB) | 528 | 753 | 1445 (1444–1446) | 374 (366–422) / 530 (526–549) / 1368 (1366–1374) | 70.3 (69.1–73.3) / 71.6 (69.6–71.9) / 95.6 (95.3–96.8) | 15.254 ± 0.73 | 15.261 ± 0.73 | – |
| Qwen3.5-0.8B | IQ4_XS | 470 | `llm-qwen35-iq45` (60.5 KB) | 463 | 688 | 1315 (1312–1316) | 282 (281–311) / 395 (394–440) / 1270 (1210–1321) | 75.0 (74.1–77.1) / 74.7 (74.4–77.7) / 102.4 (100.9–103.2) | 15.850 ± 0.76 | 15.912 ± 0.76 | – |
| Qwen3.5-0.8B | IQ4_NL | 483 | `llm-qwen35-iq4nl5` (50.7 KB) | 474 | 698 | 1339 (1337–1340) | 279 (257–315) / 390 (355–391) / 1278 (1072–1318) | 73.7 (71.7–74.2) / 72.8 (71.6–73.0) / 97.7 (96.8–100.5) | 15.827 ± 0.76 | 15.840 ± 0.76 | – |
| Qwen3.5-0.8B | Q3_K_M | 448 | `llm-qwen35-q3km5` (61.5 KB) | 445 | 670 | 1274 (1274–1277) | 398 (392–424) / 517 (509–568) / 1318 (1289–1388) | 78.6 (78.6–82.8) / 78.2 (75.9–80.4) / 102.8 (100.9–104.4) | 17.473 ± 0.84 | 17.585 ± 0.85 | – |

Relative to the same model's Q8_0 file (medians): file size, decode and prefill speed, PPL.

| model | quant | size | decode 4 / auto / gpu | prefill 4 / auto / gpu | PPL Δ |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | Q4_K_M | 0.62× | 1.46× / 1.40× / 1.24× | 1.15× / 1.16× / 0.98× | 6.6% |
| Qwen3-0.6B | UD-Q4_K_XL | 0.63× | 1.41× / 1.40× / 1.17× | 1.06× / 1.13× / 1.02× | 2.2% |
| Qwen3-0.6B | IQ4_XS | 0.58× | 1.44× / 1.45× / 1.24× | 0.75× / 0.78× / 0.96× | 9.3% |
| Qwen3-0.6B | IQ4_NL | 0.60× | 1.45× / 1.41× / 1.20× | 0.77× / 0.82× / 0.91× | 10.6% |
| Qwen3-0.6B | Q3_K_M | 0.54× | 1.52× / 1.53× / 1.13× | 1.05× / 1.03× / 1.02× | 17.4% |
| Qwen3-0.6B | Q2_K | 0.46× | 1.69× / 1.67× / 1.28× | 1.00× / 0.98× / 1.02× | 85.2% |
| Qwen3.5-0.8B | Q4_K_M | 0.66× | 1.44× / 1.35× / 1.13× | 1.15× / 1.06× / 1.07× | 4.0% |
| Qwen3.5-0.8B | UD-Q4_K_XL | 0.69× | 1.34× / 1.30× / 1.13× | 1.05× / 1.00× / 1.06× | 2.5% |
| Qwen3.5-0.8B | IQ4_XS | 0.61× | 1.43× / 1.35× / 1.21× | 0.79× / 0.74× / 0.98× | 6.5% |
| Qwen3.5-0.8B | IQ4_NL | 0.62× | 1.41× / 1.32× / 1.15× | 0.78× / 0.74× / 0.99× | 6.4% |
| Qwen3.5-0.8B | Q3_K_M | 0.58× | 1.50× / 1.42× / 1.21× | 1.12× / 0.97× / 1.02× | 17.4% |

Weight bytes by type (matrices):

- Qwen3-0.6B-Q8_0.gguf: Q8_0 604 MiB
- Qwen3-0.6B-Q4_K_M.gguf: Q6_K 168 MiB, Q4_K 205 MiB
- Qwen3-0.6B-UD-Q4_K_XL.gguf: Q6_K 173 MiB, Q5_K 45 MiB, Q4_K 140 MiB, IQ4_XS 24 MiB
- Qwen3-0.6B-IQ4_XS.gguf: Q6_K 122 MiB, IQ4_XS 223 MiB
- Qwen3-0.6B-IQ4_NL.gguf: Q6_K 122 MiB, IQ4_NL 236 MiB
- Qwen3-0.6B-Q3_K_M.gguf: Q6_K 122 MiB, Q3_K 108 MiB, Q4_K 92 MiB, Q5_K 3 MiB
- Qwen3-0.6B-Q2_K.gguf: Q6_K 122 MiB, Q2_K 83 MiB, Q3_K 72 MiB
- Qwen3.5-0.8B-Q8_0.gguf: Q8_0 762 MiB, F32 2 MiB
- Qwen3.5-0.8B-Q4_K_M.gguf: Q6_K 235 MiB, Q4_K 161 MiB, Q5_K 99 MiB, Q8_0 1 MiB, F32 2 MiB
- Qwen3.5-0.8B-UD-Q4_K_XL.gguf: Q6_K 233 MiB, Q5_K 144 MiB, Q4_K 85 MiB, F16 1 MiB, F32 2 MiB, Q8_0 38 MiB, IQ4_XS 19 MiB
- Qwen3.5-0.8B-IQ4_XS.gguf: Q6_K 199 MiB, IQ4_XS 231 MiB, Q8_0 1 MiB, F32 2 MiB, Q5_K 27 MiB
- Qwen3.5-0.8B-IQ4_NL.gguf: Q6_K 199 MiB, IQ4_NL 245 MiB, Q8_0 1 MiB, F32 2 MiB, Q5_K 27 MiB
- Qwen3.5-0.8B-Q3_K_M.gguf: Q6_K 199 MiB, Q3_K 99 MiB, Q4_K 134 MiB, Q5_K 3 MiB, Q8_0 1 MiB, F32 2 MiB
