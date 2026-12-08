# Benchmark kit report

Generated 2026-12-08 from 30 result file(s) (28 browser runs, 2 native runs). Raw 128-token prompt (`bench/prompts/prompt-128.txt`), 128 greedy tokens, EOS ignored; tok/s, best thread count per engine (median of runs); llama.cpp: llama-bench pp128 / tg128.

## Machines

| machine | hardware | browsers | native llama.cpp |
|---|---|---|---|
| m4 | Apple M4 Max, 16 cores / 16 threads, 12P + 4E, 128 GB RAM LPDDR5, Apple M4 Max, macOS 27.2.1 (26B131), power: AC | Chrome 158.0.0.0, Firefox 161.0, Safari 27.2 | Metal (b13041) |
| here: Ryzen AI 7 PRO 350 + Radeon 860M (reference) | AMD Ryzen AI 7 PRO 350 w/ Radeon 860M, 16 threads, 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300 | Chrome / Chromium (scripts/compare.mjs) | CPU, Vulkan (b13041) |

## Decode / prefill tok/s per model

Cells: decode / prefill (pp128) tok/s. Rows: backend · browser.

### Qwen3-0.6B Q8_0

![Qwen3-0.6B Q8_0](kit-2026-12-08-m4-consolidated-qwen3-0.6b-q8_0.svg)

| backend · browser | m4 | here: Ryzen AI 7 PRO 350 + Radeon 860M |
|---|---:|---:|
| llm.wasm WebGPU · Chrome | 336.5 / 4864 | 108.1 / 1594 |
| llm.wasm WebGPU · Firefox | 319.3 / 3941 | – |
| llm.wasm WebGPU · Safari | 319.6 / 4236 | – |
| llm.wasm (wasm) · Chrome | 327.5 / 2308 | 69.3 / 632 |
| llm.wasm (wasm) · Firefox | 323.4 / 984 | – |
| llm.wasm (wasm) · Safari | 186.7 / 351 | – |
| wllama · Chrome | 159.1 / 476 | 47.7 / 266 |
| wllama · Firefox | 136.8 / 327 | – |
| wllama · Safari | 106.5 / 263 | – |
| llama.cpp CPU | 275.2 / 2816 | 68.4 / 620 |
| llama.cpp Metal | 351.8 / 8659 | – |
| llama.cpp Vulkan | – | 101.7 / 2737 |

### Qwen3.5-0.8B Q8_0

![Qwen3.5-0.8B Q8_0](kit-2026-12-08-m4-consolidated-qwen3.5-0.8b-q8_0.svg)

| backend · browser | m4 | here: Ryzen AI 7 PRO 350 + Radeon 860M |
|---|---:|---:|
| llm.wasm WebGPU · Chrome | 365.4 / 4216 | 86.5 / 1204 |
| llm.wasm WebGPU · Firefox | 325.0 / 2993 | – |
| llm.wasm WebGPU · Safari | 314.6 / 3419 | – |
| llm.wasm (wasm) · Chrome | 251.9 / 1722 | 54.9 / 451 |
| llm.wasm (wasm) · Firefox | 244.3 / 897 | – |
| llm.wasm (wasm) · Safari | 158.0 / 306 | – |
| wllama · Chrome | 132.1 / 363 | 41.5 / 220 |
| wllama · Firefox | 111.6 / 257 | – |
| wllama · Safari | 60.3 / 122 | – |
| llama.cpp CPU | 199.5 / 1641 | 53.9 / 461 |
| llama.cpp Metal | 275.1 / 6342 | – |
| llama.cpp Vulkan | – | 75.7 / 1884 |

### Qwen3-1.7B Q4_K_M

![Qwen3-1.7B Q4_K_M](kit-2026-12-08-m4-consolidated-qwen3-1.7b-q4_k_m.svg)

| backend · browser | m4 | here: Ryzen AI 7 PRO 350 + Radeon 860M |
|---|---:|---:|
| llm.wasm WebGPU · Chrome | 185.5 / 2039 | 53.4 / 628 |
| llm.wasm WebGPU · Firefox | 167.5 / 1772 | – |
| llm.wasm WebGPU · Safari | 174.8 / 1757 | – |
| llm.wasm (wasm) · Chrome | 163.6 / 629 | 37.2 / 254 |
| llm.wasm (wasm) · Firefox | 113.3 / 317 | – |
| llm.wasm (wasm) · Safari | 67.1 / 91 | – |
| wllama · Chrome | 97.2 / 196 | 29.6 / 68 |
| wllama · Firefox | 68.1 / 120 | – |
| wllama · Safari | 28.9 / 44 | – |
| llama.cpp CPU | 158.3 / 700 | 39.4 / 412 |
| llama.cpp Metal | 244.5 / 3388 | – |
| llama.cpp Vulkan | – | 59.9 / 831 |

### Qwen3.5-2B Q4_K_M

![Qwen3.5-2B Q4_K_M](kit-2026-12-08-m4-consolidated-qwen3.5-2b-q4_k_m.svg)

| backend · browser | m4 | here: Ryzen AI 7 PRO 350 + Radeon 860M |
|---|---:|---:|
| llm.wasm WebGPU · Chrome | 177.1 / 1951 | 41.8 / 559 |
| llm.wasm WebGPU · Firefox | 170.7 / 1574 | – |
| llm.wasm WebGPU · Safari | 166.2 / 1641 | – |
| llm.wasm (wasm) · Chrome | 128.1 / 554 | 29.2 / 197 |
| llm.wasm (wasm) · Firefox | 91.9 / 303 | – |
| llm.wasm (wasm) · Safari | 54.1 / 89 | – |
| llama.cpp CPU | 133.9 / 621 | 29.0 / 327 |
| llama.cpp Metal | 201.4 / 3062 | – |
| llama.cpp Vulkan | – | 47.6 / 653 |

### Qwen3.5-4B Q4_K_M

![Qwen3.5-4B Q4_K_M](kit-2026-12-08-m4-consolidated-qwen3.5-4b-q4_k_m.svg)

| backend · browser | m4 | here: Ryzen AI 7 PRO 350 + Radeon 860M |
|---|---:|---:|
| llm.wasm WebGPU · Chrome | 90.3 / 858 | 20.9 / 234 |
| llm.wasm WebGPU · Firefox | 84.2 / 693 | – |
| llm.wasm WebGPU · Safari | 86.4 / 744 | – |
| llm.wasm (wasm) · Chrome | 53.5 / 178 | 15.2 / 90 |
| llm.wasm (wasm) · Firefox | 44.2 / 117 | – |
| llm.wasm (wasm) · Safari | 25.9 / 34 | – |
| llama.cpp CPU | 66.1 / 256 | 14.6 / 144 |
| llama.cpp Metal | 94.2 / 1305 | – |
| llama.cpp Vulkan | – | 20.7 / 330 |

### Qwen3.5-4B Q8_0

![Qwen3.5-4B Q8_0](kit-2026-12-08-m4-consolidated-qwen3.5-4b-q8_0.svg)

| backend · browser | m4 | here: Ryzen AI 7 PRO 350 + Radeon 860M |
|---|---:|---:|
| llm.wasm WebGPU · Chrome | 86.7 / 921 | 15.2 / 227 |
| llm.wasm WebGPU · Firefox | 84.7 / 752 | – |
| llm.wasm WebGPU · Safari | 85.7 / 803 | – |
| llm.wasm (wasm) · Chrome | 49.2 / 231 | 10.5 / 76 |
| llm.wasm (wasm) · Firefox | 52.7 / 129 | – |
| llama.cpp CPU | 49.1 / 346 | 10.0 / 69 |
| llama.cpp Metal | 79.4 / 1404 | – |

### Qwen4-35B-A3B UD-Q4_K_M

![Qwen4-35B-A3B UD-Q4_K_M](kit-2026-12-08-m4-consolidated-qwen4-35b-a3b-ud-q4_k_m.svg)

| backend · browser | m4 | here: Ryzen AI 7 PRO 350 + Radeon 860M |
|---|---:|---:|
| llm.wasm WebGPU · Chrome | 73.2 / 402 | 12.1 / 112 |
| llm.wasm WebGPU · Firefox | 62.2 / 350 | – |
| llm.wasm WebGPU (expert offload) · Chrome | – | 9.7 / 59 |
| llm.wasm (wasm) · Chrome | 47.4 / 210 | 12.1 / 16 |
| llm.wasm (wasm) · Firefox | 42.0 / 129 | – |
| llama.cpp CPU | 35.7 / 153 | 11.6 / 68 |
| llama.cpp Metal | 72.7 / 865 | – |
| llama.cpp Vulkan | – | 11.8 / 152 |

## Expert offload (MoE on WebGPU under a GPU memory budget)

Decode-only cache stats over the measured 128 tokens. Experts on the GPU: slots in the GPU cache / all experts.

| machine · browser | model | budget | experts on GPU | decode tok/s | prefill tok/s | decode hit rate | expert uploads / token | MB uploaded / token | stops / token |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| here: Ryzen AI 7 PRO 350 + Radeon 860M · Chrome (offload-bench) | Qwen4-35B-A3B UD-Q4_K_M | 16 GiB | 6818 / 10240 | 9.7 | 59 | 98.5% | 4.9 | 9.7 | 4.4 |
| here: Ryzen AI 7 PRO 350 + Radeon 860M · Chrome (offload-bench) | Qwen4-35B-A3B UD-Q4_K_M | 12 GiB | 4649 / 10240 | 7.5 | 52 | 96.2% | 12.3 | 24.3 | 9.6 |
| here: Ryzen AI 7 PRO 350 + Radeon 860M · Chrome (offload-bench) | Qwen4-35B-A3B UD-Q4_K_M | 8 GiB | 2480 / 10240 | 3.4 | 18 | 85.5% | 46.6 | 92.2 | 24.9 |

## llama.cpp --n-cpu-moe (MoE experts of the first n layers in RAM)

| machine | backend | model | n-cpu-moe | pp128 tok/s | tg128 tok/s |
|---|---|---|---:|---:|---:|
| m4 | Metal | Qwen4-35B-A3B UD-Q4_K_M | 0 | 865 | 72.7 |

## Vision (Qwen3.5-0.8B + mmproj F16, synthetic 768×768 image)

| machine · browser | engine | image tokens | encode ms | TTFT ms (image + question) |
|---|---|---:|---:|---:|
| m4 · Chrome | llm.wasm (wasm) | 576 | 618 (611–685) | 1007 (994–1097) |
| m4 · Chrome | llm.wasm WebGPU | 576 | 352 (351–357) | 484 (482–495) |
| m4 · Chrome | llm.wasm (wasm) | 576 | 889 (857–892) | 1354 (1352–1373) |
| m4 · Chrome | llm.wasm WebGPU | 576 | 354 (353–369) | 490 (486–519) |
| m4 · Firefox | llm.wasm (wasm) | 576 | 869 (833–898) | 1582 (1546–1610) |
| m4 · Firefox | llm.wasm WebGPU | 576 | 692 (597–699) | 907 (903–909) |
| m4 · Safari | llm.wasm (wasm) | 576 | 1977 (1939–1979) | 3979 (3959–3980) |
| m4 · Safari | llm.wasm WebGPU | 576 | 473 (463–483) | 615 (612–643) |

## Details per machine

### m4

Apple M4 Max, 16 cores / 16 threads, 12P + 4E, 128 GB RAM LPDDR5, Apple M4 Max, macOS 27.2.1 (26B131), power: AC

**Qwen3-0.6B Q8_0 — Chrome 158.0.0.0** (label m4c-chrome, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | 1 (1) | 97.8 (97.0–99.5) | 242 (240–244) | 529 (526–533) | 275 (269–292) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | 4 (4) | 293.9 (292.5–296.4) | 931 (921–937) | 138 (137–139) | 229 (217–229) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | 8 (8) | 318.6 (310.7–330.3) | 1798 (1755–1820) | 71 (71–73) | 218 (217–230) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 327.5 (314.4–337.5) | 2308 (2155–2444) | 56 (53–60) | 227 (227–238) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 332.1 (331.9–332.9) | 4864 (4863–4877) | 26 (26–26) | 225 (214–231) |
| wllama b12637-0b51bb2 | 1 (1) | 35.2 (34.8–35.6) | 68 (67–68) | 1922 (1905–1925) | 493 (413–518) |
| wllama b12637-0b51bb2 | 4 (4) | 100.7 (98.6–101.2) | 259 (252–262) | 505 (499–520) | 462 (452–463) |
| wllama b12637-0b51bb2 | 8 (8) | 158.8 (155.9–160.3) | 476 (462–489) | 276 (270–284) | 444 (436–457) |
| wllama b12637-0b51bb2 | auto (8) | 159.1 (130.6–159.8) | 471 (400–484) | 279 (272–330) | 475 (453–556) |

Prefill tok/s by prompt length and decode tok/s at depth (8 threads, 1 run):

| engine | pp32 | pp128 | pp512 | pp2048 | tg @ 2048 | tg @ 8192 |
|---|---:|---:|---:|---:|---:|---:|
| llmwasm | 1516 | 1540 | 1279 | 722 | 187.1 | 77.5 |
| llmwasm-webgpu | 2293 | 4950 | 5709 | 4123 | 255.9 | 165.9 |
| wllama | 347 | 306 | 347 | 262 | 35.1 | 9.9 |

llm.wasm in-cache kernel (relaxed_signed): gate 3072x1024 1t GEMM 122 / GEMV 81 GMAC/s; gate 3072x1024 4t GEMM 432 / GEMV 261 GMAC/s; gate 3072x1024 8t GEMM 773 / GEMV 380 GMAC/s; down 1024x3072 1t GEMM 119 / GEMV 79 GMAC/s; down 1024x3072 4t GEMM 430 / GEMV 259 GMAC/s; down 1024x3072 8t GEMM 772 / GEMV 366 GMAC/s

**Qwen3-0.6B Q8_0 — Chrome 158.0.0.0** (label m4c-chrome2, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | 1 (1) | 96.4 (95.7–98.6) | 237 (223–240) | 541 (533–574) | 279 (274–348) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | 4 (4) | 285.4 (278.8–287.3) | 869 (816–902) | 148 (142–157) | 215 (214–223) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | 8 (8) | 318.9 (304.1–319.5) | 1473 (1465–1580) | 87 (81–88) | 224 (208–238) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8) | 322.4 (316.5–325.3) | 1519 (1510–1521) | 85 (84–85) | 234 (223–236) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 336.5 (331.1–338.2) | 4852 (4834–4883) | 26 (26–27) | 244 (232–245) |
| wllama b12637-0b51bb2 | 1 (1) | 34.2 (33.6–35.0) | 65 (65–66) | 1985 (1954–1991) | 492 (419–492) |
| wllama b12637-0b51bb2 | 4 (4) | 93.4 (92.1–93.6) | 230 (225–243) | 570 (538–580) | 450 (448–468) |
| wllama b12637-0b51bb2 | 8 (8) | 150.0 (149.3–151.4) | 413 (409–425) | 318 (310–321) | 453 (446–454) |
| wllama b12637-0b51bb2 | auto (8) | 148.7 (147.7–148.9) | 403 (392–415) | 326 (317–335) | 445 (445–450) |

Prefill tok/s by prompt length and decode tok/s at depth (8 threads, 1 run):

| engine | pp32 | pp128 | pp512 | pp2048 | tg @ 2048 | tg @ 8192 |
|---|---:|---:|---:|---:|---:|---:|
| llmwasm | 1481 | 1485 | 1205 | 692 | 185.1 | 73.4 |
| llmwasm-webgpu | 2812 | 5416 | 5684 | 4176 | 235.3 | 158.7 |
| wllama | 336 | 369 | 342 | 257 | 34.0 | 9.6 |

llm.wasm in-cache kernel (relaxed_signed): gate 3072x1024 1t GEMM 117 / GEMV 78 GMAC/s; gate 3072x1024 4t GEMM 414 / GEMV 248 GMAC/s; gate 3072x1024 8t GEMM 744 / GEMV 363 GMAC/s; down 1024x3072 1t GEMM 114 / GEMV 76 GMAC/s; down 1024x3072 4t GEMM 409 / GEMV 243 GMAC/s; down 1024x3072 8t GEMM 739 / GEMV 349 GMAC/s

**Qwen3-0.6B Q8_0 — Firefox 161.0** (label m4c-firefox, 2026-12-08; WebGPU: ; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | 1 (1) | 67.3 (67.3–69.4) | 106 (106–107) | 1212 (1194–1212) | 364 (353–370) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | 4 (4) | 237.2 (224.7–238.7) | 421 (416–422) | 305 (304–308) | 358 (345–367) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | 8 (8) | 323.4 (300.6–323.6) | 828 (776–828) | 155 (155–165) | 373 (372–399) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 303.5 (301.1–320.3) | 984 (958–1075) | 130 (119–134) | 400 (386–407) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 319.3 (253.8–320.4) | 3941 (3421–4071) | 33 (32–38) | 567 (565–598) |
| wllama b12637-0b51bb2 | 1 (1) | 26.4 (25.7–26.4) | 51 (50–51) | 2553 (2538–2613) | 697 (693–710) |
| wllama b12637-0b51bb2 | 4 (4) | 81.1 (79.6–81.5) | 174 (172–176) | 748 (740–756) | 639 (634–645) |
| wllama b12637-0b51bb2 | 8 (8) | 136.8 (129.4–137.7) | 327 (307–336) | 399 (389–425) | 646 (644–649) |
| wllama b12637-0b51bb2 | auto (8) | 136.4 (121.3–136.9) | 320 (295–331) | 408 (396–443) | 643 (640–646) |

Prefill tok/s by prompt length and decode tok/s at depth (8 threads, 1 run):

| engine | pp32 | pp128 | pp512 | pp2048 | tg @ 2048 | tg @ 8192 |
|---|---:|---:|---:|---:|---:|---:|
| llmwasm | 730 | 722 | 645 | 449 | 154.9 | 70.4 |
| llmwasm-webgpu | 1366 | 4183 | 4792 | 3263 | 176.9 | 25.8 |
| wllama | 269 | 258 | 203 | 215 | 31.5 | 8.7 |

llm.wasm in-cache kernel (relaxed_signed): gate 3072x1024 1t GEMM 48 / GEMV 46 GMAC/s; gate 3072x1024 4t GEMM 189 / GEMV 166 GMAC/s; gate 3072x1024 8t GEMM 348 / GEMV 242 GMAC/s; down 1024x3072 1t GEMM 48 / GEMV 46 GMAC/s; down 1024x3072 4t GEMM 184 / GEMV 160 GMAC/s; down 1024x3072 8t GEMM 339 / GEMV 242 GMAC/s

**Qwen3-0.6B Q8_0 — Safari 27.2** (label m4c-safari, 2026-12-08; WebGPU: apple apple apple; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | 1 (1) | 32.1 (32.0–32.4) | 45 (45–46) | 2825 (2782–2838) | 218 (216–283) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | 4 (4) | 119.7 (119.5–122.9) | 179 (164–179) | 717 (715–780) | 202 (197–678) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | 8 (8) | 139.1 (110.7–212.4) | 330 (305–350) | 388 (366–419) | 215 (200–228) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8) | 186.7 (136.2–210.0) | 351 (336–352) | 365 (364–381) | 217 (206–726) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 319.6 (297.7–326.3) | 4236 (3958–4275) | 30 (30–32) | 396 (372–720) |
| wllama b12637-0b51bb2 | 1 (1) | 21.7 (21.6–22.0) | 36 (36–36) | 3629 (3624–3638) | 628 (618–985) |
| wllama b12637-0b51bb2 | 4 (4) | 69.4 (66.2–69.6) | 139 (138–139) | 940 (939–946) | 554 (547–557) |
| wllama b12637-0b51bb2 | 8 (8) | 106.5 (106.5–106.8) | 263 (259–266) | 500 (494–506) | 568 (560–678) |
| wllama b12637-0b51bb2 | auto (4) | 68.2 (67.2–69.5) | 138 (138–139) | 942 (939–943) | 582 (552–757) |

Prefill tok/s by prompt length and decode tok/s at depth (8 threads, 1 run):

| engine | pp32 | pp128 | pp512 | pp2048 | tg @ 2048 | tg @ 8192 |
|---|---:|---:|---:|---:|---:|---:|
| llmwasm | 343 | 345 | 330 | 275 | 145.9 | 70.1 |
| wllama | 249 | 242 | 196 | 114 | 19.8 | 8.9 |

llm.wasm in-cache kernel (simd): gate 3072x1024 1t GEMM 21 / GEMV 21 GMAC/s; gate 3072x1024 4t GEMM 80 / GEMV 78 GMAC/s; gate 3072x1024 8t GEMM 157 / GEMV 123 GMAC/s; down 1024x3072 1t GEMM 21 / GEMV 21 GMAC/s; down 1024x3072 4t GEMM 80 / GEMV 78 GMAC/s; down 1024x3072 8t GEMM 157 / GEMV 122 GMAC/s

**Qwen3.5-0.8B Q8_0 — Chrome 158.0.0.0** (label m4c-chrome, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 251.9 (241.7–253.2) | 1722 (1686–1740) | 75 (74–76) | 515 (512–540) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 351.2 (331.9–355.0) | 4088 (3911–4221) | 31 (30–33) | 460 (392–551) |
| wllama b12637-0b51bb2 | auto (8) | 131.6 (130.6–136.9) | 363 (362–366) | 355 (351–355) | 654 (615–662) |

**Qwen3.5-0.8B Q8_0 — Chrome 158.0.0.0** (label m4c-chrome2, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8) | 248.3 (241.9–248.8) | 1320 (1275–1323) | 97 (97–101) | 527 (525–535) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 365.4 (347.3–365.5) | 4216 (4064–4286) | 30 (30–32) | 464 (390–514) |
| wllama b12637-0b51bb2 | auto (8) | 132.1 (127.3–133.2) | 361 (360–371) | 357 (347–357) | 612 (606–651) |

**Qwen3.5-0.8B Q8_0 — Firefox 161.0** (label m4c-firefox, 2026-12-08; WebGPU: ; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 244.3 (241.1–248.8) | 897 (814–906) | 143 (142–158) | 579 (574–580) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 325.0 (324.0–327.4) | 2993 (2956–3026) | 43 (42–43) | 769 (752–779) |
| wllama b12637-0b51bb2 | auto (8) | 111.6 (101.0–113.3) | 257 (256–259) | 499 (495–502) | 905 (885–909) |

**Qwen3.5-0.8B Q8_0 — Safari 27.2** (label m4c-safari, 2026-12-08; WebGPU: apple apple apple; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8) | 158.0 (155.7–158.4) | 306 (304–306) | 419 (418–422) | 327 (303–332) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 314.6 (312.8–319.8) | 3419 (3062–3459) | 38 (37–42) | 548 (538–550) |
| wllama b12637-0b51bb2 | auto (4) | 60.3 (59.0–60.9) | 122 (120–122) | 1053 (1050–1067) | 1073 (783–1428) |

**Qwen3-1.7B Q4_K_M — Chrome 158.0.0.0** (label m4c-chrome, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 163.6 (161.9–167.5) | 629 (624–635) | 204 (202–205) | 333 (319–342) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 176.0 (175.7–176.3) | 2032 (2027–2041) | 63 (63–63) | 313 (300–317) |
| wllama b12637-0b51bb2 | auto (8) | 97.2 (96.8–97.3) | 196 (195–197) | 665 (663–668) | 516 (515–519) |

**Qwen3-1.7B Q4_K_M — Chrome 158.0.0.0** (label m4c-chrome2, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 162.2 (155.8–172.8) | 616 (612–644) | 208 (199–209) | 353 (331–391) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 185.5 (185.3–185.8) | 2039 (2007–2043) | 63 (63–64) | 320 (309–326) |
| wllama b12637-0b51bb2 | auto (8) | 95.7 (94.2–96.0) | 195 (194–197) | 668 (660–672) | 525 (517–526) |

**Qwen3-1.7B Q4_K_M — Firefox 161.0** (label m4c-firefox, 2026-12-08; WebGPU: ; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 113.3 (110.3–114.7) | 317 (312–323) | 404 (397–411) | 622 (606–627) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 167.5 (141.4–183.4) | 1772 (1553–1798) | 72 (71–83) | 769 (733–772) |
| wllama b12637-0b51bb2 | auto (8) | 68.1 (67.0–69.0) | 120 (119–122) | 1085 (1068–1093) | 731 (717–847) |

**Qwen3-1.7B Q4_K_M — Safari 27.2** (label m4c-safari, 2026-12-08; WebGPU: apple apple apple; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8) | 67.1 (66.6–67.1) | 91 (91–91) | 1405 (1402–1409) | 317 (303–321) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 174.8 (174.2–175.8) | 1757 (1745–1761) | 73 (73–73) | 588 (579–625) |
| wllama b12637-0b51bb2 | auto (4) | 28.9 (23.8–29.1) | 44 (44–44) | 2966 (2930–3962) | 687 (684–845) |

**Qwen3.5-2B Q4_K_M — Chrome 158.0.0.0** (label m4c-chrome, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 128.1 (119.4–131.0) | 554 (526–583) | 231 (220–244) | 517 (494–528) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 177.1 (176.6–177.2) | 1951 (1946–1962) | 66 (65–66) | 482 (480–582) |

**Qwen3.5-2B Q4_K_M — Chrome 158.0.0.0** (label m4c-chrome2, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 123.4 (121.1–124.6) | 554 (528–555) | 232 (231–243) | 540 (526–557) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 176.2 (164.5–176.3) | 1947 (1909–1966) | 66 (65–67) | 482 (475–532) |

**Qwen3.5-2B Q4_K_M — Firefox 161.0** (label m4c-firefox, 2026-12-08; WebGPU: ; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 91.9 (91.3–92.5) | 303 (302–309) | 423 (414–424) | 795 (788–926) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 170.7 (170.3–172.1) | 1574 (1543–1578) | 81 (81–83) | 923 (918–1007) |

**Qwen3.5-2B Q4_K_M — Safari 27.2** (label m4c-safari, 2026-12-08; WebGPU: apple apple apple; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8) | 54.1 (53.7–54.5) | 89 (88–90) | 1434 (1430–1452) | 410 (392–427) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 166.2 (164.9–169.1) | 1641 (1616–1644) | 78 (78–79) | 756 (746–767) |

**Qwen3.5-4B Q4_K_M — Chrome 158.0.0.0** (label m4c-chrome, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 49.7 (49.6–52.4) | 177 (166–186) | 723 (690–770) | 1063 (927–1083) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 90.3 (80.0–90.7) | 858 (835–858) | 149 (149–153) | 836 (822–869) |

**Qwen3.5-4B Q4_K_M — Chrome 158.0.0.0** (label m4c-chrome2, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 53.5 (48.8–54.1) | 178 (163–188) | 721 (683–784) | 921 (856–1166) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 89.9 (76.4–91.7) | 858 (858–862) | 149 (149–149) | 850 (781–912) |

**Qwen3.5-4B Q4_K_M — Firefox 161.0** (label m4c-firefox, 2026-12-08; WebGPU: ; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 44.2 (44.1–45.2) | 117 (117–122) | 1093 (1054–1094) | 1429 (1429–1458) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 84.2 (80.3–84.2) | 693 (676–710) | 185 (181–190) | 1483 (1460–1596) |

**Qwen3.5-4B Q4_K_M — Safari 27.2** (label m4c-safari, 2026-12-08; WebGPU: apple apple apple; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8) | 25.9 (25.9–26.0) | 34 (34–35) | 3733 (3690–3745) | 668 (662–686) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 86.4 (85.8–86.9) | 744 (733–747) | 172 (172–175) | 1362 (1311–1396) |

**Qwen3.5-4B Q8_0 — Chrome 158.0.0.0** (label m4c-chrome, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 49.2 (48.6–49.6) | 231 (212–231) | 555 (554–605) | 1061 (1029–1063) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 86.7 (86.7–88.5) | 921 (914–922) | 139 (139–140) | 1145 (1109–1177) |

**Qwen3.5-4B Q8_0 — Chrome 158.0.0.0** (label m4c-chrome2, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 46.2 (45.4–47.6) | 210 (199–215) | 609 (596–643) | 1139 (1102–1394) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 68.1 (64.2–86.0) | 838 (804–870) | 153 (147–159) | 1300 (1055–1383) |

**Qwen3.5-4B Q8_0 — Firefox 161.0** (label m4c-firefox, 2026-12-08; WebGPU: ; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/16) | 52.7 (51.3–54.7) | 129 (101–143) | 990 (895–1269) | 2108 (2054–2132) |
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 84.7 (83.8–85.1) | 752 (752–755) | 170 (170–170) | 2217 (2161–2224) |

**Qwen3.5-4B Q8_0 — Safari 27.2** (label m4c-safari, 2026-12-08; WebGPU: apple apple apple; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 85.7 (85.2–85.8) | 803 (800–806) | 160 (159–160) | 1988 (1978–1996) |
| llmwasm | – | skipped: needs WebAssembly multi-memory (model > 4 GiB), not in this browser | | | |

**Qwen4-35B-A3B UD-Q4_K_M — Chrome 158.0.0.0** (label m4c-chrome, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 68.0 (62.8–73.1) | 394 (367–422) | 326 (304–349) | 17424 (17144–17705) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 43.3 (41.6–44.9) | 185 (183–188) | 691 (683–699) | 48221 (46891–49551) |

**Qwen4-35B-A3B UD-Q4_K_M — Chrome 158.0.0.0** (label m4c-chrome2, 2026-12-08; WebGPU: apple metal-3; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 73.2 (71.4–75.0) | 402 (381–424) | 320 (303–337) | 19612 (16478–22746) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 47.4 (46.9–47.9) | 210 (184–237) | 619 (541–697) | 43883 (43348–44419) |

**Qwen4-35B-A3B UD-Q4_K_M — Firefox 161.0** (label m4c-firefox, 2026-12-08; WebGPU: ; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm-webgpu llm.wasm 1.0.0 (ece7e80) | auto (gpu) | 62.2 (59.7–64.7) | 350 (344–356) | 366 (360–373) | 15756 (14607–16906) |
| llmwasm llm.wasm 1.0.0 (ece7e80) | auto (8/12) | 42.0 (41.8–42.1) | 129 (126–132) | 996 (973–1018) | 11779 (10977–12582) |

**Qwen4-35B-A3B UD-Q4_K_M — Safari 27.2** (label m4c-safari, 2026-12-08; WebGPU: apple apple apple; GPU budget No limit)

| engine | threads | decode tok/s | prefill tok/s | TTFT ms | load ms |
|---|---|---:|---:|---:|---:|
| llmwasm | – | skipped: needs WebAssembly multi-memory (model > 4 GiB), not in this browser | | | |
| | | 2 failed run(s): Doesn't fit in Safari (per-tab memory limit ~8 GB) — use Chrome or Firefox: this model needs ~23.9 G | | | |

**Native llama.cpp 1.1.1-dev (build 13041, commit 56354d960) AppleClang 21.0.0.21000101 for Darwin arm64 (metal, 2026-12-08)**

| model | suite | ngl | threads | test | tok/s |
|---|---|---:|---:|---|---:|
| Qwen3-0.6B Q8_0 | cpu t=1 | 0 | 1 | pp128 | 326.3 |
| Qwen3-0.6B Q8_0 | cpu t=1 | 0 | 1 | tg128 | 103.2 |
| Qwen3-0.6B Q8_0 | cpu t=4 | 0 | 4 | pp128 | 1257.5 |
| Qwen3-0.6B Q8_0 | cpu t=4 | 0 | 4 | tg128 | 255.6 |
| Qwen3-0.6B Q8_0 | cpu t=8 | 0 | 8 | pp128 | 2285.5 |
| Qwen3-0.6B Q8_0 | cpu t=8 | 0 | 8 | tg128 | 275.2 |
| Qwen3-0.6B Q8_0 | cpu t=auto | 0 | 12 | pp128 | 2816.3 |
| Qwen3-0.6B Q8_0 | cpu t=auto | 0 | 12 | tg128 | 221.3 |
| Qwen3-0.6B Q8_0 | cpu prefill sweep | 0 | 12 | pp32 | 2479.2 |
| Qwen3-0.6B Q8_0 | cpu prefill sweep | 0 | 12 | pp128 | 2745.5 |
| Qwen3-0.6B Q8_0 | cpu prefill sweep | 0 | 12 | pp512 | 2078.2 |
| Qwen3-0.6B Q8_0 | cpu prefill sweep | 0 | 12 | pp2048 | 1353.9 |
| Qwen3-0.6B Q8_0 | cpu depth | 0 | 12 | tg32 @ d2048 | 110.6 |
| Qwen3-0.6B Q8_0 | cpu depth | 0 | 12 | tg32 @ d8192 | 39.8 |
| Qwen3-0.6B Q8_0 | cpu depth | 0 | 12 | tg32 @ d16384 | 18.6 |
| Qwen3-0.6B Q8_0 | gpu | 99 | 12 | pp32 | 3010.8 |
| Qwen3-0.6B Q8_0 | gpu | 99 | 12 | pp128 | 8658.8 |
| Qwen3-0.6B Q8_0 | gpu | 99 | 12 | pp512 | 11196.8 |
| Qwen3-0.6B Q8_0 | gpu | 99 | 12 | pp2048 | 7541.1 |
| Qwen3-0.6B Q8_0 | gpu | 99 | 12 | tg128 | 351.8 |
| Qwen3-0.6B Q8_0 | gpu depth | 99 | 12 | tg32 @ d2048 | 265.8 |
| Qwen3-0.6B Q8_0 | gpu depth | 99 | 12 | tg32 @ d8192 | 195.0 |
| Qwen3-0.6B Q8_0 | gpu depth | 99 | 12 | tg32 @ d16384 | 125.6 |
| Qwen3.5-0.8B Q8_0 | cpu | 0 | 12 | pp128 | 1641.4 |
| Qwen3.5-0.8B Q8_0 | cpu | 0 | 12 | tg128 | 199.5 |
| Qwen3.5-0.8B Q8_0 | gpu | 99 | 12 | pp128 | 6342.2 |
| Qwen3.5-0.8B Q8_0 | gpu | 99 | 12 | tg128 | 275.1 |
| Qwen3-1.7B Q4_K_M | cpu | 0 | 12 | pp128 | 700.3 |
| Qwen3-1.7B Q4_K_M | cpu | 0 | 12 | tg128 | 158.3 |
| Qwen3-1.7B Q4_K_M | gpu | 99 | 12 | pp128 | 3388.3 |
| Qwen3-1.7B Q4_K_M | gpu | 99 | 12 | tg128 | 244.5 |
| Qwen3.5-2B Q4_K_M | cpu | 0 | 12 | pp128 | 621.1 |
| Qwen3.5-2B Q4_K_M | cpu | 0 | 12 | tg128 | 133.9 |
| Qwen3.5-2B Q4_K_M | gpu | 99 | 12 | pp128 | 3062.2 |
| Qwen3.5-2B Q4_K_M | gpu | 99 | 12 | tg128 | 201.4 |
| Qwen3.5-4B Q4_K_M | cpu | 0 | 12 | pp128 | 256.3 |
| Qwen3.5-4B Q4_K_M | cpu | 0 | 12 | tg128 | 66.1 |
| Qwen3.5-4B Q4_K_M | gpu | 99 | 12 | pp128 | 1304.7 |
| Qwen3.5-4B Q4_K_M | gpu | 99 | 12 | tg128 | 94.2 |
| Qwen3.5-4B Q8_0 | cpu | 0 | 12 | pp128 | 346.2 |
| Qwen3.5-4B Q8_0 | cpu | 0 | 12 | tg128 | 49.1 |
| Qwen3.5-4B Q8_0 | gpu | 99 | 12 | pp128 | 1403.6 |
| Qwen3.5-4B Q8_0 | gpu | 99 | 12 | tg128 | 79.4 |
| Qwen4-35B-A3B UD-Q4_K_M | cpu | 0 | 12 | pp128 | 152.8 |
| Qwen4-35B-A3B UD-Q4_K_M | cpu | 0 | 12 | tg128 | 32.4 |
| Qwen4-35B-A3B UD-Q4_K_M | gpu ncmoe=0 | 99 | 12 | pp128 | 742.7 |
| Qwen4-35B-A3B UD-Q4_K_M | gpu ncmoe=0 | 99 | 12 | tg128 | 72.7 |

| batched decode: model | ngl | sequences | decode tok/s (all sequences) |
|---|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 0 | 1 | 185.2 |
| Qwen3-0.6B Q8_0 | 0 | 2 | 214.6 |
| Qwen3-0.6B Q8_0 | 0 | 4 | 562.0 |
| Qwen3-0.6B Q8_0 | 0 | 8 | 839.2 |
| Qwen3-0.6B Q8_0 | 0 | 16 | 1028.1 |
| Qwen3-0.6B Q8_0 | 99 | 1 | 357.9 |
| Qwen3-0.6B Q8_0 | 99 | 2 | 585.2 |
| Qwen3-0.6B Q8_0 | 99 | 4 | 1182.6 |
| Qwen3-0.6B Q8_0 | 99 | 8 | 2119.1 |
| Qwen3-0.6B Q8_0 | 99 | 16 | 3092.7 |

**Native llama.cpp 1.1.1-dev (build 13041, commit 56354d960) AppleClang 21.0.0.21000101 for Darwin arm64 (metal, 2026-12-08)**

| model | suite | ngl | threads | test | tok/s |
|---|---|---:|---:|---|---:|
| Qwen4-35B-A3B UD-Q4_K_M | cpu | 0 | 12 | pp128 | 153.5 |
| Qwen4-35B-A3B UD-Q4_K_M | cpu | 0 | 12 | tg128 | 35.7 |
| Qwen4-35B-A3B UD-Q4_K_M | gpu ncmoe=0 | 99 | 12 | pp128 | 864.7 |
| Qwen4-35B-A3B UD-Q4_K_M | gpu ncmoe=0 | 99 | 12 | tg128 | 71.9 |

Reference column (here: Ryzen AI 7 PRO 350 + Radeon 860M): compare-2026-12-07-multimemory-q8-final.json, compare-2026-12-07-multimemory-q8.json, compare-2026-12-07-multimemory.json, compare-2026-12-07-webgpu.json, compare-2026-12-07-q4km.json, compare-2026-12-07-v1b-llmwasm-only.json, compare-2026-12-07-v2.json, compare-2026-12-07-qwen35-2b4b.json, compare-2026-12-07-qwen35.json, compare-2026-12-07-qwen4.json, compare-2026-12-07-qwen4-webgpu.json, compare-2026-12-07.json, offload-2026-12-07-b.json, offload-*.json — scripts/compare.mjs runs llm.wasm / wllama in Playwright's Chromium (WebGPU: installed Chrome) and llama.cpp natively (llama-completion timings, not llama-bench); offload: scripts/offload-bench.mjs.

