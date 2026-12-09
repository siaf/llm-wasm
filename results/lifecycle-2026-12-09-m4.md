### Model lifecycle — 2026-12-09

Apple M4 Max, 128 GB RAM, Darwin 27.2.0. llmwasm: llm.wasm 1.0.0 (358a983); llmwasm-webgpu: llm.wasm WebGPU backend (1.0.0 (358a983)), browser channel chrome, 158.0.8127.108; wllama: @wllama/wllama 4.0.0 (llama.cpp b12637-0b51bb2); llamacpp: 1.1.1-dev (build 13041, commit 56354d960) AppleClang 21.0.0.21000101 for Darwin arm64; llamacpp-metal: 1.1.1-dev (build 13041, commit 56354d960) AppleClang 21.0.0.21000101 for Darwin arm64.
3 run(s), median (min–max). Threads: auto. TTFT prompt: "Question: What is the capital of France?\nAnswer:" (raw, 16 tokens generated). not measured: evicting the model from the macOS file cache needs sudo (purge); every load here has the file in the OS page cache.

#### Qwen3-0.6B-Q8_0.gguf — 610 MiB on disk

| engine | ctx | OPFS bytes MiB | load from File ms | first visit (localhost download + load) ms | load from OPFS after restart ms | reload (same page) ms | TTFT after load ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| llmwasm | 4096 | 610 | 452 (427–681) | 1197 (1157–1289) | 265 (263–266) | 258 (252–259) | 11 (10–12) |
| llmwasm-webgpu | 4096 | 610 | 568 (503–813) | 1240 (1233–1299) | 271 (269–278) | 255 (255–260) | 20 (20–29) |
| wllama | 4096 | 610 | 703 (700–711) | 998 (990–1000) | 430 (428–433) | 358 (351–358) | 39 |
| llama.cpp (native, mmap) | 4096 | – (reads the .gguf) | 402 (398–411) | – | – | – | 7 |
| llama.cpp (native Metal, mmap) | 4096 | – (reads the .gguf) | 90 (90–93) | – | – | – | 7 (7–12) |

| engine | ctx | peak footprint MiB | GPU process peak footprint MiB | steady RSS MiB | steady footprint MiB | RSS after dispose + GC MiB | after reload MiB | page baseline MiB | JS heap MiB | wasm memory (weights + KV + scratch) MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| llmwasm (renderer) | 4096 | 1548 (1547–1548) | 458 (458–460) | 1217 (1216–1217) | 981 (979–981) | 439 (438–439) | 1236 (1235–1236) | 287 (287–288) | 20.0 | 1068 = 604 + 448 + 16 |
| llmwasm-webgpu (renderer) | 4096 | 552 (546–553) | 1778 (1772–1781) | 557 (556–558) | 315 (315–316) | 539 (538–539) | 567 (567–568) | 291 | 22.3 | – |
| wllama (renderer) | 4096 | 1489 (1489–1490) | 459 (457–459) | 1668 (1667–1669) | 1240 | 1668 (1667–1669) | 1712 (1712–1713) | 280 (280–281) | 2.7 | model 604.15 MiB, output 0.58 MiB, KV 448.00 MiB, compute 32.03 MiB |
| llamacpp (process) | 4096 | 1290 (max RSS 1805 (1805–1807)) | (in the process) | – | – | 0 (process exits) | – | – | – | – |
| llamacpp-metal (process) | 4096 | 705 (max RSS 1208 (1207–1209)) | (in the process) | – | – | 0 (process exits) | – | – | – | – |

llm.wasm load breakdown (ms; read and repack overlap — they are sums over the streamed chunks):

| source | ctx | OPFS lookup | header + tokenizer | compile | memory | instantiate | workers | read | repack | tensors (all) | RoPE | autotune | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| File | 4096 | – | 122 (122–128) | 1 (1–2) | 0 | 0.0 (0.0–0.1) | 14 (13–16) | 304 (288–1316) | 596 (341–721) | 101 (99–357) | 4 (4–5) | 163 (157–192) | 452 (427–681) |
| OPFS (after restart) | 4096 | 7 (7–8) | 121 (120–122) | | | | | | | 99 (99–100) | | 0 | 265 (262–265) |
| File | 4096 | – | 119 (118–120) | 8 (8–68) | – | – | – | 311 (309–321) | – | – | – | 302 (236–487) | 567 (503–813) |
| OPFS (after restart) | 4096 | 7 | 117 (116–123) | | | | | | | – | | 5 (1–5) | 271 (269–278) |

#### Qwen3-1.7B-Q4_K_M.gguf — 1056 MiB on disk

| engine | ctx | OPFS bytes MiB | load from File ms | first visit (localhost download + load) ms | load from OPFS after restart ms | reload (same page) ms | TTFT after load ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| llmwasm | 4096 | 1056 | 718 (715–1221) | 1908 (1905–2012) | 357 (356–374) | 362 (356–375) | 29 (23–54) |
| llmwasm-webgpu | 4096 | 1056 | 874 (787–1259) | 1983 (1978–2138) | 343 (338–358) | 328 (326–338) | 36 (34–44) |
| wllama | 4096 | 1056 | 867 (866–880) | 1426 (1422–1435) | 480 (480–490) | 409 (408–411) | 77 (76–81) |
| llama.cpp (native, mmap) | 4096 | – (reads the .gguf) | 608 (606–611) | – | – | – | 22 |
| llama.cpp (native Metal, mmap) | 4096 | – (reads the .gguf) | 106 (103–167) | – | – | – | 19 (13–135) |

| engine | ctx | peak footprint MiB | GPU process peak footprint MiB | steady RSS MiB | steady footprint MiB | RSS after dispose + GC MiB | after reload MiB | page baseline MiB | JS heap MiB | wasm memory (weights + KV + scratch) MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| llmwasm (renderer) | 4096 | 2461 (2461–2464) | 460 (459–460) | 1681 (1680–1683) | 1445 (1443–1448) | 438 (437–439) | 1700 (1698–1700) | 287 (287–288) | 20.0 | 1539 = 1068 + 448 + 23 |
| llmwasm-webgpu (renderer) | 4096 | 569 (534–607) | 2266 (2261–2266) | 573 (572–577) | 336 (335–340) | 554 (553–559) | 563 (562–563) | 291 | 22.4 | – |
| wllama (renderer) | 4096 | 2046 (1875–2057) | 459 (459–460) | 2117 (2116–2119) | 1688 | 2117 (2116–2119) | 2159 (2159–2162) | 280 | 2.7 | model 1050.43 MiB, output 0.58 MiB, KV 448.00 MiB, compute 60.03 MiB |
| llamacpp (process) | 4096 | 1738 (max RSS 2695 (2695–2696)) | (in the process) | – | – | 0 (process exits) | – | – | – | – |
| llamacpp-metal (process) | 4096 | 706 (706–707) (max RSS 1655 (1655–1656)) | (in the process) | – | – | 0 (process exits) | – | – | – | – |

llm.wasm load breakdown (ms; read and repack overlap — they are sums over the streamed chunks):

| source | ctx | OPFS lookup | header + tokenizer | compile | memory | instantiate | workers | read | repack | tensors (all) | RoPE | autotune | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| File | 4096 | – | 115 (113–124) | 1 (1–2) | 0 | 0.0 | 14 (13–15) | 556 (549–2424) | 798 (656–845) | 206 (204–655) | 4 | 372 (370–414) | 718 (714–1221) |
| OPFS (after restart) | 4096 | 8 | 113 (112–125) | | | | | | | 208 (208–214) | | 0 | 357 (356–373) |
| File | 4096 | – | 110 (108–127) | 11 | – | – | – | 547 (543–564) | – | – | – | 537 (455–903) | 874 (787–1258) |
| OPFS (after restart) | 4096 | 8 | 112 (111–121) | | | | | | | – | | 6 (5–6) | 342 (338–358) |

#### Qwen3.5-4B-Q4_K_M.gguf — 2614 MiB on disk

| engine | ctx | OPFS bytes MiB | load from File ms | first visit (localhost download + load) ms | load from OPFS after restart ms | reload (same page) ms | TTFT after load ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| llmwasm | 4096 | 2614 | 1896 (1890–1949) | 4867 (4838–4900) | 891 (865–897) | 890 (887–905) | 55 (55–56) |
| llmwasm-webgpu | 4096 | 2614 | 1658 (1636–1661) | 4504 (4365–4659) | 890 (877–908) | 862 (861–877) | 85 (83–112) |
| wllama | 4096 | 2614 | 2147 (2137–2153) | 3607 (3574–3904) | 1234 (1222–1242) | 1114 (1100–1116) | 212 (204–214) |
| llama.cpp (native, mmap) | 4096 | – (reads the .gguf) | 1529 (1489–1548) | – | – | – | 50 |
| llama.cpp (native Metal, mmap) | 4096 | – (reads the .gguf) | 175 (170–282) | – | – | – | 23 (23–148) |

| engine | ctx | peak footprint MiB | GPU process peak footprint MiB | steady RSS MiB | steady footprint MiB | RSS after dispose + GC MiB | after reload MiB | page baseline MiB | JS heap MiB | wasm memory (weights + KV + scratch) MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| llmwasm (renderer) | 4096 | 4415 (4411–4425) | 459 (458–460) | 3419 (3419–3420) | 3183 (3183–3184) | 489 (488–490) | 3457 (3457–3458) | 287 (287–288) | 26.5 | 3012 = 2651 + 128 + 233 |
| llmwasm-webgpu (renderer) | 4096 | 744 (718–754) | 3763 (3747–3764) | 642 (604–643) | 405 (366–406) | 613 (575–614) | 627 (627–631) | 291 | 29.8 | – |
| wllama (renderer) | 4096 | 3377 (3375–3402) | 459 (459–461) | 3495 (3492–3495) | 3067 (3067–3068) | 3494 (3491–3495) | 3602 (3601–3604) | 280 | 2.8 | model 2603.50 MiB, output 0.95 MiB, KV 128.00 MiB, RS 50.25 MiB, compute 83.04 MiB |
| llamacpp (process) | 4096 | 2896 (2896–2897) (max RSS 5572) | (in the process) | – | – | 0 (process exits) | – | – | – | – |
| llamacpp-metal (process) | 4096 | 472 (max RSS 2971 (2971–2972)) | (in the process) | – | – | 0 (process exits) | – | – | – | – |

llm.wasm load breakdown (ms; read and repack overlap — they are sums over the streamed chunks):

| source | ctx | OPFS lookup | header + tokenizer | compile | memory | instantiate | workers | read | repack | tensors (all) | RoPE | autotune | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| File | 4096 | – | 283 (270–288) | 2 (1–2) | 1 | 0.1 | 21 (19–21) | 1562 (1560–1578) | 1060 (1051–1112) | 531 (526–531) | 7 (6–7) | 1030 (1029–1107) | 1896 (1890–1949) |
| OPFS (after restart) | 4096 | 15 (13–15) | 299 (279–300) | | | | | | | 526 (524–529) | | 0 | 891 (865–897) |
| File | 4096 | – | 321 (320–338) | 17 (16–17) | – | – | – | 1566 (1541–1662) | – | – | – | 789 (741–806) | 1658 (1635–1660) |
| OPFS (after restart) | 4096 | 13 (13–14) | 321 (314–328) | | | | | | | – | | 8 | 890 (877–908) |