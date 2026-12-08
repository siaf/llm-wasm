### Model lifecycle — 2026-12-07

AMD Ryzen AI 7 PRO 350 w/ Radeon 860M, 56 GB RAM, Microsoft Windows 11 Enterprise 10.0.26300 build 26300. llmwasm: llm.wasm 1.0.0 (a9d1547); wllama: @wllama/wllama 4.0.0 (llama.cpp b12637-0b51bb2); llamacpp: 1.1.1-dev (build 13041, commit 56354d960) Clang 22.1.8 for Windows x86_64; llmasm: llm.asm 4329d9d 2026-12-06 (FAST_Q8=1 AVX1=0 SSE2=0, NASM version 3.01), WSL2 6.18.58.1-microsoft-standard-WSL2.
3 run(s), median (min–max). Threads: auto. TTFT prompt: "Question: What is the capital of France?\nAnswer:" (raw, 16 tokens generated). not measured: evicting the model from the Windows file cache needs admin rights (standby-list purge requires SeProfileSingleProcessPrivilege); every load here has the file in the OS page cache.

#### Qwen3-0.6B-Q8_0.gguf — 610 MiB on disk

| engine | ctx | OPFS bytes MiB | load from File ms | first visit (localhost download + load) ms | load from OPFS after restart ms | reload (same page) ms | TTFT after load ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| llmwasm | 4096 | 610 | 2603 (2212–2976) | 4552 (4318–4622) | 2257 (2211–2265) | 2643 (2604–2781) | 35 (34–38) |
| llmwasm | 512 | 610 | 2651 (2412–3263) | 4359 (4350–4859) | 2204 (2172–2515) | 2739 (2736–3124) | 39 (31–42) |
| wllama | 4096 | 610 | 1953 (1949–1966) | 3565 (3410–3946) | 894 (853–923) | 676 (658–714) | 99 (87–105) |
| wllama | 512 | 610 | 2197 (1961–2268) | 3421 (3267–3546) | 777 (757–902) | 578 (573–663) | 104 (90–121) |
| llama.cpp (native, mmap) | 4096 | – (reads the .gguf) | 284 (271–344) | – | – | – | 29 (29–37) |
| llama.cpp (native, mmap) | 512 | – (reads the .gguf) | 247 (244–265) | – | – | – | 29 (28–34) |
| llm.asm (WSL2, mmap; exec + mmap + init) | 4096 | – (.asmbin 614 MiB on disk) | 9 (8–10) | – | – | – | 31 (29–82) |
| llm.asm (WSL2, mmap; exec + mmap + init) | 512 | – (.asmbin 614 MiB on disk) | 10 (9–10) | – | – | – | 27 (25–28) |

| engine | ctx | peak RSS MiB | steady RSS MiB | steady private MiB | RSS after dispose + GC MiB | after reload MiB | page baseline MiB | JS heap MiB | wasm memory (weights + KV + scratch) MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| llmwasm (renderer) | 4096 | 1528 (1525–1531) | 1026 (1023–1029) | 1377 (1376–1381) | 261 (259–262) | 1059 (1057–1059) | 185 (182–185) | 19.4 | 1101 = 640 + 448 + 13 |
| llmwasm (renderer) | 512 | 1526 (1526–1529) | 1027 (1024–1033) | 1017 (1015–1026) | 264 (260–267) | 1057 (1056–1060) | 185 (182–190) | 19.4 | 739 = 640 + 56 + 43 |
| wllama (renderer) | 4096 | 1459 (1439–1516) | 1368 (1367–1368) | 1420 (1418–1423) | 1363 (1362–1366) | 1406 (1404–1407) | 177 (174–177) | 2.7 | model 604.15 MiB, output 0.58 MiB, KV 448.00 MiB, compute 32.03 MiB |
| wllama (renderer) | 512 | 1107 (1078–1136) | 978 (971–980) | 1067 (1062–1069) | 975 (969–978) | 1012 (1009–1014) | 176 (174–180) | 2.7 | model 604.15 MiB, output 0.58 MiB, KV 56.00 MiB, compute 28.52 MiB |
| llama.cpp (process) | 4096 | 1135 | – | 888 (peak) | 0 (process exits) | – | – | – | – |
| llama.cpp (process) | 512 | 743 | – | 490 (peak) | 0 (process exits) | – | – | – | – |
| llm.asm (process, WSL2) | 4096 | 609 (max RSS) | – | – | 0 (process exits) | – | – | – | – |
| llm.asm (process, WSL2) | 512 | 609 (max RSS) | – | – | 0 (process exits) | – | – | – | – |

llm.wasm load breakdown (ms; read and repack overlap — they are sums over the streamed chunks):

| source | ctx | OPFS lookup | header + tokenizer | compile | memory | instantiate | workers | read | repack | tensors (all) | RoPE | autotune | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| File | 4096 | – | 254 (237–262) | 25 (24–30) | 2 | 0.1 | 42 (42–59) | 1013 (989–1127) | 84 (83–96) | 1130 (1102–1264) | 9 (8–12) | 1182 (733–1355) | 2603 (2212–2975) |
| OPFS (after restart) | 4096 | 57 (54–58) | 235 (219–267) | | | | | | | 1283 (1211–1395) | | 566 (520–617) | 2256 (2211–2265) |
| File | 512 | – | 260 (258–369) | 29 (29–32) | 2 | 0.1 | 48 (46–51) | 1169 (1048–1385) | 92 (88–107) | 1302 (1168–1536) | 3 (2–3) | 1138 (768–1264) | 2651 (2411–3263) |
| OPFS (after restart) | 512 | 56 (56–64) | 236 (231–297) | | | | | | | 1229 (1219–1487) | | 575 (574–611) | 2203 (2171–2515) |