# Large-HTML browser use cases: m4-static (2026-12-09)

Machine: Apple M4 Max, 128 GB, macOS 27.2.1 (26B131). Extraction for the prompts: `reader`. Raw data: `results/html-2026-12-09-m4-static.json`.

## Pages: extraction and tokens (Qwen3.5 / Qwen4 vocab, Node)

| page | kind | HTML KB | tokens raw | pretty | htmlToText | reader | htmlToText / reader ms | tokenize raw ms | tokenize reader ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wiki-eiffel | encyclopedia (medium) | 885 | 302028 | 352677 | 29701 | 13242 | 3.61 / 10.57 | 90.83 | 11.65 |
| wiki-wwii | encyclopedia (long) | 2048 | 743780 | 850838 | 61449 | 34716 | 8.44 / 25.72 | 196.47 | 23.9 |
| wiki-population | large table | 1377 | 490946 | 556065 | 26358 | 9105 | 4.63 / 15.27 | 120.68 | 3.15 |
| wiki-elements | large table | 495 | 173368 | 218583 | 13831 | 7610 | 2.04 / 8.45 | 47.01 | 1.45 |
| wiki-vpt-archive | forum thread (discussion archive) | 2443 | 863641 | 982121 | 82267 | 78234 | 9.79 / 38.52 | 149.48 | 30.91 |
| zhwiki-eiffel | encyclopedia (CJK) | 422 | 157235 | 187579 | 22837 | 15325 | 1.44 / 4.75 | 54.14 | 19.82 |
| wikinews-monta | news article | 98 | 30003 | 33250 | 1160 | 465 | 0.26 / 0.58 | 12.93 | 0.37 |
| mdn-array | docs / reference | 241 | 71702 | 82453 | 10387 | 10055 | 0.96 / 2.29 | 16.79 | 4.15 |
| mdn-fetch | docs / guide | 181 | 53714 | 57602 | 5146 | 5070 | 0.51 / 1.22 | 14.8 | 2.48 |
| gutenberg-moby-dick | long-form book | 1438 | 373617 | 348350 | 310136 | 308827 | 30.82 / 36.45 | 129.63 | 124.8 |
| books-toscrape | product listing | 49 | 10931 | 11216 | 619 | 403 | 0.23 / 0.63 | 2.32 | 0.13 |

### Where tokenize time goes on real pages (share of BPE time by pre-token class; tokens in parentheses)

| page | form | BPE ms | whitespace runs | CJK | words | digits | other | longest whitespace run (chars) | regex ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wiki-eiffel | raw | 56.71 | 0 % (1 %) | 0 % (0 %) | 95 % (62 %) | 0 % (11 %) | 4 % (26 %) | 19 | 39.31 |
| wiki-eiffel | pretty | 59.46 | 3 % (8 %) | 0 % (0 %) | 92 % (53 %) | 0 % (9 %) | 4 % (31 %) | 55 | 53.09 |
| wiki-eiffel | reader | 10.4 | 0 % (5 %) | 0 % (0 %) | 98 % (68 %) | 0 % (14 %) | 2 % (12 %) | 2 | 2.13 |
| wiki-wwii | raw | 94.74 | 0 % (1 %) | 0 % (0 %) | 92 % (57 %) | 2 % (16 %) | 5 % (26 %) | 10 | 103.57 |
| wiki-wwii | pretty | 99.51 | 4 % (7 %) | 0 % (0 %) | 89 % (50 %) | 2 % (14 %) | 5 % (30 %) | 53 | 124.84 |
| wiki-wwii | reader | 20.33 | 0 % (3 %) | 0 % (0 %) | 99 % (57 %) | 0 % (21 %) | 1 % (19 %) | 2 | 4.34 |
| wiki-population | raw | 53.4 | 0 % (1 %) | 0 % (0 %) | 92 % (57 %) | 2 % (16 %) | 6 % (27 %) | 10 | 73.15 |
| wiki-population | pretty | 56.71 | 4 % (6 %) | 0 % (0 %) | 89 % (50 %) | 1 % (14 %) | 6 % (30 %) | 39 | 83.69 |
| wiki-population | reader | 1.73 | 1 % (13 %) | 0 % (0 %) | 94 % (21 %) | 2 % (43 %) | 3 % (23 %) | 2 | 0.92 |
| wiki-elements | raw | 25.17 | 0 % (1 %) | 1 % (0 %) | 92 % (56 %) | 1 % (14 %) | 6 % (30 %) | 10 | 24.86 |
| wiki-elements | pretty | 27.35 | 6 % (10 %) | 1 % (0 %) | 86 % (44 %) | 1 % (11 %) | 7 % (35 %) | 49 | 32.03 |
| wiki-elements | reader | 0.8 | 3 % (21 %) | 0 % (0 %) | 89 % (19 %) | 4 % (43 %) | 5 % (17 %) | 2 | 0.64 |
| wiki-vpt-archive | raw | 59.31 | 0 % (1 %) | 0 % (0 %) | 89 % (56 %) | 2 % (21 %) | 8 % (22 %) | 10 | 108.94 |
| wiki-vpt-archive | pretty | 60.5 | 6 % (6 %) | 0 % (0 %) | 83 % (49 %) | 2 % (19 %) | 9 % (27 %) | 73 | 122.99 |
| wiki-vpt-archive | reader | 25.49 | 1 % (4 %) | 0 % (0 %) | 96 % (65 %) | 0 % (13 %) | 3 % (17 %) | 2 | 9.68 |
| zhwiki-eiffel | raw | 40.61 | 0 % (1 %) | 59 % (10 %) | 37 % (47 %) | 1 % (18 %) | 3 % (24 %) | 10 | 20.11 |
| zhwiki-eiffel | pretty | 46.01 | 2 % (9 %) | 56 % (9 %) | 38 % (39 %) | 0 % (15 %) | 4 % (29 %) | 39 | 22.7 |
| zhwiki-eiffel | reader | 17.8 | 0 % (5 %) | 97 % (60 %) | 2 % (1 %) | 0 % (27 %) | 1 % (7 %) | 2 | 0.82 |
| wikinews-monta | raw | 9.6 | 1 % (4 %) | 0 % (0 %) | 93 % (63 %) | 0 % (8 %) | 6 % (25 %) | 10 | 3.4 |
| wikinews-monta | pretty | 9.47 | 3 % (7 %) | 0 % (0 %) | 92 % (57 %) | 0 % (8 %) | 5 % (29 %) | 41 | 4.34 |
| wikinews-monta | reader | 0.31 | 0 % (4 %) | 0 % (0 %) | 97 % (71 %) | 0 % (11 %) | 3 % (14 %) | 2 | 0.06 |
| mdn-array | raw | 10.72 | 5 % (5 %) | 0 % (0 %) | 87 % (54 %) | 1 % (11 %) | 7 % (30 %) | 91 | 8.45 |
| mdn-array | pretty | 9.07 | 6 % (10 %) | 1 % (0 %) | 85 % (46 %) | 1 % (10 %) | 7 % (34 %) | 45 | 9.61 |
| mdn-array | reader | 3.08 | 0 % (4 %) | 0 % (0 %) | 94 % (63 %) | 0 % (5 %) | 6 % (28 %) | 2 | 1.19 |
| mdn-fetch | raw | 8.05 | 15 % (6 %) | 1 % (0 %) | 76 % (50 %) | 1 % (14 %) | 7 % (30 %) | 91 | 6.39 |
| mdn-fetch | pretty | 6.71 | 5 % (8 %) | 1 % (0 %) | 86 % (46 %) | 1 % (13 %) | 7 % (33 %) | 39 | 6.55 |
| mdn-fetch | reader | 1.96 | 0 % (1 %) | 0 % (0 %) | 96 % (69 %) | 0 % (1 %) | 4 % (29 %) | 2 | 0.64 |
| gutenberg-moby-dick | raw | 85.36 | 1 % (11 %) | 0 % (0 %) | 97 % (71 %) | 0 % (1 %) | 2 % (18 %) | 15 | 51.7 |
| gutenberg-moby-dick | pretty | 83.11 | 0 % (4 %) | 0 % (0 %) | 98 % (76 %) | 0 % (1 %) | 2 % (20 %) | 15 | 50.28 |
| gutenberg-moby-dick | reader | 93.17 | 0 % (4 %) | 0 % (0 %) | 99 % (82 %) | 0 % (0 %) | 1 % (13 %) | 2 | 41.23 |
| books-toscrape | raw | 1.72 | 27 % (15 %) | 0 % (0 %) | 65 % (41 %) | 1 % (10 %) | 8 % (35 %) | 74 | 0.4 |
| books-toscrape | pretty | 1.7 | 28 % (12 %) | 0 % (0 %) | 65 % (40 %) | 1 % (9 %) | 6 % (39 %) | 41 | 0.5 |
| books-toscrape | reader | 0.11 | 0 % (13 %) | 0 % (0 %) | 91 % (34 %) | 0 % (21 %) | 9 % (32 %) | 2 | 0.01 |
