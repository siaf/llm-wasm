# Model-quality evals: Qwen4-35B-A3B-UD-Q4_K_M (2026-12-08)

lm-evaluation-harness 0.4.13, llm.wasm `1446175`; greedy, thinking off, the GGUF chat template, few-shot as multi-turn, seed 1234; limit = lm-eval's first N docs per task (per subject for mmlu_llama). llmwasm: llm.wasm (WebGPU in Chrome); llamacpp: llama.cpp llama-server b13041 56354d960 -ngl 99 (Metal / GPU), 6 threads.

| task | metric | n | llmwasm | llamacpp | identical responses | both right / only llmwasm / only llamacpp |
|---|---|---:|---:|---:|---:|---:|
| gsm8k_cot_llama | exact_match,strict-match | 125 | 96.0 ± 1.8 | 96.0 ± 1.8 | 40/125 | 119 / 1 / 1 |
| gsm8k_cot_llama | exact_match,flexible-extract | 125 | 96.0 ± 1.8 | 96.8 ± 1.6 | 40/125 | 119 / 1 / 1 |
| arc_challenge_chat | exact_match,remove_whitespace | 125 | 96.8 ± 1.6 | 96.8 ± 1.6 | 116/125 | 121 / 0 / 0 |
| mmlu_llama | exact_match,strict_match | 171 | 88.3 ± 2.5 | 88.3 ± 2.5 | 164/171 | 149 / 2 / 2 |
| ifeval | prompt_level_strict_acc,none | 75 | 84.0 ± 4.3 | 80.0 ± 4.6 | 3/75 | 58 / 5 / 2 |
| ifeval | inst_level_strict_acc,none | 75 | 89.1 | 86.6 | 3/75 | 58 / 5 / 2 |
| ifeval | prompt_level_loose_acc,none | 75 | 86.7 ± 4.0 | 82.7 ± 4.4 | 3/75 | 58 / 5 / 2 |
| ifeval | inst_level_loose_acc,none | 75 | 90.8 | 88.2 | 3/75 | 58 / 5 / 2 |
| arc_challenge | acc,none | 125 | 60.8 ± 4.4 | n/a |  | |
| arc_challenge | acc_norm,none | 125 | 63.2 ± 4.3 | n/a |  | |
| hellaswag | acc,none | 125 | 56.8 ± 4.4 | n/a |  | |
| hellaswag | acc_norm,none | 125 | 73.6 ± 4.0 | n/a |  | |

Wall time per task (s): llmwasm gsm8k_cot_llama 274, arc_challenge_chat 74, mmlu_llama 551, ifeval 836, arc_challenge 468, hellaswag 643; llamacpp gsm8k_cot_llama 255, arc_challenge_chat 47, mmlu_llama 149, ifeval 665.
llama-server replies that repeated the assistant prefill (stripped by the proxy): 296.
