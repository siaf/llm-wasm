#!/usr/bin/env python3
"""HF `tokenizers` (Rust) encode timing for scripts/tokenizer-bench.mjs.

usage: python3 scripts/tokenizer-bench-hf.py <hf-repo> <job.json>
job.json: {"inputs": [{"key": str, "path": str, "reps": int}]}
Prints one JSON object: {"version", "loadMs", "buildMs", "rows": [{"key", "tokens", "ms": [cold..], "warmMs", "idsHash"}]}.
Needs `pip install tokenizers huggingface_hub` (tokenizer.json is fetched from the Hub once and cached).
"""
import hashlib, json, sys, time

import tokenizers
from tokenizers import Tokenizer

repo, job_path = sys.argv[1], sys.argv[2]
job = json.load(open(job_path))
t0 = time.perf_counter()
tok = Tokenizer.from_pretrained(repo)
load_ms = (time.perf_counter() - t0) * 1000
t0 = time.perf_counter()
tok = Tokenizer.from_str(tok.to_str())  # build cost without the Hub lookup
build_ms = (time.perf_counter() - t0) * 1000
tok.encode_special_tokens = True  # special-token text is ordinary text, like the JS tokenizer's allowSpecial: false
rows = []
for inp in job["inputs"]:
    text = open(inp["path"], encoding="utf-8", newline="").read()  # keep \r\n
    ids = tok.encode(text, add_special_tokens=False).ids  # warm-up + ids
    cold, warm = [], []
    for _ in range(inp["reps"]):
        if hasattr(tok.model, "_clear_cache"):
            tok.model._clear_cache()  # BPE word cache, like the JS pre-token cache cleared for cold runs
        t0 = time.perf_counter()
        tok.encode(text, add_special_tokens=False)
        cold.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        tok.encode(text, add_special_tokens=False)
        warm.append((time.perf_counter() - t0) * 1000)
    h = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]
    rows.append({"key": inp["key"], "tokens": len(ids), "ms": cold, "warmMs": warm, "idsHash": h})
print(json.dumps({"version": tokenizers.__version__, "loadMs": load_ms, "buildMs": build_ms, "rows": rows}))
