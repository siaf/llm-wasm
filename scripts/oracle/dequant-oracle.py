# Dequantization oracle: rows of real GGUF tensors dequantized by gguf-py (llama.cpp's Python port of
# dequantize_row_*), for test/fixtures/*-dequant-oracle.json. Run in WSL with the llama.cpp checkout:
#   PYTHONPATH=/root/llama.cpp-src/gguf-py python3 scripts/oracle/dequant-oracle.py out.json \
#     models/Qwen3-0.6B-Q2_K.gguf:blk.0.attn_q.weight:0,7 ...
# Each spec is file:tensor:row[,row...]; a row = the hex of its GGUF bytes + the f32 values.
import json
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

out, specs = sys.argv[1], sys.argv[2:]
rows, readers = [], {}
for spec in specs:
    path, name, rs = spec.split(':')
    reader = readers.setdefault(path, GGUFReader(path))
    t = next(t for t in reader.tensors if t.name == name)
    data = np.asarray(t.data)
    for r in map(int, rs.split(',')):
        raw = data[r:r + 1]
        vals = dequantize(raw, t.tensor_type).reshape(-1).astype(np.float32)
        rows.append({'tensor': name, 'row': r, 'type': int(t.tensor_type), 'hex': raw.tobytes().hex(), 'values': [float(v) for v in vals]})
with open(out, 'w') as f:
    json.dump({'source': 'gguf-py ' + ' '.join(specs), 'rows': rows}, f)
print(f'{len(rows)} rows -> {out}')
