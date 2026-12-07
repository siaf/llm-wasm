#!/usr/bin/env python3
"""Convert a Qwen3 GGUF (Q8_0 weights) into llm.asm's .asmbin v2 (FP16 block scales).

The int8 weights and fp16 block scales are copied bit for bit (GGUF Q8_0 block = fp16 d + 32 int8,
llm.asm v2 row = [K int8][K/32 fp16]), so llm.asm runs exactly the same weights as llm.wasm,
wllama and llama.cpp do from the same .gguf. The only value change: int8 -128 (which llm.asm's
vpabsb/vpsignb kernel cannot represent) is clamped to -127, as llm.wasm's repack does; the count
is printed. No safetensors / BF16 checkpoint is needed.

The header, tokenizer blob, layout and size check come from llm.asm's own exporter
(scripts/export_weights.py, imported), so the file is what export_weights.py would write for the
same weights. The tokenizer is rebuilt from the GGUF metadata (tokenizer.ggml.tokens / token_type /
merges); pass --tokenizer-json to also build it from a Hugging Face tokenizer.json and check that
both blobs are byte-identical.

Usage (Linux / WSL, needs numpy):
  python3 scripts/gguf-to-asmbin.py models/Qwen3-0.6B-Q8_0.gguf /root/models/qwen3-0.6b-q8_0.asmbin \
      [--llmasm-dir ~/llm.asm] [--tokenizer-json path/to/tokenizer.json] [--max-seq-len 4096]
"""
import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
import time

import numpy as np

GGUF_TYPES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
T_F32, T_F16, T_Q8_0, T_BF16 = 0, 1, 8, 30
TOK_NORMAL, TOK_CONTROL, TOK_USER_DEFINED = 1, 3, 4


class Gguf:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        if self._read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        self.version = self._u("<I")
        n_tensors, n_kv = self._u("<Q"), self._u("<Q")
        self.meta = {}
        for _ in range(n_kv):
            k = self._str()
            self.meta[k] = self._val(self._u("<I"))
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            nd = self._u("<I")
            dims = [self._u("<Q") for _ in range(nd)]
            t, off = self._u("<I"), self._u("<Q")
            self.tensors[name] = (dims, t, off)
        align = int(self.meta.get("general.alignment", 32))
        self.data = (self.pos + align - 1) // align * align

    def _read(self, n):
        b = self.mm[self.pos:self.pos + n]
        self.pos += n
        return b

    def _u(self, fmt):
        return struct.unpack(fmt, self._read(struct.calcsize(fmt)))[0]

    def _str(self):
        return self._read(self._u("<Q")).decode("utf-8", errors="surrogatepass")

    def _val(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            et, n = self._u("<I"), self._u("<Q")
            if et in GGUF_TYPES:
                fmt = GGUF_TYPES[et]
                sz = struct.calcsize(fmt)
                arr = np.frombuffer(self.mm, dtype=np.dtype(fmt), count=n, offset=self.pos).tolist()
                self.pos += sz * n
                return arr
            return [self._val(et) for _ in range(n)]
        return self._u(GGUF_TYPES[t])

    def arch_key(self, k):
        return self.meta[f"{self.meta['general.architecture']}.{k}"]

    def f32_vector(self, name, n):
        dims, t, off = self.tensors[name]
        if dims != [n]:
            raise SystemExit(f"{name}: dims {dims}, expected [{n}]")
        o = self.data + off
        if t == T_F32:
            v = np.frombuffer(self.mm, dtype="<f4", count=n, offset=o)
        elif t == T_F16:
            v = np.frombuffer(self.mm, dtype="<f2", count=n, offset=o).astype(np.float32)
        elif t == T_BF16:
            v = (np.frombuffer(self.mm, dtype="<u2", count=n, offset=o).astype(np.uint32) << 16).view(np.float32)
        else:
            raise SystemExit(f"{name}: tensor type {t} not supported for a norm vector")
        return v.astype("<f4").tobytes()

    def q8_rows(self, name, rows, k, chunk_rows=4096):
        """Yield ([n, K + K/16] uint8 rows, clamped count) in llm.asm v2 per-row split layout."""
        dims, t, off = self.tensors[name]
        if t != T_Q8_0:
            raise SystemExit(f"{name}: type {t}, only Q8_0 (8) is supported")
        if dims != [k, rows]:
            raise SystemExit(f"{name}: dims {dims}, expected [{k}, {rows}]")
        nb = k // 32
        blk = np.dtype([("d", "<f2"), ("q", "i1", (32,))])
        for r0 in range(0, rows, chunk_rows):
            n = min(chunk_rows, rows - r0)
            a = np.frombuffer(self.mm, dtype=blk, count=n * nb, offset=self.data + off + r0 * nb * 34)
            q = a["q"].reshape(n, k).copy()
            clamped = int(np.count_nonzero(q == -128))
            if clamped:
                q[q == -128] = -127
            s = a["d"].reshape(n, nb).astype("<f2").view(np.uint8)
            yield np.concatenate([q.view(np.uint8), s], axis=1), clamped


def tokenizer_json_from_gguf(g):
    toks = g.meta["tokenizer.ggml.tokens"]
    types = g.meta.get("tokenizer.ggml.token_type") or [TOK_NORMAL] * len(toks)
    vocab, added = {}, []
    for i, (tok, ty) in enumerate(zip(toks, types)):
        if ty == TOK_NORMAL:
            vocab[tok] = i
        elif ty in (TOK_CONTROL, TOK_USER_DEFINED) and not tok.startswith("[PAD"):
            added.append({"id": i, "content": tok, "special": ty == TOK_CONTROL})
    return {"model": {"type": "BPE", "vocab": vocab, "merges": g.meta["tokenizer.ggml.merges"]}, "added_tokens": added}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--llmasm-dir", default=os.path.expanduser("~/llm.asm"))
    ap.add_argument("--tokenizer-json", default="")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(args.llmasm_dir, "scripts"))
    import export_weights as ew  # noqa: E402  (llm.asm's exporter: header, tokenizer blob, sizes)

    t0 = time.time()
    g = Gguf(args.gguf)
    if g.meta["general.architecture"] != "qwen3":
        raise SystemExit(f"architecture {g.meta['general.architecture']!r}: only qwen3 is supported")
    vocab_size = len(g.meta["tokenizer.ggml.tokens"])
    c = dict(
        dim=int(g.arch_key("embedding_length")), hidden_dim=int(g.arch_key("feed_forward_length")),
        n_layers=int(g.arch_key("block_count")), n_heads=int(g.arch_key("attention.head_count")),
        n_kv_heads=int(g.arch_key("attention.head_count_kv")), vocab_size=vocab_size,
        rms_norm_eps=float(g.arch_key("attention.layer_norm_rms_epsilon")),
        rope_theta=float(g.arch_key("rope.freq_base")), tied="output.weight" not in g.tensors,
    )
    c["head_dim"] = int(g.meta.get("qwen3.attention.key_length", c["dim"] // c["n_heads"]))
    dim, hid, hd, L = c["dim"], c["hidden_dim"], c["head_dim"], c["n_layers"]
    print(f"GGUF v{g.version}: {len(g.tensors)} tensors; " + ", ".join(f"{k}={v}" for k, v in c.items()))

    tj_path = args.out + ".tokenizer.json"
    with open(tj_path, "w", encoding="utf-8") as f:
        json.dump(tokenizer_json_from_gguf(g), f, ensure_ascii=False)
    tok_blob = ew.build_tokenizer_blob(tj_path, vocab_size)
    os.remove(tj_path)
    if args.tokenizer_json:
        ref = ew.build_tokenizer_blob(args.tokenizer_json, vocab_size)
        same = ref == tok_blob
        print(f"tokenizer blob from GGUF == from {args.tokenizer_json}: {same}")
        if not same:
            raise SystemExit("tokenizer blob mismatch")

    expect = ew.asmbin_size(c, len(tok_blob), "fp16")
    clamped = 0
    names = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
    shapes = [s for _, s, _, _ in ew.qwen3_projection_shapes(c)]

    def write_q8(out, name, shape):
        nonlocal clamped
        for rows, cl in g.q8_rows(name, shape[0], shape[1]):
            out.write(rows.tobytes())
            clamped += cl

    with ew.atomic_output(args.out) as out:
        out.write(b"\x00" * ew.HEADER_SIZE)
        off_tokenizer = ew.pad64(out)
        out.write(tok_blob)
        off_embed = ew.pad64(out)
        write_q8(out, "token_embd.weight", (vocab_size, dim))
        off_layers = ew.pad64(out)
        layer_stride = 0
        for l in range(L):
            start = ew.pad64(out)
            p = f"blk.{l}"
            out.write(g.f32_vector(f"{p}.attn_norm.weight", dim))
            out.write(g.f32_vector(f"{p}.attn_q_norm.weight", hd))
            out.write(g.f32_vector(f"{p}.attn_k_norm.weight", hd))
            out.write(g.f32_vector(f"{p}.ffn_norm.weight", dim))
            for i, (n, shape) in enumerate(zip(names, shapes)):
                before = out.tell()
                ew.pad64(out)
                if i in (1, 2, 5) and out.tell() != before:
                    raise SystemExit(f"{p}.{n}: padding would break llm.asm's fused matmul")
                write_q8(out, f"{p}.{n}.weight", shape)
            stride = ew.pad64(out) - start
            layer_stride = layer_stride or stride
            if stride != layer_stride:
                raise SystemExit(f"layer {l} stride {stride} != {layer_stride}")
        off_final_norm = ew.pad64(out)
        out.write(g.f32_vector("output_norm.weight", dim))
        off_lm_head = 0
        if not c["tied"]:
            off_lm_head = ew.pad64(out)
            write_q8(out, "output.weight", (vocab_size, dim))
        file_size = ew.pad64(out)
        if file_size != expect:
            raise SystemExit(f"wrote {file_size} bytes, llm.asm's exporter expects {expect}")
        flags = (ew.FLAG_TIED_EMB if c["tied"] else 0) | ew.FLAG_QK_NORM | ew.FLAG_FP16_SCALES
        eos = g.meta.get("tokenizer.ggml.eos_token_id", 151645)
        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQQI4s", ew.MAGIC, ew.VERSION_V2, dim, hid, L, c["n_heads"], c["n_kv_heads"], hd,
            vocab_size, args.max_seq_len, c["rms_norm_eps"], c["rope_theta"], 151645, 151643, ew.HT_MASK, flags,
            off_tokenizer, off_embed, off_layers, layer_stride, off_final_norm, file_size, off_lm_head, 0, b"\x00" * 4)
        assert len(header) == ew.HEADER_SIZE
        out.seek(0)
        out.write(header)
    h = hashlib.sha256()
    with open(args.out, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    print(f"wrote {args.out}: {file_size:,} bytes, .asmbin v2 (fp16 scales), {'tied' if c['tied'] else 'untied'} embeddings, "
          f"layer stride {layer_stride:,}, GGUF eos {eos}; int8 -128 clamped to -127: {clamped} values; "
          f"sha256 {h.hexdigest()}; {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
