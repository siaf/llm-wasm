// Tiny GGUF writer for tests (headers only; tensor data is not written).
/** Minimal GGUF v3 header: metadata {key: string|u32} and tensors [{name, dims, type}]. */
export function ggufBytes(meta, tensors = []) {
  const parts = [];
  const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v); parts.push(b); };
  const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); parts.push(b); };
  const str = (s) => { const b = Buffer.from(s); u64(b.length); parts.push(b); };
  u32(0x46554747); u32(3); u64(tensors.length); u64(Object.keys(meta).length);
  for (const [k, v] of Object.entries(meta)) {
    str(k);
    if (typeof v === 'string') { u32(8); str(v); } else { u32(4); u32(v); }
  }
  let off = 0;
  for (const t of tensors) { str(t.name); u32(t.dims.length); t.dims.forEach(u64); u32(t.type); u64(off); off += 1024; }
  return new Uint8Array(Buffer.concat(parts));
}
