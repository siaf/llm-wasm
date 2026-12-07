// Bump allocator over a WebAssembly.Memory. JS owns the memory map; WAT only sees i32 pointers.
// Offsets below `base` are reserved (0 stays an invalid pointer). Grows the memory on demand.
export class Arena {
  constructor(memory, { base = 4096, align = 64 } = {}) {
    this.memory = memory;
    this.top = base;
    this.align = align;
  }

  alloc(bytes, align = this.align) {
    const p = Math.ceil(this.top / align) * align;
    const end = p + bytes;
    if (end > 0xffffffff) throw new RangeError('wasm32 address space exhausted');
    const have = this.memory.buffer.byteLength;
    if (end > have) this.memory.grow(Math.ceil((end - have) / 65536));
    this.top = end;
    return p;
  }

  mark() { return this.top; }
  reset(mark) { this.top = mark; }

  // Fresh views each call: memory.grow replaces the buffer object.
  u8(p, n) { return new Uint8Array(this.memory.buffer, p, n); }
  i8(p, n) { return new Int8Array(this.memory.buffer, p, n); }
  i32(p, n) { return new Int32Array(this.memory.buffer, p, n); }
  f32(p, n) { return new Float32Array(this.memory.buffer, p, n); }
}

export function createMemory({ shared = true, initialMB = 64, maxMB = 2048 } = {}) {
  const page = 65536;
  return new WebAssembly.Memory({
    initial: Math.ceil((initialMB * 1048576) / page),
    maximum: Math.min(65536, Math.ceil((maxMB * 1048576) / page)),
    shared,
  });
}
