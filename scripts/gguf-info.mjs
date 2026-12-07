// Print a summary of a GGUF file: metadata (large arrays elided) and tensors.
// Usage: node scripts/gguf-info.mjs [models/Qwen3-0.6B-Q8_0.gguf]
import { openSync, readSync, closeSync, fstatSync } from 'node:fs';
import { parseGGUFHeader, NeedMoreDataError, qwen3Config, ggufFileSize } from '../src/js/gguf.js';

const path = process.argv[2] ?? 'models/Qwen3-0.6B-Q8_0.gguf';
const fd = openSync(path, 'r');
const fileSize = fstatSync(fd).size;
let len = 1 << 20;
let header;
for (;;) {
  const buf = new Uint8Array(Math.min(len, fileSize));
  readSync(fd, buf, 0, buf.length, 0);
  try {
    header = parseGGUFHeader(buf);
    break;
  } catch (e) {
    if (!(e instanceof NeedMoreDataError) || len >= fileSize) throw e;
    len = Math.max(len * 2, e.needed);
  }
}
closeSync(fd);

const fmt = (v) => {
  if (typeof v === 'string') return JSON.stringify(v.length > 200 ? v.slice(0, 200) + '…' : v);
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    const head = Array.from(v.slice(0, 5), (x) => JSON.stringify(x)).join(', ');
    return `[${v.length} items: ${head}${v.length > 5 ? ', …' : ''}]`;
  }
  return String(v);
};

console.log(`GGUF v${header.version}, ${header.tensors.length} tensors, header ${header.dataOffset} bytes (read ${len}), file ${fileSize} bytes, implied ${ggufFileSize(header)}`);
console.log('\n== metadata ==');
for (const [k, v] of header.metadata) console.log(`${k} = ${fmt(v)}`);

console.log('\n== tensors ==');
const seenLayer = new Set();
for (const t of header.tensors) {
  const m = t.name.match(/^blk\.(\d+)\./);
  if (m && m[1] !== '0') { seenLayer.add(t.name.replace(/^blk\.\d+\./, 'blk.N.')); continue; }
  console.log(`${t.name.padEnd(28)} ${t.typeName.padEnd(5)} [${t.dims.join(', ')}] @${t.offset} (${t.nbytes} B)`);
}
console.log(`(blk.1..N repeat the same ${new Set([...seenLayer]).size} tensor names as blk.0)`);

const byType = {};
for (const t of header.tensors) byType[t.typeName] = (byType[t.typeName] ?? 0) + t.nbytes;
console.log('\nbytes by type:', byType);
console.log('\n== qwen3Config ==');
console.log(qwen3Config(header.metadata, header.tensors));
