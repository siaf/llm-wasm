// Test images for the vision tests: a minimal PNG codec (8-bit RGB / RGBA, non-interlaced; Node's
// zlib) and deterministic synthetic images (no fonts or decoders needed).
import { deflateSync, inflateSync } from 'node:zlib';

const CRC = new Int32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c;
});
const crc32 = (b) => {
  let c = -1;
  for (const x of b) c = CRC[(c ^ x) & 255] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
};

export function encodePNG({ width, height, data }) {
  const raw = Buffer.alloc((width * 3 + 1) * height);
  for (let y = 0; y < height; y++) Buffer.from(data.buffer, data.byteOffset + y * width * 3, width * 3).copy(raw, y * (width * 3 + 1) + 1);
  const chunk = (type, body) => {
    const b = Buffer.alloc(12 + body.length);
    b.writeUInt32BE(body.length, 0);
    b.write(type, 4, 'latin1');
    body.copy(b, 8);
    b.writeUInt32BE(crc32(b.subarray(4, 8 + body.length)), 8 + body.length);
    return b;
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0); ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; ihdr[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw, { level: 9 })), chunk('IEND', Buffer.alloc(0))]);
}

// -> { width, height, data: Uint8Array RGB }
export function decodePNG(buf) {
  let p = 8, width = 0, height = 0, ch = 3;
  const idat = [];
  while (p < buf.length) {
    const len = buf.readUInt32BE(p), type = buf.toString('latin1', p + 4, p + 8), body = buf.subarray(p + 8, p + 8 + len);
    if (type === 'IHDR') {
      width = body.readUInt32BE(0); height = body.readUInt32BE(4);
      if (body[8] !== 8 || (body[9] !== 2 && body[9] !== 6) || body[12]) throw new Error('decodePNG: only 8-bit RGB/RGBA, non-interlaced');
      ch = body[9] === 6 ? 4 : 3;
    } else if (type === 'IDAT') idat.push(body);
    p += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat)), stride = width * ch, out = new Uint8Array(width * height * 3);
  let prev = new Uint8Array(stride), cur = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const f = raw[y * (stride + 1)], row = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {
      const a = i >= ch ? cur[i - ch] : 0, b = prev[i], c = i >= ch ? prev[i - ch] : 0;
      let v = row[i];
      if (f === 1) v += a;
      else if (f === 2) v += b;
      else if (f === 3) v += (a + b) >> 1;
      else if (f === 4) { const pp = a + b - c, pa = Math.abs(pp - a), pb = Math.abs(pp - b), pc = Math.abs(pp - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      cur[i] = v & 255;
    }
    for (let x = 0; x < width; x++) for (let k = 0; k < 3; k++) out[(y * width + x) * 3 + k] = cur[x * ch + k];
    [prev, cur] = [cur, prev];
  }
  return { width, height, data: out };
}

// 5x7 bitmap font for block letters (A-Z, 0-9, space)
const FONT = {
  A: '01110100011000111111100011000110001', B: '11110100011000111110100011000111110', C: '01110100011000010000100001000101110',
  D: '11110100011000110001100011000111110', E: '11111100001000011110100001000011111', F: '11111100001000011110100001000010000',
  G: '01110100011000010111100011000101111', H: '10001100011000111111100011000110001', I: '01110001000010000100001000010001110',
  J: '00111000100001000010000101001001100', K: '10001100101010011000101001001010001', L: '10000100001000010000100001000011111',
  M: '10001110111010110101100011000110001', N: '10001100011100110101100111000110001', O: '01110100011000110001100011000101110',
  P: '11110100011000111110100001000010000', Q: '01110100011000110001101011001001101', R: '11110100011000111110101001001010001',
  S: '01111100001000001110000010000111110', T: '11111001000010000100001000010000100', U: '10001100011000110001100011000101110',
  V: '10001100011000110001100010101000100', W: '10001100011000110101101011010101010', X: '10001100010101000100010101000110001',
  Y: '10001100010101000100001000010000100', Z: '11111000010001000100010001000011111', ' ': '00000000000000000000000000000000000',
  0: '01110100011001110101110011000101110', 1: '00100011000010000100001000010001110', 2: '01110100010000100010001000100011111',
  3: '11111000100010000010000011000101110', 4: '00010001100101010010111110001000010', 5: '11111100001111000001000011000101110',
  6: '00110010001000011110100011000101110', 7: '11111000010001000100010000100001000', 8: '01110100011000101110100011000101110',
  9: '01110100011000101111000010001001100',
};

function canvas(width, height, [r, g, b]) {
  const data = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) { data[i * 3] = r; data[i * 3 + 1] = g; data[i * 3 + 2] = b; }
  const set = (x, y, c) => { if (x >= 0 && y >= 0 && x < width && y < height) data.set(c, (y * width + x) * 3); };
  return { width, height, data, set };
}

// Colored shapes on white: red disc (left), blue square (middle), green triangle (right).
export function shapes(width = 640, height = 400) {
  const im = canvas(width, height, [255, 255, 255]);
  const u = Math.min(width / 3, height) * 0.4;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const cx = width / 6, cy = height / 2;
      if ((x - cx) ** 2 + (y - cy) ** 2 <= u * u) im.set(x, y, [220, 30, 30]);
      if (Math.abs(x - width / 2) <= u && Math.abs(y - cy) <= u) im.set(x, y, [30, 60, 220]);
      const tx = x - (5 * width) / 6, ty = y - (cy - u);
      if (ty >= 0 && ty <= 2 * u && Math.abs(tx) <= ty / 2 + 0.5) im.set(x, y, [30, 170, 60]);
    }
  }
  return { width: im.width, height: im.height, data: im.data };
}

// Black block letters on white (lines of text, scale = pixels per font dot).
export function text(lines = ['HELLO', 'WORLD 42'], scale = 8, margin = 24) {
  const cols = Math.max(...lines.map((l) => l.length));
  const width = margin * 2 + cols * 6 * scale, height = margin * 2 + lines.length * 9 * scale;
  const im = canvas(width, height, [255, 255, 255]);
  lines.forEach((line, li) => [...line.toUpperCase()].forEach((c, ci) => {
    const g = FONT[c] ?? FONT[' '];
    for (let r = 0; r < 7; r++) for (let k = 0; k < 5; k++) {
      if (g[r * 5 + k] !== '1') continue;
      for (let dy = 0; dy < scale; dy++) for (let dx = 0; dx < scale; dx++) im.set(margin + (ci * 6 + k) * scale + dx, margin + (li * 9 + r) * scale + dy, [0, 0, 0]);
    }
  }));
  return { width, height, data: im.data };
}

// Smooth color gradient (r = x, g = y, b = diagonal waves), any size.
export function gradient(width = 96, height = 64) {
  const data = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = (y * width + x) * 3;
    data[i] = Math.round((255 * x) / Math.max(1, width - 1));
    data[i + 1] = Math.round((255 * y) / Math.max(1, height - 1));
    data[i + 2] = Math.round(127.5 + 127.5 * Math.sin((x + y) / 7));
  }
  return { width, height, data };
}
