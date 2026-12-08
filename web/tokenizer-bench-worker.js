// Worker side of web/tokenizer-bench.html (worker=1): the tokenizer built and run off the main thread.
import { parseGGUFHeader, NeedMoreDataError } from '../src/js/gguf.js';
import { Tokenizer } from '../src/js/tokenizer.js';

let tok;
self.onmessage = async ({ data }) => {
  if (data.type === 'init') {
    let n = 8 << 20, h;
    for (;;) {
      const buf = new Uint8Array(await (await fetch(data.model, { headers: { range: `bytes=0-${n - 1}` } })).arrayBuffer());
      try { h = parseGGUFHeader(buf); break; } catch (e) { if (!(e instanceof NeedMoreDataError)) throw e; n *= 2; }
    }
    const t0 = performance.now();
    tok = Tokenizer.fromGGUF(h.metadata);
    self.postMessage({ buildMs: performance.now() - t0 });
  } else if (data.type === 'encode') {
    tok.cache.clear();
    const t0 = performance.now();
    const ids = Int32Array.from(tok.encode(data.text, { allowSpecial: false }));
    const ms = performance.now() - t0;
    self.postMessage({ n: ids.length, ms, ids }, [ids.buffer]);
  }
};
