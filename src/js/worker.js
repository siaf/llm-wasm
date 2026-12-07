// Worker side of the pool (browser Web Worker or Node worker_threads).
// Protocol: worker -> {type:'boot'}; main -> {type:'init', module, memory, tid};
// worker -> {type:'ready'}; main -> {type:'run', id, fn, args, n, mod?}; worker -> {type:'done', id, result|error}.
// main -> {type:'link', id, name, module}: instantiate an extra module (e.g. the vision encoder) over the same
// memory, importing this worker's main-module exports as "llm"; worker -> {type:'done', id}.
// main -> {type:'wmem', id, module, mems}: weight memories 1..n (multi-memory models > 4 GiB): instantiate the
// weight-kernel module per memory (linked 'w1'..'wn') and append its kernel table to the main instance's.
// Args equal to '$tid' / '$n' are replaced by this worker's thread id / the active thread count.
const isNode = typeof process !== 'undefined' && !!process.versions?.node;

let post, instance, memory, tid = -1;
const linked = {};

function handle(msg) {
  if (msg.type === 'init') {
    tid = msg.tid;
    memory = msg.memory;
    instance = new WebAssembly.Instance(msg.module, { env: { mem: memory, now: () => performance.now() } });
    post({ type: 'ready', tid });
  } else if (msg.type === 'link') {
    try {
      linked[msg.name] = new WebAssembly.Instance(msg.module, { env: { mem: memory }, llm: instance.exports });
      post({ type: 'done', id: msg.id, tid });
    } catch (e) {
      post({ type: 'done', id: msg.id, tid, error: String(e?.stack || e) });
    }
  } else if (msg.type === 'wmem') {
    // weight memories 1..n (same as runtime.js spliceWeightKernels): kernel table copy k at k * stride
    try {
      const kt = instance.exports.kt, stride = kt.length;
      kt.grow(stride * msg.mems.length);
      msg.mems.forEach((wmem, i) => {
        const w = new WebAssembly.Instance(msg.module, { env: { mem: memory, wmem } });
        linked[`w${i + 1}`] = w;
        for (let j = 0; j < stride; j++) kt.set((i + 1) * stride + j, w.exports.kt.get(j));
      });
      post({ type: 'done', id: msg.id, tid });
    } catch (e) {
      post({ type: 'done', id: msg.id, tid, error: String(e?.stack || e) });
    }
  } else if (msg.type === 'run') {
    try {
      const args = msg.args.map((a) => (a === '$tid' ? tid : a === '$n' ? msg.n : a));
      post({ type: 'done', id: msg.id, tid, result: (msg.mod ? linked[msg.mod] : instance).exports[msg.fn](...args) });
    } catch (e) {
      post({ type: 'done', id: msg.id, tid, error: String(e?.stack || e) });
    }
  }
}

if (isNode) {
  const { parentPort } = await import('node:worker_threads');
  post = (m) => parentPort.postMessage(m);
  parentPort.on('message', handle);
} else {
  post = (m) => self.postMessage(m);
  self.onmessage = (e) => handle(e.data);
}
post({ type: 'boot' });
