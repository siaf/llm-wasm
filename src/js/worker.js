// Worker side of the pool (browser Web Worker or Node worker_threads).
// Protocol: worker -> {type:'boot'}; main -> {type:'init', module, memory, tid};
// worker -> {type:'ready'}; main -> {type:'run', id, fn, args, n}; worker -> {type:'done', id, result|error}.
// Args equal to '$tid' / '$n' are replaced by this worker's thread id / the active thread count.
const isNode = typeof process !== 'undefined' && !!process.versions?.node;

let post, instance, tid = -1;

function handle(msg) {
  if (msg.type === 'init') {
    tid = msg.tid;
    instance = new WebAssembly.Instance(msg.module, { env: { mem: msg.memory, now: () => performance.now() } });
    post({ type: 'ready', tid });
  } else if (msg.type === 'run') {
    try {
      const args = msg.args.map((a) => (a === '$tid' ? tid : a === '$n' ? msg.n : a));
      post({ type: 'done', id: msg.id, tid, result: instance.exports[msg.fn](...args) });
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
