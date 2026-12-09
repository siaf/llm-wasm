// The engine in a dedicated Worker (test/worker.test.js): load, one greedy answer, report the thread tuning.
import { createEngine } from '../../src/js/engine.js';
self.onmessage = async (e) => {
  try {
    const engine = await createEngine({ model: e.data.file, backend: 'wasm', ctx: 1024, threads: 'auto' });
    let text = '';
    for await (const ev of engine.generate('What is the capital of France? One word.', { temperature: 0, maxTokens: 8 })) if (ev.type === 'token') text += ev.text;
    const { tuning, threads, prefillThreads } = engine.info;
    await engine.dispose();
    self.postMessage({ ok: true, text, threads, prefillThreads, cached: !!tuning?.cached, tuneMs: tuning?.ms ?? 0, hasLocalStorage: typeof localStorage !== 'undefined' });
  } catch (err) { self.postMessage({ ok: false, error: String(err?.stack || err) }); }
};
