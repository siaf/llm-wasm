// A WebGPU engine for Node scripts (tool eval, perplexity): the backend runs in the installed Chrome (Playwright
// channel 'chrome': real GPU adapter, model from local Files - split GGUFs: every part), the rest of the engine
// (tokenizer, chat template, prefix reuse + state checkpoints, sampling, logitsProcessor) runs here: the same
// finishEngine() as in the browser, over a backend proxy. Logits cross the CDP bridge only when a step asks for
// them (sampling / constrained decoding: ~1 MB per token for a 248k vocabulary); greedy steps return the GPU argmax.
import { chromium } from 'playwright';
import { startServer, modelParts, WEBGPU_ARGS } from './common.mjs';
import { openSource, readHeader } from '../../src/js/model.js';
import { modelConfig } from '../../src/js/gguf.js';
import { Tokenizer } from '../../src/js/tokenizer.js';
import { finishEngine } from '../../src/js/engine.js';
import { templateFor } from '../../src/js/chat-template.js';

export async function createRemoteGpuEngine({ model, ctx = 2048, channel = process.env.LLM_WASM_GPU_CHANNEL || 'chrome', headed = false, gpu = {}, qsa, speculative, onLog = () => {} } = {}) {
  const src = await openSource(model);
  const header = await readHeader(src);
  await src.close();
  const cfg = modelConfig(header.metadata, header.tensors), tokenizer = Tokenizer.fromGGUF(header.metadata);
  const server = await startServer();
  const browser = await chromium.launch({ channel, headless: !headed, args: WEBGPU_ARGS });
  try {
    const page = await browser.newPage();
    page.on('console', (m) => onLog(m.text()));
    page.on('pageerror', (e) => onLog('page error: ' + e.message));
    await page.goto(`${server.origin}/test/fixtures/webgpu.html`);
    await page.waitForFunction(() => window.ready === true);
    await page.setInputFiles('#file', modelParts(model));
    const info = await page.evaluate(([c, g, q, s]) => window.load('gpu', { backend: 'webgpu', ctx: c, gpu: g, qsa: q, speculative: s }), [ctx, gpu, qsa, speculative]);
    await page.evaluate(() => {
      window.b64 = (f) => {
        const u8 = new Uint8Array(f.buffer, f.byteOffset, f.byteLength);
        let s = '';
        for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
        return btoa(s);
      };
      window.beOut = (be, want) => (want === 'logits' ? window.b64(be.logits()) : want === 'argmax' ? be.argmax() : null);
    });
    let L = null, A = -1;
    const take = (want, r) => {
      if (want === 'logits') { const b = Buffer.from(r, 'base64'); L = new Float32Array(b.buffer, b.byteOffset, b.length / 4); } else if (want === 'argmax') A = r;
    };
    const be = {
      argmaxOnDevice: true, snapshots: true,
      async forward(token, pos, want = 'logits') {
        take(want, await page.evaluate(async ([t, p, w]) => { const be = window.engines.gpu.raw.be; await be.forward(t, p, w); return window.beOut(be, w); }, [token, pos, want]));
      },
      async prefill(tokens, pos0, signal, want = 'logits', snaps = []) {
        const r = await page.evaluate(async ([t, p, w, s]) => { const be = window.engines.gpu.raw.be; const n = await be.prefill(t, p, null, w, s); return [n, window.beOut(be, w)]; }, [tokens, pos0, want, snaps]);
        take(want, r[1]);
        return r[0];
      },
      logits: () => L,
      argmax: () => A,
      saveState: (slot, pos) => page.evaluate(([s, p]) => window.engines.gpu.raw.be.saveState(s, p), [slot, pos]),
      loadState: (slot, pos) => page.evaluate(([s, p]) => window.engines.gpu.raw.be.loadState(s, p), [slot, pos]),
      close: async () => { await browser.close(); server.close(); },
    };
    if (info.speculative) {
      // MTP speculative decoding (engine.js specDecode): the draft / verify / rollback steps run in the page
      const call = (fn, args, want) => page.evaluate(async ([f, a, w]) => {
        const be = window.engines.gpu.raw.be, v = await be[f](...a, w);
        return w === 'logits' ? (Array.isArray(v) ? v.map((x) => window.b64(x)) : window.b64(v)) : v;
      }, [fn, args, want]);
      const dec = (s) => { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
      be.mtpDraft = async (tokens, pos0, want = 'logits') => { const v = await call('mtpDraft', [tokens, pos0], want); return want === 'logits' ? (L = dec(v)) : v; };
      be.verify = async (tokens, pos0, want = 'logits') => { const v = await call('verify', [tokens, pos0], want); return want === 'logits' ? v.map(dec) : v; };
      be.rollback = (pos) => page.evaluate((p) => window.engines.gpu.raw.be.rollback(p), pos);
    }
    const engine = finishEngine({ be, tokenizer, ctxLen: info.ctx, info: { ...info, config: cfg, remote: `${channel} (WebGPU)` }, template: templateFor(cfg), stateSlots: info.stateSlots - (info.speculative ? 1 : 0) });
    engine.page = page;
    return engine;
  } catch (e) {
    await browser.close();
    server.close();
    throw e;
  }
}
