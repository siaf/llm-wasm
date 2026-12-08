// MTP speculative decoding bench for Qwen4 (the nextn draft block): decode tok/s, acceptance and token identity of
// speculative vs plain greedy decoding, llm.wasm WebGPU / wasm vs llama.cpp (llama-server --spec-type draft-mtp).
//   node scripts/spec-bench.mjs [--backends webgpu,wasm] [--n 128] [--llama cpu] [--draft 1,3] [--model <part 1>]
//     [--out results/mtp-spec-<date>.json]
// Prompts: bench/prompts/prompt-128.txt (raw prose), a chat question (chat template) and a raw code prefix. Per
// backend one engine (speculative: 'mtp'); per prompt a plain run (speculative: false) and a speculative run, greedy,
// ignoreEos. WebGPU runs generate() inside the page (no CDP round trip per step). llama.cpp: llama-server on the same
// token ids with and without MTP drafting (n_predict, temperature 0); its timings report drafted / accepted tokens.
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { root, parseArgs, list, resolveModel, machineInfo, today, sleep } from './lib/common.mjs';
import { scrubbedJson } from './lib/scrub.mjs';
import { openSource, readHeader } from '../src/js/model.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { formatChat } from '../src/js/chat-template.js';

const a = parseArgs();
const model = resolveModel(a.model ?? 'models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
const backends = list(a.backends, ['webgpu', 'wasm']), N = Number(a.n ?? 128), llamaKinds = list(a.llama, ['cpu']);
const drafts = list(a.draft, ['1', '3']).map(Number);
const out = resolveModel(a.out ?? `results/mtp-spec-${today()}.json`);
const LLAMA = { cpu: process.env.LLAMA_CPP_DIR || join(root, 'tools', 'llama.cpp'), vulkan: join(root, 'tools', 'llama.cpp-b13041-vulkan') };
const log = (s) => console.log(s);

const src = await openSource(model), header = await readHeader(src);
await src.close();
const tok = Tokenizer.fromGGUF(header.metadata);
const chat = formatChat([{ role: 'user', content: 'Explain in a few paragraphs how a hash table works and when to use one.' }], { template: 'qwen4' });
const prompts = {
  prose: tok.encode(readFileSync(join(root, 'bench', 'prompts', 'prompt-128.txt'), 'utf8')),
  chat: tok.encode(chat),
  code: tok.encode('def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n'),
};
const res = { date: new Date().toISOString(), machine: machineInfo(), model, n: N, prompts: Object.fromEntries(Object.entries(prompts).map(([k, v]) => [k, v.length])), runs: [], llama: [] };
const save = () => { mkdirSync(dirname(out), { recursive: true }); writeFileSync(out, scrubbedJson(res)); };

// one generate() (in the page for WebGPU): ids, decode tok/s, speculative stats
async function gen(e, backend, ids, speculative) {
  const body = async ([ids, n, speculative]) => {
    const eng = globalThis.window ? window.engines.gpu : globalThis.__eng;
    eng.reset();
    const out = [];
    let st;
    for await (const ev of eng.generate(ids, { raw: true, temperature: 0, maxTokens: n, ignoreEos: true, speculative })) {
      if (ev.type === 'token') out.push(ev.id); else if (ev.type === 'done') st = ev.stats;
    }
    return { ids: out, decodeTokS: st.decodeTokS, prefillTokS: st.prefillTokS, spec: st.spec ?? null };
  };
  if (backend === 'webgpu') return e.page.evaluate(body, [ids, N, speculative]);
  globalThis.__eng = e;
  return body([ids, N, speculative]);
}

for (const backend of backends) {
  let e;
  if (backend === 'webgpu') {
    const { createRemoteGpuEngine } = await import('./lib/remote-gpu-engine.mjs');
    e = await createRemoteGpuEngine({ model, ctx: 2048, speculative: 'mtp' });
  } else {
    const { createEngine } = await import('../src/js/engine.js');
    e = await createEngine({ model, backend: 'wasm', ctx: 2048, speculative: 'mtp' });
  }
  if (!e.info.speculative) throw new Error(`${backend}: no MTP block loaded`);
  for (const [name, ids] of Object.entries(prompts)) {
    await gen(e, backend, ids.slice(0, 8), false); // warm-up
    const plain = await gen(e, backend, ids, false), spec = await gen(e, backend, ids, true);
    let k = 0;
    while (k < plain.ids.length && plain.ids[k] === spec.ids[k]) k++;
    const r = { backend, prompt: name, plainTokS: plain.decodeTokS, specTokS: spec.decodeTokS, speedup: spec.decodeTokS / plain.decodeTokS,
      acceptRate: spec.spec?.acceptRate, drafts: spec.spec?.drafts, identical: k === plain.ids.length && plain.ids.length === spec.ids.length, samePrefix: k,
      text: tok.decode(plain.ids) };
    res.runs.push(r);
    log(`${backend} ${name}: plain ${r.plainTokS.toFixed(2)} -> spec ${r.specTokS.toFixed(2)} tok/s (x${r.speedup.toFixed(2)}), accept ${(100 * r.acceptRate).toFixed(0)}%, identical ${r.identical}`);
    save();
  }
  await e.dispose();
}

// llama.cpp reference: llama-server, the same prompt ids, plain and MTP drafting (--spec-draft-n-max d, p_min 0)
const exe = (dir, name) => join(dir, process.platform === 'win32' ? `${name}.exe` : name);
async function server(kind, extra) {
  const port = 18000 + Math.floor(Math.random() * 1000);
  const p = spawn(exe(LLAMA[kind], 'llama-server'), ['-m', model, '--port', String(port), '-c', '2048', '-np', '1', '--no-warmup',
    ...(kind === 'cpu' ? ['-t', '8', '-ngl', '0'] : ['-ngl', '99']), ...extra], { stdio: 'ignore', windowsHide: true });
  for (let i = 0; i < 600; i++) {
    try { if ((await fetch(`http://127.0.0.1:${port}/health`)).ok) return { port, stop: () => p.kill() }; } catch {}
    await sleep(1000);
  }
  p.kill();
  throw new Error('llama-server did not start');
}
for (const kind of llamaKinds) {
  for (const d of [0, ...drafts]) {
    const s = await server(kind, d ? ['--spec-type', 'draft-mtp', '--spec-draft-n-max', String(d), '--spec-draft-p-min', '0'] : []);
    try {
      for (const [name, ids] of Object.entries(prompts)) {
        const q = (n) => fetch(`http://127.0.0.1:${s.port}/completion`, { method: 'POST', headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ prompt: ids, n_predict: n, temperature: 0, ignore_eos: true, cache_prompt: false, return_tokens: true }) }).then((r) => r.json());
        await q(8);
        const j = await q(N), t = j.timings ?? {};
        const r = { kind, draft: d, prompt: name, decodeTokS: t.predicted_per_second, acceptRate: t.draft_n ? t.draft_n_accepted / t.draft_n : null, text: j.content };
        const ours = res.runs.find((x) => x.prompt === name);
        if (ours) { let k = 0; while (k < r.text.length && r.text[k] === ours.text[k]) k++; r.matchCharsVsOurs = k; }
        res.llama.push(r);
        log(`llama.cpp ${kind} draft ${d} ${name}: ${r.decodeTokS?.toFixed(2)} tok/s${d ? `, accept ${(100 * r.acceptRate).toFixed(0)}%` : ''}`);
        save();
      }
    } finally { s.stop(); await sleep(3000); }
  }
}
save();
log(`-> ${out}`);
