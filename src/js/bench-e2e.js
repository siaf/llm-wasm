// End-to-end benchmark (browser + Node): fixed prompt, greedy decoding, per thread count:
// prefill tok/s, time to first token, decode tok/s and the generated token ids / text so the
// output can be compared with wllama / llama.cpp / llm.asm on the same GGUF.

// ~128 tokens with the Qwen3 tokenizer (raw text, no chat template).
export const DEFAULT_PROMPT = 'The history of computing is a story of steadily shrinking machines and growing ambitions. '
  + 'In the 1940s, room-sized computers built from vacuum tubes could perform a few thousand operations per second, '
  + 'and programming them meant rewiring panels by hand. The invention of the transistor, and later the integrated '
  + 'circuit, made computers smaller, cheaper and far more reliable. By the 1980s personal computers had arrived in '
  + 'homes and offices, and the 1990s connected them through the World Wide Web. Today a phone in your pocket is '
  + 'millions of times faster than those early machines. Explain, step by step, '
  + 'how';

const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };

/**
 * @param engine  from createEngine (pool size >= max(threads))
 * @param {{prompt?:string, threads?:number[], genTokens?:number, reps?:number, chat?:boolean, chunk?:number, onLog?:(s:string)=>void}} o
 */
export async function benchE2E(engine, { prompt = DEFAULT_PROMPT, threads = [1, 2, 4, 8], genTokens = 128, reps = 3, chat = false, chunk = 0, onLog = () => {} } = {}) {
  const rows = [];
  let ref = null;
  const input = chat ? [{ role: 'user', content: prompt }] : prompt;
  const opts = { raw: !chat, temperature: 0, maxTokens: genTokens, ignoreEos: true, enableThinking: false };
  engine.raw.setChunk(chunk);
  for (const n of threads.filter((t) => t <= engine.info.poolSize)) {
    engine.raw.setThreads({ decode: n, prefill: n });
    engine.reset();
    for await (const ev of engine.generate(input, { ...opts, maxTokens: 8 })) void ev; // warm-up
    const runs = [];
    for (let r = 0; r < reps; r++) {
      engine.reset();
      const t0 = performance.now();
      let ttft = 0, stats;
      const ids = [];
      let text = '';
      for await (const ev of engine.generate(input, opts)) {
        if (ev.type === 'token') {
          if (!ttft) ttft = performance.now() - t0;
          if (ev.id >= 0) ids.push(ev.id);
          text += ev.text;
        } else stats = ev.stats;
      }
      runs.push({ ttft, ...stats, ids, text });
    }
    const row = {
      threads: n, promptTokens: runs[0].promptTokens, genTokens: runs[0].genTokens,
      prefillTokS: median(runs.map((r) => r.prefillTokS)), ttftMs: median(runs.map((r) => r.ttft)),
      decodeTokS: median(runs.map((r) => r.decodeTokS)), decodeMsPerTok: 1000 / median(runs.map((r) => r.decodeTokS)),
      sameOutput: true,
    };
    ref ??= runs[0];
    row.sameOutput = runs.every((r) => r.ids.join() === ref.ids.join());
    rows.push(row);
    onLog(`${n} threads: prefill ${row.prefillTokS.toFixed(1)} tok/s, ttft ${row.ttftMs.toFixed(0)} ms, decode ${row.decodeTokS.toFixed(1)} tok/s${row.sameOutput ? '' : '  (OUTPUT DIFFERS)'}`);
  }
  return { prompt, chat, genTokens, reps, rows, ids: ref?.ids ?? [], text: ref?.text ?? '', info: { ...engine.info, features: undefined, config: undefined } };
}

export function formatE2E(res, label = '') {
  const lines = [];
  lines.push(`${label} build=${res.info.build} variant=${res.info.variant} ctx=${res.info.ctx} batch=${res.info.batch} chunk=${res.info.chunk} `
    + `prompt=${res.rows[0]?.promptTokens} tokens (${res.chat ? 'chat template' : 'raw'}), generate ${res.genTokens} greedy (eos ignored), median of ${res.reps}`);
  lines.push('| threads | prefill tok/s | TTFT ms | decode tok/s | ms/token | same output |');
  lines.push('|---:|---:|---:|---:|---:|:---:|');
  for (const r of res.rows) {
    lines.push(`| ${r.threads} | ${r.prefillTokS.toFixed(1)} | ${r.ttftMs.toFixed(0)} | ${r.decodeTokS.toFixed(1)} | ${r.decodeMsPerTok.toFixed(2)} | ${r.sameOutput ? 'yes' : 'NO'} |`);
  }
  return lines.join('\n');
}
