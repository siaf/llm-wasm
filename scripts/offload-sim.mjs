// Replays MoE routing traces (scripts/expert-trace.mjs) through per-layer expert caches: hit rate, misses and layers
// with a miss per decoded token, for cache sizes and replacement policies (expert offload design, docs/technical-notes.md "Expert offload").
//   node scripts/offload-sim.mjs [--trace results/expert-trace-qwen4.json] [--usage src/js/expert-usage/qwen4-35b-a3b.json]
//     [--slots 32,64,96,128,160,192] [--policies lru,lfu,lfu-decay,static,pin+lru] [--prior] (static / pin+lru need a prior:
//     --usage <table> or --prior = the eval texts' own counts, an upper bound)
import { readFileSync } from 'node:fs';
import { parseArgs, list } from './lib/common.mjs';

const a = parseArgs();
const tr = JSON.parse(readFileSync(a.trace ?? 'results/expert-trace-qwen4.json', 'utf8'));
const NE = 256, L = tr.nLayers, K = tr.k;
const slotsList = list(a.slots, ['32', '64', '96', '128', '160', '192', '224']).map(Number);
const policies = list(a.policies, ['lru', 'lfu', 'lfu-decay', 'static', 'pin+lru']);
const dec = (s) => new Uint8Array(Buffer.from(s, 'base64'));
const texts = tr.texts.map((t) => ({ name: t.name, pre: dec(t.prefill), dec: dec(t.decode) }));
// usage prior [layer][expert]: a calibration table (--usage) or the eval texts' own prefill + decode counts (oracle)
let usage;
if (a.usage) usage = JSON.parse(readFileSync(a.usage, 'utf8')).counts;
else {
  usage = Array.from({ length: L }, () => new Float64Array(NE));
  for (const t of texts) for (const s of [t.pre, t.dec]) for (let i = 0; i < s.length; i++) usage[((i / K) | 0) % L][s[i]]++;
}
const hot = a.prior || a.usage ? usage.map((u) => [...u.keys()].sort((x, y) => u[y] - u[x])) : usage.map(() => [...Array(NE).keys()]);

function sim(policy, C) {
  let sel = 0, hits = 0, layerMiss = 0, steps = 0, missTok = [];
  for (const t of texts) {
    // per layer: resident set, last use, frequency; initial fill = the hottest C (usage prior)
    const caches = Array.from({ length: L }, (_, l) => {
      const res = new Uint8Array(NE), last = new Float64Array(NE), freq = new Float64Array(NE), pinned = new Uint8Array(NE);
      const init = hot[l].slice(0, C);
      for (const e of init) res[e] = 1;
      if (policy === 'pin+lru') for (const e of hot[l].slice(0, C >> 1)) pinned[e] = 1;
      if (policy.startsWith('lfu') && a.prior) for (let e = 0; e < NE; e++) freq[e] = usage[l][e] / Math.max(1, usage[l].reduce((x, y) => x + y, 0)) * 64;
      return { res, last, freq, pinned, n: init.length };
    });
    let clock = 0;
    const access = (l, ids, count) => {
      const c = caches[l];
      clock++;
      let miss = 0;
      for (const e of ids) {
        if (policy === 'lfu-decay') { /* decay applied lazily below */ }
        c.freq[e] += 1;
        if (c.res[e]) { c.last[e] = clock; if (count) hits++; continue; }
        miss++;
        if (policy === 'static') continue; // never replaced: the miss is computed elsewhere / uploaded transiently
        if (c.n < C) { c.res[e] = 1; c.n++; c.last[e] = clock; continue; }
        // victim: not used by this token, not pinned; lowest score
        let v = -1, best = Infinity;
        for (let x = 0; x < NE; x++) {
          if (!c.res[x] || c.pinned[x] || ids.includes(x)) continue;
          const s = policy === 'lru' || policy === 'pin+lru' ? c.last[x] : c.freq[x] * 1e6 + c.last[x];
          if (s < best) { best = s; v = x; }
        }
        if (v >= 0) { c.res[v] = 0; c.res[e] = 1; c.last[e] = clock; }
      }
      if (policy === 'lfu-decay') for (let x = 0; x < NE; x++) c.freq[x] *= 0.98;
      if (count) { sel += ids.length; if (miss) layerMiss++; }
      return miss;
    };
    // prefill: every token's selections pass through the cache (not counted)
    const n = t.pre.length / (L * K);
    for (let i = 0; i < n; i++) for (let l = 0; l < L; l++) access(l, [...t.pre.subarray((i * L + l) * K, (i * L + l + 1) * K)], false);
    const m = t.dec.length / (L * K);
    for (let i = 0; i < m; i++) {
      let mt = 0;
      for (let l = 0; l < L; l++) mt += access(l, [...t.dec.subarray((i * L + l) * K, (i * L + l + 1) * K)], true);
      missTok.push(mt);
      steps++;
    }
  }
  return { hit: hits / sel, missPerTok: missTok.reduce((x, y) => x + y, 0) / steps, layersWithMiss: layerMiss / steps };
}

console.log(`${texts.length} texts, ${texts.reduce((n, t) => n + t.dec.length / (L * K), 0)} decode steps, ${L} layers, top ${K} of ${NE}; usage prior: ${a.usage ?? (a.prior ? 'oracle (the eval texts'' own counts)' : 'none (initial slots 0..C-1, the prefill warms them)')}`);
console.log(['slots/layer', ...policies].join('\t'));
for (const C of slotsList) {
  const row = [String(C)];
  for (const p of policies) { const r = sim(p, C); row.push(`${(r.hit * 100).toFixed(1)}% ${r.missPerTok.toFixed(1)}m ${r.layersWithMiss.toFixed(1)}L`); }
  console.log(row.join('\t'));
}
