// MTP speculative decoding (engine.js generate(), backends with a draft block: be.mtpDraft / verify / rollback), imported
// when a generation uses it.
import { distribution, argmax } from './sampler.js';

const clock = () => performance.now();

// One cycle: the draft block proposes d after the pending token x (MTP rows: the accepted tokens of the last cycle,
// then x), the trunk verifies [x, d] in one forward; greedy: d is kept when it is the trunk's argmax after x (then the
// trunk's next token comes for free), else the trunk's token replaces it and the recurrent state rolls back to after
// x. Sampling: standard speculative sampling (keep d with probability min(1, p(d) / q(d)), else draw from
// max(0, p - q)), so the output distribution is the target's.
//
// Adaptive (c.adaptive, default on): a cycle costs about two plain steps (draft + a 2-row verification), so drafting
// pays only at high acceptance (on the M4: ~80-90 %). The loop measures ms per token of both modes - MTP cycles, and
// plain steps in short probes - and decodes with the faster one, probing the other again after REPROBE tokens (doubled
// each time a probe loses). A cycle yields at most 2 tokens, so once it costs 2 plain steps or more drafting can't win
// at any acceptance and stays off (WebGPU on the M4: ~2.2 steps per cycle).
// Plain steps keep the draft block current: the trunk's residual ring (both backends) and, through be.prefill (wasm;
// WebGPU sampling), its KV; WebGPU greedy uses be.forward (the on-device chain) and the draft block catches up the
// last <= 15 tokens (the ring) when drafting resumes. Output is unchanged: greedy tokens are the trunk's either way,
// sampling stays exact.
const PROBE = 8, MTP_WINDOW = 8, REPROBE = 64, RING = 15;
export async function* specDecode(c) {
  const now = c.clock ?? clock; // c.clock: an injected ms clock (tests: deterministic adaptive decisions)
  const { be, stats, decoder, generated, stops, maxTokens, ctxLen, signal, rng, onDevice, kvTokens } = c;
  const { temperature, topK, topP, minP } = c.sampling;
  let { pos } = c;
  const opts = c.sampling;
  const out = [];
  const push = (id) => {
    if (stops.has(id)) { stats.stopReason = 'eos'; return false; }
    generated.push(id);
    stats.genTokens++;
    out.push({ type: 'token', text: decoder.push(id), id });
    if (stats.genTokens >= maxTokens) { stats.stopReason = 'length'; return false; }
    return true;
  };
  const draw = (dist) => {
    let r = rng() * dist.sum;
    for (let i = 0; i < dist.ids.length; i++) { r -= dist.probs[i]; if (r <= 0) return dist.ids[i]; }
    return dist.ids.at(-1);
  };
  const pick = (l) => (temperature > 0 ? draw(distribution(Float32Array.from(l), opts)) : argmax(l));
  stats.spec = { drafts: 0, accepted: 0, draftMs: 0, verifyMs: 0 };
  const devArg = onDevice && !(temperature > 0); // WebGPU greedy: argmax on the device, 4 bytes per row read back
  // adaptive mode: the last 32 (ms, tokens) samples per mode - steps slower than 2.5x the median (a stall: GC, another
  // process) don't count - tokens since the last switch, the probe still to run
  const ad = c.adaptive !== false, rate = { mtp: [], plain: [] };
  let mode = 'mtp', inMode = 0, probe = 0, reprobe = REPROBE, hopeless = false;
  const note = (m, ms, n) => { rate[m].push({ ms, n }); if (rate[m].length > 32) rate[m].shift(); inMode += n; };
  const median = (m) => { const v = rate[m].map((x) => x.ms).sort((a, b) => a - b); return v.length ? v[v.length >> 1] : Infinity; };
  const per = (m) => {
    const lim = 2.5 * median(m), ok = rate[m].filter((x) => x.ms <= lim);
    return ok.length ? ok.reduce((a, x) => a + x.ms, 0) / ok.reduce((a, x) => a + x.n, 0) : Infinity;
  };
  const decide = () => {
    if (!ad || hopeless) return;
    const next = probe ? (inMode >= probe ? null : mode) // a probe runs its length, then the faster mode wins
      : mode === 'mtp' && !rate.plain.length && inMode >= MTP_WINDOW ? 'plain' // first plain probe
        : inMode >= reprobe ? (mode === 'mtp' ? 'plain' : 'mtp') : mode; // re-probe the other mode now and then
    if (next === mode) return;
    if (next === null) {
      probe = 0; inMode = 0;
      hopeless = median('mtp') >= 2 * median('plain'); // a cycle (<= 2 tokens) costs 2 plain steps or more
      const best = hopeless || per('plain') < per('mtp') ? 'plain' : 'mtp';
      reprobe = best === mode ? REPROBE : reprobe * 2; // the probed mode lost: probe less often
      if (best !== mode) { mode = best; stats.spec.switches++; }
      return;
    }
    mode = next; probe = PROBE; inMode = 0; stats.spec.switches++;
  };
  stats.spec.switches = 0;
  const plainStep = async (tok, p) => {
    if (devArg) { await be.forward(tok, p, 'argmax'); return be.argmax(); }
    await be.prefill([tok], p, null, 'logits');
    return pick(be.logits());
  };
  let t0 = now(), x = onDevice ? be.argmax() : pick(be.logits()), catchup = [], ok = push(x), gen0 = stats.genTokens;
  stats.decodeMs += now() - t0;
  yield* out.splice(0);
  while (ok) {
    if (signal?.aborted) { stats.stopReason = 'abort'; break; }
    // several sessions (engine.js): a preemption point between cycles (x is known; nothing is read from the backend)
    if (c.pause && !(await c.pause())) { stats.stopReason = 'abort'; break; }
    t0 = now();
    if (pos + 1 >= ctxLen) {
      // no room for a verification: the last position the plain way
      if (pos >= ctxLen) { stats.stopReason = 'ctx'; break; }
      await be.forward(x, pos, 'logits');
      kvTokens.push(x);
      pos++;
      x = pick(be.logits());
      ok = push(x);
      stats.decodeMs += now() - t0;
      yield* out.splice(0);
      if (ok) stats.stopReason = 'ctx';
      break;
    }
    if (mode === 'plain') {
      // one trunk step (the draft block catches up these tokens, up to the ring, when drafting resumes)
      const nx = await plainStep(x, pos);
      kvTokens.push(x);
      catchup = [...catchup, x].slice(-RING);
      pos++;
      x = nx;
      ok = push(x);
      const dt = now() - t0;
      stats.decodeMs += dt;
      note('plain', dt, 1);
      decide();
      yield* out.splice(0);
      continue;
    }
    const dl = await be.mtpDraft([...catchup, x], pos - catchup.length, devArg ? 'argmax' : 'logits');
    const t1 = now();
    stats.spec.draftMs += t1 - t0;
    let d, q = null;
    if (devArg) d = dl;
    else if (temperature > 0) { q = distribution(Float32Array.from(dl), opts); d = draw(q); } else d = argmax(dl);
    const rows = await be.verify([x, d], pos, devArg ? 'argmax' : 'logits');
    stats.spec.verifyMs += now() - t1;
    kvTokens.push(x);
    stats.spec.drafts++;
    let keep, a0;
    if (temperature > 0) {
      const p = distribution(Float32Array.from(rows[0]), opts), pd = p.ids.indexOf(d), qd = q.ids.indexOf(d);
      const pv = pd >= 0 ? p.probs[pd] / p.sum : 0, qv = q.probs[qd] / q.sum;
      keep = rng() < Math.min(1, pv / qv);
      if (!keep) {
        // the residual max(0, p - q), normalized
        const qm = new Map(q.ids.map((id, i) => [id, q.probs[i] / q.sum])), res = { ids: [], probs: [], sum: 0 };
        p.ids.forEach((id, i) => { const v = p.probs[i] / p.sum - (qm.get(id) ?? 0); if (v > 0) { res.ids.push(id); res.probs.push(v); res.sum += v; } });
        a0 = res.sum > 0 ? draw(res) : draw(p);
      }
    } else { a0 = devArg ? rows[0] : argmax(rows[0]); keep = a0 === d; }
    if (keep) {
      stats.spec.accepted++;
      kvTokens.push(d);
      pos += 2;
      catchup = [d];
      ok = push(d);
      if (ok) { x = devArg ? rows[1] : pick(rows[1]); ok = push(x); }
    } else {
      await be.rollback(pos + 1);
      pos += 1;
      catchup = [];
      x = a0;
      ok = push(x);
    }
    const dt = now() - t0;
    stats.decodeMs += dt;
    note('mtp', dt, keep ? 2 : 1);
    decide();
    yield* out.splice(0);
  }
  stats.spec.acceptRate = stats.spec.drafts ? stats.spec.accepted / stats.spec.drafts : 0;
  if (ad) Object.assign(stats.spec, { msPerToken: { mtp: per('mtp'), plain: per('plain') }, msPerCycle: median('mtp'), mode, hopeless });
  stats.decodeTokS = stats.decodeMs ? ((stats.genTokens - gen0) * 1000) / stats.decodeMs : 0;
}
