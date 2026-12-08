// MTP speculative decoding (engine.js generate(), backends with a draft block: be.mtpDraft / verify / rollback), imported
// when a generation uses it.
import { distribution, argmax } from './sampler.js';

const now = () => performance.now();

// One cycle: the draft block proposes d after the pending token x (MTP rows: the accepted tokens of the last cycle,
// then x), the trunk verifies [x, d] in one forward; greedy: d is kept when it is the trunk's argmax after x (then the
// trunk's next token comes for free), else the trunk's token replaces it and the recurrent state rolls back to after
// x. Sampling: standard speculative sampling (keep d with probability min(1, p(d) / q(d)), else draw from
// max(0, p - q)), so the output distribution is the target's.
export async function* specDecode(c) {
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
  let t0 = now(), x = onDevice ? be.argmax() : pick(be.logits()), catchup = [], ok = push(x), gen0 = stats.genTokens;
  stats.decodeMs += now() - t0;
  yield* out.splice(0);
  while (ok) {
    if (signal?.aborted) { stats.stopReason = 'abort'; break; }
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
    stats.decodeMs += now() - t0;
    yield* out.splice(0);
  }
  stats.spec.acceptRate = stats.spec.drafts ? stats.spec.accepted / stats.spec.drafts : 0;
  stats.decodeTokS = stats.decodeMs ? ((stats.genTokens - gen0) * 1000) / stats.decodeMs : 0;
}
