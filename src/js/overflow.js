// Context-overflow policies for chat prompts (engine.generate({ overflow }), runAgent, web/agent-chat.js), imported only
// when a prompt doesn't fit:
//   'error' (default): the engine refuses the prompt (stopReason 'ctx'), as before;
//   'drop-oldest': drop the oldest messages after the system message and the first user message (the task) - an
//     assistant message with its tool results goes as one unit - keeping the latest one; if that is not enough, the
//     middle of the newest observation is cut as well;
//   'truncate-middle': cut the middle of the newest observation (the last tool result, else the last user message),
//     keeping its head and tail around a "[… N tokens omitted …]" marker.
// The report says what was dropped: { policy, budget, before, after, dropped: [{indices, roles, tokens}] (message units),
// truncated: {index, role, removedTokens} | null }.

const textOf = (c) => (typeof c === 'string' ? c : Array.isArray(c) ? c.map((p) => (typeof p === 'string' ? p : p?.text ?? '')).join('') : c == null ? '' : String(c));

/**
 * @param {object[]} messages  chat messages (role, content, tool_calls ...)
 * @param {object} o
 * @param {'error'|'drop-oldest'|'truncate-middle'} o.policy
 * @param {number} o.budget  prompt tokens allowed (ctx minus the room kept for the answer)
 * @param {(messages: object[]) => number} o.count  prompt tokens of messages as rendered
 * @param {{encode(s: string): number[], decode(ids: number[]): string}} o.tokenizer
 * @returns {{messages: object[], fits: boolean, report: object}}
 */
export function fitMessages(messages, { policy, budget, count, tokenizer }) {
  const before = count(messages), report = { policy, budget, before, after: before, dropped: [], truncated: null };
  if (before <= budget || policy === 'error' || !policy) return { messages, fits: before <= budget, report };
  let msgs = messages.map((m, i) => ({ ...m, _i: i }));
  const strip = (ms) => ms.map(({ _i, ...m }) => m);
  let n = before;
  if (policy === 'drop-oldest') {
    // units: a message, with the tool results that follow it; kept: a leading system message, the first user message
    // and the last unit
    const units = [];
    msgs.forEach((m, i) => { if (m.role === 'tool' && units.length) units.at(-1).push(i); else units.push([i]); });
    const first = msgs.findIndex((m) => m.role === 'user');
    const keep = new Set([...(msgs[0]?.role === 'system' ? [0] : []), ...(first >= 0 ? [first] : []), ...units.at(-1)]);
    const removable = units.filter((u) => !u.some((i) => keep.has(i)));
    const gone = new Set();
    for (const u of removable) {
      if (n <= budget) break;
      for (const i of u) gone.add(i);
      const left = msgs.filter((m, i) => !gone.has(i));
      const c = count(strip(left));
      report.dropped.push({ indices: u, roles: u.map((i) => msgs[i].role), tokens: n - c });
      n = c;
    }
    msgs = msgs.filter((m, i) => !gone.has(i));
  }
  if (n > budget) {
    // truncate-middle (or what drop-oldest couldn't free): the newest observation
    let at = -1;
    for (let i = msgs.length - 1; i >= 0 && at < 0; i--) if (msgs[i].role === 'tool') at = i;
    for (let i = msgs.length - 1; i >= 0 && at < 0; i--) if (msgs[i].role === 'user') at = i;
    if (at >= 0) {
      const ids = tokenizer.encode(textOf(msgs[at].content));
      for (let pass = 0; pass < 3 && n > budget; pass++) {
        const cut = Math.min(ids.length, n - budget + 16 + 8 * pass); // + the marker's tokens
        if (cut >= ids.length) break;
        const head = Math.ceil((ids.length - cut) / 2), removed = (report.truncated?.removedTokens ?? 0) + cut;
        const text = tokenizer.decode(ids.slice(0, head)) + `\n[… ${removed} tokens omitted …]\n` + tokenizer.decode(ids.slice(head + cut));
        const m = { ...msgs[at], content: text };
        const trial = msgs.map((x, i) => (i === at ? m : x));
        const c = count(strip(trial));
        if (c >= n) break;
        msgs = trial;
        n = c;
        ids.splice(head, cut);
        report.truncated = { index: msgs[at]._i, role: msgs[at].role, removedTokens: removed };
      }
    }
  }
  report.after = n;
  return { messages: strip(msgs), fits: n <= budget, report };
}
