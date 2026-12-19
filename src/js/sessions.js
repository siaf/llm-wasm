// Several conversations on one engine (engine.session(), src/js/engine.js finishEngine): imported when a second
// conversation is created, so single-conversation pages don't load it.
//
// Only the live conversation (S) is on the device. Switching parks it - be.sessionStore copies its rows [0, n), its
// live recurrent state and up to 2 checkpoints out, within ses.maxBytes (LRU eviction of other parked conversations;
// one that doesn't fit keeps only its token list) - and restores the next one. Prefix rows are reused across
// conversations only within one host-supplied partition (a cache hit across sites would show in TTFT). One request
// runs at a time: a queue by priority (+1 per agingMs waited), FIFO within one; a request of a higher priority
// preempts the running one at a decode-token or prefill-chunk boundary (parked; it resumes without re-prefill).
const now = () => performance.now();

/**
 * c: { be, main, newConv, cfg: {maxBytes, host, agingMs}, ctxLen, IMS, S(), setS(s), tick(), vis(), disposed() } from
 * finishEngine. Returns the manager: acquire / release / pause / activate (the engine's run loop), session(), info().
 */
export function createSessions(c) {
  const { be, main, newConv, cfg } = c;
  const ses = {
    list: new Set([main]), maxBytes: cfg.maxBytes ?? 2 ** 30, host: !!cfg.host, agingMs: cfg.agingMs ?? 10000,
    parkedBytes: 0, evictions: 0, preemptions: 0, seq: 0, running: null, waiting: [],
  };
  let sid = 0;
  const emit = (s, ev) => { try { s?.onEvent?.({ session: s.id, ...ev }); } catch { /* the host's callback */ } };
  const sharePrefix = (a, b) => a !== b && a.partition != null && a.partition === b.partition;
  const commonLen = (a, b) => { const n = Math.min(a.length, b.length); let i = 0; while (i < n && a[i] === b[i]) i++; return i; };
  function drop(s, why = 'evicted') {
    if (!s.store) return;
    be.sessionStore.free(s.store);
    ses.parkedBytes -= s.store.bytes;
    s.store = null;
    if (why === 'evicted') { ses.evictions++; emit(s, { type: 'evicted' }); }
  }
  async function park(s) {
    // checkpoints kept (up to 2): pinned ones, then the latest at message starts (the next turn / an edit resume there)
    const n = s.kv.length, keep = [...s.cks.filter((k) => s.pinned.has(k)),
      ...s.cks.filter((k) => !s.pinned.has(k) && s.kv[k.pos] === c.IMS).sort((a, b) => b.pos - a.pos)].slice(0, 2);
    s.cks = [];
    s.pinned = new Set();
    if (!n || s.closed) return;
    if (be.sessionStore) {
      const bytes = be.sessionStore.bytes(n, keep.length);
      const lru = [...ses.list].filter((x) => x.store).sort((a, b) => a.used - b.used);
      while (ses.parkedBytes + bytes > ses.maxBytes && lru.length) drop(lru.shift());
      if (ses.parkedBytes + bytes <= ses.maxBytes) {
        s.store = await be.sessionStore.save(n, keep.map((c) => c.slot), { host: ses.host });
        Object.assign(s.store, { cks: keep.map(({ pos, tokens, used }) => ({ pos, tokens, used })), spans: c.vis()?.spans ?? null });
        ses.parkedBytes += s.store.bytes;
        return;
      }
    }
    ses.evictions++; // doesn't fit: the token list only
    emit(s, { type: 'evicted' });
  }
  // make s the live conversation; mid: s was preempted inside a generate (its state must come back exactly)
  async function activate(s, mid = false) {
    if (c.S() === s) return;
    const prev = c.S(), prevCks = prev.cks;
    await park(prev);
    c.setS(s);
    s.used = c.tick();
    const shared = sharePrefix(prev, s);
    let spans = shared ? c.vis()?.spans : [];
    const vis = c.vis();
    if (s.store) {
      const st = s.store;
      s.store = null;
      ses.parkedBytes -= st.bytes;
      s.cks = st.cks.map((c, i) => ({ ...c, slot: i }));
      await be.sessionStore.load(st, shared ? commonLen(prev.kv, s.kv) : 0, s.cks.map((c) => c.slot));
      be.sessionStore.free(st);
      spans = st.spans;
    } else if (mid && s.kv.length) {
      // evicted while preempted: rebuild the state from the token list
      const toks = s.kv.splice(0);
      s.cks = [];
      await be.prefill(toks, 0, null, 'none');
      s.kv.push(...toks);
    } else if (shared) {
      // an empty (or evicted) conversation of the same partition starts from the rows on the device
      s.kv.length = 0;
      s.kv.push(...prev.kv);
      s.cks = prevCks.map((c) => ({ ...c }));
    } else s.kv.length = 0;
    if (vis && (spans ?? []) !== vis.spans) { vis.spans = spans ?? []; be.writeRope?.(0, vis.ropeRows(vis.spans, 0, c.ctxLen)); }
  }
  const effPrio = (r, t) => r.priority + (t - r.since) / ses.agingMs;
  const queueOrder = () => { const t = now(); return [...ses.waiting].sort((a, b) => effPrio(b, t) - effPrio(a, t) || a.seq - b.seq); };
  function grantNext() {
    if (ses.running || !ses.waiting.length) return;
    const r = queueOrder()[0];
    ses.waiting.splice(ses.waiting.indexOf(r), 1);
    ses.running = r;
    r.grant(true);
  }
  function enqueue(r) {
    r.since = now();
    const p = new Promise((res) => { r.grant = res; });
    ses.waiting.push(r);
    if (r.signal && !r.onAbort) {
      r.onAbort = () => { const i = ses.waiting.indexOf(r); if (i >= 0) { ses.waiting.splice(i, 1); r.grant(false); } };
      r.signal.addEventListener('abort', r.onAbort);
    }
    if (r.signal?.aborted) r.onAbort();
    grantNext();
    if (ses.running !== r) emit(r.s, { type: 'queued', position: queueOrder().indexOf(r) + 1 });
    return p;
  }
  async function acquire(r) {
    r.seq = ++ses.seq;
    if (c.disposed()) throw new Error('engine disposed');
    if (!ses.running && !ses.waiting.length) { ses.running = r; return true; }
    return enqueue(r);
  }
  function release(r) {
    if (r.onAbort) r.signal.removeEventListener('abort', r.onAbort);
    if (ses.running === r) { ses.running = null; grantNext(); }
  }
  // preemption point of request r: a waiting request of a higher priority runs first; false = r was aborted meanwhile
  async function pause(r) {
    if (!ses.waiting.some((w) => w.priority > r.priority)) return true;
    ses.preemptions++;
    emit(r.s, { type: 'preempted' });
    ses.running = null;
    if (!(await enqueue(r))) return false;
    emit(r.s, { type: 'resumed' });
    await activate(r.s, true);
    return true;
  }
  function sessionInfo() {
    const list = [...ses.list];
    return { sessions: list.length, parked: list.filter((x) => x.store).length, parkedBytes: ses.parkedBytes, maxBytes: ses.maxBytes, host: ses.host,
      evictions: ses.evictions, preemptions: ses.preemptions, queued: ses.waiting.length };
  }

  return {
    acquire, release, pause, activate, emit, drop,
    multi: () => ses.list.size > 1,
    preemptions: () => ses.preemptions,
    running: () => ses.running,
    info: sessionInfo,
    configure(o) { for (const k of ['maxBytes', 'host', 'agingMs']) if (o[k] != null) ses[k] = o[k]; },
    dispose() { for (const x of ses.list) drop(x, 'closed'); },
    /** A handle for a new conversation; run(s, input, opts) is the engine's generate loop. */
    session({ priority = 0, partition = null, onEvent } = {}, run) {
      const s = newConv({ id: ++sid, priority, partition, onEvent });
      ses.list.add(s);
      return {
        id: s.id,
        generate: (input, opts) => run(s, input, opts),
        /** 'live' (on the device) | 'parked' | 'empty' (no state: new, reset or evicted) */
        get state() { return c.S() === s ? 'live' : s.store ? 'parked' : 'empty'; },
        /** position of its waiting request in the queue (1 = next), 0 if none is waiting */
        get queuePosition() { const o = queueOrder(), i = o.findIndex((r) => r.s === s); return i + 1; },
        /** Give it another priority, its requests under way and waiting too (but those given one of their own): the
         * conversation the user looks at now goes before the ones they left. */
        prioritize(p) {
          s.priority = p;
          for (const r of [ses.running, ...ses.waiting]) if (r?.s === s && !r.ownPriority) r.priority = p;
        },
        reset() { drop(s, 'reset'); s.kv.length = 0; if (c.S() === s) { s.cks = []; s.pinned = new Set(); } },
        /** Release its memory; requests already queued still run, later ones throw. */
        close() { s.closed = true; drop(s, 'closed'); ses.list.delete(s); },
      };
    },
  };
}

/**
 * Where parked conversations (engine.session) live and how much they may take: GPU buffers when the GPU memory budget
 * is known and leaves room (WebGPU, no expert offload), else host memory; maxBytes = min(1 GiB, that room) - in a
 * browser with a per-tab memory limit (Safari) the tab's budget minus the engine. Explicit sessions options win.
 */
export async function configureSessions(engine, { sessions: o = {}, tabMemory, features }) {
  const GiB = 2 ** 30, info = engine.info;
  let cpuRoom = Infinity;
  if (tabMemory !== false) {
    const tab = (await import('./tab-memory.js')).tabMemoryLimit({ bytes: +tabMemory || 0, multiMemory: features.multiMemory });
    if (tab) cpuRoom = tab.bytes - (info.memoryBytes || 0) - (info.gpuBytes || 0) - GiB / 2;
  }
  let host = true, room = cpuRoom;
  const b = info.gpu?.memoryBudget;
  if (info.backend === 'webgpu' && !info.offload?.active && b?.known) {
    const gpuRoom = Number.isFinite(b.bytes) ? 0.9 * b.bytes - info.gpuBytes : Infinity;
    if (gpuRoom >= GiB) { host = false; room = Math.min(gpuRoom, cpuRoom); }
  }
  const cfg = { host: o.host ?? host, maxBytes: o.maxBytes ?? Math.max(0, Math.min(GiB, room)), ...(o.agingMs ? { agingMs: o.agingMs } : {}) };
  engine.raw.setSessions(cfg);
  info.sessionsConfig = { host: cfg.host, maxBytes: cfg.maxBytes };
}


/** The wasm backend's session store (engine.js makeEngine): host-memory copies of a conversation's per-position state. */
export function wasmSessionStore({ rt, m, cfg, ctxLen, ple, ring, slotAddr, qsa: Q }) {
  // Sessions (finishEngine): the per-position state of [0, n) - K / V rows ([layer][kv head][pos][head_dim] bf16), QSA
  // raw / pooled keys, the PLE token history, the MTP residual ring - plus the live recurrent state and checkpoint slots,
  // copied to host memory and back. Regions: { addr, rowB, count, from(f): rows shared with the live conversation }.
  const P0 = m.plan, all = () => 0;
  function sessionRegions(n, slots) {
    const R = [], hd2 = cfg.headDim * 2, slabs = P0.kvBytes / (ctxLen * hd2);
    for (const base of [P0.kc, P0.vc]) for (let h = 0; h < slabs; h++) if (n) R.push({ addr: base + h * ctxLen * hd2, rowB: hd2, count: n, from: (f) => f });
    if (Q) for (const L of [...P0.layers, ...(P0.mtp ? [P0.mtp.L] : [])]) if (!L.type && L.ixK) {
      if (n) R.push({ addr: L.ixK, rowB: Q.D * 2, count: n, from: (f) => f });
      if (n) R.push({ addr: L.ixP, rowB: Q.D * 4, count: Math.ceil(n / Q.R), from: (f) => Math.floor(f / Q.R) });
    }
    if (m.stateBytes) {
      R.push({ addr: P0.stateBase, rowB: m.stateBytes, count: 1, from: all });
      for (const k of slots) R.push({ addr: slotAddr(k), rowB: m.stateBytes, count: 1, from: all });
    }
    return R;
  }
  return {
    bytes: (n, nSlots = 0) => sessionRegions(n, Array(nSlots).fill(0)).reduce((a, r) => a + r.rowB * r.count, 0),
    async save(n, slots = []) {
      const R = sessionRegions(n, slots), bytes = R.reduce((a, r) => a + r.rowB * r.count, 0), data = new Uint8Array(bytes), mem = new Uint8Array(rt.memory.buffer);
      let o = 0;
      for (const r of R) { data.set(mem.subarray(r.addr, r.addr + r.rowB * r.count), o); o += r.rowB * r.count; }
      return { n, bytes, host: true, nSlots: slots.length, data, ple: ple ? ple.history(n) : null, ring: ring() ? new Map(ring()) : null };
    },
    async load(store, from = 0, slots = []) {
      const R = sessionRegions(store.n, slots), mem = new Uint8Array(rt.memory.buffer);
      let o = 0;
      for (const r of R) {
        const f = Math.min(r.count, r.from(from));
        mem.set(store.data.subarray(o + r.rowB * f, o + r.rowB * r.count), r.addr + r.rowB * f);
        o += r.rowB * r.count;
      }
      if (store.ple) ple.setHistory(store.ple, from);
      if (store.ring) { const r = ring(); r.clear(); for (const [k, v] of store.ring) r.set(k, v); }
    },
    free(store) { store.data = null; },
  };
}

/** The WebGPU backend's session store (webgpu.js): copies in a GPU buffer, or in host memory (host: true). */
export function gpuSessionStore({ device, queue, mapAsync, drop, KC, VC, nAttn, nKvHeads, HD, ctx, QX, PLT, MTPB, SS, layers, STATE, CKB,
  stateBytes, layerWords, PLE, pleSt, pleWords, pleCk, pleReader, resetArgmax }) {
  const B = GPUBufferUsage, alignUp = (n, a) => Math.ceil(n / a) * a;
  // Sessions (engine.js): everything a conversation leaves per position - K / V rows of [0, n), the QSA raw / pooled
  // keys, the PLE token history, the MTP residual ring - plus the live recurrent state at n and checkpoint slots,
  // copied into a store (a GPU buffer, or host memory: under expert offload / tight VRAM) and back. A region is
  // { buf, off, rowB, count, from(n) }: `from` rows are shared with the live conversation and not copied back.
  function sessionRegions(n, slots) {
    const R = [], all = () => 0;
    const rows = (b, slabs, stride, rowB, count, skip = (f) => f) => { if (count) for (let h = 0; h < slabs; h++) R.push({ buf: b, off: h * stride, rowB, count, from: skip }); };
    for (let l = 0; l < nAttn; l++) for (const b of [KC[l], VC[l]]) rows(b, nKvHeads, ctx * HD * 2, HD * 2, n);
    if (QX) {
      const { IK, IP, D, R: r } = QX.keys;
      for (const b of IK) rows(b, 1, 0, D * 2, n);
      for (const b of IP) rows(b, 1, 0, D * 2, Math.ceil(n / r), (f) => Math.floor(f / r));
    }
    if (PLT?.HIST) rows(PLT.HIST, 1, 0, 4, n);
    if (MTPB) R.push({ buf: MTPB.RING, off: 0, rowB: MTPB.RING.size, count: 1, from: all });
    const st = (b, off, words) => R.push({ buf: b, off, rowB: words * 4, count: 1, from: all });
    if (SS) {
      const live = (n & 1) * stateBytes;
      for (const L of layers) if (L.type === 1) st(STATE, live + L.st.conv * 4, layerWords);
      if (PLE) st(STATE, live + pleSt * 4, pleWords);
      for (const k of slots) {
        for (const L of layers) if (L.type === 1) st(CKB, (L.ck + k * layerWords) * 4, layerWords);
        if (PLE) st(CKB, (pleCk + k * pleWords) * 4, pleWords);
      }
    }
    return R;
  }
  return {
    bytes: (n, nSlots = 0) => sessionRegions(n, Array(nSlots).fill(0)).reduce((a, r) => a + r.rowB * r.count, 0),
    async save(n, slots = [], { host = false } = {}) {
      await drop();
      const R = sessionRegions(n, slots), bytes = R.reduce((a, r) => a + r.rowB * r.count, 0);
      const store = { n, bytes, host, nSlots: slots.length, ple: pleReader ? pleReader.history(n) : null };
      if (!bytes) return store;
      const dst = device.createBuffer({ size: alignUp(bytes, 4), usage: host ? B.MAP_READ | B.COPY_DST : B.COPY_SRC | B.COPY_DST, label: 'session' });
      const enc = device.createCommandEncoder();
      let o = 0;
      for (const r of R) { enc.copyBufferToBuffer(r.buf, r.off, dst, o, r.rowB * r.count); o += r.rowB * r.count; }
      queue.submit([enc.finish()]);
      if (host) {
        await mapAsync(dst, GPUMapMode.READ);
        store.data = dst.getMappedRange(0, alignUp(bytes, 4)).slice(0);
        dst.destroy();
      } else store.buf = dst;
      return store;
    },
    async load(store, from = 0, slots = []) {
      await drop();
      const R = sessionRegions(store.n, slots);
      const enc = store.buf ? device.createCommandEncoder() : null;
      let o = 0;
      for (const r of R) {
        const f = Math.min(r.count, r.from(from)), size = r.rowB * (r.count - f), so = o + r.rowB * f;
        if (size) { if (enc) enc.copyBufferToBuffer(store.buf, so, r.buf, r.off + r.rowB * f, size); else queue.writeBuffer(r.buf, r.off + r.rowB * f, store.data, so, size); }
        o += r.rowB * r.count;
      }
      if (enc) queue.submit([enc.finish()]);
      if (store.ple) pleReader.setHistory(store.ple, from);
      resetArgmax();
    },
    free(store) { store.buf?.destroy(); store.buf = null; store.data = null; },
  };
}
