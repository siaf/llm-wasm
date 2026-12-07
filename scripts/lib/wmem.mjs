// Derives the weight-memory kernel module (dist/wmem[-simd|-scalar][-st].wasm) from a preprocessed llm.wat:
// the matrix kernels of the kernel table and the repack_* functions, with every access to weight bytes (q / s
// arrays) moved to their own imported memory. llm.wasm itself is unchanged; for models whose weights exceed one
// wasm32 memory the runtime instantiates this module once per extra weight memory and splices its kernel table
// into llm's (see src/js/runtime.js addWeightMemories).
//
//   memory 0 "env" "wmem"  weights (one extra memory per instance)
//   memory 1 "env" "mem"   activations, scratch, KV cache, records (the LLM module's memory)
//
// Weights first: accesses to a non-zero memory index cost a little more in V8 (its base is not kept in a
// register as reliably), and the 4-token prefill kernels issue fewer weight than activation loads but are
// more sensitive to it (Chromium 159, 1 thread: prefill 70-72 GMAC/s weights-first vs 64-67 activations-first,
// 74 with everything in one memory; decode in cache -11% either way, hidden once decode is DRAM-bound).
//
// Which memory an access targets is derived, not annotated: a taint analysis over the kernels' locals starts
// from the parameter roles (kernel (q, s) -> weights, (xq, xs, y) -> activations; repack src -> activations,
// (q, s) -> weights), follows local.set / local.tee and call arguments (helpers such as $or8), and every load /
// store / memory.fill address must resolve to exactly one of the two (else the build fails). Values loaded from
// memory carry no pointer taint.
const W = 1, A = 2;
const WEIGHTS_FIRST = true;

// ---------------------------------------------------------------- s-expressions with source positions
function parse(text) {
  const root = { kids: [], start: 0 };
  const stack = [root];
  const n = text.length;
  for (let i = 0; i < n;) {
    const c = text[i];
    if (c === ';' && text[i + 1] === ';') { while (i < n && text[i] !== '\n') i++; continue; }
    if (c === '(' && text[i + 1] === ';') { let d = 0; do { if (text.startsWith('(;', i)) { d++; i += 2; } else if (text.startsWith(';)', i)) { d--; i += 2; } else i++; } while (d > 0 && i < n); continue; }
    if (c === '(') { const node = { kids: [], start: i }; stack.at(-1).kids.push(node); stack.push(node); i++; continue; }
    if (c === ')') { const node = stack.pop(); node.end = i + 1; i++; continue; }
    if (/\s/.test(c)) { i++; continue; }
    if (c === '"') { let j = i + 1; while (text[j] !== '"') j += text[j] === '\\' ? 2 : 1; stack.at(-1).kids.push({ atom: text.slice(i, j + 1), start: i, end: j + 1 }); i = j + 1; continue; }
    let j = i;
    while (j < n && !/[\s()]/.test(text[j]) && !(text[j] === ';' && text[j + 1] === ';')) j++;
    stack.at(-1).kids.push({ atom: text.slice(i, j), start: i, end: j });
    i = j;
  }
  if (stack.length !== 1) throw new Error('wmem: unbalanced parentheses');
  return root;
}
const head = (node) => node.kids?.[0]?.atom;
const lists = (node) => node.kids.filter((k) => k.kids);
function walk(node, fn) { fn(node); for (const k of node.kids ?? []) if (k.kids) walk(k, fn); }

const isMemOp = (op) => /^(i32|i64|f32|f64|v128)\.(load|store)/.test(op) || op === 'memory.fill';
const isLoad = (op) => /^(i32|i64|f32|f64|v128)\.load/.test(op);

/**
 * @param {string} text  preprocessed llm.wat of one variant (scripts/build.mjs)
 * @param {{weightsFirst?: boolean}} [o]  weightsFirst: the weights are memory 0 and the activations memory 1
 *   (imports in that order); false: activations 0, weights 1
 * @returns {{wat: string, weightAccesses: number, activationAccesses: number}} the weight-memory kernel module
 */
export function weightKernelModule(text, { weightsFirst = WEIGHTS_FIRST } = {}) {
  const mod = lists(parse(text))[0];
  if (head(mod) !== 'module') throw new Error('wmem: no module');
  const fields = lists(mod);
  const funcs = new Map(), types = [];
  let table, elem;
  for (const f of fields) {
    const h = head(f);
    if (h === 'func' && f.kids[1]?.atom?.startsWith('$')) funcs.set(f.kids[1].atom, f);
    else if (h === 'type') types.push(f);
    else if (h === 'table') table = f;
    else if (h === 'elem') elem = f;
  }
  if (!table || !elem) throw new Error('wmem: kernel table not found');
  // roots: the table's kernels (role by type: $mv / $mmk) and the repack exports
  const roles = new Map(); // func -> [param taints]
  const kernelRoles = [W, W, A, A, A];
  for (const a of elem.kids) if (a.atom?.startsWith('$')) roles.set(a.atom, kernelRoles);
  for (const [name] of funcs) if (/^\$repack_/.test(name)) roles.set(name, [A, 0, 0, W, W]);
  // transitive callees
  const keep = new Set(roles.keys()), queue = [...keep];
  while (queue.length) {
    const f = funcs.get(queue.pop());
    if (!f) continue;
    walk(f, (n) => { if (head(n) === 'call' && !keep.has(n.kids[1].atom)) { keep.add(n.kids[1].atom); queue.push(n.kids[1].atom); } });
  }
  // per function: param names in order, taints of locals
  const info = new Map();
  for (const name of keep) {
    const f = funcs.get(name);
    if (!f) throw new Error(`wmem: ${name} is called but not defined`);
    const params = [];
    for (const k of lists(f)) {
      if (head(k) !== 'param') continue;
      if (k.kids[1].atom.startsWith('$')) params.push(k.kids[1].atom);
      else params.push(...k.kids.slice(1).map(() => null));
    }
    const taint = new Map(params.filter(Boolean).map((p) => [p, 0]));
    (roles.get(name) ?? []).forEach((t, i) => { if (params[i]) taint.set(params[i], t); });
    info.set(name, { f, params, taint });
  }
  const exprTaint = (node, taint) => {
    if (!node.kids) return 0;
    const h = head(node);
    if (h === 'local.get') return taint.get(node.kids[1].atom) ?? 0;
    if (isLoad(h) || h === 'call') return 0; // loaded / returned values are data, not pointers
    let t = 0;
    for (const k of lists(node)) t |= exprTaint(k, taint);
    return t;
  };
  // fixed point over local.set / local.tee and call arguments
  for (let changed = true; changed;) {
    changed = false;
    for (const { f, taint } of info.values()) {
      walk(f, (n) => {
        const h = head(n);
        if (h === 'local.set' || h === 'local.tee') {
          const x = n.kids[1].atom, t = (taint.get(x) ?? 0) | exprTaint(lists(n)[0], taint);
          if (t !== (taint.get(x) ?? 0)) { taint.set(x, t); changed = true; }
        } else if (h === 'call') {
          const callee = info.get(n.kids[1].atom);
          lists(n).forEach((arg, i) => {
            const p = callee.params[i], t = exprTaint(arg, taint);
            if (p && t && ((callee.taint.get(p) ?? 0) | t) !== callee.taint.get(p)) { callee.taint.set(p, (callee.taint.get(p) ?? 0) | t); changed = true; }
          });
        }
      });
    }
  }
  // rewrite: insert memory index 1 after the opcode of every weight access; drop exports except repack_*
  const edits = []; // [pos, deleteLen, insert]
  let nW = 0, nA = 0;
  for (const [name, { f, taint }] of info) {
    walk(f, (n) => {
      const h = head(n);
      if (!h || !isMemOp(h)) return;
      const addr = lists(n)[0], t = exprTaint(addr, taint);
      if (t !== W && t !== A) throw new Error(`wmem: ${name}: cannot tell the memory of ${h} at ${text.slice(n.start, n.start + 120)} (taint ${t})`);
      if (t === (weightsFirst ? A : W)) edits.push([n.kids[0].end, 0, ' 1']);
      if (t === W) nW++; else nA++;
    });
    for (const k of lists(f)) if (head(k) === 'export' && !/^\$repack_/.test(name)) edits.push([k.start, k.end - k.start, '']);
  }
  const body = (node) => {
    let s = text.slice(node.start, node.end);
    for (const [pos, del, ins] of edits.filter(([p]) => p >= node.start && p < node.end).sort((a, b) => b[0] - a[0])) {
      s = s.slice(0, pos - node.start) + ins + s.slice(pos - node.start + del);
    }
    return s;
  };
  const shared = /\(memory 1 65536 shared\)/.test(text) ? ' shared' : '';
  const memImport = `  (import "env" "mem" (memory 1 65536${shared}))`, wmemImport = `  (import "env" "wmem" (memory 1 65536${shared}))`;
  const out = [
    `;; generated by scripts/lib/wmem.mjs from llm.wat: kernels with their weights in memory ${weightsFirst ? 0 : 1} (${nW} weight / ${nA} activation accesses)`,
    '(module',
    ...(weightsFirst ? [wmemImport, memImport] : [memImport, wmemImport]),
    ...types.map((t) => '  ' + body(t)),
    ...[...keep].filter((k) => funcs.has(k)).map((k) => '  ' + body(funcs.get(k))),
    '  ' + body(table).replace(/^\(table\s+(\$\S+\s+)?(\(export "[^"]*"\)\s*)?/, '(table (export "kt") '),
    '  ' + body(elem),
    ')',
  ];
  return { wat: out.join('\n'), weightAccesses: nW, activationAccesses: nA };
}
