// run_js in Node (worker_threads + vm). Browser sandbox escape tests: test/ui.test.js ("run_js sandbox").
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { runSandboxed, createRunJs, formatRun } from '../src/js/tools/run-js.js';

const run = (code, o) => runSandboxed(code, o);

test('run_js (Node): last expression, return / await, logs, readable errors', async () => {
  assert.deepEqual(await run('1 + 2'), { ok: true, result: '3', error: '', logs: '', truncated: false });
  assert.equal((await run('const a = [5, 3, 9]; a.sort((x, y) => x - y)')).result, '[3,5,9]');
  assert.equal((await run('let s = 0; for (let i = 1; i <= 100; i++) s += i; return s;')).result, '5050');
  assert.equal((await run('const x = await Promise.resolve(41); x + 1')).result, '42');
  assert.equal((await run('Promise.resolve("p")')).result, 'p');
  assert.equal((await run('({ a: 1, b: [2n] })')).result, '{"a":1,"b":["2n"]}');
  assert.equal((await run('undefined')).result, 'undefined');
  const r = await run('console.log("hi", {x: 1}); console.warn("careful"); 7');
  assert.deepEqual([r.result, r.logs], ['7', 'hi {"x":1}\nwarning: careful']);
  assert.match((await run('1 +')).error, /^SyntaxError: /);
  assert.equal((await run('const a = 1;\nconst b = 2;\nundefinedFn(a + b);')).error, 'ReferenceError: undefinedFn is not defined (line 3)');
  assert.equal((await run('throw new RangeError("bad")')).error, 'RangeError: bad (line 1)');
  assert.equal((await run('throw 42')).error, 'Uncaught 42');
  assert.equal((await run('await Promise.reject(new Error("async fail"))')).error.startsWith('Error: async fail'), true);
  assert.match((await run('new Promise(() => {})')).error, /never settled/);
  // the tool's text for the model
  assert.equal(formatRun({ ok: true, result: '3', logs: '' }), '3');
  assert.equal(formatRun({ ok: true, result: 'undefined', logs: 'a' }), 'console output:\na');
  assert.throws(() => formatRun({ ok: false, error: 'TypeError: x', logs: 'before' }), /TypeError: x\nconsole output:\nbefore/);
});

test('run_js (Node): limits — timeout, output cap, memory cap', async () => {
  let t = performance.now();
  assert.equal((await run('while (true) {}', { timeoutMs: 300 })).error, 'timed out after 0.3 s (the code was stopped)');
  assert.ok(performance.now() - t < 3000);
  // a microtask loop never yields to the event loop: the vm timeout stops it too
  t = performance.now();
  assert.match((await run('const f = () => Promise.resolve().then(f); f(); 1', { timeoutMs: 300 })).error, /timed out|out of memory/);
  assert.ok(performance.now() - t < 3000);
  const big = await run('console.log("x".repeat(10000)); "y".repeat(10000)', { maxChars: 1000 });
  assert.equal(big.result.length, 1000);
  assert.ok(big.logs.length <= 1000 && big.truncated);
  const many = await run('for (let i = 0; i < 1e5; i++) console.log(i); 1', { maxChars: 500 });
  assert.ok(many.logs.length <= 600 && many.truncated);
  const bomb = await run('const a = []; while (true) a.push(new Array(1e6).fill(1));', { timeoutMs: 20000, memoryMb: 32 });
  assert.equal(bomb.ok, false);
  assert.match(bomb.error, /out of memory|timed out|crashed/);
});

test('run_js (Node): no host access — escape attempts fail', async () => {
  const no = async (code, re = /./) => {
    const r = await run(code);
    assert.ok(!r.ok || /^(undefined|false|"undefined"|1)$/.test(r.result), `${code} -> ${JSON.stringify(r)}`);
    if (!r.ok) assert.match(r.error, re, code);
  };
  for (const g of ['process', 'require', 'module', 'Buffer', 'fetch', 'setTimeout', 'setInterval', 'queueMicrotask', 'XMLHttpRequest', 'WebSocket', 'globalThis.process', 'SharedArrayBuffer && Atomics.wait']) {
    assert.ok(['undefined', 'false'].includes((await run(`typeof ${g.split(' ')[0]} === 'undefined' ? 'undefined' : String(typeof ${g.split(' ')[0]})`)).result) || g.includes('SharedArrayBuffer'), g);
  }
  assert.equal((await run('typeof process')).result, 'undefined');
  assert.equal((await run('typeof require')).result, 'undefined');
  await no('this.constructor.constructor("return process")()');
  await no('Function("return process")()');
  await no('(() => {}).constructor("return process")()');
  await no('globalThis.constructor.constructor("return typeof process")()');
  // dynamic import: no module loader; its rejection must not carry a host object
  await no('import("node:fs")');
  await no('import("node:fs").catch((e) => typeof e.constructor.constructor("return process")())');
  await no('try { null.x } catch (e) { typeof e.constructor.constructor("return process")() }');
  // a hostile then() / getters on the result run inside the sandbox and see no host functions
  await no('({ then(res) { res(typeof res.constructor.constructor("return process")()) } })');
  await no('Object.defineProperty(Object.prototype, "state", { set() {} }); ({ toJSON() { try { return typeof this.constructor.constructor("return process")(); } catch { return "undefined"; } } })');
  await no('Object.defineProperty(Object.prototype, "then", { get() { return (res) => res(typeof res.constructor.constructor("return process")()) } }); 1');
  // WebAssembly code generation is off
  await no('WebAssembly.compile(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]))');
  // prototype pollution stays inside the sandbox
  await run('Object.prototype.polluted = 1; Array.prototype.map = null; JSON.stringify = () => "x"; 1');
  assert.equal({}.polluted, undefined);
  assert.equal(typeof [].map, 'function');
  assert.equal(JSON.stringify({ a: 1 }), '{"a":1}');
  // each run is a fresh context
  await run('globalThis.leak = 1');
  assert.equal((await run('typeof leak')).result, 'undefined');
});

test('run_js tool: confirmation, pinned clock, errors as text for the model', async () => {
  const declined = createRunJs({ confirm: async () => false });
  await assert.rejects(declined.call({ code: '1' }), /declined/);
  let asked = '';
  const t = createRunJs({ confirm: async (code) => { asked = code; return true; } });
  assert.equal(await t.call({ code: '6 * 7' }), '42');
  assert.equal(asked, '6 * 7');
  const now = new Date('2026-12-07T15:00:00Z');
  const days = 'const t = new Date(); Math.ceil((new Date(t.getFullYear() + 1, 0, 1) - new Date(t.getFullYear(), t.getMonth(), t.getDate())) / 864e5)';
  assert.equal(await createRunJs().call({ code: days }, { now }), '25');
  assert.equal(await createRunJs().call({ code: 'Date.now()' }, { now }), String(now.getTime()));
  assert.equal(await createRunJs().call({ code: 'new Date(2020, 1, 29).getDate()' }, { now }), '29');
  await assert.rejects(createRunJs().call({ code: 'foo(' }), /SyntaxError/);
});
