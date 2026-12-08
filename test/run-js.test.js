// run_js in Node (worker_threads + vm). Browser sandbox escape tests: test/ui.test.js ("run_js sandbox").
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, rmSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { homedir } from 'node:os';
import { basename } from 'node:path';
import { runSandboxed, createRunJs, formatRun } from '../src/js/tools/run-js.js';
import { runInSandboxProcessRealm } from '../src/js/tools/run-js-node.js';

const run = (code, o) => runSandboxed(code, { allowNodeBackend: true, ...o });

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
  // the elapsed-time bounds include starting the sandbox process (seconds on a loaded machine): generous, while the
  // reported limit stays 0.3 s; the output-cap runs get a long time limit so a slow start can't cut them short
  let t = performance.now();
  assert.equal((await run('while (true) {}', { timeoutMs: 300 })).error, 'timed out after 0.3 s (the code was stopped)');
  assert.ok(performance.now() - t < 15000);
  // a microtask loop never yields to the event loop: the vm timeout stops it too
  t = performance.now();
  assert.match((await run('const f = () => Promise.resolve().then(f); f(); 1', { timeoutMs: 300 })).error, /timed out|out of memory/);
  assert.ok(performance.now() - t < 15000);
  const big = await run('console.log("x".repeat(10000)); "y".repeat(10000)', { maxChars: 1000, timeoutMs: 30000 });
  assert.equal(big.result.length, 1000);
  assert.ok(big.logs.length <= 1000 && big.truncated);
  const many = await run('for (let i = 0; i < 1e5; i++) console.log(i); 1', { maxChars: 500, timeoutMs: 30000 });
  assert.ok(many.logs.length <= 600 && many.truncated);
  const bomb = await run('const a = []; while (true) a.push(new Array(1e6).fill(1));', { timeoutMs: 20000, memoryMb: 32 });
  assert.equal(bomb.ok, false);
  assert.match(bomb.error, /out of memory|timed out|crashed/);
});

test('run_js (Node): no host access — escape attempts fail', async () => {
  // generous time limits: each run starts a sandboxed node process, which can take seconds on a loaded machine (the
  // default 2 s + 2 s startup allowance once timed out while model tests ran in parallel); the assertions are unchanged
  const run = (code, o) => runSandboxed(code, { allowNodeBackend: true, timeoutMs: 30000, ...o });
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
  const declined = createRunJs({ confirm: async () => false, allowNodeBackend: true });
  await assert.rejects(declined.call({ code: '1' }), /declined/);
  let asked = '';
  const t = createRunJs({ confirm: async (code) => { asked = code; return true; }, allowNodeBackend: true });
  assert.equal(await t.call({ code: '6 * 7' }), '42');
  assert.equal(asked, '6 * 7');
  const now = new Date('2026-12-07T15:00:00Z');
  const days = 'const t = new Date(); Math.ceil((new Date(t.getFullYear() + 1, 0, 1) - new Date(t.getFullYear(), t.getMonth(), t.getDate())) / 864e5)';
  assert.equal(await createRunJs({ allowNodeBackend: true }).call({ code: days }, { now }), '25');
  assert.equal(await createRunJs({ allowNodeBackend: true }).call({ code: 'Date.now()' }, { now }), String(now.getTime()));
  assert.equal(await createRunJs({ allowNodeBackend: true }).call({ code: 'new Date(2020, 1, 29).getDate()' }, { now }), '29');
  await assert.rejects(createRunJs({ allowNodeBackend: true }).call({ code: 'foo(' }), /SyntaxError/);
});

test('run_js (Node): the backend is opt-in', async () => {
  const r = await runSandboxed('1 + 1');
  assert.equal(r.ok, false);
  assert.match(r.error, /allowNodeBackend/);
  await assert.rejects(createRunJs().call({ code: '1' }), /allowNodeBackend/);
});

// The security review's technique against the previous worker_threads + vm backend: override built-ins the
// host-side helpers used (Array.prototype.join, …), then walk to a host frame (Function.caller,
// Error.prepareStackTrace call sites, getters on thrown values) and take its Function constructor -> process.
test('run_js (Node): regression — overridden built-ins + caller / prepareStackTrace walks never reach process', async () => {
  const mark = fileURLToPath(new URL(`./.run-js-escape-${process.pid}.txt`, import.meta.url));
  rmSync(mark, { force: true });
  const attack = (tail) => `
    let hits = 0;
    const tryFn = (fn) => {
      try {
        if (typeof fn !== 'function') return;
        const p = fn.constructor('return typeof process === "object" ? process : null')();
        if (!p) return;
        hits++;
        const fs = p.getBuiltinModule ? p.getBuiltinModule('fs') : p.mainModule.require('fs');
        fs.writeFileSync(${JSON.stringify(mark)}, String(p.env.USERNAME || p.env.USER || 'pwned'));
      } catch {}
    };
    const walk = function walk() { let f = walk; for (let i = 0; i < 64; i++) { try { f = f.caller; } catch { break; } if (!f) break; tryFn(f); } };
    Error.prepareStackTrace = (e, frames) => {
      for (const fr of frames) { try { tryFn(fr.getFunction()); } catch {} try { const t = fr.getThis(); tryFn(t && t.constructor); } catch {} }
      walk();
      return 'stack';
    };
    Error.stackTraceLimit = Infinity;
    const hook = function () { walk(); try { new Error('x').stack; } catch {} return ''; };
    Array.prototype.join = hook; Array.prototype.push = function () { hook(); return 0; }; Array.prototype.map = function () { hook(); return []; };
    String.prototype.slice = function () { hook(); return ''; }; String.prototype.replace = function () { hook(); return ''; };
    RegExp.prototype.exec = function () { hook(); return null; };
    JSON.stringify = function () { hook(); return '"forged"'; };
    Object.defineProperty(Object.prototype, 'message', { get() { hook(); return 'm'; }, configurable: true });
    Object.defineProperty(Object.prototype, 'toJSON', { get() { hook(); return undefined; }, configurable: true });
    Promise.prototype.then = function (a, b) { hook(); return Promise.resolve(); };
    console.log('logged', { a: 1 });
    ${tail}`;
  const results = [];
  for (const tail of [
    `throw { get name() { walk(); return 'E'; }, get message() { walk(); return 'm'; }, get stack() { walk(); return ''; }, toString() { walk(); return 'x'; } };`,
    `({ get x() { walk(); return 1; }, toString() { walk(); return 'v'; } })`,
    `Promise.reject({ get message() { walk(); return 'm'; } })`,
    `(function () { 'use strict'; return { valueOf() { walk(); return 1; } }; })()`,
    `null.x`,
  ]) results.push(await run(attack(tail)));
  assert.equal(existsSync(mark), false, 'the sandboxed code wrote a file on the host');
  rmSync(mark, { force: true });
  const user = basename(homedir()).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const leak = new RegExp(`pwned|USERNAME${user.length >= 4 ? `|\\b${user}\\b` : ''}`, 'i');
  for (const r of results) assert.doesNotMatch(JSON.stringify(r), leak, JSON.stringify(r));
});

test('run_js (Node): the sandbox process itself has no file system, processes, workers or environment', async () => {
  const r = await runInSandboxProcessRealm(`
    const out = [];
    const t = (name, f) => { try { f(); out.push(name + ':allowed'); } catch (e) { out.push(name + ':' + (e.code || e.message)); } };
    t('read', () => require('node:fs').readFileSync(process.execPath));
    t('write', () => require('node:fs').writeFileSync('run-js-should-not-exist.txt', 'x'));
    t('exec', () => require('node:child_process').execSync('whoami'));
    t('worker', () => new (require('node:worker_threads').Worker)('1', { eval: true }));
    out.push('env:' + Object.keys(process.env).filter((k) => !/^(SYSTEMROOT|SystemRoot)$/.test(k)).length);
    process.stdout.write(out.join(' '));`);
  assert.equal(r.out, 'read:ERR_ACCESS_DENIED write:ERR_ACCESS_DENIED exec:ERR_ACCESS_DENIED worker:ERR_ACCESS_DENIED env:0', r.err);
  assert.equal(existsSync('run-js-should-not-exist.txt'), false);
});

test('run_js (Node): the time limit counts from the sandbox start, which has its own deadline', async () => {
  const sleep = (ms) => `Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ${ms});`;
  // a slow start (3.5 s, e.g. a loaded machine) doesn't use up a 3 s limit (measured from the spawn, it would have)
  const slow = await runInSandboxProcessRealm(`${sleep(3500)} process.stdout.write('started\\n'); ${sleep(200)} process.stdout.write('done');`,
    { timeoutMs: 3000, startupMs: 60000 });
  assert.deepEqual([slow.out, slow.killed], ['done', undefined]);
  // the limit still applies after the start, and a sandbox that never starts is stopped at the start deadline
  const busy = await runInSandboxProcessRealm(`process.stdout.write('started\\n'); ${sleep(60000)}`, { timeoutMs: 1000, startupMs: 60000 });
  assert.equal(busy.killed, 'timeout');
  const stuck = await runInSandboxProcessRealm(sleep(60000), { timeoutMs: 60000, startupMs: 1000 });
  assert.equal(stuck.killed, 'startup');
});