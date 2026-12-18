// Shared helpers for the M3 harnesses (scripts/compare.mjs, scripts/lifecycle.mjs).
import { spawn, execFileSync } from 'node:child_process';
import { createServer } from 'node:net';
import { readFileSync, statSync, existsSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { join, dirname, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import os from 'node:os';

export const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const MiB = 2 ** 20;

export function parseArgs(argv = process.argv.slice(2)) {
  const o = {};
  for (let i = 0; i < argv.length; i++) {
    if (!argv[i].startsWith('--')) continue;
    const k = argv[i].slice(2);
    if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) o[k] = argv[++i];
    else o[k] = true;
  }
  return o;
}
export const list = (s, def) => (s == null || s === true ? def : String(s).split(',').map((x) => x.trim()).filter(Boolean));

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export function stats(xs) {
  const a = xs.filter((x) => typeof x === 'number' && Number.isFinite(x)).sort((x, y) => x - y);
  if (!a.length) return null;
  const mid = a.length >> 1;
  return { median: a.length % 2 ? a[mid] : (a[mid - 1] + a[mid]) / 2, min: a[0], max: a[a.length - 1], n: a.length };
}
export const resolveModel = (m) => resolve(root, m);
/** All files of a model: the parts of a split GGUF (`name-00001-of-0000N.gguf`, any part given), else [path]. */
export function modelParts(path) {
  const m = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i.exec(path);
  if (!m) return [path];
  return Array.from({ length: +m[3] }, (_, i) => `${m[1]}-${String(i + 1).padStart(5, '0')}-of-${m[3]}.gguf`);
}
export const modelUrl = (abs) => '/' + relative(root, abs).replaceAll('\\', '/');

/** Start scripts/serve.mjs (COOP/COEP) on a free port. */
export async function startServer() {
  const port = await new Promise((r) => { const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => r(p)); }); });
  const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((res, rej) => {
    server.stdout.on('data', (d) => { if (String(d).includes('http://')) res(); });
    server.on('exit', (c) => rej(new Error(`server exited ${c}`)));
  });
  return { port, origin: `http://localhost:${port}`, close: () => server.kill() };
}

/** Chromium launch options shared by all browser engines (same flags for every engine). */
export const CHROMIUM_ARGS = ['--js-flags=--expose-gc', '--enable-precise-memory-info'];
/** Linux: Chrome leaves Vulkan off, and WebGPU with it on most GPUs (reported for a Radeon 8060S), unless started with these. */
export const WEBGPU_ARGS = process.platform === 'linux' ? ['--ignore-gpu-blocklist', '--enable-unsafe-webgpu', '--enable-features=Vulkan'] : [];

export function fileInfo(path) {
  const buf = readFileSync(path);
  return { name: relative(root, path).replaceAll('\\', '/'), bytes: buf.length, gzipBytes: gzipSync(buf, { level: 9 }).length };
}
export function sumFiles(files) {
  return { files, bytes: files.reduce((a, f) => a + f.bytes, 0), gzipBytes: files.reduce((a, f) => a + (f.gzipBytes ?? 0), 0) };
}

/** Static ES-module import graph from entry files (relative imports only, incl. new URL(..., import.meta.url) workers). */
export function jsGraph(entries) {
  const seen = new Set();
  const stack = entries.map((e) => resolve(e));
  while (stack.length) {
    const f = stack.pop();
    if (seen.has(f) || !existsSync(f)) continue;
    seen.add(f);
    const src = readFileSync(f, 'utf8');
    const re = /(?:import\s*(?:[^'"()]*?from\s*)?|import\s*\(\s*|new URL\(\s*)['"](\.{1,2}\/[^'"]+)['"]/g;
    for (const m of src.matchAll(re)) if (/\.m?js$/.test(m[1])) stack.push(resolve(dirname(f), m[1]));
  }
  return [...seen];
}

export function machineInfo() {
  const cpus = os.cpus();
  let cpuName = cpus[0]?.model?.trim();
  let osName = `${os.type()} ${os.release()}`;
  let ram = os.totalmem();
  if (process.platform === 'win32') {
    try {
      osName = execFileSync('powershell.exe', ['-NoProfile', '-Command', '(Get-CimInstance Win32_OperatingSystem | ForEach-Object { $_.Caption + " " + $_.Version + " build " + $_.BuildNumber })'], { encoding: 'utf8' }).trim();
    } catch { /* keep os.release */ }
  }
  let power = null;
  if (process.platform === 'win32') {
    try { power = execFileSync('powershell.exe', ['-NoProfile', '-Command', '(Get-CimInstance -Namespace root/cimv2 Win32_Battery | Select-Object -First 1 -ExpandProperty BatteryStatus)'], { encoding: 'utf8' }).trim(); } catch { /* */ }
  }
  return {
    cpu: cpuName, logicalCpus: cpus.length, ramBytes: ram, os: osName, node: process.version,
    // Win32_Battery BatteryStatus 2 = on AC ("unknown"/charging), 1 = discharging
    batteryStatus: power || null, date: new Date().toISOString(),
  };
}

export function fmt(x, digits = 0) {
  if (x == null || Number.isNaN(x)) return '–';
  return Number(x).toFixed(digits);
}
/** "median (min–max)" */
export function fmtStat(s, digits = 0, scale = 1) {
  if (!s) return '–';
  const f = (v) => (v / scale).toFixed(digits);
  return s.n > 1 && f(s.min) !== f(s.max) ? `${f(s.median)} (${f(s.min)}–${f(s.max)})` : f(s.median);
}
export const today = () => new Date().toISOString().slice(0, 10);
export { statSync };

const cpuTimes = () => os.cpus().reduce((a, c) => { const t = c.times; a.busy += t.user + t.nice + t.sys + t.irq; a.total += t.user + t.nice + t.sys + t.irq + t.idle; return a; }, { busy: 0, total: 0 });
/** System-wide CPU busy fraction over `ms`. */
export async function cpuBusy(ms = 1000) {
  const a = cpuTimes();
  await sleep(ms);
  const b = cpuTimes();
  return (b.busy - a.busy) / Math.max(1, b.total - a.total);
}
/**
 * Wait until the machine is quiet (other apps, e.g. a chat tab, can use the CPU): busy < threshold
 * over a 1.5 s window, up to maxWaitMs. Returns {busy, waitedMs, quiet}.
 */
export async function waitForIdle({ threshold = 0.1, maxWaitMs = 90000, windowMs = 1500 } = {}) {
  const t0 = Date.now();
  let busy = 1;
  while (Date.now() - t0 < maxWaitMs) {
    busy = await cpuBusy(windowMs);
    if (busy < threshold) return { busy, waitedMs: Date.now() - t0, quiet: true };
  }
  return { busy, waitedMs: Date.now() - t0, quiet: false };
}
