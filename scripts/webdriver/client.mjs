// A small W3C WebDriver client (classic HTTP protocol) for the browser agent (scripts/webdriver-agent.mjs).
// Works with any endpoint: chromedriver, safaridriver, or a browser's own remote end given by URL.
//
// Node, not the page: web pages can't be WebDriver clients (some remote ends refuse any request with an Origin
// header; WebDriver clients send none). Requests go to 127.0.0.1 with a plain Host header. Every command is logged
// (name, time, error) so a run can report which commands the agent needed and which failed.
import { request } from 'node:http';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';

export const ELEMENT = 'element-6066-11e4-a52e-4f735466cecf';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const freePort = () => new Promise((r) => { const s = createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });

export class WebDriverError extends Error {
  constructor(status, error, message, command) {
    super(`${command}: ${error}${message ? `: ${String(message).split('\n')[0]}` : ''}`);
    Object.assign(this, { status, error, command });
  }
}

/** Raw HTTP to a remote end: JSON in, `value` out (throws WebDriverError on a W3C error). */
function call(base, method, path, body, timeoutMs) {
  const u = new URL(base.replace(/\/$/, '') + path);
  const data = body === undefined ? null : Buffer.from(JSON.stringify(body));
  return new Promise((resolve, reject) => {
    const req = request({
      host: u.hostname, port: u.port, path: u.pathname, method,
      headers: { Host: `${u.hostname}:${u.port}`, Accept: 'application/json', ...(data ? { 'Content-Type': 'application/json; charset=utf-8', 'Content-Length': data.length } : {}) },
      timeout: timeoutMs,
    }, async (res) => {
      const chunks = [];
      for await (const c of res) chunks.push(c);
      const text = Buffer.concat(chunks).toString('utf8');
      let json = null;
      try { json = text ? JSON.parse(text) : {}; } catch { /* not JSON */ }
      const v = json?.value;
      if (res.statusCode >= 400 || (v && typeof v === 'object' && typeof v.error === 'string')) {
        reject(new WebDriverError(res.statusCode, v?.error ?? `HTTP ${res.statusCode}`, v?.message ?? text.slice(0, 300), `${method} ${path}`));
      } else resolve(v ?? null);
    });
    req.on('timeout', () => req.destroy(new Error(`${method} ${path}: no answer within ${timeoutMs / 1000} s`)));
    req.on('error', reject);
    req.end(data);
  });
}

/** The command's name for the log: session and element ids replaced. */
const commandName = (method, path) => `${method} ${path.replace(/^\/session\/[^/]+/, '/session/{id}').replace(/\/(element|shadow)\/[^/]+/g, '/$1/{id}')}`;

export class WebDriver {
  constructor(url, { timeoutMs = 60000 } = {}) {
    this.url = url.replace(/\/$/, '');
    this.timeoutMs = timeoutMs;
    this.sessionId = null;
    this.capabilities = null;
    this.log = []; // {command, ms, ok, error?}
    this.process = null;
  }

  async cmd(method, path, body) {
    const command = commandName(method, path);
    const t0 = performance.now();
    try {
      const v = await call(this.url, method, path, body, this.timeoutMs);
      this.log.push({ command, ms: performance.now() - t0, ok: true });
      return v;
    } catch (e) {
      this.log.push({ command, ms: performance.now() - t0, ok: false, error: e.error ?? e.message });
      throw e;
    }
  }
  s(path) { if (!this.sessionId) throw new Error('no WebDriver session'); return `/session/${this.sessionId}${path}`; }

  status() { return this.cmd('GET', '/status'); }
  async newSession(alwaysMatch = {}) {
    const v = await this.cmd('POST', '/session', { capabilities: { alwaysMatch } });
    this.sessionId = v.sessionId;
    this.capabilities = v.capabilities ?? {};
    return v;
  }
  async deleteSession() { if (this.sessionId) { await this.cmd('DELETE', this.s('')).catch(() => {}); this.sessionId = null; } }
  setTimeouts(t) { return this.cmd('POST', this.s('/timeouts'), t); }
  navigate(url) { return this.cmd('POST', this.s('/url'), { url }); }
  getUrl() { return this.cmd('GET', this.s('/url')); }
  title() { return this.cmd('GET', this.s('/title')); }
  back() { return this.cmd('POST', this.s('/back'), {}); }
  refresh() { return this.cmd('POST', this.s('/refresh'), {}); }
  executeSync(script, args = []) { return this.cmd('POST', this.s('/execute/sync'), { script, args }); }
  executeAsync(script, args = []) { return this.cmd('POST', this.s('/execute/async'), { script, args }); }
  findElement(using, value) { return this.cmd('POST', this.s('/element'), { using, value }); }
  findElements(using, value) { return this.cmd('POST', this.s('/elements'), { using, value }); }
  click(el) { return this.cmd('POST', this.s(`/element/${elId(el)}/click`), {}); }
  clear(el) { return this.cmd('POST', this.s(`/element/${elId(el)}/clear`), {}); }
  sendKeys(el, text) { return this.cmd('POST', this.s(`/element/${elId(el)}/value`), { text }); }
  text(el) { return this.cmd('GET', this.s(`/element/${elId(el)}/text`)); }
  property(el, name) { return this.cmd('GET', this.s(`/element/${elId(el)}/property/${encodeURIComponent(name)}`)); }
  computedRole(el) { return this.cmd('GET', this.s(`/element/${elId(el)}/computedrole`)); }
  computedLabel(el) { return this.cmd('GET', this.s(`/element/${elId(el)}/computedlabel`)); }
  screenshot() { return this.cmd('GET', this.s('/screenshot')); }

  /** Commands used and failed in this run: [{command, count, failed, errors: {error: n}, ms}] by count. */
  usage() {
    const m = new Map();
    for (const e of this.log) {
      const u = m.get(e.command) ?? { command: e.command, count: 0, failed: 0, errors: {}, ms: 0 };
      u.count++; u.ms += e.ms;
      if (!e.ok) { u.failed++; u.errors[e.error] = (u.errors[e.error] ?? 0) + 1; }
      m.set(e.command, u);
    }
    return [...m.values()].sort((a, b) => b.count - a.count);
  }

  async close() {
    await this.deleteSession();
    if (this.process) { this.process.kill(); this.process = null; }
  }

  /**
   * Start a driver (`chromedriver` or `safaridriver`, from PATH or `binary`) on a free port, or use a running remote
   * end at `url`. Waits until GET /status answers.
   */
  static async start({ driver = 'chromedriver', binary, url, timeoutMs } = {}) {
    if (url) {
      const wd = new WebDriver(url, { timeoutMs });
      await wd.status();
      return wd;
    }
    const port = await freePort();
    const exe = binary ?? driver;
    const args = driver === 'safaridriver' ? ['--port', String(port)] : [`--port=${port}`, '--allowed-ips=127.0.0.1'];
    const p = spawn(exe, args, { stdio: ['ignore', 'pipe', 'pipe'] });
    const out = [];
    p.stdout.on('data', (d) => out.push(String(d)));
    p.stderr.on('data', (d) => out.push(String(d)));
    let spawnError = null;
    p.on('error', (e) => { spawnError = e; });
    const wd = new WebDriver(`http://127.0.0.1:${port}`, { timeoutMs });
    wd.process = p;
    const t0 = Date.now();
    for (;;) {
      if (spawnError) throw new Error(spawnError.code === 'ENOENT' ? `${exe} not found` : String(spawnError));
      if (p.exitCode != null) throw new Error(`${driver} exited (${p.exitCode}): ${out.join('').slice(-500)}`);
      try { await call(wd.url, 'GET', '/status', undefined, 2000); break; } catch {
        if (Date.now() - t0 > 15000) { p.kill(); throw new Error(`${driver} did not answer on port ${port}: ${out.join('').slice(-500)}`); }
        await sleep(200);
      }
    }
    return wd;
  }
}

export const elId = (el) => (typeof el === 'string' ? el : el?.[ELEMENT] ?? el?.ELEMENT);

/** Capabilities for a fresh, isolated browser of each driver kind (chromedriver: a temporary profile). */
export function capabilitiesFor(driver, { headless = true, chromeBinary } = {}) {
  if (driver === 'chromedriver') {
    return {
      browserName: 'chrome',
      'goog:chromeOptions': { ...(chromeBinary ? { binary: chromeBinary } : {}), args: [...(headless ? ['--headless=new'] : []), '--window-size=1280,900', '--no-first-run', '--no-default-browser-check'] },
    };
  }
  if (driver === 'safaridriver') return { browserName: 'safari' };
  return {};
}
