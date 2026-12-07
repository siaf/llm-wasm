// Real end-to-end check of tool calling in the chat UI (not part of `npm test`: needs the model and
// a browser). Usage: node test/ui-tools-real.e2e.mjs [--headed] [--model Qwen3-0.6B-Q8_0.gguf | Qwen3.5-0.8B-Q8_0.gguf]
// Starts the static server and the MCP test server on free ports, loads the real model in
// headless Chromium, turns Tools on, adds the MCP server through the Tools panel (cross-origin:
// exercises CORS incl. the Mcp-Session-Id header), then asks a calculator, a current_time and an
// MCP (get_weather) question. Screenshots go to results/ui-tools-*.png. Exits non-zero on failure.
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { startMcpTestServer } from '../scripts/mcp-test-server.mjs';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i >= 0 ? process.argv[i + 1] : d; };
const MODEL = arg('model', 'Qwen3-0.6B-Q8_0.gguf');
const TAG = MODEL === 'Qwen3-0.6B-Q8_0.gguf' ? '' : '-' + MODEL.replace(/\.gguf$/i, ''); // screenshot name suffix for other models
mkdirSync(join(root, 'results'), { recursive: true });

const freePort = () => new Promise((resolve) => { const s = createServer().listen(0, () => { const p = s.address().port; s.close(() => resolve(p)); }); });
const port = await freePort();
const server = spawn(process.execPath, [join(root, 'scripts', 'serve.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((resolve, reject) => {
  server.stdout.on('data', (d) => { if (String(d).includes('dev server')) resolve(); });
  server.on('exit', (c) => reject(new Error(`server exited ${c}`)));
});
const mcp = await startMcpTestServer();
console.log(`page http://localhost:${port}/  MCP ${mcp.url}`);

const checks = [];
const check = (name, ok, detail = '') => { checks.push({ name, ok }); console.log(`${ok ? 'PASS' : 'FAIL'}: ${name}${detail ? ` — ${detail}` : ''}`); };

const browser = await chromium.launch({ headless: !process.argv.includes('--headed') });
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
  page.on('pageerror', (e) => console.error('[page error]', e.message));
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.log(`[${m.type()}]`, m.text()); });
  await page.addInitScript((model) => {
    localStorage.setItem('llmwasm.settings.v1', JSON.stringify({
      thinking: false, sampling: { normal: { temperature: 0 }, thinking: { temperature: 0 } }, maxTokens: 256, modelUrl: `/models/${model}`,
    }));
  }, MODEL);
  const t0 = Date.now();
  await page.goto(`http://localhost:${port}/`);
  await page.waitForSelector('body[data-ready="1"]');
  if (await page.evaluate(() => window.llmUI.backend.mock)) throw new Error('UI fell back to the mock engine');
  if (await page.isVisible('#load-btn')) await page.click('#load-btn');
  await page.waitForFunction(() => !document.querySelector('#empty').hidden || !document.querySelector('#load-error').hidden, null, { timeout: 10 * 60e3 });
  if (await page.isVisible('#load-error')) throw new Error('load failed: ' + await page.textContent('#error-text'));
  const info = await page.evaluate(() => ({ model: window.llmUI.source?.name ?? window.llmUI.source, threads: window.llmUI.engine.info.threads, ctx: window.llmUI.engine.info.ctx }));
  console.log(`model ready in ${((Date.now() - t0) / 1000).toFixed(1)} s`, info);

  // Tools on, then add the MCP server through the panel
  await page.click('#tools-toggle');
  check('tools toggle on', (await page.getAttribute('#tools-toggle', 'aria-pressed')) === 'true');
  await page.click('#tools-config');
  await page.fill('#tools-server-url', mcp.url);
  await page.press('#tools-server-url', 'Enter');
  await page.waitForSelector('#tools-servers .badge.ok, #tools-servers .badge.bad', { timeout: 20e3 });
  const srvError = await page.$eval('#tools-servers', (e) => e.querySelector('.srv-error')?.textContent || '');
  const srvTools = await page.$$eval('#tools-servers .srv-tools .tool-name', (els) => els.map((e) => e.textContent));
  check('MCP server connected from the page (CORS)', !srvError && srvTools.includes('get_weather'), srvError || srvTools.join(', '));
  await page.locator('#tools-servers').scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(root, 'results', `ui-tools-panel${TAG}.png`) });
  await page.keyboard.press('Escape');
  console.log('tools count badge:', await page.textContent('#tools-count'));

  const ask = async (q, name, { tool, answer }) => {
    const n = await page.$$eval('.msg.assistant', (e) => e.length);
    await page.fill('#prompt', q);
    await page.press('#prompt', 'Enter');
    await page.waitForFunction((k) => document.querySelectorAll('.msg.assistant').length > k && !document.querySelector('.msg.assistant:last-child').hasAttribute('aria-busy'), n, { timeout: 5 * 60e3 });
    const last = '.msg.assistant:last-child';
    const cards = await page.$$eval(`${last} .tool-card`, (els) => els.map((d) => ({ name: d.querySelector('.tc-name')?.textContent, ok: d.classList.contains('ok'), err: d.classList.contains('err'), args: d.querySelector('.tc-args')?.textContent, result: d.querySelector('.tc-result')?.textContent })));
    const text = await page.$$eval(`${last} .ag-seg`, (els) => els.map((e) => e.textContent).join(' ').trim());
    const stats = await page.textContent(`${last} .msg-stats`).catch(() => '');
    const notice = await page.textContent(`${last} .notice`).catch(() => null);
    const agentStats = await page.evaluate(() => window.llmUI.chat.at(-1).stats);
    console.log(`\nQ: ${q}`);
    for (const c of cards) console.log(`  [${c.ok ? 'ok' : c.err ? 'err' : '?'}] ${c.name} ${c.args?.replace(/\s+/g, ' ')} -> ${c.result?.replace(/\s+/g, ' ').slice(0, 160)}`);
    console.log(`A: ${text}`);
    console.log(`  ${stats}${notice ? ` | notice: ${notice}` : ''} | steps ${agentStats?.steps} prompt ${agentStats?.promptTokens} cached(last step) ${agentStats?.cachedTokens}`);
    // open the cards so the screenshot shows arguments and results
    await page.$$eval(`${last} .tool-card`, (els) => els.forEach((d) => { d.open = true; }));
    await page.locator(last).scrollIntoViewIfNeeded();
    await page.screenshot({ path: join(root, 'results', `ui-tools-${name}${TAG}.png`) });
    check(`${name}: called ${tool}`, cards.some((c) => c.name === tool && c.ok), cards.map((c) => c.name).join(', ') || 'no tool card');
    check(`${name}: answer uses the result`, answer.test(text), text.slice(0, 120));
  };

  await ask('What is 1234 * 5678?', 'calculator', { tool: 'calculator', answer: /7,?006,?652/ });
  await ask('What time is it right now in Tokyo?', 'time', { tool: 'current_time', answer: /\d{1,2}:\d{2}/ });
  await ask('What is the weather in Tokyo right now?', 'mcp', { tool: 'get_weather', answer: /22|sunny/i });
  const sessions = new Set(mcp.log.map(([, sid]) => sid).filter(Boolean));
  console.log(`\nMCP server log: ${mcp.log.map(([m]) => m).join(', ')} (${sessions.size} session id(s))`);
  check('MCP session id round-tripped (exposed via CORS)', sessions.size === 1 && mcp.log.some(([m, sid]) => m === 'tools/call' && sid));
} finally {
  await browser.close();
  server.kill();
  await mcp.close();
}
const failed = checks.filter((c) => !c.ok);
console.log(failed.length ? `\n${failed.length} check(s) failed` : '\nall checks passed');
process.exit(failed.length ? 1 : 0);
