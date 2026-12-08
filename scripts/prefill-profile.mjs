// Per-phase prefill profile in Chromium (llm-prof build, thread 0's ms per phase; see engine.raw.profile()).
//   node scripts/prefill-profile.mjs <model.gguf> [--threads 8] [--tokens 128,128,512] [--offset 0] [--build llm-prof]
// Phase names are the dense program's; Qwen4 ($q4_batch): serial = hc mixes, qkv = in-proj / qkv, attention = DeltaNet /
// attention units, o = o / ssm_out, swiglu = router + shared expert, gate_up / down = the experts, lm_head = the PLE layer.
import { readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { root, parseArgs, list, startServer, modelParts, resolveModel } from './lib/common.mjs';
import { launchBrowser, openHarness } from './lib/engines/browser.mjs';
const a = parseArgs();
const off = Number(a.offset ?? 0); // --offset k: ids[k..] (prompt rows not seen by the warm-up: cold PLE row cache)
const model = resolveModel(process.argv[2]), threads = Number(a.threads ?? 8), build = a.build ?? 'llm-prof';
const ids = readFileSync(`${root}/bench/prompts/${/qwen3\.5|qwen4/i.test(basename(model)) ? 'long-qwen35' : 'long'}.ids`, 'utf8').split(',').map(Number);
const server = await startServer();
const b = await launchBrowser();
try {
  const page = await openHarness(b.context, server.origin, 'compare-llmwasm');
  await page.setInputFiles('#file', modelParts(model));
  await page.evaluate((o) => window.benchLoad(o), { source: 'file', threads, ctx: 2048, build });
  await page.evaluate((x) => window.benchPrefillIds({ ids: x }), ids.slice(0, 64));
  for (const n of list(a.tokens, ['128', '128', '512']).map(Number)) {
    await page.evaluate(() => window.benchProfile());
    const r = await page.evaluate((x) => window.benchPrefillIds({ ids: x }), ids.slice(off, off + n));
    const p = await page.evaluate(() => window.benchProfile());
    console.log(`${n} tokens: ${r.tokS.toFixed(1)} tok/s; ms: ${Object.entries(p).filter(([, v]) => v > 0.5).map(([k, v]) => `${k} ${v.toFixed(0)}`).join(', ')}`);
  }
} finally { await b.close(); server.close(); }
