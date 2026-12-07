// End-to-end with the real model (Qwen3-0.6B, greedy): it calls a tool on the local MCP test server
// and uses the result in its answer; checks KV prefix reuse across agent steps, across a follow-up
// turn and across conversations (prefill tokens per step are logged). Skipped without the model;
// ~10 s on 8 threads.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../src/js/engine.js';
import { runAgentToEnd } from '../src/js/agent.js';
import { connectMcp } from '../src/js/mcp.js';
import { startMcpTestServer } from '../scripts/mcp-test-server.mjs';
import { calculator } from '../src/js/tools/builtin.js';

const MODEL = fileURLToPath(new URL('../models/Qwen3-0.6B-Q8_0.gguf', import.meta.url));
const skip = existsSync(MODEL) ? false : 'model not downloaded (models/Qwen3-0.6B-Q8_0.gguf)';
const THREADS = Math.min(8, navigator.hardwareConcurrency || 4);

let engine, server, mcp;
before(async () => {
  if (skip) return;
  engine = await createEngine({ model: MODEL, threads: THREADS, ctx: 1536 });
  server = await startMcpTestServer();
  mcp = await connectMcp(server.url);
});
after(async () => {
  await mcp?.client.close();
  await server?.close();
  await engine?.dispose();
});

const log = (r) => {
  for (const s of r.steps) {
    console.log(`step ${s.step}: prompt ${s.promptTokens} tok, cached ${s.cachedTokens}, prefilled ${s.prefilledTokens} in ${s.prefillMs.toFixed(0)} ms, ` +
      `generated ${s.genTokens} (${s.decodeTokS.toFixed(1)} tok/s), ${s.stopReason}` +
      (s.constraint ? `, constraint ${s.constraint.ms.toFixed(1)} ms / ${s.constraint.steps} tokens (${s.constraint.constrainedSteps} constrained, max ${s.constraint.maxMs.toFixed(1)} ms)` : ''));
  }
  for (const e of r.events) if (e.type === 'tool_call' || e.type === 'tool_result') console.log(`  ${e.type}: ${e.name} ${e.type === 'tool_call' ? JSON.stringify(e.arguments) : e.output}`);
  console.log(`  answer: ${JSON.stringify(r.text)}`);
};

test('model calls an MCP tool and answers with its result; later steps prefill only the new turn', { skip }, async () => {
  engine.reset();
  const r = await runAgentToEnd(engine, 'What is the weather in Tokyo right now?', {
    tools: [...mcp.tools, calculator], maxSteps: 3, constrained: true, temperature: 0, maxTokens: 96,
  });
  log(r);
  const call = r.events.find((e) => e.type === 'tool_call');
  assert.equal(call?.name, 'get_weather');
  assert.match(call.arguments.city, /tokyo/i);
  const res = r.events.find((e) => e.type === 'tool_result');
  assert.equal(res.ok, true);
  assert.equal(r.stopReason, 'answer');
  assert.match(r.text, /22|sunny/i);
  const [s1, s2] = r.steps;
  assert.equal(s2.cachedTokens, s1.promptTokens + s1.genTokens, 'step 2 reuses prompt + generated call');
  assert.ok(s2.prefilledTokens < 80, `step 2 prefilled ${s2.prefilledTokens}`);

  // follow-up turn on the returned transcript: the KV cache is reused up to the previous assistant
  // turn (the template re-renders it without the empty <think></think> block, so the cache diverges
  // right after "<|im_start|>assistant\n"); only the previous exchange and the new question are prefilled
  const f = await runAgentToEnd(engine, [...r.messages, { role: 'user', content: 'And in Paris?' }], {
    tools: [...mcp.tools, calculator], maxSteps: 3, constrained: true, temperature: 0, maxTokens: 96,
  });
  log(f);
  const fc = f.events.find((e) => e.type === 'tool_call');
  assert.equal(fc?.name, 'get_weather');
  assert.match(fc.arguments.city, /paris/i);
  assert.match(f.text, /18|rain/i);
  assert.ok(f.steps[0].cachedTokens >= s1.promptTokens - 4, `follow-up cached ${f.steps[0].cachedTokens} of ${f.steps[0].promptTokens}`);
});

test('a second question reuses the tools block from the KV cache', { skip }, async () => {
  const r = await runAgentToEnd(engine, 'Please add 1234 and 4321 using the add tool.', {
    tools: [...mcp.tools, calculator], maxSteps: 3, constrained: true, temperature: 0, maxTokens: 96,
  });
  log(r);
  // the system/tools block is identical to the previous run, so only the user turn is new
  assert.ok(r.steps[0].cachedTokens > 300, `cached ${r.steps[0].cachedTokens}`);
  const call = r.events.find((e) => e.type === 'tool_call');
  assert.equal(call?.name, 'add');
  assert.deepEqual([call.arguments.a, call.arguments.b].sort(), [1234, 4321]);
  assert.match(r.text, /5,?555/);
});
