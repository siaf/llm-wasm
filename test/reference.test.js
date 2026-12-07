import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { parseGGUFHeader } from '../src/js/gguf.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { formatChat } from '../src/js/chat-template.js';
import { createReferenceModel, argmax, topK } from '../src/js/reference.js';

const MODEL = new URL('../models/Qwen3-0.6B-Q8_0.gguf', import.meta.url);
const skip = existsSync(MODEL) ? false : 'model not downloaded (models/Qwen3-0.6B-Q8_0.gguf)';
const fixture = JSON.parse(readFileSync(new URL('./fixtures/reference-logits.json', import.meta.url), 'utf8'));

let ctx;
function load() {
  if (ctx) return ctx;
  const bytes = readFileSync(MODEL);
  const header = parseGGUFHeader(bytes);
  ctx = { tok: Tokenizer.fromGGUF(header.metadata), model: createReferenceModel(bytes, header) };
  return ctx;
}

test('reference logits match committed fixture', { skip }, () => {
  const { model } = load();
  model.reset();
  for (const p of fixture.positions) {
    const logits = model.forward(p.token, p.pos);
    assert.equal(argmax(logits), p.argmax, `argmax at pos ${p.pos}`);
    assert.deepEqual(topK(logits, 5).map((e) => e.id), p.top5.map((e) => e.id), `top5 ids at pos ${p.pos}`);
    for (const e of p.top5) assert.ok(Math.abs(logits[e.id] - e.logit) < 1e-3, `logit ${e.id} at pos ${p.pos}`);
    for (const [i, v] of Object.entries(p.samples)) assert.ok(Math.abs(logits[i] - v) < 1e-3, `sample ${i} at pos ${p.pos}`);
  }
});

test('"The capital of France is" -> " Paris"', { skip }, () => {
  const { tok, model } = load();
  model.reset();
  const ids = tok.encode('The capital of France is');
  let logits;
  ids.forEach((id, pos) => { logits = model.forward(id, pos); });
  assert.equal(tok.decode([argmax(logits)]), ' Paris');
});

test('greedy ChatML answer mentions Paris', { skip }, () => {
  const { tok, model } = load();
  model.reset();
  const prompt = formatChat([{ role: 'user', content: 'What is the capital of France?' }], { enableThinking: false });
  const ids = tok.encode(prompt);
  const imEnd = tok.tokenToId('<|im_end|>');
  let logits;
  ids.forEach((id, pos) => { logits = model.forward(id, pos); });
  const outIds = [];
  for (let pos = ids.length; outIds.length < 24; pos++) {
    const next = argmax(logits);
    if (next === imEnd || next === tok.eosId) break;
    outIds.push(next);
    logits = model.forward(next, pos);
  }
  const answer = tok.decode(outIds);
  console.log(`reference answer: ${JSON.stringify(answer)}`);
  assert.match(answer, /Paris/);
});
