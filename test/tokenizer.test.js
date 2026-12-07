import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync, openSync, readSync, closeSync } from 'node:fs';
import { parseGGUFHeader } from '../src/js/gguf.js';
import { Tokenizer } from '../src/js/tokenizer.js';
import { formatChat, stripThinking } from '../src/js/chat-template.js';

const MODEL = new URL('../models/Qwen3-0.6B-Q8_0.gguf', import.meta.url);
const fixture = JSON.parse(readFileSync(new URL('./fixtures/tokenizer-cases.json', import.meta.url), 'utf8'));
const skip = existsSync(MODEL) ? false : 'model not downloaded (models/Qwen3-0.6B-Q8_0.gguf)';

let tok;
function tokenizer() {
  if (tok) return tok;
  const buf = new Uint8Array(8 << 20);
  const fd = openSync(MODEL, 'r');
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  tok = Tokenizer.fromGGUF(parseGGUFHeader(buf).metadata);
  return tok;
}

test('encode matches HF oracle on corpus', { skip }, () => {
  const t = tokenizer();
  let ok = 0;
  for (const c of fixture.cases) {
    assert.deepEqual(t.encode(c.text), c.ids, `mismatch for ${JSON.stringify(c.text.slice(0, 60))}`);
    ok++;
  }
  assert.equal(ok, fixture.cases.length);
});

test('chat template matches HF apply_chat_template (text and ids)', { skip }, () => {
  const t = tokenizer();
  for (const c of fixture.chats) {
    const text = formatChat(c.messages, { enableThinking: c.enable_thinking });
    assert.equal(text, c.text);
    assert.deepEqual(t.encode(text), c.ids);
  }
});

test('special tokens are atomic only when allowed', { skip }, () => {
  const t = tokenizer();
  const imStart = t.tokenToId('<|im_start|>');
  assert.equal(imStart, 151644);
  assert.equal(t.tokenToId('<|im_end|>'), 151645);
  assert.deepEqual(t.encode('<|im_start|>'), [imStart]);
  const plain = t.encode('<|im_start|>', { allowSpecial: false });
  assert.ok(plain.length > 1 && !plain.includes(imStart));
  assert.equal(t.decode(plain), '<|im_start|>');
  // User-defined tokens such as <think> are always matched (llama.cpp/HF behaviour).
  assert.deepEqual(t.encode('<think>', { allowSpecial: false }), [151667]);
});

test('decode round-trips the corpus', { skip }, () => {
  const t = tokenizer();
  for (const c of fixture.cases) assert.equal(t.decode(c.ids), c.text.normalize('NFC'));
  assert.equal(t.decode(t.encode('<|im_start|>user\nhi<|im_end|>'), { skipSpecial: true }), 'user\nhi');
});

test('streaming decoder buffers partial UTF-8 sequences', { skip }, () => {
  const t = tokenizer();
  const text = 'Emoji 😀🎉 and 你好世界 done';
  const ids = t.encode(text);
  const d = t.createDecoder();
  let out = '';
  for (const id of ids) {
    const piece = d.push(id);
    assert.ok(!piece.includes('\uFFFD'), 'emitted a partial character');
    out += piece;
  }
  out += d.flush();
  assert.equal(out, text);
  // A rare character split into byte tokens must not be emitted until the sequence completes.
  const rareIds = t.encode('𓀀');
  assert.ok(rareIds.length > 1);
  const d2 = t.createDecoder();
  assert.equal(d2.push(rareIds[0]), '');
  let rest = '';
  for (const id of rareIds.slice(1)) rest += d2.push(id);
  assert.equal(rest, '𓀀');
});

test('encode is fast', { skip }, () => {
  const t = tokenizer();
  const text = fixture.cases.map((c) => c.text).join('\n').repeat(2);
  t.encode(text);
  t.cache.clear();
  const t0 = performance.now();
  t.encode(text);
  const ms = performance.now() - t0;
  assert.ok(ms < 100, `encoding ${text.length} chars took ${ms.toFixed(1)} ms`);
});

test('stripThinking removes the think block', () => {
  assert.equal(stripThinking('<think>\nhmm\n</think>\n\nParis.'), 'Paris.');
  assert.equal(stripThinking('Paris.'), 'Paris.');
});

// Qwen3.5: pre-tokenizer "qwen35" (letters + combining marks), 248k vocab, its chat template
const MODEL35 = new URL('../models/Qwen3.5-0.8B-Q8_0.gguf', import.meta.url);
const skip35 = existsSync(MODEL35) ? false : 'model not downloaded (models/Qwen3.5-0.8B-Q8_0.gguf)';
const fixture35 = JSON.parse(readFileSync(new URL('./fixtures/tokenizer-cases-qwen35.json', import.meta.url), 'utf8'));
test('Qwen3.5 tokenizer (pre-tokenizer qwen35) and chat template match the HF oracle', { skip: skip35 }, () => {
  const buf = new Uint8Array(16 << 20);
  const fd = openSync(MODEL35, 'r');
  readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  const t = Tokenizer.fromGGUF(parseGGUFHeader(buf).metadata);
  assert.equal(t.pre, 'qwen35');
  assert.equal(t.tokenToId('<|im_end|>'), 248046);
  for (const c of fixture35.cases) assert.deepEqual(t.encode(c.text), c.ids, `mismatch for ${JSON.stringify(c.text.slice(0, 60))}`);
  for (const c of fixture35.chats) {
    const text = formatChat(c.messages, { enableThinking: !!c.enable_thinking, template: 'qwen35' });
    assert.equal(text, c.text);
    assert.deepEqual(t.encode(text), c.ids);
  }
});
