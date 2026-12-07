import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseBlocks, parseInline, safeHref, splitThink } from '../web/markdown.js';

test('blocks: paragraphs, headings, fenced code (open while streaming), lists, tables', () => {
  const b = parseBlocks('# Title\n\nHello **world**\nnext line\n\n- a\n- b\n  - nested\n\n1. one\n2. two\n\n```js\nlet x = 1;\n```\n\n| a | b |\n|---|--:|\n| 1 | 2 |\n\n```py\nprint(1)');
  assert.deepEqual(b.map((x) => x.type), ['heading', 'p', 'list', 'list', 'code', 'table', 'code']);
  assert.equal(b[1].text, 'Hello **world**\nnext line');
  assert.equal(b[2].items.length, 2);
  assert.equal(b[2].items[1].children[0].type, 'list');
  assert.equal(b[3].ordered, true);
  assert.deepEqual([b[4].lang, b[4].text, b[4].closed], ['js', 'let x = 1;', true]);
  assert.deepEqual(b[5].align, ['left', 'right']);
  assert.deepEqual([b[6].lang, b[6].text, b[6].closed], ['py', 'print(1)', false]);
});

test('blocks: src of earlier blocks is stable as text streams in (DOM reuse)', () => {
  const a = parseBlocks('First para.\n\nSecond pa');
  const b = parseBlocks('First para.\n\nSecond paragraph is longer');
  assert.equal(a[0].src, b[0].src);
  assert.notEqual(a[1].src, b[1].src);
});

test('inline: code, strong, em, del, links; unsafe links dropped; html stays text', () => {
  const n = parseInline('a `x*y` **b** *c* ~~d~~ [e](https://ex.com) [f](javascript:void0) <img src=x onerror=alert(1)> snake_case_name');
  const types = n.map((x) => x.t);
  assert.deepEqual(types.filter((t) => t !== 'text'), ['code', 'strong', 'em', 'del', 'link']);
  assert.equal(n.find((x) => x.t === 'code').text, 'x*y');
  assert.equal(n.find((x) => x.t === 'link').href, 'https://ex.com/');
  const text = n.filter((x) => x.t === 'text').map((x) => x.text).join('');
  assert.match(text, /f <img src=x onerror=alert\(1\)> snake_case_name/);
  assert.equal(safeHref('javascript:alert(1)'), null);
  assert.equal(safeHref('/relative'), null);
  assert.deepEqual(parseInline('2 * 3 * 4').map((x) => x.t), ['text']);
  assert.deepEqual(parseInline('**unclosed').map((x) => x.t), ['text']);
});

test('splitThink: streaming states of a <think> block', () => {
  assert.deepEqual(splitThink('<thi'), { reasoning: null, answer: '', thinking: false });
  assert.deepEqual(splitThink('<think>\nhmm </thi'), { reasoning: 'hmm', answer: '', thinking: true });
  assert.deepEqual(splitThink('<think>\nhmm\n</think>\n\nParis.'), { reasoning: 'hmm', answer: 'Paris.', thinking: false });
  assert.deepEqual(splitThink('Paris.'), { reasoning: null, answer: 'Paris.', thinking: false });
  assert.deepEqual(splitThink('<think>\n\n</think>\n\nParis.'), { reasoning: '', answer: 'Paris.', thinking: false });
});
