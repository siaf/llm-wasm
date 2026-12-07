// Generate test/fixtures/tokenizer-cases.json using the Hugging Face Qwen3
// tokenizer (transformers.js) as the reference oracle. Needs network once.
// Usage: node scripts/tokenizer-oracle.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { AutoTokenizer } from '@huggingface/transformers';

const cases = [
  'Hello, world!',
  'The capital of France is',
  'What is the capital of France?',
  "I'm sure it's fine, they've said we'll go, you'd know, she's here. DON'T SHOUT, IT'S LOUD",
  'Numbers: 12345 3.14159 -42 1,000,000 2026-12-06 0x1F 1e-6',
  'Spaces:  two   three    four     five',
  'Trailing spaces   ',
  '   leading spaces',
  'Line one\nLine two\n\nLine four\r\nWindows line\r\n\r\n',
  '\n\n\n',
  'Tabs\tand\t\tmore\ttabs',
  ' \t \n mixed \n\t whitespace \n ',
  'Emoji: 😀🎉👍🏽 👨‍👩‍👧‍👦 🇫🇷 ❤️',
  'CJK: 你好，世界！今天天气很好。日本語のテキストです。한국어 텍스트',
  'Кириллица: Привет, мир! Как дела?',
  'Ελληνικά, العربية, עברית, हिन्दी, ไทย',
  'Accents: café naïve résumé Ångström Straße',
  'Decomposed: cafe\u0301 vs café',
  'function add(a, b) {\n  return a + b; // sum\n}\n\nconst x = add(1, 2);\nconsole.log(`x = ${x}`);\n',
  'def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n',
  '<div class="main">\n  <p>Hello &amp; welcome</p>\n</div>',
  '{"key": "value", "arr": [1, 2, 3], "nested": {"a": null}}',
  'Symbols: !@#$%^&*()_+-=[]{}|;\':",./<>?`~ ... --- ***',
  'URL: https://example.com/path?query=1&b=two#frag',
  'Math: ∑_{i=1}^{n} x_i² ≤ ∞ ± √2 ≈ 1.414',
  '<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n',
  '<|im_start|>assistant\n<think>\n\n</think>\n\nParis is the capital.<|im_end|>',
  'Text with <|endoftext|> in the middle',
  '<think>Let me reason step by step.</think> Answer: 42',
  'Not special: <|im_start but <im_end|> and < think >',
  "Contractions without apostrophe: dont cant wont; apostrophes 'quoted' 'S 'LL 'Re",
  'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
  '----------------------------------------------------------------',
  '                                                                ',
  'Mixed123abc456 ABC123 a1b2c3',
  'Ünïcödé ÜBER größer',
  '\u00a0non-breaking\u00a0space and\u2003em space and\u3000ideographic',
  'The quick brown fox jumps over the lazy dog. '.repeat(20),
  '',
];

const tok = await AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B');
const encode = (text) => Array.from(tok.encode(text, { add_special_tokens: false }));

const chats = [
  { messages: [{ role: 'user', content: 'What is the capital of France?' }], enable_thinking: false },
  { messages: [{ role: 'user', content: 'What is the capital of France?' }], enable_thinking: true },
  {
    messages: [
      { role: 'system', content: 'You are a helpful assistant.' },
      { role: 'user', content: 'Hi!' },
      { role: 'assistant', content: 'Hello! How can I help?' },
      { role: 'user', content: 'Tell me a joke.' },
    ],
    enable_thinking: false,
  },
  {
    messages: [
      { role: 'user', content: '2+2?' },
      { role: 'assistant', content: '<think>\nSimple.\n</think>\n\n4' },
      { role: 'user', content: 'And 3+3?' },
    ],
    enable_thinking: true,
  },
];

const out = {
  oracle: 'transformers.js AutoTokenizer Qwen/Qwen3-0.6B',
  cases: cases.map((text) => ({ text, ids: encode(text) })),
  chats: chats.map((c) => {
    const text = tok.apply_chat_template(c.messages, {
      tokenize: false,
      add_generation_prompt: true,
      enable_thinking: c.enable_thinking,
    });
    return { ...c, text, ids: encode(text) };
  }),
};
mkdirSync('test/fixtures', { recursive: true });
writeFileSync('test/fixtures/tokenizer-cases.json', JSON.stringify(out, null, 1) + '\n');
console.log(`wrote ${out.cases.length} cases + ${out.chats.length} chats`);
