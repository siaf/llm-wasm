// Generate test/fixtures/tools-template-cases.json: Qwen3 tool-calling prompts rendered by the
// Hugging Face tokenizer (transformers.js apply_chat_template) as the reference oracle.
// Needs network once (or the transformers.js cache). Usage: node scripts/tools-template-oracle.mjs
//   node scripts/tools-template-oracle.mjs qwen35   Qwen/Qwen3.5-0.8B (XML tool calls) -> tools-template-cases-qwen35.json
import { writeFileSync, mkdirSync } from 'node:fs';
import { AutoTokenizer } from '@huggingface/transformers';

const weather = {
  type: 'function',
  function: {
    name: 'get_weather',
    description: 'Get the current weather for a city.',
    parameters: {
      type: 'object',
      properties: {
        city: { type: 'string', description: 'City name, e.g. "Paris"' },
        unit: { type: 'string', enum: ['celsius', 'fahrenheit'] },
      },
      required: ['city'],
    },
  },
};
const calc = {
  type: 'function',
  function: {
    name: 'calculator',
    description: 'Evaluate an arithmetic expression (+ - * / ^, parentheses, sqrt).',
    parameters: { type: 'object', properties: { expression: { type: 'string' } }, required: ['expression'] },
  },
};
const order = {
  type: 'function',
  function: {
    name: 'lookup_order',
    description: 'Look up an order — état / Größe / 注文.',
    parameters: {
      type: 'object',
      properties: {
        order_id: { type: 'string' },
        include_items: { type: 'boolean' },
        limit: { type: 'integer', minimum: 1 },
        tags: { type: 'array', items: { type: 'string' } },
      },
      required: ['order_id'],
      additionalProperties: false,
    },
  },
};

const cases = [
  {
    name: 'tools, single user turn, thinking off',
    messages: [{ role: 'user', content: 'What is the weather in Paris?' }],
    tools: [weather, calc],
    enable_thinking: false,
  },
  {
    name: 'tools + system prompt, thinking on',
    messages: [
      { role: 'system', content: 'You are a helpful assistant.' },
      { role: 'user', content: 'Compute 2^10.' },
    ],
    tools: [calc],
    enable_thinking: true,
  },
  {
    name: 'multi-step: tool calls, grouped tool responses, final answer, follow-up',
    messages: [
      { role: 'system', content: 'Be brief.' },
      { role: 'user', content: 'Weather in Paris and Tokyo?' },
      {
        role: 'assistant',
        content: '',
        tool_calls: [
          { type: 'function', function: { name: 'get_weather', arguments: { city: 'Paris' } } },
          { type: 'function', function: { name: 'get_weather', arguments: { city: 'Tokyo', unit: 'celsius' } } },
        ],
      },
      { role: 'tool', content: '{"city": "Paris", "temp_c": 18}' },
      { role: 'tool', content: '{"city": "Tokyo", "temp_c": 22}' },
      { role: 'assistant', content: 'Paris 18 °C, Tokyo 22 °C.' },
      { role: 'user', content: 'Thanks! And 3*7?' },
    ],
    tools: [weather, calc],
    enable_thinking: false,
  },
  {
    name: 'in-progress agent step (thinking on, reasoning + content + string arguments)',
    messages: [
      { role: 'user', content: 'Look up order A-17 with items.' },
      {
        role: 'assistant',
        content: 'Let me check.',
        reasoning_content: 'The user wants order A-17.',
        tool_calls: [{ type: 'function', function: { name: 'lookup_order', arguments: '{"order_id": "A-17", "include_items": true}' } }],
      },
      { role: 'tool', content: 'status: shipped' },
    ],
    tools: [order],
    enable_thinking: true,
  },
  {
    name: 'in-progress agent step (thinking off, empty content)',
    messages: [
      { role: 'user', content: 'What is 12*12?' },
      { role: 'assistant', content: '', tool_calls: [{ type: 'function', function: { name: 'calculator', arguments: { expression: '12*12' } } }] },
      { role: 'tool', content: '144' },
    ],
    tools: [calc, weather, order],
    enable_thinking: false,
  },
  {
    name: 'tool messages without tools list',
    messages: [
      { role: 'user', content: 'hi' },
      { role: 'assistant', content: '', tool_calls: [{ type: 'function', function: { name: 'x', arguments: {} } }] },
      { role: 'tool', content: 'ok' },
    ],
    tools: null,
    enable_thinking: false,
  },
];

// Qwen3.5: arguments must be objects (the template renders string arguments as no parameters) and
// null values are not renderable by the HF Jinja port; values of every other JSON type are covered.
const q35 = process.argv[2] === 'qwen35';
const timer = {
  type: 'function',
  function: {
    name: 'set_timer',
    description: 'Start a timer.',
    parameters: {
      type: 'object',
      properties: { minutes: { type: 'integer' }, label: { type: 'string' }, repeat: { type: 'boolean' }, ratio: { type: 'number' } },
      required: ['minutes'],
    },
  },
};
const cases35 = [
  cases[0], cases[1], cases[2],
  {
    name: 'in-progress agent step (thinking on, reasoning + content + boolean / integer / array arguments)',
    messages: [
      { role: 'user', content: 'Look up order A-17 with items.' },
      {
        role: 'assistant',
        content: 'Let me check.',
        reasoning_content: 'The user wants order A-17.',
        tool_calls: [{ type: 'function', function: { name: 'lookup_order', arguments: { order_id: 'A-17', include_items: true, limit: 3, tags: ['gift', 'rush'] } } }],
      },
      { role: 'tool', content: 'status: shipped' },
    ],
    tools: [order],
    enable_thinking: true,
  },
  cases[4],
  {
    name: 'two tool rounds, multi-line string, object / number arguments, padded tool output, whitespace system prompt',
    messages: [
      { role: 'system', content: '   ' },
      { role: 'user', content: 'Set a 90 minute timer, then tell me the weather.' },
      { role: 'assistant', content: '', tool_calls: [{ type: 'function', function: { name: 'set_timer', arguments: { minutes: 90, label: 'line one\nline two', repeat: false, ratio: 0.5 } } }] },
      { role: 'tool', content: '  {"ok": true}\n' },
      { role: 'assistant', content: 'Timer set.', tool_calls: [{ type: 'function', function: { name: 'get_weather', arguments: { city: 'Paris', unit: 'celsius' } } }] },
      { role: 'tool', content: 'sunny, 21 °C' },
    ],
    tools: [timer, weather],
    enable_thinking: false,
  },
  {
    name: 'answered tool round, then a new question with thinking on',
    messages: [
      { role: 'user', content: 'What is 12*12?' },
      { role: 'assistant', content: '', tool_calls: [{ type: 'function', function: { name: 'calculator', arguments: { expression: '12*12' } } }] },
      { role: 'tool', content: '144' },
      { role: 'assistant', content: '<think>\nIt is 144.\n</think>\n\n12*12 = 144.' },
      { role: 'user', content: 'And 13*13?' },
    ],
    tools: [calc],
    enable_thinking: true,
  },
  cases[5],
];
const tok = await AutoTokenizer.from_pretrained(q35 ? 'Qwen/Qwen3.5-0.8B' : 'Qwen/Qwen3-0.6B');
const encode = (text) => Array.from(tok.encode(text, { add_special_tokens: false }));
const out = {
  oracle: `transformers.js AutoTokenizer ${q35 ? 'Qwen/Qwen3.5-0.8B' : 'Qwen/Qwen3-0.6B'} apply_chat_template`,
  cases: (q35 ? cases35 : cases).map((c) => {
    const text = tok.apply_chat_template(c.messages, {
      tools: c.tools ?? undefined,
      tokenize: false,
      add_generation_prompt: true,
      enable_thinking: c.enable_thinking,
    });
    return { ...c, text, ids: encode(text) };
  }),
};
mkdirSync('test/fixtures', { recursive: true });
writeFileSync(q35 ? 'test/fixtures/tools-template-cases-qwen35.json' : 'test/fixtures/tools-template-cases.json', JSON.stringify(out, null, 1) + '\n');
console.log(`wrote ${out.cases.length} cases`);
