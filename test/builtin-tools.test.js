import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { evaluateExpression, calculator, currentTime, fetchPageText, htmlToText } from '../src/js/tools/builtin.js';

test('calculator: precedence, power, unary, functions, percent; no eval', () => {
  const cases = [
    ['1 + 2 * 3', 7], ['(1 + 2) * 3', 9], ['2^10', 1024], ['2 ** 3 ** 2', 512], ['-2^2', -4], ['2^-1', 0.5],
    ['10 / 4', 2.5], ['17 % 5', 2], ['50%', 0.5], ['200 * 15%', 30], ['sqrt(144) + abs(-3)', 15], ['max(1, 7, 3)', 7],
    ['round(2.5)', 3], ['pi', Math.PI], ['ln(e)', 1], ['log(1000)', 3], ['3 × 4 ÷ 2', 6], ['1,234 + 1', 1235], ['.5 + 1e3', 1000.5],
  ];
  for (const [src, want] of cases) assert.ok(Math.abs(evaluateExpression(src) - want) < 1e-12, `${src} = ${evaluateExpression(src)}`);
  for (const bad of ['', '1 +', '(1', 'alert(1)', 'constructor', '1; 2', 'process.exit()', '2 3', '"a"']) {
    assert.throws(() => evaluateExpression(bad), Error, bad);
  }
  assert.equal(calculator.call({ expression: '0.1 + 0.2' }), '0.3');
  assert.equal(calculator.call({ expression: '1/0' }), 'Infinity');
});

test('current_time: IANA zones, error for an unknown zone', () => {
  const now = new Date('2026-01-02T03:04:05Z');
  const r = currentTime.call({ timezone: 'Asia/Tokyo' }, { now });
  assert.equal(r.timezone, 'Asia/Tokyo');
  assert.equal(r.iso_utc, '2026-01-02T03:04:05.000Z');
  assert.match(r.local, /January 2, 2026.*12:04:05/);
  assert.ok(currentTime.call({}).timezone);
  assert.throws(() => currentTime.call({ timezone: 'Mars/Olympus' }), /unknown time zone/);
});

test('htmlToText strips scripts/styles/tags and decodes entities', () => {
  const { title, text } = htmlToText('<html><head><title>T &amp; U</title><style>p{}</style></head><body><nav>menu</nav><h1>Hi</h1><p>a&nbsp;b &lt;c&gt; &#233;&#x1F600;</p><script>x=1</script><ul><li>one</li><li>two</li></ul></body></html>');
  assert.equal(title, 'T & U');
  assert.equal(text, 'Hi\n\na b <c> é😀\n\none\n\ntwo');
});

test('fetch_page_text against a local server: text, truncation, errors', async () => {
  const server = createServer((req, res) => {
    if (req.url === '/page') { res.writeHead(200, { 'content-type': 'text/html' }); res.end(`<title>Local</title><p>${'word '.repeat(100)}</p>`); }
    else if (req.url === '/plain') { res.writeHead(200, { 'content-type': 'text/plain' }); res.end('  just text  '); }
    else { res.writeHead(404); res.end(); }
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    const r = await fetchPageText.call({ url: `${base}/page`, max_chars: 120 });
    assert.equal(r.title, 'Local');
    assert.ok(r.truncated && r.text.startsWith('word word') && r.text.endsWith('…[truncated]') && r.text.length < 140);
    assert.equal((await fetchPageText.call({ url: `${base}/plain` })).text, 'just text');
    await assert.rejects(fetchPageText.call({ url: `${base}/missing` }), /HTTP 404/);
    await assert.rejects(fetchPageText.call({ url: 'file:///etc/passwd' }), /http/);
    await assert.rejects(fetchPageText.call({ url: 'not a url' }), /invalid URL/);
  } finally {
    server.close();
  }
});
