import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { evaluateExpression, calculator, currentTime, dateMath, parseDate, fetchPageText, htmlToText } from '../src/js/tools/builtin.js';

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
  // handy fields: local date / weekday / day of year / days left (incl. today) = days until Jan 1
  const d = currentTime.call({}, { now: new Date('2026-12-07T15:00:00Z'), timeZone: 'America/New_York' });
  assert.deepEqual([d.timezone, d.date, d.time, d.weekday, d.day_of_year, d.days_left_in_year, d.unix], ['America/New_York', '2026-12-07', '10:00:00', 'Monday', 341, 25, 1796655600]);
  // the zone decides the date: 23:30 on Dec 31 in New York is already Jan 1 in Tokyo
  const nye = new Date('2027-01-01T04:30:00Z');
  assert.deepEqual([currentTime.call({ timezone: 'America/New_York' }, { now: nye }).days_left_in_year, currentTime.call({ timezone: 'Asia/Tokyo' }, { now: nye }).date], [1, '2027-01-01']);
  assert.equal(currentTime.call({}, { now: new Date('2024-12-31T12:00:00Z'), timeZone: 'UTC' }).day_of_year, 366);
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

test('date_math: days between, add, weekday; leap years, month ends, DST, "today" per zone', () => {
  const ctx = { now: new Date('2026-12-07T15:00:00Z'), timeZone: 'America/New_York' };
  const dm = (a) => dateMath.call(a, ctx);
  assert.equal(dm({ operation: 'days_between', date: 'today', end_date: '2027-01-01' }).days, 25);
  assert.match(dm({ operation: 'days_between', date: 'today', end_date: '2027-01-01' }).text, /Friday, 2027-01-01 is 25 days after Monday, 2026-12-07/);
  assert.equal(dm({ operation: 'days_between', date: '2026-03-03', end_date: '2026-07-19' }).days, 138);
  assert.equal(dm({ operation: 'days_between', date: '2027-01-01', end_date: 'today' }).days, -25);
  assert.equal(dm({ operation: 'days_between', date: '2024-01-01', end_date: '2025-01-01' }).days, 366); // leap year
  assert.equal(dm({ operation: 'days_between', date: '2100-02-28', end_date: '2100-03-01' }).days, 1); // 2100: not leap
  assert.equal(dm({ operation: 'days_between', date: '2000-02-28', end_date: '2000-03-01' }).days, 2); // 2000: leap
  // DST transitions don't change calendar-day counts
  assert.equal(dm({ operation: 'days_between', date: '2026-03-07', end_date: '2026-03-09', timezone: 'America/New_York' }).days, 2);
  assert.equal(dm({ operation: 'days_between', date: '2026-10-24', end_date: '2026-10-26', timezone: 'Europe/Berlin' }).days, 2);
  assert.deepEqual([dm({ operation: 'add', date: 'today', amount: 100 }).result, dm({ operation: 'add', date: 'today', amount: 100 }).weekday], ['2027-03-17', 'Wednesday']);
  assert.equal(dm({ operation: 'add', date: '2024-01-31', amount: 1, unit: 'months' }).result, '2024-02-29');
  assert.equal(dm({ operation: 'add', date: '2023-01-31', amount: 1, unit: 'months' }).result, '2023-02-28');
  assert.equal(dm({ operation: 'add', date: '2024-02-29', amount: 1, unit: 'years' }).result, '2025-02-28');
  assert.equal(dm({ operation: 'add', date: '2026-01-15', amount: -3, unit: 'weeks' }).result, '2025-12-25');
  assert.equal(dm({ operation: 'add', date: '2026-03-31', amount: -13, unit: 'months' }).result, '2025-02-28');
  assert.equal(dm({ operation: 'weekday', date: '1976-07-04' }).weekday, 'Sunday');
  assert.equal(dm({ operation: 'weekday', date: '2000-01-01' }).weekday, 'Saturday');
  assert.equal(dm({ operation: 'weekday', date: '1900-03-01' }).weekday, 'Thursday');
  assert.equal(dm({ operation: 'weekday', date: '2024-12-31' }).day_of_year, 366);
  assert.equal(dm({ operation: 'weekday', date: 'tomorrow' }).date, '2026-12-08');
  // "today" depends on the zone: 03:00 UTC on Dec 8 is still Dec 7 in New York
  const late = { now: new Date('2026-12-08T03:00:00Z') };
  assert.equal(dateMath.call({ operation: 'weekday', date: 'today', timezone: 'America/New_York' }, late).date, '2026-12-07');
  assert.equal(dateMath.call({ operation: 'weekday', date: 'today', timezone: 'Asia/Tokyo' }, late).date, '2026-12-08');
  // date formats
  for (const s of ['2027-01-01', '2027/1/1', '2027-01-01T10:00:00Z', 'January 1, 2027', 'Jan 1 2027', '1 January 2027', 'Friday, January 1st, 2027']) {
    assert.deepEqual(parseDate(s), { y: 2027, m: 1, d: 1 }, s);
  }
  // errors the model can act on
  assert.throws(() => dm({ operation: 'weekday', date: '2026-02-30' }), /invalid date "2026-02-30": use YYYY-MM-DD/);
  assert.throws(() => dm({ operation: 'weekday', date: 'next friday' }), /invalid date/);
  assert.throws(() => dm({ operation: 'days_between', date: 'today' }), /needs end_date/);
  assert.throws(() => dm({ operation: 'add', date: 'today', amount: 1, unit: 'fortnights' }), /unknown unit/);
  assert.throws(() => dm({ operation: 'divide', date: 'today' }), /unknown operation/);
  assert.throws(() => dm({ operation: 'weekday', date: 'today', timezone: 'Mars/Base' }), /unknown time zone/);
});