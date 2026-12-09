// Reference solutions of the code-generation tasks (web/code-tasks.js): every check must pass on these, and fail on
// an empty page (test/code-gen.test.js). Also served to the WebDriver bridge tests.
const page = (body, script = '', style = '') => `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ref</title><style>body{font-family:system-ui;background:#111111;color:#fff}${style}</style></head>
<body>
${body}
<script>
${script}
</script>
</body></html>`;

export const REFERENCE_APPS = {
  hello: page('<h1 id="title" style="text-align:center">Hello, world!</h1>'),
  counter: page('<span id="count">0</span><button id="inc">+1</button><button id="dec">-1</button><button id="reset">Reset</button>',
    `let n = 0; const show = () => { document.getElementById('count').textContent = n; };
inc.onclick = () => { n++; show(); }; dec.onclick = () => { n--; show(); }; reset.onclick = () => { n = 0; show(); };`),
  fizzbuzz: page('<ol id="out" style="columns:3"></ol>',
    `for (let n = 1; n <= 30; n++) { const li = document.createElement('li'); li.textContent = n % 15 === 0 ? 'FizzBuzz' : n % 3 === 0 ? 'Fizz' : n % 5 === 0 ? 'Buzz' : n; out.append(li); }`),
  temperature: page('<label for="celsius">Celsius</label><input id="celsius" type="number"><label for="fahrenheit">Fahrenheit</label><input id="fahrenheit" type="number">',
    `const r = (x) => Math.round(x * 10) / 10;
celsius.addEventListener('input', () => { fahrenheit.value = celsius.value === '' ? '' : r(celsius.value * 9 / 5 + 32); });
fahrenheit.addEventListener('input', () => { celsius.value = fahrenheit.value === '' ? '' : r((fahrenheit.value - 32) * 5 / 9); });`),
  tabs: page(`<div role="tablist"><button role="tab" id="t1" aria-controls="p1">One</button><button role="tab" id="t2" aria-controls="p2">Two</button><button role="tab" id="t3" aria-controls="p3">Three</button></div>
<div role="tabpanel" id="p1">First</div><div role="tabpanel" id="p2">Second</div><div role="tabpanel" id="p3">Third</div>`,
  `const tabs = [...document.querySelectorAll('[role=tab]')];
const select = (t) => { for (const x of tabs) { const on = x === t; x.setAttribute('aria-selected', String(on)); document.getElementById(x.getAttribute('aria-controls')).hidden = !on; } };
tabs.forEach((t) => t.addEventListener('click', () => select(t))); select(tabs[0]);`),
  table: page('<input id="filter" aria-label="Filter"><table id="people"><thead><tr><th data-key="name">Name</th><th data-key="age">Age</th><th data-key="city">City</th></tr></thead><tbody></tbody></table>',
    `const data = [['Alice', 34, 'Paris'], ['Bob', 27, 'Berlin'], ['Carmen', 45, 'Madrid'], ['Daniel', 19, 'Toronto'], ['Erin', 52, 'Dublin'], ['Frank', 31, 'Oslo']]
  .map(([name, age, city]) => ({ name, age, city }));
let key = null, dir = 1;
const body = document.querySelector('#people tbody');
function render() {
  const q = filter.value.toLowerCase();
  const rows = data.filter((d) => d.name.toLowerCase().includes(q));
  if (key) rows.sort((a, b) => (a[key] > b[key] ? 1 : a[key] < b[key] ? -1 : 0) * dir);
  body.replaceChildren(...rows.map((d) => { const tr = document.createElement('tr'); for (const k of ['name', 'age', 'city']) tr.insertCell().textContent = d[k]; return tr; }));
}
for (const th of document.querySelectorAll('th')) th.addEventListener('click', () => { if (key === th.dataset.key) dir = -dir; else { key = th.dataset.key; dir = 1; } render(); });
filter.addEventListener('input', render); render();`),
  todo: page('<input id="new-todo" aria-label="New todo"><button id="add">Add</button><ul id="list"></ul>',
    `let todos = JSON.parse(localStorage.getItem('todos') || '[]');
const save = () => localStorage.setItem('todos', JSON.stringify(todos));
function render() {
  list.replaceChildren(...todos.map((t, i) => { const li = document.createElement('li'); li.append(t + ' '); const b = document.createElement('button'); b.className = 'delete'; b.textContent = 'Delete'; b.onclick = () => { todos.splice(i, 1); save(); render(); }; li.append(b); return li; }));
}
function addTodo() { const v = document.getElementById('new-todo').value.trim(); if (!v) return; todos.push(v); document.getElementById('new-todo').value = ''; save(); render(); }
add.onclick = addTodo;
document.getElementById('new-todo').addEventListener('keydown', (e) => { if (e.key === 'Enter') addTodo(); });
render();`),
  particles: page('<canvas id="sim" width="400" height="300"></canvas><input type="range" id="count" min="10" max="500" value="80"><button id="pause">Pause</button>',
    `const ctx = sim.getContext('2d'); let ps = [], paused = false;
const make = (n) => { ps = Array.from({ length: n }, (_, i) => ({ x: (i * 37) % 400, y: (i * 53) % 300, vx: 1 + (i % 3), vy: 1 + (i % 2), c: 'hsl(' + (i * 47) % 360 + ',80%,60%)' })); };
count.oninput = () => make(+count.value); make(+count.value);
pause.onclick = () => { paused = !paused; pause.textContent = paused ? 'Resume' : 'Pause'; };
(function loop() {
  if (!paused) {
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, 400, 300);
    for (const p of ps) { p.x += p.vx; p.y += p.vy; if (p.x < 0 || p.x > 400) p.vx *= -1; if (p.y < 0 || p.y > 300) p.vy *= -1; ctx.fillStyle = p.c; ctx.fillRect(p.x - 2, p.y - 2, 4, 4); }
  }
  requestAnimationFrame(loop);
})();`),
};
