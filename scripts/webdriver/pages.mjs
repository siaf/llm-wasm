// Shared pages for the WebDriver agent: the smoke task's form, used by scripts/webdriver-agent.mjs and the tests.
export const SIGNUP_PAGE = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Newsletter</title>
<style>body{font-family:system-ui;max-width:30rem;margin:2rem auto}label{display:block;margin:.5rem 0}</style></head>
<body><main>
<h1>Newsletter</h1>
<form id="f">
  <label>Name <input id="name" autocomplete="off"></label>
  <label>Plan <select id="plan"><option>Free</option><option>Pro</option><option>Team</option></select></label>
  <label><input type="checkbox" id="terms"> I accept the terms</label>
  <button type="submit">Sign up</button>
</form>
<p id="msg" role="status"></p>
</main>
<script>
const $ = (id) => document.getElementById(id);
$('f').addEventListener('submit', (e) => {
  e.preventDefault();
  const n = $('name').value.trim();
  $('msg').textContent = !n ? 'Please enter your name.' : !$('terms').checked ? 'Please accept the terms.' : 'Thanks, ' + n + '! You are on the ' + $('plan').value + ' plan.';
});
</script>
</body></html>`;

export const SIGNUP_GOAL = 'Sign up for the newsletter as Ada Lovelace on the Pro plan (accept the terms), then tell me the confirmation message.';
export const SIGNUP_EXPECTED = 'Thanks, Ada Lovelace! You are on the Pro plan.';
