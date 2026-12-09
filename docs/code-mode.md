# Code mode and the WebDriver agent

Two uses of a local model beyond chat: the model writes small web apps that run in a sandboxed preview and are fixed
from their own errors (Code mode), and the model operates a real browser over W3C WebDriver, including testing the apps
it wrote ("generate → test in a real browser → fix").

**Status:** working with small models (Qwen3.5-0.8B: 3 of 8 tasks; untimed build smoke on a busy machine). The
Qwen4-35B-A3B and Qwen3.5-4B measurements wait for a measurement window.

## Code mode (web UI)

The **Code** toggle in the header (or `/#code`) switches the chat UI to an app builder:

- Describe an app, or pick one of the examples. The model writes one HTML file, with inline CSS and JavaScript, into
  the editor as it streams. Greedy decoding, up to 4,096 tokens per round. Code mode keeps a separate conversation
  through `engine.session()`, so the chat's KV cache stays parked.
- The app runs in the preview. The preview shows the app's errors, console output and check results.
- **Fix rounds:** uncaught errors, `console.error` output, failed checks, a missing code block or a file cut off at
  the token limit go back to the model as a follow-up message: "I ran your file in a browser and it has these
  problems: … Answer with the complete corrected file". This repeats for up to 1–5 rounds (default 3). Each round sends
  the system prompt, the request, the previous answer and its problems. Older rounds are dropped, so the context stays
  bounded and the system prompt and request remain a reusable prefix.
- The editor is editable: **Run** renders your edited code and runs its checks again.
- **Test suite** runs the 8 example tasks in turn and reports pass / fail, rounds, checks, generated tokens, time to
  first token, generation tok/s and time for each.

Code: `web/code-gen.js` (prompt, answer parsing, loop, suite), `web/code-sandbox.js` (preview + harness),
`web/code-tasks.js` (tasks + checks), `web/code-ui.js` (UI, loaded on first use).

### Preview sandbox

The preview has the same threat model as `run_js` ([technical notes](technical-notes.md)): the code is untrusted.

- Each render is a fresh `<iframe sandbox="allow-scripts allow-forms">` with a `srcdoc` document. Without
  `allow-same-origin` it has an opaque origin, so the app can't reach the chat page's DOM, globals, cookies,
  localStorage, IndexedDB, OPFS or caches. It also can't navigate the top page, open popups or show modal dialogs.
- A CSP meta tag comes first in the document:
  - scripts, styles, images and fonts load only inline or from `data:` / `blob:`;
  - `connect-src 'none'`: no fetch, XHR, WebSocket or EventSource;
  - no external frames, form targets or `<base>`.
  `allow-forms` only lets the app's own submit handlers run; `form-action 'none'` blocks the submission itself.
- Unlike `run_js`, the code runs on the frame's main thread, because it needs a DOM. Chrome runs sandboxed frames in
  their own process. A browser that keeps them in the app's process would freeze if the app loops forever.
- A harness, the first script in the document, does the following:
  - records errors, rejections and console output (line numbers count from the app's first line);
  - replaces `localStorage` / `sessionStorage` with in-memory stores, because the real ones throw in an opaque origin.
    The stores are carried over to the next render for "reload" checks;
  - runs check bodies on request.
- The harness talks to the app over `postMessage` with a random nonce. Its listener runs before the page's own, and
  the page never sees the app's commands, so a page can't forge results (tested). Check results are signals for the
  fix loop; the sandbox is the security boundary.

### Task set and checks

| task | checks |
|---|---|
| hello (smoke) | heading text, light text colour |
| counter | starts at 0; +1 three times shows 3, −1 shows 2; reset |
| fizzbuzz | 30 items, every value |
| temperature | 100 °C → 212 °F, 32 °F → 0 °C, 37 °C → 98.6 °F, labels |
| tabs | three ARIA tabs, one visible panel, selection by click |
| table | 6 rows, filter "an" → Daniel and Frank, sort by age ascending then descending |
| todo | add, ignore empty, Enter adds, delete; the rest survives a reload (localStorage) |
| particles | 400 × 300 canvas drawn, animates, pause stops it and resume restarts it, range input |

Every check runs on a freshly loaded page with empty storage. The same check source runs in the preview and, through
WebDriver `execute/async`, in a real browser. Uncaught errors and `console.error` fail a task. The tests check that a
reference solution of each task passes every check and that an empty page fails them (`test/fixtures/code-apps.js`).

```sh
npm run bench:codegen -- --model /models/Qwen3.5-4B-Q4_K_M.gguf --backend webgpu --channel chrome [--rounds 3] [--tasks all|smoke|<ids>]
# Qwen4: --model /models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --backend webgpu --gpu-memory none --channel chrome
```

The script drives the real UI. It writes `results/codegen-<date>-<label>.json` / `.md`; `--video <dir>` and
`--screenshots <dir>` record the run. `npm test` runs the smoke task with Qwen3.5-0.8B on wasm when the model is in
`models/`.

## WebDriver agent

`scripts/webdriver-agent.mjs` lets the model operate any W3C WebDriver remote end. It has been verified with
chromedriver. With safaridriver, sessions need Safari → Settings → Developer → Allow remote automation.

- **Bridge:** web pages can't be WebDriver clients, because some remote ends refuse requests that carry an `Origin`
  header. So a Node bridge (`scripts/webdriver/client.mjs`, no dependencies) sends the commands. The model runs in
  llm.wasm in a Chrome page behind `scripts/agent-server.mjs`, the same OpenAI-style endpoint as the agent benchmark.
- **Observation:** an accessibility-style outline built in the page through `execute/sync`. It holds ARIA and implicit
  roles, accessible names, values, states and `#id` hints, with a number per element. For interactive elements, the
  role and name come from the remote end's `computedrole` / `computedlabel` when it supports them.
- **Actions** are tool calls: `click`, `type` (with an optional Enter), `select`, `scroll`, `navigate`, `back`,
  `read_text` and `done(success, message)`. In the grammar only, the element numbers are an enum of the fitting
  elements: interactive ones for `click`, text fields for `type`, drop-downs for `select`. `tool_choice: auto` lets the
  model write one sentence of reasoning before the constrained call.
- **Prompt layout**, as recommended in [agent readiness](agent-readiness.md#observation-layout-and-prompt-injection):
  - a fixed system prompt (page text is untrusted);
  - the goal as a user turn;
  - each page as a `read_page` / action result framed as untrusted data (`<page>…</page>`), in a growing conversation,
    so the engine reuses its prefix;
  - `read_page` appears in the prompt's tools but not in the grammar.
- **Generate → test → fix** (`--codegen`):
  1. The model writes each task's app.
  2. A local server serves it as a top-level page, with an error-capture prelude and a CSP without network. Remote
     ends may support only the top-level frame.
  3. The task checks run on fresh pages through `execute/async`.
  4. The agent tests the app by using it with real WebDriver input and reports whether it works.
  5. Failed checks and errors go back to the model. The tester's findings are added when a check failed too, since a
     small tester can be wrong.
  The report also gives how often the tester's verdict agrees with the checks.
- Each run reports the WebDriver commands it used, and those that failed, on that remote end.
- **Local pages only:** the start URL and the `navigate` action are limited to `127.0.0.1` / `localhost` (the
  bridge's apps and fixtures, a local dev server). It is a test and benchmark tool, not for live sites. The browser
  is not disguised: no user-agent changes, and `navigator.webdriver` stays as the driver sets it.

```sh
node scripts/webdriver-agent.mjs --smoke --model models/Qwen3.5-0.8B-Q8_0.gguf            # chromedriver from tools/ or PATH
node scripts/webdriver-agent.mjs --codegen --endpoint http://127.0.0.1:8091 [--driver safaridriver | --webdriver-url http://127.0.0.1:4444]
node scripts/webdriver-agent.mjs --goal "…" --url http://127.0.0.1:<port>/… --endpoint …   # local pages only
```

`test/webdriver-agent.test.js` uses a scripted model to test the snapshot, an agent episode (type, select, check,
submit, done), the task checks and a fix round. It needs a chromedriver that matches the installed Chrome, for example
`npx @puppeteer/browsers install chromedriver@<version>` in `tools/`, or `LLM_WASM_WEBDRIVER_URL` pointing to a
running remote end. Without one, the test is skipped.
