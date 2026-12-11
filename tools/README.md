# Node Toolchain (Person 2 / Epic 16)

This directory contains standalone Node.js subprocess tools invoked by the Python ADK agents:

- `babel_validate.js` (ISSUE-037): AST parsing using `@babel/parser` with `errorRecovery: true`.
- `vite_render.mjs` (ISSUE-038): Boots Vite dev server for rendering generated React code.
- `playwright_shoot.mjs` (ISSUE-039): Headless browser screenshot capture at specified viewport.
- `react_template/` (ISSUE-053): the React project — `index.html`, `vite.config.js`, `package.json`
  and `src/{main.jsx,index.css,App.jsx}` — that generated files are staged into before rendering.
  See `src/codegen/render_project.py`.

Each tool reads JSON from stdin or arguments and prints structured JSON to stdout.

## Setup

Requires Node.js 18+.

```bash
cd tools
npm install
npm test          # node --test
```

`node_modules/` is gitignored; `package-lock.json` is committed so installs are reproducible.

## `babel_validate.js` (ISSUE-037)

Pre-render syntax gate for Loop #1 (`ValidationLoop`). It never runs the code — it only parses
it, so a broken file costs milliseconds instead of the 10–30 s a broken Vite render would burn.

```bash
echo '{"files": ["out/App.jsx", "out/Card.jsx"]}' | node tools/babel_validate.js
```

**stdin** — `{"files": ["App.jsx", "components/NavBar.jsx"]}`. Paths may be absolute or relative to
the process cwd; they are echoed back exactly as given.

**stdout**

```json
{
  "results": [
    { "file": "App.jsx", "errors": [] },
    { "file": "components/NavBar.jsx",
      "errors": [{ "line": 12, "col": 5, "message": "Unexpected token, expected \"jsxTagEnd\"", "code": "MissingJsxClosingTag" }] }
  ]
}
```

- `line` is 1-based; `col` is converted to 1-based (Babel's `loc.column` is 0-based).
- `code` is Babel's machine-readable `reasonCode`. `JSXValidatorAgent` (ISSUE-035) classifies
  errors as auto-fixable vs needs-model from `code`, never by parsing message strings.
- The trailing `(line:col)` suffix is stripped from `message`, since both are separate fields.
- Unreadable files are reported as `{line: 0, col: 0, code: "FileReadError"}` (line 0 = "not a
  source location") instead of crashing the batch.

**Exit codes**

| Code | Meaning |
| --- | --- |
| `0` | No syntax errors in any file |
| `1` | At least one file reported one or more errors (or could not be read) |
| `2` | Invalid invocation — unparsable stdin JSON, bad `files` shape, or an **empty** `files` array. Diagnostic on stderr, nothing on stdout. |

An empty `files` array exits `2` on purpose: zero generated files is always an upstream bug, and
a syntax gate must fail loudly rather than report a clean batch.

From Python (`JSXValidatorAgent`, ISSUE-035):

```python
proc = await asyncio.create_subprocess_exec(
    "node", "tools/babel_validate.js",
    stdin=asyncio.subprocess.PIPE,
    stdout=asyncio.subprocess.PIPE,
    stderr=asyncio.subprocess.PIPE,
)
stdout, stderr = await proc.communicate(json.dumps({"files": paths}).encode())
report = json.loads(stdout) if proc.returncode in (0, 1) else None
```

### Known limitation: `errorRecovery` is partial

`errorRecovery: true` reports **every recoverable** error in one pass (duplicate declarations,
bad escapes, strict-mode violations, …). Structural failures — an unclosed JSX tag, a stray `}`
— abort the parse, so only the first such error is returned for that file. This is Babel
behaviour, not a tool bug; it is why `RepairAgent` (ISSUE-036) is expected to converge across a
few validate → repair iterations rather than fixing everything at once.

**Tests** — `tools/test/babel_validate.test.mjs` (the tool's own suite, run by `npm test`) and
`tests/test_babel_validate.py` (the Python-side contract: stdin/stdout/exit codes as
`JSXValidatorAgent` sees them, part of the repo's single `pytest` run, skipped when Node or
`tools/node_modules` is absent).

## `vite_render.mjs` (ISSUE-038)

Boots a Vite dev server for a generated project and hands back a URL (Loop #2, `BrowserRenderAgent`
in ISSUE-040 drives it).

```bash
printf '%s\n' '{"project_dir": "tools/.render"}' | node tools/vite_render.mjs
```

**stdin** — one JSON line: `{"project_dir": "...", "timeout_ms": 60000, "port": 5173}`. `port` is
optional; 5173 is tried first and the next free port is used if it is taken (`strictPort: false`).
The pipe must stay **open** for as long as the server is wanted: closing stdin is how the caller
says "done", and it is also why a crashed Python process cannot leave a server behind.

**stdout** — one line. On success the process **stays alive** for as long as the caller needs the
server:

```json
{"url": "http://127.0.0.1:5173/", "port": 5173, "modules": 4, "boot_ms": 1088}
```

On failure it prints the error and exits:

```json
{"error": "/src/App.jsx does not compile: ... Unterminated JSX contents. (1:55)", "module": "/src/App.jsx", "stderr": "..."}
```

| case | exit |
| --- | --- |
| server up, every module compiles | 0 (process stays alive) |
| a module fails to transform | 1 |
| no `index.html`, missing dir, vite not installed | 1 |
| invalid JSON / no `project_dir` | 2 |

**Four things worth knowing, all measured**

1. **Vite runs in-process** (`createServer`), not as a spawned `npx vite`. There is no child, no
   process group and no `taskkill /T`: the server's lifetime *is* this process's lifetime.
2. **Vite answering `/` with 200 does not mean the project compiles.** A broken component still
   serves a 200 root — the failure only appears when that module is requested. So after boot the
   tool calls `server.transformRequest()` on every `.jsx`/`.tsx`/`.css` in the project and reports
   the first failure as the compile error. This also catches a stylesheet that cannot resolve its
   `@import`, which used to boot cleanly and render an unstyled page.
3. **The compile check poisons the module graph unless it is invalidated.** Transforming modules
   before Vite's dependency optimizer settles memoizes a stale `?v=` hash; the page then loads,
   every dependency request 504s ("Outdated Optimize Dep"), and React never mounts — a blank page
   produced by the check that exists to prevent blank pages. `server.moduleGraph.invalidateAll()`
   after the check is what keeps the first real request correct, and a test pins it.
4. **A render root must live under `tools/`.** `@vitejs/plugin-react` and `tailwindcss` resolve by
   walking up to `tools/node_modules`; outside it the page renders *unstyled* instead of failing.
   `render_project.stage_project()` refuses a root elsewhere for exactly this reason.

**Lifecycle** — the server stops when stdin closes, on `SIGTERM`/`SIGINT`, or when the parent
process disappears (a one-second `ppid` watch, so a crashed orchestrator cannot leave it behind).

**Tests** — `tools/test/vite_render.test.mjs` (`npm test`) covers the contract, the refusals and
criterion 3; `tests/test_vite_render.py` covers the Python seam ISSUE-040 uses (one JSON line,
stdin held open, then a clean shutdown). Both skip when `tools/node_modules/vite` is absent.

## `playwright_shoot.mjs` (ISSUE-039)

Photographs whatever `vite_render.mjs` is serving, at an exact viewport.

```bash
echo '{"url":"http://127.0.0.1:42549/","viewport_width":1280,"viewport_height":800,"output_path":"shot.png"}' \
  | node tools/playwright_shoot.mjs
```

**stdout**

```json
{"screenshot_path": "/abs/shot.png", "width": 1280, "height": 800, "bytes": 5040, "navigation_ms": 718}
```

| case | exit |
| --- | --- |
| page settled, PNG written at the requested size | 0 |
| navigation never settles | 1, `{"error": "timeout"}`, **no file** |
| the written PNG is not the requested size | 1 |
| missing `url` / `output_path`, bad viewport, invalid JSON | 2 |

**Why `networkidle` is not enough** — React renders after the bundle runs, and a webfont can swap in
after the network goes quiet. The tool waits for `networkidle`, then `document.fonts.ready`, then
two animation frames, with `reducedMotion: "reduce"` and `animations: "disabled"`: two runs over the
same project produce **byte-identical** files (asserted in both test suites). The comparison stage
scores images, so a screenshot that flickers would read as visual regression.

**Worst case is about 4 × `timeout_ms`** — up to three navigations, each with its own mount wait
(the default is 60 s, so ~2 minutes). Whoever calls this (ISSUE-040) must allow for that, or bound
`timeout_ms` and treat the timeout as a failed iteration.

**A failed run never writes to `output_path`.** The blank frame is kept for debugging as
`<output>.blank.png` and reported under `debug_path`, so a caller that checks "does the file exist?"
instead of the exit code cannot score an empty page. The same rule deletes a stale file at
`output_path` before the run starts.

**The reported size is the file's own** — the PNG's IHDR chunk is parsed after writing; a mismatch
is an error rather than a silently scaled score downstream. A stale file at `output_path` is
deleted *before* the run, so a previous attempt can never be mistaken for this one.

**Tests** — `tools/test/playwright_shoot.test.mjs` (`npm test`, needs
`npx playwright install chromium`) and `tests/test_playwright_shoot.py`, which runs the two tools
together on a real project and asserts the files are byte-identical across runs.

### `collect_boxes` (ISSUE-041)

`playwright_shoot.mjs` accepts `"collect_boxes": true` and then returns, next to the usual fields:

```json
{"boxes": {"header": {"x": 0, "y": 0, "w": 1280, "h": 64}}, "box_count": 1, "duplicate_ids": []}
```

One box per `[data-uir-id]`, in document coordinates, read from the same page load as the screenshot.
A `display:none` node is a zero box (it is still a node); an id used twice keeps the first element and
is listed in `duplicate_ids`. A request without the flag returns exactly what it returned before.
