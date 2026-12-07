# Node Toolchain (Person 2 / Epic 16)

This directory contains standalone Node.js subprocess tools invoked by the Python ADK agents:

- `babel_validate.js` (ISSUE-037): AST parsing using `@babel/parser` with `errorRecovery: true`.
- `vite_render.mjs` (ISSUE-038): Boots Vite dev server for rendering generated React code.
- `playwright_shoot.mjs` (ISSUE-039): Headless browser screenshot capture at specified viewport.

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

## Tests

- `tools/test/babel_validate.test.mjs` — the tool's own suite, run with `npm test`
  (`node --test`, 12 tests, no Python needed).
- `tests/test_babel_validate.py` — the Python-side contract test (stdin/stdout/exit codes as
  `JSXValidatorAgent` will see them), part of the repo's single `pytest` run. Skipped when Node
  or `tools/node_modules` is absent.
