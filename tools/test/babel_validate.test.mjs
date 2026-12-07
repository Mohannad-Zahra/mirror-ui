// Tests for babel_validate.js (ISSUE-037 / GitHub #38).
// Run from tools/:  npm install && npm test
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const SCRIPT = join(dirname(fileURLToPath(import.meta.url)), "..", "babel_validate.js");
const dir = mkdtempSync(join(tmpdir(), "babel-validate-"));

function fixture(name, source) {
  const path = join(dir, name);
  writeFileSync(path, source);
  return path;
}

function run(stdin) {
  const p = spawnSync(process.execPath, [SCRIPT], { input: stdin, encoding: "utf8" });
  return {
    code: p.status,
    stderr: p.stderr,
    out: p.stdout ? JSON.parse(p.stdout) : null,
  };
}

const VALID = `import React from "react";

export default function Card({ title }) {
  return (
    <div className="rounded-md p-4 shadow">
      <h2 className="text-lg font-semibold">{title}</h2>
      <button className="bg-blue-600 text-white">Sign Up</button>
    </div>
  );
}
`;

// Two *recoverable* errors (duplicate declarations on lines 3 and 5):
// with errorRecovery Babel must report both, not stop at the first.
const TWO_ERRORS = `export default function App() {
  let title = "a";
  let title = "b";
  let count = 1;
  let count = 2;
  return <div>{title}{count}</div>;
}
`;

// Unclosed tag: a fatal error, Babel throws instead of recovering.
const UNCLOSED = `export default function App() {
  return (
    <div className="p-4">
      <span>Hello
    </div>
  );
}
`;

test("valid JSX: empty errors, exit 0", () => {
  const file = fixture("Valid.jsx", VALID);
  const r = run(JSON.stringify({ files: [file] }));
  assert.equal(r.code, 0);
  assert.deepEqual(r.out, { results: [{ file, errors: [] }] });
});

test("two recoverable errors: both reported with line/col, exit 1", () => {
  const file = fixture("TwoErrors.jsx", TWO_ERRORS);
  const r = run(JSON.stringify({ files: [file] }));
  assert.equal(r.code, 1);
  const errors = r.out.results[0].errors;
  assert.equal(errors.length, 2);
  assert.deepEqual(errors.map((e) => e.line), [3, 5]);
  for (const e of errors) {
    assert.ok(e.col >= 1, "col is 1-based");
    assert.match(e.message, /already been declared/);
    assert.ok(e.code, "reasonCode is passed through");
  }
});

test("message has the trailing (line:col) suffix stripped", () => {
  const file = fixture("Suffix.jsx", TWO_ERRORS);
  const errors = run(JSON.stringify({ files: [file] })).out.results[0].errors;
  for (const e of errors) assert.doesNotMatch(e.message, /\(\d+:\d+\)\s*$/);
});

test("fatal error (unclosed tag) is reported, exit 1", () => {
  const file = fixture("Unclosed.jsx", UNCLOSED);
  const r = run(JSON.stringify({ files: [file] }));
  assert.equal(r.code, 1);
  const errors = r.out.results[0].errors;
  assert.ok(errors.length >= 1);
  assert.ok(errors[0].line >= 1);
  assert.ok(errors[0].code, "fatal errors carry a reasonCode too");
});

test("a UTF-8 BOM does not cause a syntax error", () => {
  const file = fixture("Bom.jsx", "\ufeff" + VALID);
  const r = run(JSON.stringify({ files: [file] }));
  assert.equal(r.code, 0);
  assert.deepEqual(r.out.results[0].errors, []);
});

test("multiple files: per-file results, exit 1 if any fails", () => {
  const ok = fixture("Ok.jsx", VALID);
  const bad = fixture("Bad.jsx", UNCLOSED);
  const r = run(JSON.stringify({ files: [ok, bad] }));
  assert.equal(r.code, 1);
  assert.equal(r.out.results.length, 2);
  assert.deepEqual(r.out.results[0].errors, []);
  assert.ok(r.out.results[1].errors.length >= 1);
});

test("paths are echoed back exactly as given", () => {
  const file = fixture("Echo.jsx", VALID);
  const r = run(JSON.stringify({ files: [file] }));
  assert.equal(r.out.results[0].file, file);
});

test("missing file is reported as an error entry, exit 1", () => {
  const r = run(JSON.stringify({ files: [join(dir, "nope.jsx")] }));
  assert.equal(r.code, 1);
  const err = r.out.results[0].errors[0];
  assert.equal(err.code, "FileReadError");
  assert.equal(err.line, 0, "line 0 means 'not a source location'");
  assert.equal(err.col, 0);
});

test("empty file list: exit 2, nothing on stdout", () => {
  const r = run(JSON.stringify({ files: [] }));
  assert.equal(r.code, 2);
  assert.equal(r.out, null);
  assert.match(r.stderr, /empty/);
});

test("invalid JSON on stdin: exit 2 with message on stderr", () => {
  const r = run("not json");
  assert.equal(r.code, 2);
  assert.equal(r.out, null);
  assert.match(r.stderr, /not valid JSON/);
});

test("wrong shape on stdin: exit 2", () => {
  const r = run(JSON.stringify({ file: "App.jsx" }));
  assert.equal(r.code, 2);
  assert.match(r.stderr, /"files" array/);
});

test("non-string or empty path on stdin: exit 2", () => {
  assert.equal(run(JSON.stringify({ files: [""] })).code, 2);
  assert.equal(run(JSON.stringify({ files: [42] })).code, 2);
});
