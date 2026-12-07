#!/usr/bin/env node
/**
 * babel_validate.js — ISSUE-037 (GitHub #38)
 *
 * Syntax gate for generated JSX, run before any browser render.
 *
 * Input  (stdin):  {"files": ["path/to/App.jsx", ...]}
 * Output (stdout): {"results": [{"file": "...", "errors": [{"line", "col", "message", "code"}]}]}
 *
 * Exit codes:
 *   0  every file parsed without errors
 *   1  at least one file has syntax errors (or could not be read)
 *   2  stdin was not valid JSON / not the expected shape, or the file list was empty
 *      (message on stderr, nothing on stdout)
 *
 * Notes:
 *   - `errorRecovery: true` makes Babel collect every recoverable error in `ast.errors`
 *     instead of stopping at the first. Some errors (an unclosed JSX tag, a stray brace)
 *     are still fatal and thrown; those are reported too, one per file.
 *   - `line` is 1-based (Babel's own convention). `col` is converted to 1-based so it
 *     matches what editors show.
 *   - `code` is Babel's machine-readable reasonCode (e.g. "UnterminatedJsxContent").
 *     JSXValidatorAgent (ISSUE-035) uses it to classify errors as auto-fixable vs
 *     needs-model without parsing message strings.
 *   - A file that cannot be read is reported as {line: 0, col: 0, code: "FileReadError"}
 *     rather than crashing the batch; line 0 means "not a source location".
 *   - An empty `files` array exits 2: zero generated files always signals an upstream
 *     bug, and a syntax gate must fail loudly instead of passing an empty batch.
 */
"use strict";

const fs = require("fs");
const path = require("path");
const { parse } = require("@babel/parser");

const PARSER_OPTIONS = {
  sourceType: "module", // generated components use import/export
  plugins: ["jsx"],
  errorRecovery: true,
};

/** Babel reports `(line:col)` inside the message too; line/col have their own fields. */
function cleanMessage(raw) {
  return String(raw).replace(/\s*\(\d+:\d+\)\s*$/, "");
}

function toErrorEntry(err) {
  const loc = err.loc || {};
  return {
    line: typeof loc.line === "number" ? loc.line : 0,
    col: typeof loc.column === "number" ? loc.column + 1 : 0,
    message: cleanMessage(err.message || err),
    code: err.reasonCode || err.code || null,
  };
}

function validateSource(source) {
  try {
    const ast = parse(source, PARSER_OPTIONS);
    return (ast.errors || []).map(toErrorEntry);
  } catch (err) {
    // Fatal (non-recoverable) syntax error: Babel stops and throws.
    return [toErrorEntry(err)];
  }
}

function validateFile(file) {
  let source;
  try {
    source = fs.readFileSync(path.resolve(process.cwd(), file), "utf8");
  } catch (err) {
    return {
      file,
      errors: [{ line: 0, col: 0, message: `Cannot read file: ${err.message}`, code: "FileReadError" }],
    };
  }
  // @babel/parser throws on a UTF-8 BOM at column 0; editors and some generators emit one.
  if (source.charCodeAt(0) === 0xfeff) source = source.slice(1);
  return { file, errors: validateSource(source) };
}

function fail(message) {
  process.stderr.write(`babel_validate: ${message}\n`);
  process.exit(2);
}

function main(rawInput) {
  let request;
  try {
    request = JSON.parse(rawInput);
  } catch (err) {
    fail(`stdin is not valid JSON (${err.message}). Expected {"files": ["a.jsx", ...]}`);
  }
  if (!request || typeof request !== "object" || Array.isArray(request) ||
      !Array.isArray(request.files) || !request.files.every((f) => typeof f === "string" && f.length > 0)) {
    fail('stdin must be an object with a non-empty-string "files" array, e.g. {"files": ["App.jsx"]}');
  }
  if (request.files.length === 0) {
    fail('"files" is empty: no generated files to validate, refusing to report a clean batch');
  }

  const results = request.files.map(validateFile);
  process.stdout.write(JSON.stringify({ results }) + "\n");
  process.exitCode = results.some((r) => r.errors.length > 0) ? 1 : 0;
}

let input = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => (input += chunk));
process.stdin.on("end", () => main(input));
