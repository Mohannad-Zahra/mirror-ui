"""
Python-side contract tests for tools/babel_validate.js (ISSUE-037).

The tool's own behaviour is covered by `tools/test/babel_validate.test.mjs` (`npm test`).
This file only pins the wire contract that `JSXValidatorAgent` (ISSUE-035) depends on:
stdin shape, stdout shape, and exit codes — driven through a real subprocess, the way the
ADK agent will call it.

Skipped when Node.js or `tools/node_modules/@babel/parser` is missing, so the Python suite
stays runnable without the Node toolchain. Install it with:  cd tools && npm install
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).parent.parent / "tools"
TOOL = TOOLS_DIR / "babel_validate.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(
    NODE is None or not (TOOLS_DIR / "node_modules" / "@babel" / "parser").exists() or not TOOL.exists(),
    reason="Node.js and/or tools/node_modules/@babel/parser not installed (cd tools && npm install)",
)

VALID_JSX = """export default function LoginButton({ label }) {
  return <button className="rounded-md bg-blue-600 px-4 py-2 text-white">{label}</button>;
}
"""

BROKEN_JSX = """export default function X() {
  return (
    <div className="p-4">
      <p>no closing tag
    </div
  );
}
"""


def run_validator(payload, cwd):
    stdin = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run([NODE, str(TOOL)], input=stdin, capture_output=True, text=True,
                          cwd=str(cwd), timeout=60)


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "Valid.jsx").write_text(VALID_JSX, encoding="utf-8")
    (tmp_path / "Broken.jsx").write_text(BROKEN_JSX, encoding="utf-8")
    return tmp_path


def test_clean_batch_exits_zero(workspace):
    proc = run_validator({"files": ["Valid.jsx"]}, workspace)

    assert proc.returncode == 0
    assert json.loads(proc.stdout) == {"results": [{"file": "Valid.jsx", "errors": []}]}


def test_errors_exit_one_with_line_col_and_code(workspace):
    proc = run_validator({"files": ["Valid.jsx", "Broken.jsx"]}, workspace)

    assert proc.returncode == 1
    results = json.loads(proc.stdout)["results"]
    assert [r["file"] for r in results] == ["Valid.jsx", "Broken.jsx"]
    assert results[0]["errors"] == []

    error = results[1]["errors"][0]
    assert set(error) == {"line", "col", "message", "code"}
    assert error["line"] >= 1 and error["col"] >= 1
    assert error["code"], "JSXValidatorAgent classifies on `code`, so it must never be null here"


@pytest.mark.parametrize("stdin", ["not json", '{"file": "App.jsx"}', '{"files": []}', '{"files": [""]}'])
def test_bad_invocations_exit_two_with_stderr_only(stdin, workspace):
    proc = run_validator(stdin, workspace)

    assert proc.returncode == 2
    assert proc.stdout == ""
    assert proc.stderr.strip()


def test_agent_style_call_round_trip(workspace):
    """Exactly how JSXValidatorAgent invokes the tool: json.dumps in, json.loads out."""
    (workspace / "App.jsx").write_text(VALID_JSX, encoding="utf-8")
    report = json.loads(run_validator({"files": ["App.jsx", "Valid.jsx"]}, workspace).stdout)

    assert [r["errors"] for r in report["results"]] == [[], []]
