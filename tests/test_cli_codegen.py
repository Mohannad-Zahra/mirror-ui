"""Tests for run_codegen_pipeline.py CLI entry point (#49)."""

import json
import subprocess
import sys
from pathlib import Path

import run_codegen_pipeline
from src.observability import tracing


def test_cli_help_exits_zero():
    proc = subprocess.run(
        [sys.executable, "run_codegen_pipeline.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--input" in proc.stdout
    assert "--profile" in proc.stdout
    assert "--debug-trace" in proc.stdout


def test_cli_mock_llm_generates_dist_and_trace(tmp_path: Path):
    out_dir = tmp_path / "dist"
    trace_path = tmp_path / "trace.json"
    tracing.reset()
    try:
        code = run_codegen_pipeline.main([
            "--input", "tests/fixtures/uir_samples/01_login_form.json",
            "--output", str(out_dir),
            "--mock-llm",
            "--no-render",
            "--debug-trace", str(trace_path),
        ])
    finally:
        tracing.reset()

    assert code == 0
    assert (out_dir / "src" / "App.jsx").exists()
    assert (out_dir / "codegen_report.json").exists()
    report = json.loads((out_dir / "codegen_report.json").read_text(encoding="utf-8"))
    assert report["exit_code"] == 0

    assert trace_path.exists()
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace["service"] == "mirror-ui"
    span_names = {s["name"] for s in trace["spans"]}
    assert {
        "IngestionAgent",
        "ComponentizationAgent",
        "CodeGenAgent",
        "JSXValidatorAgent",
        "OutputAssemblyAgent",
    }.issubset(span_names)


def test_cli_exits_one_on_missing_or_invalid_uir(tmp_path: Path):
    missing = tmp_path / "does_not_exist.json"
    assert run_codegen_pipeline.main([
        "--input", str(missing),
        "--output", str(tmp_path / "out_missing"),
        "--mock-llm",
        "--no-render",
    ]) == 1

    invalid = tmp_path / "invalid_uir.json"
    invalid.write_text(json.dumps({"bad": "uir"}), encoding="utf-8")
    assert run_codegen_pipeline.main([
        "--input", str(invalid),
        "--output", str(tmp_path / "out_invalid"),
        "--mock-llm",
        "--no-render",
    ]) == 1


def test_cli_exits_one_on_forced_syntax_failure(tmp_path: Path):
    async def _failing_validator(paths, cwd=None):
        return {
            p: [{"message": "Unexpected token", "line": 1, "column": 1}]
            for p in paths
        }

    code = run_codegen_pipeline.main(
        [
            "--input", "tests/fixtures/uir_samples/01_login_form.json",
            "--output", str(tmp_path / "out_fail"),
            "--mock-llm",
            "--no-render",
            "--no-loops",
        ],
        validator=_failing_validator,
    )
    assert code == 1
