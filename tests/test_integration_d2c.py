"""Tests for Pipeline 2 Design2Code integration runner (#48)."""

import json
from pathlib import Path

from src.evaluation.integration_d2c import (
    BEGIN_D2C_MARKER,
    END_D2C_MARKER,
    run_d2c_integration,
)


async def _stub_validator(paths, cwd=None):
    return {p: [] for p in paths}


def _make_d2c_manifest(tmp_path: Path, count: int = 10) -> Path:
    uir_dir = Path("tests/fixtures/uir_samples")
    samples = sorted(uir_dir.glob("*.json"))[:count]
    entries = [{"id": p.stem, "uir": str(p)} for p in samples]
    manifest_path = tmp_path / "d2c_manifest.json"
    manifest_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return manifest_path


def test_d2c_integration_10_samples_mock_llm(tmp_path: Path):
    manifest_path = _make_d2c_manifest(tmp_path, count=10)
    md_path = tmp_path / "results.md"
    md_path.write_text(
        "# Integration Test Results\n\n"
        "<!-- BEGIN_RICO_INTEGRATION -->\nexisting rico\n<!-- END_RICO_INTEGRATION -->\n",
        encoding="utf-8",
    )

    report = run_d2c_integration(
        manifest_path,
        limit=10,
        profile_name="benchmark",
        mock_llm=True,
        render=False,
        enable_deep_metrics=False,
        device="cpu",
        validator=_stub_validator,
        md_path=md_path,
    )

    assert report["sample_count"] == 10
    assert report["compilation_pass_rate"] == 1.0
    assert report["passed"] is True

    md_text = md_path.read_text(encoding="utf-8")
    assert BEGIN_D2C_MARKER in md_text
    assert END_D2C_MARKER in md_text
    assert "100.0%" in md_text
    assert "existing rico" in md_text
