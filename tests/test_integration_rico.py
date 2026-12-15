"""Tests for Pipeline 1 RICO Stage 1-7 integration runner (#47)."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from src.evaluation.integration_rico import (
    BEGIN_RICO_MARKER,
    END_RICO_MARKER,
    run_rico_integration,
)


class _StubVLMEngine:
    def load_model(self) -> None:
        return None

    def generate_response(self, _image, _prompt: str) -> str:
        return json.dumps([
            {
                "id": "btn_submit",
                "type": "button",
                "bounds": {"x": 40, "y": 120, "w": 200, "h": 48},
                "text": "Continue",
            },
            {
                "id": "hdr_title",
                "type": "text_block",
                "bounds": {"x": 40, "y": 32, "w": 220, "h": 36},
                "text": "Welcome",
            },
        ])


def _make_synthetic_manifest(tmp_path: Path, count: int = 20) -> Path:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for i in range(count):
        img_path = img_dir / f"rico_{i:02d}.png"
        img = Image.new("RGB", (360, 640), color=(245, 247, 250))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 32, 260, 68], fill=(30, 41, 59))
        draw.rectangle([40, 120, 240, 168], fill=(194, 120, 50))
        img.save(img_path)
        entries.append({"id": f"rico_{i:02d}", "image": str(img_path)})

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return manifest_path


def test_rico_integration_20_synthetic_images(tmp_path: Path):
    manifest_path = _make_synthetic_manifest(tmp_path, count=20)
    md_path = tmp_path / "results.md"
    md_path.write_text(
        "# Integration Test Results\n\n"
        "<!-- BEGIN_D2C_INTEGRATION -->\nexisting d2c\n<!-- END_D2C_INTEGRATION -->\n",
        encoding="utf-8",
    )

    report = run_rico_integration(
        manifest_path,
        limit=20,
        output_dir=tmp_path / "out",
        md_path=md_path,
        vlm_engine=_StubVLMEngine(),
        run_ocr=False,
    )

    assert report["evaluated_count"] == 20
    assert report["schema_valid_count"] == 20
    assert report["schema_valid_rate"] == 1.0
    assert report["non_empty_count"] == 20
    assert report["non_empty_rate"] == 1.0
    assert report["passed"] is True

    md_text = md_path.read_text(encoding="utf-8")
    assert BEGIN_RICO_MARKER in md_text
    assert END_RICO_MARKER in md_text
    assert "20/20 (100.0%)" in md_text
    assert "existing d2c" in md_text


def test_rico_integration_fewer_than_limit_records_actual_count(tmp_path: Path):
    manifest_path = _make_synthetic_manifest(tmp_path, count=3)
    md_path = tmp_path / "results.md"

    report = run_rico_integration(
        manifest_path,
        limit=20,
        output_dir=tmp_path / "out",
        md_path=md_path,
        vlm_engine=_StubVLMEngine(),
        run_ocr=False,
    )

    assert report["evaluated_count"] == 3
    assert report["schema_valid_count"] == 3
    assert report["passed"] is True
