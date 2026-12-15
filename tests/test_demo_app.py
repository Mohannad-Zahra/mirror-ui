"""Tests for minimalist Gradio demo UI and stage callbacks (#53)."""

import zipfile
from pathlib import Path

from src.demo.app import build_demo, iter_pipeline_events

FIXTURE_IMAGE = Path(__file__).resolve().parent / "fixtures" / "cards_page.png"


def test_iter_pipeline_events_mock_mode_streams_and_bundles(tmp_path: Path):
    updates = list(
        iter_pipeline_events(
            FIXTURE_IMAGE,
            profile_name="laptop",
            modality_override="wireframe",
            mock_llm=True,
            render=False,
            work_root=tmp_path,
        )
    )

    assert len(updates) >= 6
    assert any("Stage 1 Preprocessing" in u["feed"] for u in updates)
    assert any("Stage 2A/2B VLM + OCR" in u["feed"] for u in updates)
    assert any("CodeGen & JSX Validation" in u["feed"] for u in updates)

    final = updates[-1]
    assert final["done"] is True
    assert final["error"] is None

    overlay_path = Path(final["overlay_path"])
    assert overlay_path.exists()
    assert overlay_path.stat().st_size > 0

    assert isinstance(final["uir_tree"], dict)
    assert final["uir_tree"]["modality"] == "wireframe"
    assert "root" in final["uir_tree"]

    assert "src/App.jsx" in final["files"]
    assert "codegen_report.json" in final["files"]

    zip_path = Path(final["zip_path"])
    assert zip_path.exists()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "src/App.jsx" in names
        assert "ui_tree.json" in names
        assert "codegen_report.json" in names


def test_build_demo_instantiates():
    demo = build_demo(default_profile="laptop", mock_llm=True, render=False)
    assert demo is not None
    assert getattr(demo, "title", None) == "Mirror-UI"
