"""Tests for minimalist Gradio demo UI and stage callbacks (#53)."""

import json
import shutil
import zipfile
from pathlib import Path
from unittest.mock import patch

from src.codegen.browser_render import RenderOutcome, STATUS_RENDERED
from src.demo.app import (
    _extract_uploaded_bundle,
    build_demo,
    iter_pipeline_events,
    render_uploaded_output,
)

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

    input_preview = Path(final["input_image_path"])
    assert input_preview.exists()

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
    dl_files = final["download_files"]
    assert str(zip_path) in dl_files
    assert any(Path(p).name == "ui_tree.json" for p in dl_files)
    assert any("debug_overlay" in Path(p).name for p in dl_files)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        for required in (
            "package.json",
            "index.html",
            "vite.config.js",
            "src/main.jsx",
            "src/index.css",
            "src/App.jsx",
            "ui_tree.json",
            "codegen_report.json",
        ):
            assert required in names, f"Missing {required} in runnable bundle zip"
        pkg = json.loads(zf.read("package.json").decode("utf-8"))
        assert pkg["scripts"]["dev"] == "vite"
        assert pkg["scripts"]["build"] == "vite build"


def test_build_demo_instantiates_with_side_by_side_and_upload_tab():
    demo = build_demo(default_profile="laptop", mock_llm=True, render=False)
    assert demo is not None
    assert getattr(demo, "title", None) == "Mirror-UI"

    config = demo.get_config_file()
    labels = {c["props"].get("label") for c in config["components"]}
    assert "Uploaded Input Image" in labels
    assert "Playwright Rendered React+Tailwind Output" in labels
    assert "Upload & Preview Output" in labels
    assert "Upload Generated .zip or App.jsx" in labels
    assert "CV Refine Boxes" in labels
    assert "Download Produced Files (.zip project, ui_tree.json, overlays, render)" in labels


def test_extract_uploaded_bundle_zip_and_jsx(tmp_path: Path):
    jsx_file = tmp_path / "App.jsx"
    jsx_file.write_text("export default function App() { return <div>Hi</div>; }\n", encoding="utf-8")
    files, uir = _extract_uploaded_bundle(jsx_file)
    assert "src/App.jsx" in files
    assert uir is None

    zip_file = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_file, "w") as zf:
        zf.writestr("my-app/src/App.jsx", "export default function App() { return <div />; }\n")
        zf.writestr("my-app/src/components/Btn.jsx", "export default function Btn() { return <button />; }\n")
        zf.writestr("my-app/src/main.jsx", "// shell\n")
        zf.writestr("my-app/ui_tree.json", json.dumps({"root": {"id": "root"}}))
    files2, uir2 = _extract_uploaded_bundle(zip_file)
    assert set(files2.keys()) == {"src/App.jsx", "src/components/Btn.jsx"}
    assert uir2 == {"root": {"id": "root"}}


def test_render_uploaded_output_with_reference_metrics(tmp_path: Path):
    jsx_file = tmp_path / "App.jsx"
    jsx_file.write_text("export default function App() { return <div>Preview</div>; }\n", encoding="utf-8")

    async def _fake_render(files, *, viewport, screenshot_path, project_dir, **_kwargs):
        shutil.copyfile(FIXTURE_IMAGE, screenshot_path)
        return RenderOutcome(
            status=STATUS_RENDERED,
            stage="done",
            screenshot=Path(screenshot_path),
            width=viewport[0],
            height=viewport[1],
            viewport=viewport,
            boxes={},
            elapsed_ms=120,
        )

    with (
        patch("src.demo.app._has_playwright", return_value=True),
        patch("src.demo.app.render_page", side_effect=_fake_render),
    ):
        res = render_uploaded_output(jsx_file, FIXTURE_IMAGE, work_root=tmp_path)

    assert res["ok"] is True
    assert Path(res["screenshot_path"]).exists()
    assert len(res["metric_rows"]) == 1
    assert res["metric_rows"][0][0] == 1.0  # identical image SSIM
