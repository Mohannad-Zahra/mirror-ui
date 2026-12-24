"""Unit tests for conditional hybrid visual re-ranker and thumbnail pipeline (#52)."""

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from src.codegen.rag.retrieval import RAGRetrievalTool, crop_node_region
from src.codegen.rag.thumbnails import (
    build_pattern_thumbnails,
    load_thumbnail_embeddings,
    wrap_pattern_for_render,
)
from src.codegen.visual_metrics import TorchDeepMetrics
from src.evaluation.rag_visual_ablation import (
    format_ablation_markdown,
    run_visual_ablation_async,
)


class _StubStore:
    def __init__(self, hits: List[Dict[str, Any]]):
        self._hits = hits
        self.last_k = None

    def query(self, text: str, k: int = 3, level=None, component_type=None, layout_direction=None):
        self.last_k = k
        return [dict(h) for h in self._hits[:k]]


def _unit_vec(vals: List[float]) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float32)
    return v / float(np.linalg.norm(v))


def test_crop_node_region_guards_and_clamping():
    img = np.zeros((40, 60, 3), dtype=np.uint8)
    assert crop_node_region(None, {"x": 0, "y": 0, "w": 20, "h": 20}) is None
    assert crop_node_region(img, None) is None
    assert crop_node_region(img, {"x": 0, "y": 0, "w": 20}) is None
    assert crop_node_region(img, {"x": 0, "y": 0, "w": 7, "h": 20}) is None
    assert crop_node_region(img, {"x": 0, "y": 0, "w": 20, "h": 7}) is None
    assert crop_node_region(img, {"x": 55, "y": 35, "w": 20, "h": 20}) is None  # clamped to 5x5

    cropped = crop_node_region(img, {"x": -4, "y": 5, "w": 24, "h": 50})
    assert cropped is not None
    assert cropped.shape == (35, 20, 3)


def test_visual_rerank_modality_gating_and_blending():
    hits = [
        {"id": "p-text-top", "score": 0.90, "level": "component", "component_type": "card",
         "layout_direction": "column", "description": "card a", "code": "<div />"},
        {"id": "p-vis-top", "score": 0.70, "level": "component", "component_type": "card",
         "layout_direction": "column", "description": "card b", "code": "<div />"},
    ]
    store = _StubStore(hits)
    thumbs = {
        "p-text-top": _unit_vec([1.0, 0.0, 0.0]),
        "p-vis-top": _unit_vec([0.0, 1.0, 0.0]),
    }
    calls = {"count": 0}

    def fake_clip(_crop: np.ndarray) -> np.ndarray:
        calls["count"] += 1
        return _unit_vec([0.0, 1.0, 0.0])

    tool = RAGRetrievalTool(
        store,
        top_k=2,
        visual_rerank=True,
        visual_alpha=0.6,
        visual_candidate_k=10,
        clip_encoder=fake_clip,
        thumbnail_embeddings=thumbs,
    )
    crop = np.zeros((24, 24, 3), dtype=np.uint8)

    for mod in ("wireframe", "sketch", None):
        out = tool.retrieve("card", top_k=2, modality=mod, image_crop=crop)
        assert out["visual_rerank_applied"] is False
        assert out["results"][0]["id"] == "p-text-top"
        assert store.last_k == 2
    assert calls["count"] == 0

    tiny_crop = np.zeros((4, 4, 3), dtype=np.uint8)
    out_tiny = tool.retrieve("card", top_k=2, modality="screenshot", image_crop=tiny_crop)
    assert out_tiny["visual_rerank_applied"] is False
    assert calls["count"] == 0

    out_ss = tool.retrieve("card", top_k=2, modality="screenshot", image_crop=crop)
    assert out_ss["visual_rerank_applied"] is True
    assert calls["count"] == 1
    assert store.last_k == 10
    assert out_ss["results"][0]["id"] == "p-vis-top"
    # p-vis-top: 0.4 * 0.70 + 0.6 * 1.0 = 0.88
    assert out_ss["results"][0]["score"] == pytest.approx(0.88, abs=1e-4)
    # p-text-top: 0.4 * 0.90 + 0.6 * 0.5 = 0.66
    assert out_ss["results"][1]["score"] == pytest.approx(0.66, abs=1e-4)


def test_wrap_pattern_for_render_variants():
    raw = wrap_pattern_for_render('<button className="px-3">{label}</button>', "comp-btn")
    assert "src/App.jsx" in raw
    assert "export default function App()" in raw["src/App.jsx"]
    assert "const label =" in raw["src/App.jsx"]

    comp = wrap_pattern_for_render(
        "export default function MediaCard({ title }) { return <div>{title}</div>; }",
        "comp-card",
    )
    assert "export default function App()" in comp["src/App.jsx"]
    assert "<MediaCard {..._previewProps} />" in comp["src/App.jsx"]


def test_build_pattern_thumbnails_sha_skip_overwrite_and_failure(tmp_path: Path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "p1.md").write_text(
        "---\nid: p-ok\nlevel: component\ncomponent_type: button\n"
        "layout_direction: none\ndescription: ok button\n---\n\n"
        "```jsx\n<button>{label}</button>\n```\n",
        encoding="utf-8",
    )
    (corpus_dir / "p2.md").write_text(
        "---\nid: p-fail\nlevel: component\ncomponent_type: badge\n"
        "layout_direction: none\ndescription: fail badge\n---\n\n"
        "```jsx\n<span>{badge}</span>\n```\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "thumbs"

    render_calls: List[str] = []

    def fake_renderer(_files: Dict[str, str], screenshot_path: Path, pid: str):
        render_calls.append(pid)
        if pid == "p-ok":
            arr = np.full((16, 16, 3), 128, dtype=np.uint8)
            screenshot_path.parent.mkdir(parents=True, exist_ok=True)
            screenshot_path.write_bytes(b"png")
            return {"ok": True, "screenshot": arr}
        return {"ok": False, "screenshot": None, "error": "compile_error"}

    def fake_encoder(_img: np.ndarray) -> np.ndarray:
        return np.array([3.0, 4.0], dtype=np.float32)

    m1 = build_pattern_thumbnails(
        corpus_dir=corpus_dir,
        out_dir=out_dir,
        renderer=fake_renderer,
        clip_encoder=fake_encoder,
    )
    assert m1["rendered_ok"] == 1
    assert m1["rendered_failed"] == 1
    assert m1["skipped"] == 0
    assert render_calls == ["p-ok", "p-fail"]

    loaded = load_thumbnail_embeddings(out_dir)
    assert list(loaded.keys()) == ["p-ok"]
    assert np.linalg.norm(loaded["p-ok"]) == pytest.approx(1.0, abs=1e-5)

    manifest_disk = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_disk["patterns"]["p-fail"]["render_ok"] is False

    render_calls.clear()
    m2 = build_pattern_thumbnails(
        corpus_dir=corpus_dir,
        out_dir=out_dir,
        renderer=fake_renderer,
        clip_encoder=fake_encoder,
        overwrite=False,
    )
    assert m2["skipped"] == 2
    assert render_calls == []

    m3 = build_pattern_thumbnails(
        corpus_dir=corpus_dir,
        out_dir=out_dir,
        renderer=fake_renderer,
        clip_encoder=fake_encoder,
        overwrite=True,
    )
    assert m3["skipped"] == 0
    assert len(render_calls) == 2

    assert load_thumbnail_embeddings(tmp_path / "missing_dir") == {}


def test_torch_deep_metrics_encode_clip_image_unit_norm():
    import torch

    class _FakeModel:
        def encode_image(self, tensor):
            return torch.tensor([[3.0, 4.0, 0.0, 0.0]], dtype=torch.float32)

    dm = TorchDeepMetrics(device="cpu")
    dm._clip_bundle = (_FakeModel(), lambda pil_img: torch.zeros((3, 224, 224), dtype=torch.float32))

    vec = dm.encode_clip_image(np.zeros((16, 16, 3), dtype=np.uint8))
    assert vec.dtype == np.float32
    assert vec.shape == (4,)
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)

    score = dm.clip(
        np.zeros((16, 16, 3), dtype=np.uint8),
        np.ones((16, 16, 3), dtype=np.uint8),
    )
    assert score == pytest.approx(1.0, abs=1e-5)


def test_rag_visual_ablation_mock_llm():
    report = asyncio.run(run_visual_ablation_async(mock_llm=True, limit=2))
    assert report["baseline"]["sample_count"] == 2
    assert report["visual_rerank"]["sample_count"] == 2
    md = format_ablation_markdown(report)
    assert "RAG Conditional Visual Re-Ranker Ablation" in md
    assert "Compilation Pass Rate (CPR)" in md


def test_wrap_all_corpus_patterns_single_export_and_valid_jsx(tmp_path: Path):
    import shutil
    from src.codegen.rag.store import load_corpus
    from src.codegen.syntax_gate import run_babel_validator

    patterns = load_corpus()
    assert len(patterns) == 37

    wrapped_paths: List[str] = []
    for pattern in patterns:
        pid = pattern["id"]
        files = wrap_pattern_for_render(pattern["code"], pid)
        assert "src/App.jsx" in files
        src = files["src/App.jsx"]

        assert src.count("export default function App") == 1, f"{pid} has wrong App export count"
        if pid == "comp-radio":
            assert "const group =" in src
        elif pid == "comp-switch":
            assert "const on =" in src
        elif pid == "comp-tab":
            assert "const tabs =" in src
        elif pid == "section-card-grid":
            assert "function Card(" in src
        elif pid in ("comp-navbar", "section-header", "section-sidebar-nav"):
            assert "links:" in src
        elif pid in ("shell-centered", "shell-landing", "shell-sidebar", "shell-topnav"):
            assert "function _PreviewApp(" in src
            for comment in ("{/* Form */}", "{/* Sidebar */}", "{/* Content */}", "{/* Header */}", "{/* Footer */}"):
                assert comment not in src

        out_file = tmp_path / f"{pid}.jsx"
        out_file.write_text(src, encoding="utf-8")
        wrapped_paths.append(str(out_file))

    babel_parser = Path(__file__).resolve().parents[1] / "tools" / "node_modules" / "@babel" / "parser"
    if shutil.which("node") and babel_parser.exists():
        results = asyncio.run(run_babel_validator(wrapped_paths))
        errors = {p: errs for p, errs in results.items() if errs}
        assert not errors, f"Babel syntax errors in wrapped corpus patterns: {errors}"
