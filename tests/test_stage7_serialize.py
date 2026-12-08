"""Unit tests for Stage 7 coordinate back-scaling and JSON serialization (ISSUE-023)."""

import json
from pathlib import Path

from src.codegen.ingestion import ingest_ui_tree
from src.common.types import BoundingBox, Stage1Result, StyleHints, TextRegion, UIRNode
from src.vision.stage7_serialize import back_scale, serialize_uir


def _sample_tree() -> UIRNode:
    btn = UIRNode(
        id="btn_0",
        type="button",
        bounds=BoundingBox(320.0, 100.0, 120.0, 40.0),
        style_hints=StyleHints(),
        text="Go",
        parent_id="root",
    )
    return UIRNode(
        id="root",
        type="container",
        bounds=BoundingBox(0.0, 0.0, 1280.0, 720.0),
        style_hints=StyleHints(),
        child_text_nodes=[TextRegion(text="Header", bounds=BoundingBox(40.0, 20.0, 200.0, 30.0), confidence=0.98)],
        parent_id=None,
        children=[btn],
    )


def test_back_scale_divides_by_resize_ratio():
    root = _sample_tree()
    scaled = back_scale(root, resize_ratio=0.5, image_size=(2560, 1440))
    assert scaled.children[0].bounds.x == 640.0
    assert scaled.children[0].bounds.y == 200.0
    assert scaled.children[0].bounds.w == 240.0
    assert scaled.children[0].bounds.h == 80.0
    assert scaled.child_text_nodes[0].bounds.x == 80.0
    # Original tree is unchanged
    assert root.children[0].bounds.x == 320.0


def test_back_scale_identity_at_ratio_1():
    root = _sample_tree()
    scaled = back_scale(root, resize_ratio=1.0, image_size=(1280, 720))
    assert scaled.children[0].bounds.to_dict() == {"x": 320.0, "y": 100.0, "w": 120.0, "h": 40.0}


def test_serialize_uir_writes_valid_utf8_json_accepted_by_pipeline2(tmp_path):
    root = _sample_tree()
    stage1 = Stage1Result(
        normalized_image_path=str(tmp_path / "norm.png"),
        input_type="screenshot",
        resize_ratio=0.5,
        original_size=(2560, 1440),
        normalized_size=(1280, 720),
    )
    out_path, report = serialize_uir(root, stage1, output_dir=tmp_path / "uir_out")
    assert report.ok
    p = Path(out_path)
    assert p.name == "ui_tree.json"
    raw = p.read_text(encoding="utf-8")
    assert "\n  " in raw  # indented JSON
    doc = ingest_ui_tree(p)
    assert doc["image_dimensions"] == {"width": 2560, "height": 1440}
    assert doc["root"]["children"][0]["bounds"]["x"] == 640.0
