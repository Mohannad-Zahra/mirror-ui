"""
Unit tests for data types and schemas in src.common.types.
"""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

from src.common.structural_signature import compute_signature
from src.common.types import (
    BoundingBox,
    EnrichedUIElement,
    RepeatedPattern,
    StyleHints,
    UIElement,
    Stage1Result,
    Stage2AResult,
    TextRegion,
    UIRNode,
)

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "docs" / "schemas" / "ui_tree.schema.json").read_text(encoding="utf-8"))
EXAMPLE = ROOT / "docs" / "schemas" / "examples" / "login_form" / "ui_tree.json"


def test_bounding_box_to_dict():
    box = BoundingBox(x=10.1234, y=20.5678, w=100.0, h=50.0)
    d = box.to_dict()
    assert d == {"x": 10.12, "y": 20.57, "w": 100.0, "h": 50.0}


def test_style_hints_to_dict():
    style = StyleHints(background="#ffffff", border="1px solid #ccc", rounded="md", shadow=None)
    d = style.to_dict()
    assert d["background"] == "#ffffff"
    assert d["border"] == "1px solid #ccc"
    assert d["rounded"] == "md"
    assert d["shadow"] is None


def test_ui_element_to_dict():
    box = BoundingBox(x=0, y=0, w=100, h=40)
    style = StyleHints(background="#007bff")
    elem = UIElement(id="btn_1", type="button", bounds=box, style_hints=style)
    d = elem.to_dict()
    assert d["id"] == "btn_1"
    assert d["type"] == "button"
    assert d["bounds"]["w"] == 100
    assert d["style_hints"]["background"] == "#007bff"


def test_stage1_result_to_dict():
    res = Stage1Result(
        normalized_image_path="test.png",
        input_type="screenshot",
        resize_ratio=0.8,
        original_size=(1600, 1200),
        normalized_size=(1280, 960),
    )
    d = res.to_dict()
    assert d["input_type"] == "screenshot"
    assert d["resize_ratio"] == 0.8
    assert d["original_size"] == [1600, 1200]
    assert d["normalized_size"] == [1280, 960]


def test_stage2a_result_to_dict():
    box = BoundingBox(x=10, y=20, w=30, h=40)
    elem = UIElement(id="elem_0", type="card", bounds=box, style_hints=StyleHints())
    res = Stage2AResult(elements=[elem], status="success", error_message=None)
    d = res.to_dict()
    assert d["status"] == "success"
    assert d["element_count"] == 1
    assert len(d["elements"]) == 1


def test_ui_element_to_dict_unchanged_keys():
    """UIElement stays the pure Stage 2A shape (no layout/text fields)."""
    elem = UIElement(id="a", type="card", bounds=BoundingBox(0, 0, 1, 1), style_hints=StyleHints())
    assert set(elem.to_dict()) == {"id", "type", "bounds", "style_hints"}


def test_text_region_to_dict():
    tr = TextRegion(text="Login", bounds=BoundingBox(1, 2, 3, 4))
    assert tr.to_dict() == {"text": "Login", "bounds": {"x": 1, "y": 2, "w": 3, "h": 4}, "confidence": None}
    assert TextRegion("a", BoundingBox(0, 0, 1, 1), 0.9).to_dict()["confidence"] == 0.9


def test_enriched_element_extends_ui_element():
    el = EnrichedUIElement(
        id="c", type="card", bounds=BoundingBox(0, 0, 10, 10), style_hints=StyleHints(),
        text="Hi", child_text_nodes=[TextRegion("Hi", BoundingBox(1, 1, 2, 2), 0.8)],
    )
    d = el.to_dict()
    assert isinstance(el, UIElement)
    assert d["text"] == "Hi" and d["child_text_nodes"][0]["text"] == "Hi"
    assert {"id", "type", "bounds", "style_hints"} <= set(d)


def test_from_enriched_carries_fields():
    el = EnrichedUIElement(
        id="b", type="button", bounds=BoundingBox(5, 5, 20, 10),
        style_hints=StyleHints(background="#fff"), text="Go",
    )
    node = UIRNode.from_enriched(el)
    assert (node.id, node.type, node.text) == ("b", "button", "Go")
    assert node.bounds is el.bounds and node.style_hints is el.style_hints
    assert node.children == [] and node.parent_id is None and node.repeated_pattern is None


def test_uirnode_fields_match_schema():
    """Every schema field has a UIRNode field, and vice versa."""
    base = SCHEMA["$defs"]["UIRNodeBase"]
    names = {f.name for f in dataclasses.fields(UIRNode)}
    assert names == set(base["properties"])
    assert names == set(base["required"])


def test_login_example_round_trips_and_validates():
    doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    root = UIRNode.from_dict(doc["root"])
    out = dict(doc)
    out["root"] = root.to_dict()
    assert out == doc
    Draft202012Validator(SCHEMA).validate(out)


def test_default_node_is_schema_valid():
    node = UIRNode(id="root", type="container", bounds=BoundingBox(0, 0, 100, 100), style_hints=StyleHints())
    doc = {
        "schema_version": "1.0.0", "modality": "screenshot",
        "image_dimensions": {"width": 100, "height": 100}, "root": node.to_dict(),
    }
    Draft202012Validator(SCHEMA).validate(doc)


def test_repeated_pattern_round_trip():
    rp = RepeatedPattern(instance_count=3, suggested_component_name="Card", variable_props=["title"])
    assert RepeatedPattern.from_dict(rp.to_dict()) == rp
    assert rp.to_dict()["is_repeated"] is True


def test_signature_agrees_with_serialized_tree():
    doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert compute_signature(UIRNode.from_dict(doc["root"]).to_dict()) == compute_signature(doc["root"])


def test_issue_import_command():
    r = subprocess.run(
        [sys.executable, "-c", "from src.types import UIRNode, TextRegion, EnrichedUIElement"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr


def test_legacy_entrypoints_import():
    r = subprocess.run(
        [sys.executable, "-c", "import src.stage1_preprocessing, src.stage2a_vlm, src.pipeline"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
