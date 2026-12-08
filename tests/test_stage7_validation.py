"""Unit tests for Stage 7 UIR validation (ISSUE-022)."""

import logging

from src.common.types import BoundingBox, StyleHints, UIRNode
from src.vision.stage7_serialize import validate_uir


def _node(nid: str, ntype: str = "container", parent_id=None, children=None, bounds=None) -> UIRNode:
    return UIRNode(
        id=nid,
        type=ntype,
        bounds=bounds or BoundingBox(0, 0, 100, 100),
        style_hints=StyleHints(),
        parent_id=parent_id,
        children=children or [],
    )


def test_valid_single_root_tree_passes():
    child = _node("btn", "button", parent_id="root", bounds=BoundingBox(10, 10, 80, 30))
    root = _node("root", "container", parent_id=None, children=[child], bounds=BoundingBox(0, 0, 200, 200))
    report = validate_uir(root, (200, 200))
    assert report.ok
    assert report.hard_errors == []


def test_missing_bounds_field_reports_node_id_and_field():
    bad = {"id": "n1", "type": "button", "text": None, "child_text_nodes": [],
           "style_hints": {}, "direction": "none", "gap": "none", "align": "start",
           "justify": "start", "parent_id": None, "children": [], "repeated_pattern": None}
    report = validate_uir(bad, (200, 200))
    assert not report.ok
    assert any(e.node_id == "n1" and e.field == "bounds" and e.check == "required_fields" for e in report.hard_errors)


def test_bounds_outside_image_fails():
    root = _node("root", bounds=BoundingBox(0, 0, 500, 200))
    report = validate_uir(root, (200, 200))
    assert not report.ok
    assert any(e.check == "bounds_in_image" for e in report.hard_errors)


def test_zero_roots_fails():
    n1 = _node("n1", parent_id="missing")
    report = validate_uir([n1], (200, 200))
    assert not report.ok
    assert any(e.check == "single_root" for e in report.hard_errors)


def test_two_roots_fails():
    r1 = _node("r1", parent_id=None)
    r2 = _node("r2", parent_id=None)
    report = validate_uir([r1, r2], (200, 200))
    assert not report.ok
    assert any(e.check == "single_root" for e in report.hard_errors)


def test_cycle_fails_acyclic_check():
    a = _node("a", parent_id="b")
    b = _node("b", parent_id="a")
    report = validate_uir([a, b], (200, 200))
    assert not report.ok
    assert any(e.check == "acyclic" for e in report.hard_errors)


def test_non_string_text_fails_text_type_check():
    root = _node("root")
    root.text = 123  # type: ignore[assignment]
    report = validate_uir(root, (200, 200))
    assert not report.ok
    assert any(e.check == "text_type" for e in report.hard_errors)


def test_invalid_direction_fails_direction_vocab_check():
    root = _node("root")
    root.direction = "diagonal"
    report = validate_uir(root, (200, 200))
    assert not report.ok
    assert any(e.check == "direction_vocab" for e in report.hard_errors)


def test_duplicate_ids_fails_unique_ids_check():
    c1 = _node("dup", "button", parent_id="dup")
    root = _node("dup", "container", parent_id=None, children=[c1])
    report = validate_uir(root, (200, 200))
    assert not report.ok
    assert any(e.check == "unique_ids" for e in report.hard_errors)


def test_unsupported_type_soft_normalizes_to_container_and_logs(caplog):
    root = _node("root", ntype="unsupported_type")
    with caplog.at_level(logging.WARNING):
        report = validate_uir(root, (200, 200))
    assert report.ok
    assert root.type == "container"
    assert len(report.soft_warnings) == 1
    assert any("unsupported_type" in rec.message for rec in caplog.records)
