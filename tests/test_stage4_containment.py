"""Unit tests for Stage 4 containment detection (ISSUE-014)."""

import logging

from src.common.types import BoundingBox, EnrichedUIElement, StyleHints, TextRegion
from src.vision.stage3_fusion import orphans_to_text_blocks
from src.vision.stage4_containment import (
    build_containment_tree,
    classify_overlap,
    detect_cycles,
    find_parents,
)


def _el(eid: str, etype: str, x: float, y: float, w: float, h: float) -> EnrichedUIElement:
    return EnrichedUIElement(id=eid, type=etype, bounds=BoundingBox(x, y, w, h), style_hints=StyleHints())


def test_nested_button_card_container():
    container = _el("cont", "container", 0, 0, 600, 400)
    card = _el("card", "card", 50, 50, 300, 200)
    button = _el("btn", "button", 80, 180, 100, 40)

    parents = find_parents([container, card, button])
    assert parents == {"cont": None, "card": "cont", "btn": "card"}

    root = build_containment_tree([container, card, button], (600, 400))
    assert root.id == "cont"
    assert [c.id for c in root.children] == ["card"]
    assert [c.id for c in root.children[0].children] == ["btn"]
    assert root.children[0].children[0].parent_id == "card"


def test_two_non_overlapping_buttons_in_card_are_siblings():
    card = _el("card", "card", 0, 0, 300, 200)
    b1 = _el("b1", "button", 20, 120, 100, 40)
    b2 = _el("b2", "button", 140, 120, 100, 40)

    root = build_containment_tree([card, b1, b2], (300, 200))
    assert root.id == "card"
    assert [c.id for c in root.children] == ["b1", "b2"]


def test_half_overlapping_element_fails_0_8_threshold():
    cont = _el("cont", "container", 0, 0, 200, 200)
    half = _el("box", "button", 150, 50, 100, 40)  # only 50% inside cont
    parents = find_parents([cont, half], threshold=0.8)
    assert parents["box"] is None


def test_orphaned_text_blocks_participate_in_containment():
    card = _el("card", "card", 20, 20, 300, 200)
    orphans = [TextRegion(text="Orphan label", bounds=BoundingBox(40, 50, 120, 20))]
    blocks = orphans_to_text_blocks(orphans, taken_ids=[card.id])

    root = build_containment_tree([card, *blocks], (400, 300))
    assert root.id == "card"
    assert len(root.children) == 1
    assert root.children[0].type == "text_block"
    assert root.children[0].text == "Orphan label"


def test_multiple_natural_roots_are_wrapped_in_synthetic_root():
    navbar = _el("nav", "navbar", 0, 0, 1280, 64)
    main = _el("main", "section", 0, 64, 1280, 656)
    c1 = _el("c1", "card", 40, 100, 300, 200)
    c2 = _el("c2", "card", 380, 100, 300, 200)

    root = build_containment_tree([navbar, main, c1, c2], (1280, 720))
    assert root.id == "root"
    assert root.type == "container"
    assert root.parent_id is None
    assert [c.id for c in root.children] == ["nav", "main"]
    assert all(c.parent_id == "root" for c in root.children)
    assert [c.id for c in root.children[1].children] == ["c1", "c2"]


def test_empty_elements_returns_synthetic_root():
    root = build_containment_tree([], (800, 600))
    assert root.id == "root"
    assert root.bounds.w == 800.0 and root.bounds.h == 600.0
    assert root.children == []


def test_identical_bounding_boxes_cycle_resolves_to_siblings_and_logs(caplog):
    outer = _el("outer", "section", 0, 0, 500, 400)
    a = _el("dup_a", "card", 50, 50, 200, 150)
    b = _el("dup_b", "container", 50, 50, 200, 150)

    raw_parents = find_parents([outer, a, b])
    assert detect_cycles(raw_parents)  # a <-> b cycle before resolution

    with caplog.at_level(logging.WARNING):
        root = build_containment_tree([outer, a, b], (500, 400))

    assert root.id == "outer"
    assert {c.id for c in root.children} == {"dup_a", "dup_b"}
    assert all(c.parent_id == "outer" for c in root.children)
    assert any("dup_a" in rec.message and "dup_b" in rec.message for rec in caplog.records)

    # Verify DFS traversal terminates cleanly without infinite loop
    visited = []
    stack = [root]
    while stack:
        node = stack.pop()
        visited.append(node.id)
        stack.extend(node.children)
    assert set(visited) == {"outer", "dup_a", "dup_b"}


def test_three_identical_boxes_cycle_terminates():
    outer = _el("outer", "section", 0, 0, 500, 400)
    a = _el("a", "card", 50, 50, 200, 150)
    b = _el("b", "card", 50, 50, 200, 150)
    c = _el("c", "card", 50, 50, 200, 150)
    root = build_containment_tree([outer, a, b, c], (500, 400))
    assert root.id == "outer"
    assert {n.id for n in root.children} == {"a", "b", "c"}


def test_overlapping_non_containing_elements_are_siblings():
    outer = _el("outer", "section", 0, 0, 500, 400)
    left = _el("left", "card", 20, 50, 200, 150)
    right = _el("right", "card", 140, 50, 200, 150)  # 80x150 overlap = 40% < 80%

    assert classify_overlap(left.bounds, right.bounds) == "overlap"
    root = build_containment_tree([outer, left, right], (500, 400))
    assert root.id == "outer"
    assert [c.id for c in root.children] == ["left", "right"]
