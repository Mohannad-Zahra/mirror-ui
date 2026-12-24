"""Unit tests for Stage 4.5 synthetic horizontal banding and parent eligibility."""

import json
from pathlib import Path

from src.common.types import BoundingBox, EnrichedUIElement, StyleHints, UIRNode
from src.vision.stage4_containment import build_containment_tree, group_horizontal_bands
from src.vision.stage5_layout import annotate_layout, classify_direction, classify_justify

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _el(eid: str, etype: str, x: float, y: float, w: float, h: float) -> EnrichedUIElement:
    return EnrichedUIElement(id=eid, type=etype, bounds=BoundingBox(x, y, w, h), style_hints=StyleHints())


def test_landing_page_gt_banding_groups_horizontal_rows():
    gt_data = json.loads((FIXTURES / "landing_page_gt.json").read_text(encoding="utf-8"))
    size = tuple(gt_data["size"])
    elements = [
        _el(f"gt_{i}", item["type"], **item["bounds"])
        for i, item in enumerate(gt_data["elements"])
    ]

    root = build_containment_tree(elements, size)
    root = group_horizontal_bands(root)
    annotate_layout(root)

    assert root.type == "container"
    assert root.direction == "column"
    assert root.justify == "start"  # vertical root must not be "between"

    # Expect: header, hero buttons band, 4-card band, form+image 2-col band, footer
    assert len(root.children) == 5
    header = root.children[0]
    hero_band = root.children[1]
    cards_band = root.children[2]
    split_band = root.children[3]
    footer = root.children[4]

    assert header.type == "header"
    assert hero_band.type == "section" and hero_band.id.startswith("band_")
    assert len(hero_band.children) == 2
    assert hero_band.direction == "row"

    assert cards_band.type == "section" and cards_band.id.startswith("band_")
    assert len(cards_band.children) == 4
    assert all(c.type == "card" for c in cards_band.children)
    assert cards_band.direction == "row"

    assert split_band.type == "section" and split_band.id.startswith("band_")
    assert len(split_band.children) == 2
    assert {c.type for c in split_band.children} == {"card", "image"}
    assert split_band.direction == "row"

    assert footer.type == "footer"


def test_banding_skips_single_child_and_overlapping_stack():
    # Single child container: untouched
    solo = UIRNode(
        id="root",
        type="container",
        bounds=BoundingBox(0, 0, 500, 400),
        style_hints=StyleHints(),
        children=[
            UIRNode(id="c0", type="card", bounds=BoundingBox(10, 10, 200, 100), style_hints=StyleHints(), parent_id="root")
        ],
    )
    group_horizontal_bands(solo)
    assert [c.id for c in solo.children] == ["c0"]

    # Overlapping vertical stack (X-overlapping, not X-separated): untouched
    stacked = UIRNode(
        id="root",
        type="container",
        bounds=BoundingBox(0, 0, 500, 400),
        style_hints=StyleHints(),
        children=[
            UIRNode(id="a", type="card", bounds=BoundingBox(20, 10, 200, 100), style_hints=StyleHints(), parent_id="root"),
            UIRNode(id="b", type="card", bounds=BoundingBox(40, 30, 200, 100), style_hints=StyleHints(), parent_id="root"),
            UIRNode(id="c", type="card", bounds=BoundingBox(20, 200, 200, 100), style_hints=StyleHints(), parent_id="root"),
        ],
    )
    group_horizontal_bands(stacked)
    assert [c.id for c in stacked.children] == ["a", "b", "c"]


def test_image_cannot_be_sole_root_and_leaf_cannot_parent_structural_sibling():
    big_img = _el("img_0", "image", 0, 0, 800, 600)
    root = build_containment_tree([big_img], (800, 600))
    assert root.type == "container"
    assert [c.id for c in root.children] == ["img_0"]

    big_btn = _el("btn_0", "button", 10, 10, 400, 200)
    card_inside = _el("card_0", "card", 30, 30, 100, 80)
    root2 = build_containment_tree([big_btn, card_inside], (500, 300))
    assert {c.id for c in root2.children} == {"btn_0", "card_0"}


def test_stage5_relaxed_grid_and_column_justify():
    # 5 cards in a 3-column incomplete grid
    boxes = [
        BoundingBox(0, 0, 100, 80),
        BoundingBox(120, 0, 100, 80),
        BoundingBox(240, 0, 100, 80),
        BoundingBox(0, 100, 100, 80),
        BoundingBox(120, 100, 100, 80),
    ]
    assert classify_direction(boxes) == "grid"

    # Vertical column touching top and bottom edges should not become "between"
    parent = BoundingBox(0, 0, 800, 600)
    col_children = [BoundingBox(0, 0, 800, 60), BoundingBox(0, 560, 800, 40)]
    assert classify_justify(col_children, "column", parent) == "start"


def test_empty_overlapping_ghost_text_block_is_pruned_before_banding():
    # Two side-by-side panels (card + image) plus an empty overlapping ghost text_block
    # over the image and an oversized empty text_block covering > 10% of the page.
    elems = [
        _el("hdr", "header", 0, 0, 1280, 64),
        _el("signup_card", "card", 40, 200, 520, 200),
        _el("hero_img", "image", 640, 200, 560, 200),
        _el("ghost_tb", "text_block", 640, 195, 560, 250),
        _el("huge_empty_tb", "text_block", 0, 450, 1000, 120),
        _el("ftr", "footer", 0, 720, 1280, 80),
    ]
    root = build_containment_tree(elems, (1280, 800))
    root = group_horizontal_bands(root)

    all_ids = []
    stack = [root]
    while stack:
        cur = stack.pop()
        all_ids.append(cur.id)
        stack.extend(cur.children)

    assert "ghost_tb" not in all_ids
    assert "huge_empty_tb" not in all_ids
    assert len(root.children) == 3  # header, band_0 (card + image), footer
    band = root.children[1]
    assert band.id.startswith("band_")
    assert band.direction == "row"
    assert {c.id for c in band.children} == {"signup_card", "hero_img"}

