"""Unit tests for Stage 5 layout annotation (ISSUE-017)."""

from src.common.types import BoundingBox, StyleHints, UIRNode
from src.vision.stage5_layout import (
    annotate_layout,
    classify_align,
    classify_direction,
    classify_justify,
    estimate_gap,
)


def test_three_horizontal_buttons_classify_as_row():
    boxes = [
        BoundingBox(10, 20, 80, 40),
        BoundingBox(110, 22, 80, 40),
        BoundingBox(210, 21, 80, 40),
    ]
    assert classify_direction(boxes) == "row"


def test_three_vertical_fields_classify_as_column():
    boxes = [
        BoundingBox(20, 10, 240, 40),
        BoundingBox(21, 70, 240, 40),
        BoundingBox(19, 130, 240, 40),
    ]
    assert classify_direction(boxes) == "column"


def test_2x3_grid_classifies_as_grid():
    boxes = [
        BoundingBox(col * 220, row * 180, 200, 150)
        for row in range(2)
        for col in range(3)
    ]
    assert classify_direction(boxes) == "grid"


def test_single_child_and_empty_classify_as_none():
    assert classify_direction([]) == "none"
    assert classify_direction([BoundingBox(0, 0, 100, 40)]) == "none"


def test_gap_estimation_small_medium_large():
    # Default calibrated thresholds (11, 37, 91)
    assert estimate_gap([BoundingBox(i * 84, 10, 80, 30) for i in range(5)], "row") == "none"
    assert estimate_gap([BoundingBox(i * 96, 10, 80, 30) for i in range(5)], "row") == "small"
    assert estimate_gap([BoundingBox(i * 128, 10, 80, 30) for i in range(5)], "row") == "medium"
    assert estimate_gap([BoundingBox(i * 180, 10, 80, 30) for i in range(5)], "row") == "large"

    # Explicit (4, 12, 28) thresholds
    small_row = [BoundingBox(i * 86, 10, 80, 30) for i in range(5)]  # 6px gap
    med_row = [BoundingBox(i * 104, 10, 80, 30) for i in range(5)]   # 24px gap
    large_row = [BoundingBox(i * 112, 10, 80, 30) for i in range(5)] # 32px gap
    assert estimate_gap(small_row, "row", thresholds=(4, 12, 28)) == "small"
    assert estimate_gap(med_row, "row", thresholds=(4, 12, 28)) == "medium"
    assert estimate_gap(large_row, "row", thresholds=(4, 12, 28)) == "large"


def test_align_start_center_end_stretch():
    top_aligned = [
        BoundingBox(0, 10, 80, 30),
        BoundingBox(100, 10, 80, 50),
        BoundingBox(200, 10, 80, 40),
    ]
    center_aligned = [
        BoundingBox(0, 20, 80, 20),   # cy=30
        BoundingBox(100, 10, 80, 40), # cy=30
        BoundingBox(200, 15, 80, 30), # cy=30
    ]
    bottom_aligned = [
        BoundingBox(0, 20, 80, 30),   # bottom=50
        BoundingBox(100, 0, 80, 50),  # bottom=50
        BoundingBox(200, 10, 80, 40), # bottom=50
    ]
    varied = [
        BoundingBox(0, 0, 80, 20),
        BoundingBox(100, 25, 80, 35),
        BoundingBox(200, 5, 80, 70),
    ]
    assert classify_align(top_aligned, "row") == "start"
    assert classify_align(center_aligned, "row") == "center"
    assert classify_align(bottom_aligned, "row") == "end"
    assert classify_align(varied, "row") == "stretch"


def test_justify_between_center_start_end():
    parent = BoundingBox(0, 0, 500, 60)
    between = [
        BoundingBox(0, 10, 80, 40),
        BoundingBox(210, 10, 80, 40),
        BoundingBox(420, 10, 80, 40),
    ]
    centered = [
        BoundingBox(140, 10, 80, 40),
        BoundingBox(280, 10, 80, 40),
    ]
    at_start = [
        BoundingBox(10, 10, 80, 40),
        BoundingBox(100, 10, 80, 40),
    ]
    at_end = [
        BoundingBox(310, 10, 80, 40),
        BoundingBox(400, 10, 80, 40),
    ]
    assert classify_justify(between, "row", parent) == "between"
    assert classify_justify(centered, "row", parent) == "center"
    assert classify_justify(at_start, "row", parent) == "start"
    assert classify_justify(at_end, "row", parent) == "end"


def test_annotate_layout_sets_fields_and_reorders_children():
    c2 = UIRNode(id="b2", type="button", bounds=BoundingBox(200, 10, 80, 40), style_hints=StyleHints())
    c1 = UIRNode(id="b1", type="button", bounds=BoundingBox(10, 10, 80, 40), style_hints=StyleHints())
    root = UIRNode(
        id="row",
        type="container",
        bounds=BoundingBox(0, 0, 400, 60),
        style_hints=StyleHints(),
        children=[c2, c1],
    )
    annotate_layout(root)
    assert root.direction == "row"
    assert root.gap == "large"  # 110px > 91px
    assert [c.id for c in root.children] == ["b1", "b2"]
