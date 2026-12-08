"""Unit tests for Stage 5 layout annotation (ISSUE-017)."""

from src.common.types import BoundingBox
from src.vision.stage5_layout import classify_direction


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
