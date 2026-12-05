"""
Unit tests for Stage 2B OCR logic (ISSUE-010). PaddleOCR is mocked, no model needed.
"""

import logging

import pytest

from src.common.types import BoundingBox, TextRegion
from src.vision.stage2b_ocr import (
    extract_text_regions,
    parse_paddle_result,
    polygon_to_bbox,
    regions_to_text_regions,
)

SQUARE = [[10, 20], [110, 20], [110, 60], [10, 60]]


class FakeEngine:
    """Minimal stand-in for PaddleOCR 3.x: predict() returns a list of dicts."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def predict(self, path):
        self.calls.append(path)
        return self.result


def paddle_result(texts, scores, polys):
    return [{"rec_texts": texts, "rec_scores": scores, "rec_polys": polys}]


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "img.png"
    path.write_bytes(b"not read by the fake engine")
    return str(path)


# --- polygon -> AABB --------------------------------------------------------


def test_polygon_to_bbox_axis_aligned():
    assert polygon_to_bbox(SQUARE) == BoundingBox(x=10, y=20, w=100, h=40)


def test_polygon_to_bbox_rotated_polygon_returns_envelope():
    rotated = [[50, 10], [90, 50], [50, 90], [10, 50]]
    assert polygon_to_bbox(rotated) == BoundingBox(x=10, y=10, w=80, h=80)


def test_polygon_to_bbox_accepts_numpy_array():
    import numpy as np

    box = polygon_to_bbox(np.array(SQUARE))
    assert (box.x, box.y, box.w, box.h) == (10, 20, 100, 40)


# --- confidence filter ------------------------------------------------------


def test_confidence_055_is_excluded():
    assert regions_to_text_regions([(SQUARE, "Hello", 0.55)]) == []


def test_confidence_060_is_included():
    out = regions_to_text_regions([(SQUARE, "Hello", 0.6)])
    assert len(out) == 1 and out[0].text == "Hello" and out[0].confidence == 0.6


def test_custom_threshold():
    assert regions_to_text_regions([(SQUARE, "Hi", 0.7)], confidence_threshold=0.8) == []


# --- exact text -------------------------------------------------------------


def test_text_is_not_modified():
    raw = [(SQUARE, "  LoGiN  now,  Sign-UP! ", 0.99)]
    assert regions_to_text_regions(raw)[0].text == "  LoGiN  now,  Sign-UP! "


# --- parsing PaddleOCR 3.x result -------------------------------------------


def test_parse_paddle_result_zips_three_lists():
    res = paddle_result(["A", "B"], [0.9, 0.8], [SQUARE, SQUARE])
    assert parse_paddle_result(res) == [(SQUARE, "A", 0.9), (SQUARE, "B", 0.8)]


@pytest.mark.parametrize("res", [[], None, [None], paddle_result([], [], [])])
def test_parse_paddle_result_empty(res):
    assert parse_paddle_result(res) == []


def test_parse_paddle_result_length_mismatch_skipped_with_warning(caplog):
    res = paddle_result(["A", "B"], [0.9], [SQUARE, SQUARE])
    with caplog.at_level(logging.WARNING):
        assert parse_paddle_result(res) == []
    assert "lengths differ" in caplog.text


def test_parse_paddle_result_skips_bad_page_keeps_good_page():
    bad = {"rec_texts": ["A"], "rec_scores": [], "rec_polys": [SQUARE]}
    good = {"rec_texts": ["B"], "rec_scores": [0.9], "rec_polys": [SQUARE]}
    assert parse_paddle_result([bad, good]) == [(SQUARE, "B", 0.9)]


# --- extract_text_regions ---------------------------------------------------


def test_extract_text_regions_end_to_end_with_fake_engine(image_file):
    engine = FakeEngine(
        paddle_result(["Login", "noise", "Sign up"], [0.98, 0.3, 0.6], [SQUARE] * 3)
    )
    regions = extract_text_regions(image_file, ocr_engine=engine)
    assert [r.text for r in regions] == ["Login", "Sign up"]
    assert all(isinstance(r, TextRegion) for r in regions)
    assert regions[0].bounds == BoundingBox(x=10, y=20, w=100, h=40)
    assert engine.calls == [image_file]


def test_extract_text_regions_no_text(image_file):
    assert extract_text_regions(image_file, ocr_engine=FakeEngine(paddle_result([], [], []))) == []


def test_extract_text_regions_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_text_regions("does_not_exist.png", ocr_engine=FakeEngine([]))


def test_stage2b_does_not_import_stage2a():
    import src.vision.stage2b_ocr as mod

    assert not hasattr(mod, "infer_elements")
    with open(mod.__file__, encoding="utf-8") as fh:
        assert "stage2a" not in fh.read().replace("Stage 2A", "")
