"""Tests for Stage 2A deterministic OpenCV refinement."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.common.types import BoundingBox
from src.evaluation.stage2a_iou import match_predictions_to_gt
from src.vision.geometry import iou
from src.vision.stage2a_cv_refine import refine_elements
from src.vision.stage2a_vlm import (
    parse_screentag_to_raw_elements,
    validate_and_filter_elements,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"

# Actual ScreenVLM raw output captured on tests/fixtures/cards_page.png
_CARDS_SCREENVLM_RAW = (
    "<screentag>"
    "<Text><loc_16><loc_21><loc_28><loc_26></Text>"
    "<Text><loc_25><loc_81><loc_47><loc_86></Text>"
    "<Image><loc_31><loc_120><loc_157><loc_381></Image>"
    "<Image><loc_181><loc_120><loc_307><loc_381></Image>"
    "</screentag>"
)


def test_refine_cards_page_recovers_and_relabels_all_gt():
    img = Image.open(FIXTURES / "cards_page.png").convert("RGB").resize((1280, 800), Image.LANCZOS)
    rgb = np.asarray(img, dtype=np.uint8)
    raw = parse_screentag_to_raw_elements(_CARDS_SCREENVLM_RAW, 1280, 800)
    vlm = validate_and_filter_elements(raw, 1280, 800)

    s = 0.8
    gt = [("header", BoundingBox(0, 0, 1280, 80))]
    for i in range(3):
        cx = (100 + i * 480) * s
        gt += [
            ("card", BoundingBox(cx, 192, 320, 416)),
            ("image", BoundingBox(cx + 20, 212, 280, 160)),
            ("button", BoundingBox(cx + 20, 512, 280, 60)),
        ]

    refined, report = refine_elements(vlm, rgb)
    preds = [(e.type, e.bounds) for e in refined if e.type != "text_block"]
    matched = match_predictions_to_gt(gt, preds, iou_threshold=0.50)

    assert report.relabeled == 2  # both cards initially emitted as "image"
    assert matched["tp_50"] == len(gt)
    assert float(np.mean(matched["gt_ious"])) >= 0.90

    type_hits = 0
    for gt_type, g_box in gt:
        best = max((e for e in refined if e.type != "text_block"), key=lambda e: iou(e.bounds, g_box))
        if iou(best.bounds, g_box) >= 0.50 and best.type == gt_type:
            type_hits += 1
    assert type_hits == len(gt)


def test_refine_landing_page_cv_only_matches_all_gt():
    rgb = np.asarray(Image.open(FIXTURES / "landing_page.png").convert("RGB"), dtype=np.uint8)
    gt_data = json.loads((FIXTURES / "landing_page_gt.json").read_text(encoding="utf-8"))
    gt = [(item["type"], BoundingBox(**item["bounds"])) for item in gt_data["elements"]]

    refined, report = refine_elements([], rgb)
    preds = [(e.type, e.bounds) for e in refined]
    matched = match_predictions_to_gt(gt, preds, iou_threshold=0.50)

    assert report.added == len(refined)
    assert matched["tp_50"] == len(gt)
    assert float(np.mean(matched["gt_ious"])) >= 0.95

    type_hits = 0
    for gt_type, g_box in gt:
        best = max(refined, key=lambda e: iou(e.bounds, g_box))
        if iou(best.bounds, g_box) >= 0.50 and best.type == gt_type:
            type_hits += 1
    assert type_hits == len(gt)
