"""Tests for Stage 2A deterministic OpenCV refinement."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.common.types import BoundingBox, StyleHints, UIElement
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


def test_refine_backfills_missing_bg_and_preserves_existing():
    rgb = np.full((300, 500, 3), (245, 247, 250), dtype=np.uint8)
    # Card 1: solid blue rectangle with no VLM background
    rgb[40:140, 40:200] = (37, 99, 235)
    # Card 2: solid green rectangle with pre-populated VLM background
    rgb[40:140, 260:420] = (22, 163, 74)

    e1 = UIElement(
        id="vlm_1",
        type="container",
        bounds=BoundingBox(42, 42, 156, 96),
        style_hints=StyleHints(background=None),
    )
    e2 = UIElement(
        id="vlm_2",
        type="container",
        bounds=BoundingBox(262, 42, 156, 96),
        style_hints=StyleHints(background="#112233"),
    )

    refined, _ = refine_elements([e1, e2], rgb)
    by_id = {e.id: e for e in refined}
    assert by_id["vlm_1"].style_hints.background == "#2563EB"
    assert by_id["vlm_2"].style_hints.background == "#112233"


def test_refine_detects_outlined_box_and_input_relabel():
    # White page with a bordered white input box (interior matches page bg)
    rgb = np.full((400, 800, 3), (255, 255, 255), dtype=np.uint8)
    x0, y0, w, h = 100, 120, 300, 30
    rgb[y0, x0:x0 + w] = (148, 163, 184)
    rgb[y0 + h - 1, x0:x0 + w] = (148, 163, 184)
    rgb[y0:y0 + h, x0] = (148, 163, 184)
    rgb[y0:y0 + h, x0 + w - 1] = (148, 163, 184)

    vlm_generic = UIElement(
        id="vlm_in",
        type="container",
        bounds=BoundingBox(x0, y0, w, h),
        style_hints=StyleHints(),
    )
    refined, report = refine_elements([vlm_generic], rgb)
    matched = next(e for e in refined if e.id == "vlm_in")
    assert matched.type == "input"
    assert report.relabeled >= 1
    assert matched.style_hints.background is not None


def test_full_width_non_header_non_footer_band_classified_as_section():
    from src.vision.stage2a_cv_refine import CVRegion, classify_regions

    # Dark full-width hero banner in the middle of the page (not top header, not bottom footer)
    hero = CVRegion(bounds=BoundingBox(0, 80, 1280, 100), color=(15, 23, 42))
    # Slightly narrower 88% wide dark banner
    sub_band = CVRegion(bounds=BoundingBox(76, 260, 1128, 60), color=(37, 99, 235))
    # Normal narrow blue button
    btn = CVRegion(bounds=BoundingBox(100, 400, 180, 44), color=(37, 99, 235))
    # Header and footer stay header / footer
    hdr = CVRegion(bounds=BoundingBox(0, 0, 1280, 64), color=(255, 255, 255))
    ftr = CVRegion(bounds=BoundingBox(0, 740, 1280, 60), color=(15, 23, 42))

    regions = [hero, sub_band, btn, hdr, ftr]
    classify_regions(regions, (1280, 800))

    assert hero.type == "section"
    assert sub_band.type == "section"
    assert btn.type == "button"
    assert hdr.type == "header"
    assert ftr.type == "footer"


def test_full_width_hero_band_recovers_full_height_across_text_and_buttons():
    from src.vision.stage2a_cv_refine import _detect_full_width_bands

    width, height = 1280, 800
    rgb = np.full((height, width, 3), (241, 245, 249), dtype=np.uint8)
    # Full-width dark hero band spanning y=64..320 (crosses the 160px band boundary)
    hero_y0, hero_y1 = 64, 320
    rgb[hero_y0:hero_y1, :] = (30, 41, 59)
    # Horizontal white headline bar crossing most of the hero width
    headline_box = BoundingBox(80, 120, 1120, 48)
    rgb[120:168, 80:1200] = (255, 255, 255)
    # Two colored buttons inside the lower half of the hero band
    btn1_box = BoundingBox(80, 230, 180, 48)
    btn2_box = BoundingBox(280, 230, 180, 48)
    rgb[230:278, 80:260] = (37, 99, 235)
    rgb[230:278, 280:460] = (22, 163, 74)

    bands = _detect_full_width_bands(rgb)
    section_bands = [b for b in bands if b.type == "section"]
    assert len(section_bands) == 1
    hb = section_bands[0].bounds
    assert hb.x == 0.0
    assert hb.y == float(hero_y0)
    assert hb.w == float(width)
    assert hb.h == float(hero_y1 - hero_y0)

    # Full refine_elements with no VLM boxes recovers the full-height hero section
    refined, _ = refine_elements([], rgb)
    hero_elems = [
        e for e in refined
        if e.type == "section" and e.bounds.w >= 0.95 * width
    ]
    assert len(hero_elems) == 1
    eh = hero_elems[0].bounds
    assert eh.y <= hero_y0
    assert eh.y + eh.h >= hero_y1
    for inner in (headline_box, btn1_box, btn2_box):
        assert inner.y >= eh.y
        assert inner.y + inner.h <= eh.y + eh.h
        assert inner.x >= eh.x
        assert inner.x + inner.w <= eh.x + eh.w

    # Existing clipped VLM section of the same color is extended to full band height
    clipped = UIElement(
        id="vlm_hero",
        type="section",
        bounds=BoundingBox(0, hero_y0, width, 96),
        style_hints=StyleHints(background="#1E293B"),
    )
    refined_ext, report_ext = refine_elements([clipped], rgb)
    ext_hero = [e for e in refined_ext if e.id == "vlm_hero"]
    assert len(ext_hero) == 1
    assert ext_hero[0].bounds.y == float(hero_y0)
    assert ext_hero[0].bounds.h == float(hero_y1 - hero_y0)
    assert report_ext.snapped >= 1
    # No duplicate full-width section emitted alongside the extended element
    dup_sections = [
        e for e in refined_ext
        if e.type == "section" and e.bounds.w >= 0.95 * width
    ]
    assert len(dup_sections) == 1


def test_sketch_input_cv_refine_safe_and_bounded():
    from src.vision.stage2a_cv_refine import MAX_ADDED
    from tests.test_modality_detection import make_sketch_photo

    rgb = np.asarray(make_sketch_photo().convert("RGB"), dtype=np.uint8)
    refined, report = refine_elements([], rgb)
    assert report.added <= MAX_ADDED
    assert len(refined) <= MAX_ADDED


def test_sketch_wavy_rectangles_are_recovered():
    import cv2
    from src.vision.stage2a_cv_refine import MAX_ADDED

    h, w = 600, 1000
    rgb = np.full((h, w, 3), 252, dtype=np.uint8)
    rng = np.random.default_rng(7)

    expected_boxes = [
        BoundingBox(60, 80, 260, 140),   # summary card 1
        BoundingBox(370, 80, 260, 140),  # summary card 2
        BoundingBox(680, 80, 260, 140),  # summary card 3
        BoundingBox(60, 270, 880, 250),  # checklist panel
    ]

    def _draw_wavy_rect(canvas: np.ndarray, box: BoundingBox) -> None:
        x0, y0 = int(box.x), int(box.y)
        x1, y1 = int(box.x + box.w), int(box.y + box.h)
        pts = []
        for x in range(x0, x1 + 1, 12):
            pts.append([x, y0 + int(rng.integers(-2, 3))])
        for y in range(y0, y1 + 1, 12):
            pts.append([x1 + int(rng.integers(-2, 3)), y])
        for x in range(x1, x0 - 1, -12):
            pts.append([x, y1 + int(rng.integers(-2, 3))])
        for y in range(y1, y0 - 1, -12):
            pts.append([x0 + int(rng.integers(-2, 3)), y])
        poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [poly], isClosed=True, color=(25, 25, 25), thickness=3)

    for box in expected_boxes:
        _draw_wavy_rect(rgb, box)

    refined, report = refine_elements([], rgb)
    assert report.added <= MAX_ADDED
    assert len(refined) <= MAX_ADDED

    for expected in expected_boxes:
        best_iou = max((iou(e.bounds, expected) for e in refined), default=0.0)
        assert best_iou >= 0.75, f"missed wavy box {expected}, best_iou={best_iou:.3f}"



