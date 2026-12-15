"""Tests for Stage 2A IoU (ISSUE-025) and Stage 4-6 Hierarchy TED (ISSUE-026)."""

import json
from pathlib import Path

import pytest
from PIL import Image

from configs.config import UI_TYPE_VOCABULARY
from src.common.types import BoundingBox
from src.evaluation.hierarchy_ted import evaluate_hierarchy_ted
from src.evaluation.stage2a_iou import (
    evaluate_stage2a_iou,
    match_predictions_to_gt,
    normalize_rico_type,
)


def test_normalize_rico_type_ids_and_labels():
    assert normalize_rico_type("0") == "text_block"
    assert normalize_rico_type("3") == "button"
    assert normalize_rico_type("18") == "navbar"
    assert normalize_rico_type("Text Button") == "button"
    assert normalize_rico_type("Toolbar") == "navbar"
    assert normalize_rico_type("Drawer") == "sidebar"
    assert normalize_rico_type("UnknownWidget") == "container"
    for key in ("0", "1", "2", "3", "7", "10", "16", "18", "20", "24"):
        assert normalize_rico_type(key) in UI_TYPE_VOCABULARY


def test_match_predictions_to_gt_handles_empty_and_partial_overlap():
    gt = [
        ("button", BoundingBox(0, 0, 100, 40)),
        ("input", BoundingBox(0, 50, 100, 40)),
    ]
    # Empty predictions -> 0.0 IoU for every GT box, 0 TP
    empty = match_predictions_to_gt(gt, [])
    assert empty["gt_ious"] == [0.0, 0.0]
    assert empty["tp_50"] == 0

    # Exact match for first box, 0.49 IoU (below 0.50 threshold) for second
    preds = [
        ("button", BoundingBox(0, 0, 100, 40)),
        ("input", BoundingBox(0, 50, 49, 40)),
    ]
    partial = match_predictions_to_gt(gt, preds, iou_threshold=0.50)
    assert partial["gt_ious"][0] == pytest.approx(1.0)
    assert partial["gt_ious"][1] == pytest.approx(0.49)
    assert partial["tp_50"] == 1


def test_evaluate_stage2a_iou_with_mock_inference_and_predictions(tmp_path):
    ann = {
        "bounds": [0, 0, 500, 400],
        "componentLabel": "Drawer",
        "children": [
            {"bounds": [10, 10, 110, 50], "componentLabel": "Text Button", "children": []},
            {"bounds": [10, 70, 210, 110], "componentLabel": "Text", "children": []},
        ],
    }
    ann_path = tmp_path / "sample.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (500, 400), color="white").save(img_path)

    class _MockEngine:
        model_name = "docling-project/ScreenVLM"

        def load_model(self):
            return None

        def generate_response(self, pil_image, prompt_text=""):
            # Normalized [0, 500] coordinates matching the 500x400 image boxes
            return (
                "<screentag>"
                "<sidebar><loc_0><loc_0><loc_500><loc_500></sidebar>"
                "<button><loc_10><loc_12><loc_110><loc_62>Go</button>"
                "<text><loc_10><loc_87><loc_210><loc_137>Hi</text>"
                "</screentag>"
            )

    res_live = evaluate_stage2a_iou(
        [("sample", ann_path, img_path)],
        vlm_engine=_MockEngine(),
    )
    assert res_live["sample_count"] == 1
    assert res_live["mean_iou"] > 0.9
    assert res_live["f1_at_50"] == pytest.approx(1.0)
    assert set(res_live["per_type_iou"]) == {"sidebar", "button", "text_block"}

    preds_by_id = {
        "sample": [
            {"type": "button", "bounds": {"x": 10, "y": 10, "w": 100, "h": 40}},
            {"type": "bad", "bounds": {"x": 0, "y": 0, "w": 0, "h": 10}},  # zero-area ignored
        ]
    }
    res_offline = evaluate_stage2a_iou(
        [("sample", ann_path, None)],
        predictions_by_id=preds_by_id,
    )
    assert res_offline["sample_count"] == 1
    assert res_offline["precision_at_50"] == pytest.approx(1.0)
    assert res_offline["recall_at_50"] == pytest.approx(1 / 3, rel=1e-3)


def test_evaluate_hierarchy_ted_on_fixture_and_missing_dir(tmp_path):
    fixture_dir = Path(__file__).parent / "fixtures" / "rico"
    report = evaluate_hierarchy_ted(fixture_dir, samples=10)
    assert report["sample_count"] == 1
    assert report["mean_ted"] >= 0.0
    assert report["mean_norm_ted"] >= 0.0
    assert "stage4_only_mean_ted" in report

    with pytest.raises(ValueError, match="No valid RICO JSON samples"):
        evaluate_hierarchy_ted(tmp_path, samples=10)
