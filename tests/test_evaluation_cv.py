"""Tests for Stage 2A IoU (ISSUE-025) and Stage 4-6 Hierarchy TED (ISSUE-026)."""

import json
from pathlib import Path

import pytest
from PIL import Image

from configs.config import UI_TYPE_VOCABULARY
from src.common.types import BoundingBox
from src.evaluation.fetch_rico_pairs import fetch_rico_pairs
from src.evaluation.hierarchy_ted import evaluate_hierarchy_ted
from src.evaluation.stage2a_iou import (
    _load_samples_and_predictions,
    evaluate_stage2a_iou,
    match_predictions_to_gt,
    normalize_rico_type,
    render_stage2a_iou_markdown,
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


def test_evaluate_stage2a_iou_reuses_single_default_vlm_engine(tmp_path, monkeypatch):
    ann = {
        "bounds": [0, 0, 500, 400],
        "componentLabel": "Drawer",
        "children": [
            {"bounds": [10, 10, 110, 50], "componentLabel": "Text Button", "children": []},
        ],
    }
    samples = []
    for idx in range(2):
        ann_path = tmp_path / f"sample_{idx}.json"
        ann_path.write_text(json.dumps(ann), encoding="utf-8")
        img_path = tmp_path / f"sample_{idx}.png"
        Image.new("RGB", (500, 400), color="white").save(img_path)
        samples.append((f"sample_{idx}", ann_path, img_path))

    created_engines = []

    class _CountingEngine:
        model_name = "docling-project/ScreenVLM"

        def __init__(self):
            self.load_calls = 0

        def load_model(self):
            self.load_calls += 1

        def generate_response(self, pil_image, prompt_text=""):
            return (
                "<screentag>"
                "<sidebar><loc_0><loc_0><loc_500><loc_500></sidebar>"
                "<button><loc_10><loc_12><loc_110><loc_62>Go</button>"
                "</screentag>"
            )

    def _fake_factory():
        eng = _CountingEngine()
        created_engines.append(eng)
        return eng

    monkeypatch.setattr("src.evaluation.stage2a_iou.create_default_vlm_engine", _fake_factory)
    report = evaluate_stage2a_iou(samples)
    assert report["sample_count"] == 2
    assert len(created_engines) == 1
    assert report["mean_iou"] > 0.9


def test_fetch_rico_pairs_manifest_and_markdown_render(tmp_path):
    rows = [
        {
            "image": Image.new("RGB", (1440, 2560), color="white"),
            "ui_hierarchy": json.dumps(
                {
                    "bounds": [0, 0, 1440, 2560],
                    "componentLabel": "Group",
                    "children": [
                        {"bounds": [10, 10, 400, 120], "componentLabel": "Text Button", "children": []}
                    ],
                }
            ),
        },
        {
            "image": Image.new("RGB", (1440, 2560), color="black"),
            "ui_hierarchy": {
                "bounds": [0, 0, 1440, 2560],
                "componentLabel": "Card",
                "children": [
                    {"bounds": [20, 20, 500, 200], "componentLabel": "Text", "children": []}
                ],
            },
        },
    ]
    out_dir = tmp_path / "rico"
    manifest = fetch_rico_pairs(out_dir=out_dir, limit=2, rows=rows)
    assert len(manifest) == 2
    manifest_path = out_dir / "manifest.json"
    assert manifest_path.exists()

    loaded_samples, preds = _load_samples_and_predictions(
        rico_dir=None,
        images_dir=None,
        manifest=manifest_path,
        predictions_path=None,
        limit=10,
    )
    assert preds is None
    assert len(loaded_samples) == 2
    assert loaded_samples[0][0] == "0000"
    assert loaded_samples[0][2].exists()

    # Also verify direct HF parquet row extraction (top-level bounds/klass/children/screenshot)
    parquet_rows = [
        {
            "screenshot": Image.new("RGB", (1440, 2560), color="white"),
            "klass": "PhoneWindow$DecorView",
            "bounds": [0, 0, 1440, 2560],
            "children": [
                {
                    "bounds": [[0, 84, 1440, 280], [100, 300, 500, 420]],
                    "component_label": [18, 3],
                    "klass": ["Toolbar", "Button"],
                }
            ],
        }
    ]
    parquet_dir = tmp_path / "rico_parquet"
    parquet_manifest = fetch_rico_pairs(out_dir=parquet_dir, limit=1, rows=parquet_rows)
    assert len(parquet_manifest) == 1
    from src.calibration.rico import load_rico_sample

    parsed = load_rico_sample(Path(parquet_manifest[0]["annotation"]))
    assert parsed is not None
    elements, _, _ = parsed
    assert len(elements) >= 3


def test_evaluate_stage2a_iou_scales_raw_predictions_to_norm_size(tmp_path):
    # GT is 1440x2560, which load_rico_sample scales to 720x1280 (scale=0.5)
    ann = {
        "bounds": [0, 0, 1440, 2560],
        "componentLabel": "Group",
        "children": [
            {"bounds": [144, 256, 720, 512], "componentLabel": "Text Button", "children": []},
        ],
    }
    ann_path = tmp_path / "rico_large.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")

    # Raw screenshot is 1440x2560
    img_path = tmp_path / "rico_large.png"
    Image.new("RGB", (1440, 2560), color="white").save(img_path)

    class _LargeEngine:
        model_name = "docling-project/ScreenVLM"

        def load_model(self):
            return None

        def generate_response(self, pil_image, prompt_text=""):
            # ScreenTag [0, 500] normalized tokens corresponding to exact GT boxes on 1440x2560
            return (
                "<screentag>"
                "<group><loc_0><loc_0><loc_500><loc_500></group>"
                "<button><loc_50><loc_50><loc_250><loc_100>OK</button>"
                "</screentag>"
            )

    report = evaluate_stage2a_iou(
        [("rico_large", ann_path, img_path)],
        vlm_engine=_LargeEngine(),
    )
    assert report["sample_count"] == 1
    assert report["mean_iou"] == pytest.approx(1.0, abs=1e-3)
    assert report["f1_at_50"] == pytest.approx(1.0)

    md = render_stage2a_iou_markdown(
        {
            "sample_count": 2,
            "failed_inference_count": 0,
            "mean_iou": 0.75,
            "precision_at_50": 0.8,
            "recall_at_50": 0.7,
            "f1_at_50": 0.7467,
            "per_type_iou": {"button": 0.85, "text_block": 0.65},
        }
    )
    assert "# Stage 2A Element Detection IoU Report" in md
    assert "| Mean IoU | 0.7500 |" in md
    assert "| `button` | 0.8500 |" in md


def test_fetch_rico_pairs_skips_invalid_and_activity_null(tmp_path):
    rows = [
        # Only 1 valid element (no children) -> skipped
        {
            "image": Image.new("RGB", (1440, 2560), color="white"),
            "ui_hierarchy": {
                "bounds": [0, 0, 1440, 2560],
                "componentLabel": "Group",
                "children": [],
            },
        },
        # activity: null with < 2 elements -> handled safely and skipped
        {
            "image": Image.new("RGB", (1440, 2560), color="white"),
            "ui_hierarchy": {
                "activity": None,
                "bounds": [0, 0, 1440, 2560],
                "componentLabel": "Group",
                "children": [],
            },
        },
        # First valid sample (>= 2 elements) -> saved as 0000
        {
            "image": Image.new("RGB", (1440, 2560), color="white"),
            "ui_hierarchy": {
                "activity": None,
                "bounds": [0, 0, 1440, 2560],
                "componentLabel": "Group",
                "children": [
                    {"bounds": [10, 10, 400, 120], "componentLabel": "Text Button", "children": []}
                ],
            },
        },
        # Second valid sample -> saved as 0001
        {
            "image": Image.new("RGB", (1440, 2560), color="black"),
            "ui_hierarchy": {
                "bounds": [0, 0, 1440, 2560],
                "componentLabel": "Card",
                "children": [
                    {"bounds": [20, 20, 500, 200], "componentLabel": "Text", "children": []}
                ],
            },
        },
    ]
    out_dir = tmp_path / "rico_filtered"
    manifest = fetch_rico_pairs(out_dir=out_dir, limit=2, rows=rows)
    assert len(manifest) == 2
    assert [entry["id"] for entry in manifest] == ["0000", "0001"]
    assert not (out_dir / "images" / "0002.png").exists()
