"""Tests for configs.config constants (ISSUE-003)."""

import json
from pathlib import Path

import configs.config as cfg

SCHEMA = json.loads(
    (Path(__file__).resolve().parent.parent / "docs" / "schemas" / "ui_tree.schema.json").read_text(encoding="utf-8")
)
NODE = SCHEMA["$defs"]["UIRNodeBase"]["properties"]

REQUIRED = [
    "MAX_IMAGE_DIMENSION", "PDF_DPI", "DEFAULT_MODEL_NAME", "USE_4BIT_QUANTIZATION",
    "MAX_PARSE_RETRIES", "UI_TYPE_VOCABULARY", "CONTAINMENT_THRESHOLD",
    "IOU_ASSIGNMENT_THRESHOLD", "CONFIDENCE_THRESHOLD_OCR",
]


def test_required_constants_exist():
    assert [n for n in REQUIRED if not hasattr(cfg, n)] == []


def test_vocabularies_match_schema():
    assert list(cfg.UI_TYPE_VOCABULARY) == SCHEMA["$defs"]["UIType"]["enum"]
    assert list(cfg.MODALITY_VOCABULARY) == SCHEMA["properties"]["modality"]["enum"]
    assert list(cfg.DIRECTION_VOCABULARY) == NODE["direction"]["enum"]
    assert list(cfg.GAP_VOCABULARY) == NODE["gap"]["enum"]
    assert list(cfg.ALIGN_VOCABULARY) == NODE["align"]["enum"]
    assert list(cfg.JUSTIFY_VOCABULARY) == NODE["justify"]["enum"]
    assert cfg.SCHEMA_VERSION == SCHEMA["properties"]["schema_version"]["const"]


def test_thresholds_are_sane():
    assert 0 < cfg.CONTAINMENT_THRESHOLD <= 1
    assert 0 < cfg.CONFIDENCE_THRESHOLD_OCR <= 1
    assert cfg.IOU_ORPHAN_THRESHOLD < cfg.IOU_ASSIGNMENT_THRESHOLD <= 1
    assert 0 < cfg.IOU_AMBIGUITY_MARGIN < cfg.IOU_ASSIGNMENT_THRESHOLD


def test_gap_thresholds_match_labels():
    t = cfg.GAP_THRESHOLDS_PX
    assert list(t) == sorted(set(t))
    assert len(t) == len(cfg.GAP_VOCABULARY) - 1
