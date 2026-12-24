"""Integration test for Stages 1 -> 6 on the cards_page fixture (ISSUE-021)."""

import json
from pathlib import Path

import src.vision.pipeline as pipeline
from src.codegen.ingestion import ingest_ui_tree
from src.common.types import BoundingBox, Stage2AResult, StyleHints, UIElement

FIXTURES = Path(__file__).parent / "fixtures"


class _FixtureOCR:
    def __init__(self, regions):
        self.regions = regions

    def predict(self, path):
        polys = [
            [
                [r["bounds"]["x"], r["bounds"]["y"]],
                [r["bounds"]["x"] + r["bounds"]["w"], r["bounds"]["y"]],
                [r["bounds"]["x"] + r["bounds"]["w"], r["bounds"]["y"] + r["bounds"]["h"]],
                [r["bounds"]["x"], r["bounds"]["y"] + r["bounds"]["h"]],
            ]
            for r in self.regions
        ]
        return [{
            "rec_texts": [r["text"] for r in self.regions],
            "rec_scores": [r["confidence"] for r in self.regions],
            "rec_polys": polys,
        }]


def test_pipeline_stages_1_to_6_detects_repeated_cards(monkeypatch, tmp_path):
    fixture = json.loads((FIXTURES / "cards_page_vlm.json").read_text(encoding="utf-8"))
    elements = [
        UIElement(
            id=el["id"],
            type=el["type"],
            bounds=BoundingBox(**el["bounds"]),
            style_hints=StyleHints(**el["style_hints"]),
        )
        for el in fixture["elements"]
    ]
    monkeypatch.setattr(
        pipeline,
        "infer_elements",
        lambda **kw: Stage2AResult(elements=elements, status="success"),
    )

    out = pipeline.run_pipeline(
        str(FIXTURES / "cards_page.png"),
        output_dir=str(tmp_path / "out"),
        vlm_engine=object(),
        save_debug_image=False,
        ocr_engine=_FixtureOCR(fixture["ocr_regions"]),
        cv_refine=False,
    )
    root = out["uir_tree"]
    assert root["id"] == "root"
    # Navbar, orphaned heading ("Featured Plans"), and cards_row section
    assert [c["id"] for c in root["children"]] == ["navbar_0", "text_0", "cards_row"]

    cards_row = root["children"][2]
    assert cards_row["direction"] == "row"
    assert len(cards_row["children"]) == 3
    for card in cards_row["children"]:
        rp = card["repeated_pattern"]
        assert rp is not None
        assert rp["is_repeated"] is True
        assert rp["instance_count"] == 3
        assert rp["suggested_component_name"] == "Card"
        assert rp["variable_props"] == ["children[1].text", "children[2].text", "children[3].text"]

    # Stage 7 output passes Pipeline 2 IngestionAgent contract with back-scaled 1600x1000 coords
    doc = ingest_ui_tree(out["uir_path"])
    assert doc["image_dimensions"] == {"width": 1600, "height": 1000}
    assert doc["root"]["children"][2]["children"][0]["bounds"]["w"] == 400.0
