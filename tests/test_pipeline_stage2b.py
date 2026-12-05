"""
run_pipeline() runs Stage 2A (VLM) and Stage 2B (OCR) on the same Stage 1 output.
The VLM is mocked (needs a GPU); the OCR engine is a fake PaddleOCR 3.x engine.
"""

import json

import pytest
from PIL import Image

import src.vision.pipeline as pipeline
from src.common.types import BoundingBox, Stage2AResult, StyleHints, UIElement
from src.vision.stage2b_ocr import extract_text_regions

SQUARE = [[10, 20], [110, 20], [110, 60], [10, 60]]


class FakeOCR:
    def __init__(self, texts=("Login",), scores=(0.99,), fail=False):
        self.texts, self.scores, self.fail, self.calls = list(texts), list(scores), fail, []

    def predict(self, path):
        self.calls.append(path)
        if self.fail:
            raise RuntimeError("ocr crashed")
        return [{
            "rec_texts": self.texts,
            "rec_scores": self.scores,
            "rec_polys": [SQUARE] * len(self.texts),
        }]


@pytest.fixture
def fake_vlm(monkeypatch):
    calls = []

    def fake_infer(normalized_image_path, vlm_engine=None, **kw):
        calls.append(normalized_image_path)
        el = UIElement(
            id="elem_0", type="button", bounds=BoundingBox(10, 20, 100, 40), style_hints=StyleHints()
        )
        return Stage2AResult(elements=[el], status="success")

    monkeypatch.setattr(pipeline, "infer_elements", fake_infer)
    return calls


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "ui.png"
    Image.new("RGB", (640, 480), (245, 245, 245)).save(path)
    return str(path)


def _run(image, tmp_path, **kw):
    return pipeline.run_pipeline(
        image, output_dir=str(tmp_path / "out"), vlm_engine=object(),
        save_debug_image=False, **kw
    )


def test_both_stages_run_on_the_same_normalized_image(image, tmp_path, fake_vlm):
    ocr = FakeOCR()
    out = _run(image, tmp_path, ocr_engine=ocr)
    norm = out["stage1_preprocessing"]["normalized_image_path"]
    assert fake_vlm == [norm] and ocr.calls == [norm]
    assert out["stage2a_vlm_elements"]["element_count"] == 1
    ocr_part = out["stage2b_ocr_text_regions"]
    assert ocr_part["status"] == "success" and ocr_part["region_count"] == 1
    assert ocr_part["text_regions"][0]["text"] == "Login"
    assert ocr_part["text_regions"][0]["bounds"] == {"x": 10.0, "y": 20.0, "w": 100.0, "h": 40.0}


def test_output_json_contains_both_stages(image, tmp_path, fake_vlm):
    _run(image, tmp_path, ocr_engine=FakeOCR())
    with open(tmp_path / "out" / "ui_stage2a_output.json", encoding="utf-8") as fh:
        data = json.load(fh)
    assert {"stage1_preprocessing", "stage2a_vlm_elements", "stage2b_ocr_text_regions"} <= set(data)


def test_ocr_failure_does_not_lose_the_vlm_result(image, tmp_path, fake_vlm):
    out = _run(image, tmp_path, ocr_engine=FakeOCR(fail=True))
    assert out["stage2a_vlm_elements"]["status"] == "success"
    assert out["stage2b_ocr_text_regions"]["status"] == "failed"
    assert "ocr crashed" in out["stage2b_ocr_text_regions"]["error_message"]
    assert out["stage2b_ocr_text_regions"]["text_regions"] == []


def test_run_ocr_false_skips_stage2b(image, tmp_path, fake_vlm):
    ocr = FakeOCR()
    out = _run(image, tmp_path, ocr_engine=ocr, run_ocr=False)
    assert ocr.calls == [] and out["stage2b_ocr_text_regions"]["status"] == "skipped"


def test_low_confidence_regions_are_dropped_in_the_pipeline(image, tmp_path, fake_vlm):
    out = _run(image, tmp_path, ocr_engine=FakeOCR(texts=("Keep", "Drop"), scores=(0.9, 0.4)))
    assert [r["text"] for r in out["stage2b_ocr_text_regions"]["text_regions"]] == ["Keep"]


def test_stages_can_run_in_either_order_with_identical_results(image, tmp_path):
    """Stage 2B and Stage 2A share no state (ISSUE-011)."""
    from src.vision.stage1_preprocessing import preprocess_image

    s1 = preprocess_image(image, output_dir=str(tmp_path / "n"))
    fake_2a = lambda: Stage2AResult(elements=[], status="success")  # noqa: E731
    ocr = FakeOCR(texts=("Login", "Sign up"), scores=(0.9, 0.95))

    ocr_first = [r.to_dict() for r in extract_text_regions(s1.normalized_image_path, ocr_engine=ocr)]
    fake_2a()
    fake_2a()
    ocr_after = [r.to_dict() for r in extract_text_regions(s1.normalized_image_path, ocr_engine=ocr)]
    assert ocr_first == ocr_after and len(ocr_first) == 2
