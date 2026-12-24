"""
Unit tests for Stage 2A VLM Parsing and Validation.
"""

import pytest
from PIL import Image

from src.common.types import BoundingBox, StyleHints, UIElement
from src.vision.stage2a_vlm import (
    _resolve_cuda_dtype,
    build_system_prompt,
    deduplicate_elements,
    extract_json_from_text,
    infer_elements,
    map_screentag_label,
    parse_screentag_to_raw_elements,
    Qwen2VLInference,
    ScreenVLMInference,
    validate_and_filter_elements,
)
from configs.config import SCREENVLM_NO_REPEAT_NGRAM_SIZE, UI_TYPE_VOCABULARY


def test_build_system_prompt():
    prompt = build_system_prompt(1280, 720)
    assert "1280 width x 720 height" in prompt
    assert "Strict Type Vocabulary:" in prompt
    assert "button" in prompt
    assert "Output ONLY the raw JSON array" in prompt


def test_extract_json_from_clean_text():
    raw = '[{"id": "elem_0", "type": "button", "bounds": {"x": 10, "y": 20, "w": 30, "h": 40}}]'
    res = extract_json_from_text(raw)
    assert res is not None
    assert len(res) == 1
    assert res[0]["id"] == "elem_0"


def test_extract_json_from_markdown_fence():
    raw = """```json
[
  {"id": "elem_1", "type": "card", "bounds": {"x": 0, "y": 0, "w": 100, "h": 100}}
]
```"""
    res = extract_json_from_text(raw)
    assert res is not None
    assert len(res) == 1
    assert res[0]["type"] == "card"


def test_extract_json_with_surrounding_prose():
    raw = """Here is the UI structure:
[
  {"id": "elem_0", "type": "navbar", "bounds": {"x": 0, "y": 0, "w": 800, "h": 60}}
]
Hope this helps!"""
    res = extract_json_from_text(raw)
    assert res is not None
    assert len(res) == 1
    assert res[0]["type"] == "navbar"


def test_extract_json_invalid():
    raw = "This is not valid JSON at all."
    assert extract_json_from_text(raw) is None


def test_validate_and_filter_elements():
    raw_elements = [
        # Valid element
        {
            "id": "elem_0",
            "type": "button",
            "bounds": {"x": 10, "y": 20, "w": 100, "h": 40},
            "style_hints": {"background": "#007bff"}
        },
        # Out-of-bounds negative x -> should be discarded
        {
            "id": "elem_1",
            "type": "card",
            "bounds": {"x": -10, "y": 20, "w": 100, "h": 40}
        },
        # Negative width/height -> should be discarded
        {
            "id": "elem_2",
            "type": "input",
            "bounds": {"x": 10, "y": 20, "w": 0, "h": 40}
        },
        # Beyond image boundary (width=1000) -> should be discarded or clamped
        {
            "id": "elem_3",
            "type": "container",
            "bounds": {"x": 1050, "y": 20, "w": 100, "h": 40}
        },
        # Unknown type -> should fallback to container
        {
            "id": "elem_4",
            "type": "super_fancy_widget",
            "bounds": {"x": 10, "y": 20, "w": 50, "h": 50}
        }
    ]

    valid = validate_and_filter_elements(raw_elements, image_width=1000, image_height=800)
    assert len(valid) == 2
    assert valid[0].id == "elem_0"
    assert valid[0].type == "button"
    assert valid[1].id == "elem_4"
    assert valid[1].type == "container"  # coerced fallback


def test_map_screentag_label_covers_55_classes_and_fallback():
    assert map_screentag_label("navigation_bar") == "navbar"
    assert map_screentag_label("utility_button") == "button"
    assert map_screentag_label("search_field") == "input"
    assert map_screentag_label("text_input") == "input"
    assert map_screentag_label("heading") == "text_block"
    assert map_screentag_label("radiobox") == "radio"
    assert map_screentag_label("toggles") == "switch"
    assert map_screentag_label("logo") == "image"
    assert map_screentag_label("unknown_custom_tag") == "container"
    for mapped in [
        map_screentag_label("navigation_bar"),
        map_screentag_label("utility_button"),
        map_screentag_label("search_field"),
        map_screentag_label("heading"),
    ]:
        assert mapped in UI_TYPE_VOCABULARY


def test_parse_screentag_to_raw_elements_scales_coordinates():
    screentag_output = """<screentag>
<navigation_bar><loc_0><loc_0><loc_500><loc_50>
  <link><loc_25><loc_10><loc_75><loc_40>Home</link>
</navigation_bar>
<button><loc_100><loc_200><loc_200><loc_250>Submit</button>
</screentag>"""
    raw = parse_screentag_to_raw_elements(screentag_output, image_width=1000, image_height=800)
    assert raw is not None
    assert len(raw) == 3

    assert raw[0]["type"] == "navbar"
    assert raw[0]["bounds"] == {"x": 0.0, "y": 0.0, "w": 1000.0, "h": 80.0}

    assert raw[1]["type"] == "link"
    assert raw[1]["bounds"] == {"x": 50.0, "y": 16.0, "w": 100.0, "h": 48.0}

    assert raw[2]["type"] == "button"
    assert raw[2]["bounds"] == {"x": 200.0, "y": 320.0, "w": 200.0, "h": 80.0}


def test_parse_screentag_empty_returns_none():
    assert parse_screentag_to_raw_elements("no tags here", 1000, 800) is None


def test_infer_elements_with_mocked_screenvlm(tmp_path):
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (1000, 800), color="white").save(img_path)

    class MockScreenVLM(ScreenVLMInference):
        def load_model(self):
            self.model = object()

        def generate_response(self, pil_image, prompt_text=""):
            return (
                "<screentag>"
                "<search_field><loc_50><loc_100><loc_250><loc_130></search_field>"
                "<utility_button><loc_260><loc_100><loc_310><loc_130>Go</utility_button>"
                "</screentag>"
            )

    res = infer_elements(str(img_path), vlm_engine=MockScreenVLM(device="cpu"))
    assert res.status == "success"
    assert res.error_message is None
    assert len(res.elements) == 2
    assert res.elements[0].type == "input"
    assert res.elements[0].bounds.x == 100.0
    assert res.elements[0].bounds.w == 400.0
    assert res.elements[1].type == "button"


def test_resolve_cuda_dtype_falls_back_to_float16():
    class _TorchNoBF16:
        bfloat16 = "bf16"
        float16 = "fp16"

        class cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def is_bf16_supported():
                return False

    class _TorchBF16(_TorchNoBF16):
        class cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def is_bf16_supported():
                return True

    assert _resolve_cuda_dtype(_TorchNoBF16) == "fp16"
    assert _resolve_cuda_dtype(_TorchBF16) == "bf16"


def test_screenvlm_rejects_remote_mode():
    with pytest.raises(ValueError, match="STAGE2A_REMOTE_URL"):
        ScreenVLMInference(device="cpu", use_remote=True)


def test_infer_elements_routes_remote_flag_to_qwen(monkeypatch, tmp_path):
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (500, 400), color="white").save(img_path)

    captured = {}

    class _DummyRemoteQwen(Qwen2VLInference):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("use_remote", True)
            super().__init__(*args, **kwargs)
            captured["used_qwen"] = True

        def load_model(self):
            return None

        def generate_response(self, pil_image, prompt_text):
            return '[{"id":"elem_0","type":"button","bounds":{"x":10,"y":10,"w":80,"h":30}}]'

    monkeypatch.setattr("src.vision.stage2a_vlm.STAGE2A_REMOTE_ENABLED", True)
    monkeypatch.setattr("src.vision.stage2a_vlm.Qwen2VLInference", _DummyRemoteQwen)

    res = infer_elements(str(img_path))
    assert captured.get("used_qwen") is True
    assert res.status == "success"
    assert len(res.elements) == 1
    assert res.elements[0].type == "button"


def test_screenvlm_load_model_supports_auto_model_for_image_text_to_text(monkeypatch):
    import sys
    import types

    calls = {}

    class _DummyModel:
        def to(self, device):
            calls["device"] = device
            return self

        def eval(self):
            calls["eval"] = True
            return self

    class _DummyAutoProcessor:
        @staticmethod
        def from_pretrained(name):
            calls["processor"] = name
            return object()

    class _DummyAutoImageTextToText:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls["model"] = name
            calls["kwargs"] = kwargs
            return _DummyModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = _DummyAutoProcessor
    fake_transformers.AutoModelForImageTextToText = _DummyAutoImageTextToText
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    eng = ScreenVLMInference(device="cpu")
    eng.load_model()
    assert calls["model"] == eng.model_name
    assert calls["kwargs"]["attn_implementation"] == "sdpa"
    assert calls["eval"] is True


def test_deduplicate_elements_precedence_and_threshold():
    b1 = BoundingBox(10, 10, 100, 40)
    b_high_iou = BoundingBox(12, 10, 100, 40)  # IoU ~ 0.96 >= 0.85
    b_low_iou = BoundingBox(60, 10, 100, 40)   # IoU ~ 0.33 < 0.85

    # 1. Duplicate same-type boxes collapse to first-seen
    dup_same = deduplicate_elements([
        UIElement(id="b_first", type="button", bounds=b1, style_hints=StyleHints()),
        UIElement(id="b_second", type="button", bounds=b_high_iou, style_hints=StyleHints()),
    ])
    assert [e.id for e in dup_same] == ["b_first"]

    # 2. Container seen first is replaced by overlapping specific non-container type
    container_first = deduplicate_elements([
        UIElement(id="c_0", type="container", bounds=b1, style_hints=StyleHints()),
        UIElement(id="btn_0", type="button", bounds=b_high_iou, style_hints=StyleHints()),
    ])
    assert [(e.id, e.type) for e in container_first] == [("btn_0", "button")]

    # 3. Specific type seen first drops overlapping container
    specific_first = deduplicate_elements([
        UIElement(id="btn_0", type="button", bounds=b1, style_hints=StyleHints()),
        UIElement(id="c_0", type="container", bounds=b_high_iou, style_hints=StyleHints()),
    ])
    assert [(e.id, e.type) for e in specific_first] == [("btn_0", "button")]

    # 4. Distinct non-container types are preserved even at high IoU
    distinct_types = deduplicate_elements([
        UIElement(id="btn_0", type="button", bounds=b1, style_hints=StyleHints()),
        UIElement(id="txt_0", type="text_block", bounds=b_high_iou, style_hints=StyleHints()),
    ])
    assert [(e.id, e.type) for e in distinct_types] == [("btn_0", "button"), ("txt_0", "text_block")]

    # 5. Low-IoU same-type boxes are preserved
    low_iou = deduplicate_elements([
        UIElement(id="btn_0", type="button", bounds=b1, style_hints=StyleHints()),
        UIElement(id="btn_1", type="button", bounds=b_low_iou, style_hints=StyleHints()),
    ])
    assert [e.id for e in low_iou] == ["btn_0", "btn_1"]


def test_screenvlm_generate_response_passes_no_repeat_ngram_size():
    import torch

    generate_calls = {}

    class _DummyInputs(dict):
        @property
        def input_ids(self):
            return self["input_ids"]

        def to(self, device):
            return self

    class _DummyProcessor:
        def apply_chat_template(self, messages, add_generation_prompt=True):
            return "prompt"

        def __call__(self, text, images, return_tensors="pt"):
            return _DummyInputs({"input_ids": torch.tensor([[1, 2, 3]])})

        def batch_decode(self, ids, skip_special_tokens=False):
            return ["<screentag></screentag>"]

    class _DummyModel:
        def generate(self, **kwargs):
            generate_calls.update(kwargs)
            return torch.tensor([[1, 2, 3, 4, 5]])

    eng = ScreenVLMInference(device="cpu")
    eng.processor = _DummyProcessor()
    eng.model = _DummyModel()

    out = eng.generate_response(Image.new("RGB", (64, 64), color="white"))
    assert out == "<screentag></screentag>"
    if SCREENVLM_NO_REPEAT_NGRAM_SIZE > 0:
        assert generate_calls["no_repeat_ngram_size"] == SCREENVLM_NO_REPEAT_NGRAM_SIZE
    else:
        assert "no_repeat_ngram_size" not in generate_calls
    assert generate_calls["do_sample"] is False


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("socket timeout"),
        RuntimeError("Remote ScreenVLM request timed out after 90s"),
    ],
)
def test_infer_elements_fails_fast_on_remote_timeout(tmp_path, exc):
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (640, 480), color="white").save(img_path)

    attempts = {"count": 0}

    class _TimeoutScreenVLM(ScreenVLMInference):
        def load_model(self):
            self.model = object()

        def generate_response(self, pil_image, prompt_text="", **kwargs):
            attempts["count"] += 1
            raise exc

    res = infer_elements(str(img_path), vlm_engine=_TimeoutScreenVLM(device="cpu"), max_retries=2)
    assert res.status == "failed"
    assert res.elements == []
    assert attempts["count"] == 1
    assert "timed out" in (res.error_message or "").lower()
