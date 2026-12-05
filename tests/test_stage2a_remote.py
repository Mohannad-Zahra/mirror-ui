"""
Unit tests for Stage 2A remote inference (hosted Qwen2-VL Space).

No network calls: the Gradio client and file handling are replaced with fakes.
"""

import pytest
from PIL import Image

from configs import config
from src.vision import remote_vlm
from src.vision.remote_vlm import RemoteQwen2VLInference
from src.vision.stage2a_vlm import Qwen2VLInference, infer_elements


VALID_JSON = (
    '[{"id": "elem_0", "type": "button", '
    '"bounds": {"x": 10, "y": 20, "w": 80, "h": 40}}]'
)


class FakeClient:
    """Stands in for gradio_client.Client."""

    def __init__(self, answer=VALID_JSON):
        self.answer = answer
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return self.answer


def _write_image(tmp_path, name="wireframe.png", size=(200, 100)):
    path = tmp_path / name
    Image.new("RGB", size, "white").save(path)
    return str(path)


def test_remote_is_off_by_default():
    assert config.STAGE2A_REMOTE_ENABLED is False


def test_remote_engine_sends_image_and_prompt(monkeypatch):
    monkeypatch.setattr(remote_vlm, "_handle_file", lambda path: ("file", path))
    engine = RemoteQwen2VLInference(space_id="owner/space", api_name="/analyze")
    engine._client = FakeClient()

    out = engine.generate_response(Image.new("RGB", (120, 60), "white"), "PROMPT")

    assert out == VALID_JSON
    call = engine._client.calls[0]
    assert call["api_name"] == "/analyze"
    assert call["text_input"] == "PROMPT"
    assert call["image"][0] == "file"


def test_remote_engine_honours_configured_param_names(monkeypatch):
    monkeypatch.setattr(remote_vlm, "_handle_file", lambda path: path)
    engine = RemoteQwen2VLInference(image_param="media_input", text_param="text_input")
    engine._client = FakeClient()

    engine.generate_response(Image.new("RGB", (10, 10), "white"), "P")

    assert "media_input" in engine._client.calls[0]


def test_remote_engine_rejects_non_text_response(monkeypatch):
    monkeypatch.setattr(remote_vlm, "_handle_file", lambda path: path)
    engine = RemoteQwen2VLInference()
    engine._client = FakeClient(answer={"not": "text"})

    with pytest.raises(RuntimeError):
        engine.generate_response(Image.new("RGB", (10, 10), "white"), "P")


def test_qwen_engine_in_remote_mode_skips_local_model(monkeypatch):
    fake = RemoteQwen2VLInference()
    fake._client = FakeClient()
    monkeypatch.setattr(remote_vlm, "_handle_file", lambda path: path)
    monkeypatch.setattr("src.vision.stage2a_vlm.RemoteQwen2VLInference", lambda *a, **k: fake)

    engine = Qwen2VLInference(use_remote=True)
    engine.load_model()

    assert engine.model is None
    assert engine.device == "remote"
    assert engine.generate_response(Image.new("RGB", (10, 10), "white"), "P") == VALID_JSON


def test_infer_elements_runs_through_remote_engine(monkeypatch, tmp_path):
    fake = RemoteQwen2VLInference()
    fake._client = FakeClient()
    monkeypatch.setattr(remote_vlm, "_handle_file", lambda path: path)
    monkeypatch.setattr("src.vision.stage2a_vlm.RemoteQwen2VLInference", lambda *a, **k: fake)

    result = infer_elements(
        _write_image(tmp_path),
        vlm_engine=Qwen2VLInference(use_remote=True),
    )

    assert result.status == "success"
    assert len(result.elements) == 1
    assert result.elements[0].type == "button"


def test_infer_elements_reports_remote_failure(monkeypatch, tmp_path):
    class BoomClient:
        def predict(self, **kwargs):
            raise OSError("space is sleeping")

    fake = RemoteQwen2VLInference()
    fake._client = BoomClient()
    monkeypatch.setattr(remote_vlm, "_handle_file", lambda path: path)
    monkeypatch.setattr("src.vision.stage2a_vlm.RemoteQwen2VLInference", lambda *a, **k: fake)

    result = infer_elements(
        _write_image(tmp_path),
        vlm_engine=Qwen2VLInference(use_remote=True),
        max_retries=0,
    )

    assert result.status == "failed"
    assert "space is sleeping" in result.error_message


def test_load_client_passes_token_with_supported_kwarg(monkeypatch):
    import sys
    import types

    seen = {}

    class StubClient:
        def __init__(self, src, token=None, verbose=True):
            seen["src"] = src
            seen["token"] = token

    stub = types.SimpleNamespace(Client=StubClient, handle_file=lambda path: path)
    monkeypatch.setitem(sys.modules, "gradio_client", stub)

    remote_vlm._load_client("owner/space", "hf_123")

    assert seen == {"src": "owner/space", "token": "hf_123"}
