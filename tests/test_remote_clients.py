"""
Mocked HTTP tests for Phase 1 remote FastAPI clients (no network calls).
"""

import io
import json
import socket
import urllib.error
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from src.codegen.visual_metrics import RemoteDeepMetrics
from src.vision.remote_vlm import (
    RemoteFastAPIVLMClient,
    resolve_remote_api_key,
    resolve_remote_vlm_url,
)
from src.vision.stage2a_vlm import ScreenVLMInference, create_default_vlm_engine
from src.vision.stage2b_ocr import extract_text_regions


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _make_http_error(code: int, message: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://example.trycloudflare.com/test",
        code=code,
        msg=message,
        hdrs={},
        fp=io.BytesIO(message.encode("utf-8")),
    )


def _write_png(tmp_path, name="test.png", size=(64, 48)):
    path = tmp_path / name
    Image.new("RGB", size, "white").save(path)
    return str(path)


# --- env precedence ---------------------------------------------------------


def test_resolve_remote_vlm_url_precedence(monkeypatch):
    monkeypatch.delenv("STAGE2A_REMOTE_URL", raising=False)
    monkeypatch.delenv("MIRROR_UI_REMOTE_URL", raising=False)
    assert resolve_remote_vlm_url() is None

    monkeypatch.setenv("MIRROR_UI_REMOTE_URL", "https://mirror.example.com/")
    assert resolve_remote_vlm_url() == "https://mirror.example.com"

    monkeypatch.setenv("STAGE2A_REMOTE_URL", "https://stage2a.example.com/")
    assert resolve_remote_vlm_url() == "https://stage2a.example.com"

    assert resolve_remote_vlm_url("https://explicit.example.com/") == "https://explicit.example.com"


def test_resolve_remote_api_key_precedence(monkeypatch):
    for var in ("STAGE2A_REMOTE_API_KEY", "MIRROR_UI_REMOTE_API_KEY", "MIRROR_UI_LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert resolve_remote_api_key() is None

    monkeypatch.setenv("MIRROR_UI_LLM_API_KEY", "llm-key")
    assert resolve_remote_api_key() == "llm-key"

    monkeypatch.setenv("MIRROR_UI_REMOTE_API_KEY", "mirror-key")
    assert resolve_remote_api_key() == "mirror-key"

    monkeypatch.setenv("STAGE2A_REMOTE_API_KEY", "stage2a-key")
    assert resolve_remote_api_key() == "stage2a-key"

    assert resolve_remote_api_key("explicit-key") == "explicit-key"


# --- RemoteFastAPIVLMClient -------------------------------------------------


def test_remote_vlm_detect_and_generate_response():
    raw_text = "<button><loc_10><loc_20><loc_100><loc_60>"
    elements = [{"id": "elem_0", "type": "button", "bounds": {"x": 2, "y": 2, "w": 18, "h": 8}}]
    captured = {}

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["timeout"] = timeout
        return _FakeHTTPResponse({"elements": elements, "raw_text": raw_text})

    client = RemoteFastAPIVLMClient(
        base_url="https://demo.trycloudflare.com/",
        api_key="secret-123",
        timeout_s=45.0,
    )
    img = Image.new("RGB", (100, 100), "white")

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        got_elements, got_raw = client.detect(img)
        got_gen = client.generate_response(img, "ignored")

    assert got_elements == elements
    assert got_raw == raw_text
    assert got_gen == raw_text
    assert captured["url"] == "https://demo.trycloudflare.com/v1/vision/detect"
    assert captured["headers"]["x-api-key"] == "secret-123"
    assert captured["timeout"] == 45.0


@pytest.mark.parametrize(
    "side_effect,expected",
    [
        (_make_http_error(401, "Unauthorized"), "HTTP 401"),
        (_make_http_error(500, "Internal Server Error"), "HTTP 500"),
        (socket.timeout("timed out"), "timed out"),
    ],
)
def test_remote_vlm_error_paths(side_effect, expected):
    client = RemoteFastAPIVLMClient(base_url="https://demo.trycloudflare.com", api_key="bad")
    img = Image.new("RGB", (32, 32), "white")

    with patch("urllib.request.urlopen", side_effect=side_effect):
        with pytest.raises(RuntimeError, match=expected):
            client.detect(img)


def test_screenvlm_remote_guard_and_auto_activation(monkeypatch):
    monkeypatch.delenv("STAGE2A_REMOTE_URL", raising=False)
    monkeypatch.delenv("MIRROR_UI_REMOTE_URL", raising=False)

    with pytest.raises(ValueError, match="STAGE2A_REMOTE_URL"):
        ScreenVLMInference(use_remote=True)

    monkeypatch.setenv("MIRROR_UI_REMOTE_URL", "https://demo.trycloudflare.com")
    engine = create_default_vlm_engine()
    assert isinstance(engine, ScreenVLMInference)
    assert engine.use_remote is True
    assert engine.device == "remote"


# --- stage2b_ocr remote path ------------------------------------------------


def test_remote_ocr_filters_confidence_and_sends_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("STAGE2B_REMOTE_URL", raising=False)
    monkeypatch.setenv("MIRROR_UI_REMOTE_URL", "https://ocr.trycloudflare.com")
    monkeypatch.setenv("MIRROR_UI_REMOTE_API_KEY", "ocr-key")

    img_path = _write_png(tmp_path)
    captured = {}

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        return _FakeHTTPResponse(
            {
                "text_regions": [
                    {"text": "Keep", "bounds": {"x": 1, "y": 2, "w": 30, "h": 10}, "confidence": 0.9},
                    {"text": "Drop", "bounds": {"x": 5, "y": 6, "w": 20, "h": 10}, "confidence": 0.4},
                ],
                "inference_ms": 12.3,
            }
        )

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        regions = extract_text_regions(img_path, confidence_threshold=0.6)

    assert len(regions) == 1
    assert regions[0].text == "Keep"
    assert captured["url"] == "https://ocr.trycloudflare.com/v1/vision/ocr"
    assert captured["headers"]["x-api-key"] == "ocr-key"


def test_mock_ocr_engine_bypasses_remote_url(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROR_UI_REMOTE_URL", "https://should-not-be-called.example.com")
    img_path = _write_png(tmp_path)

    class MockEngine:
        def predict(self, path):
            return [
                {
                    "rec_texts": ["Local"],
                    "rec_scores": [0.95],
                    "rec_polys": [[[0, 0], [10, 0], [10, 10], [0, 10]]],
                }
            ]

    with patch("urllib.request.urlopen", side_effect=AssertionError("Should not call remote")):
        regions = extract_text_regions(img_path, ocr_engine=MockEngine())

    assert [r.text for r in regions] == ["Local"]


@pytest.mark.parametrize(
    "side_effect,expected",
    [
        (_make_http_error(401, "Unauthorized"), "HTTP 401"),
        (_make_http_error(500, "Server Error"), "HTTP 500"),
        (socket.timeout("timed out"), "timed out"),
    ],
)
def test_remote_ocr_error_paths(monkeypatch, tmp_path, side_effect, expected):
    monkeypatch.setenv("STAGE2B_REMOTE_URL", "https://ocr.trycloudflare.com")
    img_path = _write_png(tmp_path)

    with patch("urllib.request.urlopen", side_effect=side_effect):
        with pytest.raises(RuntimeError, match=expected):
            extract_text_regions(img_path)


# --- RemoteDeepMetrics ------------------------------------------------------


def test_remote_deep_metrics_caches_pair_and_sends_key():
    calls = []

    def fake_urlopen(req, timeout=0):
        calls.append(
            (req.full_url, {k.lower(): v for k, v in req.header_items()}, timeout)
        )
        return _FakeHTTPResponse({"lpips": 0.88, "clip": 0.94})

    metrics = RemoteDeepMetrics(
        base_url="https://metrics.trycloudflare.com/",
        api_key="metrics-key",
        timeout_s=30.0,
    )
    ref = np.zeros((16, 16, 3), dtype=np.uint8)
    cand = np.full((16, 16, 3), 255, dtype=np.uint8)

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        assert metrics.lpips(ref, cand) == pytest.approx(0.88)
        assert metrics.clip(ref, cand) == pytest.approx(0.94)

    assert len(calls) == 1
    url, headers, timeout = calls[0]
    assert url == "https://metrics.trycloudflare.com/v1/metrics/deep"
    assert headers["x-api-key"] == "metrics-key"
    assert timeout == 30.0


@pytest.mark.parametrize(
    "side_effect,expected",
    [
        (_make_http_error(401, "Unauthorized"), "HTTP 401"),
        (_make_http_error(500, "Server Error"), "HTTP 500"),
        (socket.timeout("timed out"), "timed out"),
    ],
)
def test_remote_deep_metrics_error_paths(side_effect, expected):
    metrics = RemoteDeepMetrics(base_url="https://metrics.trycloudflare.com", api_key="k")
    img = np.zeros((8, 8, 3), dtype=np.uint8)

    with patch("urllib.request.urlopen", side_effect=side_effect):
        with pytest.raises(RuntimeError, match=expected):
            metrics.lpips(img, img)
