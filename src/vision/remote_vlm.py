"""
Stage 2A remote inference: run Qwen2-VL on a hosted Gradio Space.

Disabled by default (configs/config.py, STAGE2A_REMOTE_ENABLED = False). Local
transformers inference stays the default path; this module is only used when the
flag is on, for machines without a GPU.

The Space must expose a Gradio API that takes an image and a prompt and returns
text, such as a Hugging Face ZeroGPU Space running Qwen2-VL.
"""

import io
import inspect
import json
import os
import socket
import tempfile
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Mapping, Optional, Tuple

from PIL import Image

from configs.config import (
    STAGE2A_REMOTE_API_NAME,
    STAGE2A_REMOTE_IMAGE_PARAM,
    STAGE2A_REMOTE_SPACE,
    STAGE2A_REMOTE_TEXT_PARAM,
)


def resolve_remote_vlm_url(explicit: Optional[str] = None) -> Optional[str]:
    """Resolve the remote FastAPI VLM server URL.

    Precedence: explicit argument -> STAGE2A_REMOTE_URL -> MIRROR_UI_REMOTE_URL.
    """
    for candidate in (
        explicit,
        os.environ.get("STAGE2A_REMOTE_URL"),
        os.environ.get("MIRROR_UI_REMOTE_URL"),
    ):
        if candidate and str(candidate).strip():
            return str(candidate).strip().rstrip("/")
    return None


def resolve_remote_api_key(explicit: Optional[str] = None) -> Optional[str]:
    """Resolve the API key for the remote FastAPI server.

    Precedence: explicit argument -> STAGE2A_REMOTE_API_KEY ->
    MIRROR_UI_REMOTE_API_KEY -> MIRROR_UI_LLM_API_KEY.
    """
    for candidate in (
        explicit,
        os.environ.get("STAGE2A_REMOTE_API_KEY"),
        os.environ.get("MIRROR_UI_REMOTE_API_KEY"),
        os.environ.get("MIRROR_UI_LLM_API_KEY"),
    ):
        if candidate and str(candidate).strip():
            return str(candidate).strip()
    return None


def _encode_multipart_form(
    fields: Optional[Mapping[str, Any]] = None,
    files: Optional[Mapping[str, Tuple[str, bytes, str]]] = None,
) -> Tuple[bytes, str]:
    """Encode form fields and binary files as multipart/form-data using stdlib only."""
    boundary = f"----MirrorUI{uuid.uuid4().hex}"
    chunks: List[bytes] = []

    for name, value in (fields or {}).items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8")
        )
        chunks.append(f"{value}\r\n".encode("utf-8"))

    for name, (filename, data, content_type) in (files or {}).items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode(
                "utf-8"
            )
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        chunks.append(data)
        chunks.append(b"\r\n")

    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)
    content_type_header = f"multipart/form-data; boundary={boundary}"
    return body, content_type_header


def _pil_to_png_bytes(pil_image: Image.Image) -> bytes:
    """Serialize a PIL image to PNG bytes."""
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()


class RemoteFastAPIVLMClient:
    """Lean stdlib HTTP client for the remote FastAPI ScreenVLM endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        timeout_s: float = 90.0,
        engine: str = "screenvlm",
        max_new_tokens: int = 3072,
        no_repeat_ngram_size: int = 0,
    ):
        resolved_url = (base_url or "").strip().rstrip("/")
        if not resolved_url:
            raise ValueError("RemoteFastAPIVLMClient requires a non-empty base_url.")
        self.base_url = resolved_url
        self.api_key = (api_key or "").strip() or None
        self.timeout_s = float(timeout_s)
        self.engine = engine
        self.max_new_tokens = int(max_new_tokens)
        self.no_repeat_ngram_size = int(no_repeat_ngram_size)

    def load_model(self) -> None:
        """No-op: model weights live on the remote FastAPI server."""
        return None

    def detect(
        self,
        pil_image: Image.Image,
        *,
        engine: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        no_repeat_ngram_size: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Call POST {base_url}/v1/vision/detect and return (elements, raw_text)."""
        png_bytes = _pil_to_png_bytes(pil_image)
        fields = {
            "engine": engine if engine is not None else self.engine,
            "max_new_tokens": (
                max_new_tokens if max_new_tokens is not None else self.max_new_tokens
            ),
            "no_repeat_ngram_size": (
                no_repeat_ngram_size
                if no_repeat_ngram_size is not None
                else self.no_repeat_ngram_size
            ),
        }
        body, content_type = _encode_multipart_form(
            fields=fields,
            files={"image": ("image.png", png_bytes, "image/png")},
        )
        url = f"{self.base_url}/v1/vision/detect"
        headers = {
            "Content-Type": content_type,
            "Accept": "application/json",
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                detail = ""
            if exc.code == 401:
                raise RuntimeError(
                    f"Remote VLM authentication failed (HTTP 401) at {url}: "
                    f"check API key configuration. {detail}".strip()
                ) from exc
            raise RuntimeError(
                f"Remote VLM server error (HTTP {exc.code}) at {url}: {detail or exc.reason}"
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise RuntimeError(
                f"Remote VLM request timed out after {self.timeout_s}s at {url}"
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise RuntimeError(
                    f"Remote VLM request timed out after {self.timeout_s}s at {url}"
                ) from exc
            raise RuntimeError(
                f"Remote VLM request failed at {url}: {exc.reason}"
            ) from exc

        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Remote VLM server returned invalid JSON from {url}: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise RuntimeError(
                f"Unexpected response from remote VLM server at {url}: expected JSON object."
            )
        elements = payload.get("elements")
        if not isinstance(elements, list):
            elements = []
        raw_text = payload.get("raw_text")
        if not isinstance(raw_text, str):
            raise RuntimeError(
                f"Unexpected response from remote VLM server at {url}: missing string raw_text."
            )
        return elements, raw_text

    def generate_response(self, pil_image: Image.Image, prompt_text: str = "") -> str:
        """Return raw_text from /v1/vision/detect for compatibility with infer_elements()."""
        _ = prompt_text
        _, raw_text = self.detect(pil_image)
        return raw_text


def _load_client(space_id: str, hf_token: Optional[str]) -> Any:
    """Create the Gradio client (imported lazily: only needed in remote mode)."""
    try:
        from gradio_client import Client
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "STAGE2A_REMOTE_ENABLED is True but gradio_client is not installed. "
            "Install it with: pip install gradio_client"
        ) from exc
    kwargs = {"verbose": False}
    if hf_token:
        # gradio_client 2.x renamed hf_token to token; support both.
        params = inspect.signature(Client.__init__).parameters
        kwargs["token" if "token" in params else "hf_token"] = hf_token
    return Client(space_id, **kwargs)


def _handle_file(path: str) -> Any:
    """Wrap a local path the way gradio_client expects."""
    from gradio_client import handle_file
    return handle_file(path)


class RemoteQwen2VLInference:
    """Calls a hosted Qwen2-VL Space and returns the raw model text."""

    def __init__(
        self,
        space_id: Optional[str] = None,
        api_name: str = STAGE2A_REMOTE_API_NAME,
        image_param: str = STAGE2A_REMOTE_IMAGE_PARAM,
        text_param: str = STAGE2A_REMOTE_TEXT_PARAM,
        hf_token: Optional[str] = None,
    ):
        self.space_id = (
            space_id
            or os.environ.get("STAGE2A_REMOTE_SPACE")
            or STAGE2A_REMOTE_SPACE
        )
        self.api_name = api_name
        self.image_param = image_param
        self.text_param = text_param
        # A token is optional; it only raises the Space's daily GPU quota.
        self.hf_token = hf_token or os.environ.get("STAGE2A_REMOTE_HF_TOKEN") or None
        self._client = None

    def get_client(self) -> Any:
        if self._client is None:
            self._client = _load_client(self.space_id, self.hf_token)
        return self._client

    def load_model(self) -> None:
        """No-op: the model lives on the Space. Kept for parity with Qwen2VLInference."""
        return None

    def generate_response(self, pil_image: Image.Image, prompt_text: str) -> str:
        """Send the image and prompt to the Space and return its text answer."""
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = tmp.name
            pil_image.save(tmp_path, format="PNG")

            result = self.get_client().predict(
                **{
                    self.image_param: _handle_file(tmp_path),
                    self.text_param: prompt_text,
                },
                api_name=self.api_name,
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

        if not isinstance(result, str):
            raise RuntimeError(
                "Unexpected response from the remote Space: expected text, got "
                f"{type(result).__name__}"
            )
        return result
