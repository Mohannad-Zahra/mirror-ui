"""
Stage 2A remote inference: run Qwen2-VL on a hosted Gradio Space.

Disabled by default (configs/config.py, STAGE2A_REMOTE_ENABLED = False). Local
transformers inference stays the default path; this module is only used when the
flag is on, for machines without a GPU.

The Space must expose a Gradio API that takes an image and a prompt and returns
text, such as a Hugging Face ZeroGPU Space running Qwen2-VL.
"""

import inspect
import os
import tempfile
from typing import Any, Optional

from PIL import Image

from configs.config import (
    STAGE2A_REMOTE_API_NAME,
    STAGE2A_REMOTE_IMAGE_PARAM,
    STAGE2A_REMOTE_SPACE,
    STAGE2A_REMOTE_TEXT_PARAM,
)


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
