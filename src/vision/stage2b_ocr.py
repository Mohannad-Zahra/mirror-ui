"""
Stage 2B - OCR Text Extraction (PaddleOCR) (Person 2 CV Pipeline, ISSUE-010)

Responsibilities:
1. Run PaddleOCR 3.x on the Stage 1 normalized image.
2. Isolate all PaddleOCR-version-specific parsing in ``parse_paddle_result`` so the
   rest of the stage works on plain (polygon, text, confidence) tuples.
3. Convert 4-point polygons to axis-aligned bounding boxes (AABB).
4. Drop regions below CONFIDENCE_THRESHOLD_OCR. Text is never modified.

Stage 2B is stateless and independent of Stage 2A: it only reads the image file.
"""

import json
import logging
import os
import socket
import urllib.error
import urllib.request
import uuid
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from configs.config import CONFIDENCE_THRESHOLD_OCR
from src.common.types import BoundingBox, TextRegion

logger = logging.getLogger(__name__)

# (polygon as list of [x, y] points, text, confidence)
RawRegion = Tuple[Any, str, float]

_OCR_ENGINE: Optional[Any] = None


def get_ocr_engine() -> Any:
    """Lazily create the PaddleOCR 3.x engine (created once, reused)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from paddleocr import PaddleOCR  # imported lazily: heavy dependency

        _OCR_ENGINE = PaddleOCR(
            lang="en",
            use_textline_orientation=True,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            # paddlepaddle 3.3 crashes in oneDNN (ConvertPirAttribute2RuntimeAttribute)
            # on CPU detection; disabling MKLDNN avoids it with identical results.
            enable_mkldnn=False,
        )
    return _OCR_ENGINE


def parse_paddle_result(result: Any) -> List[RawRegion]:
    """
    Convert a PaddleOCR 3.x ``predict()`` result into plain tuples.

    ``result`` is a list with one dict-like entry per image. Each entry has the
    parallel lists ``rec_texts``, ``rec_scores`` and ``rec_polys``. An entry whose
    lists differ in length is skipped with a warning. Empty results give [].
    """
    regions: List[RawRegion] = []
    if not result:
        return regions
    for page in result:
        if page is None:
            continue
        texts = page.get("rec_texts") if hasattr(page, "get") else None
        scores = page.get("rec_scores") if hasattr(page, "get") else None
        polys = page.get("rec_polys") if hasattr(page, "get") else None
        texts = [] if texts is None else list(texts)
        scores = [] if scores is None else list(scores)
        polys = [] if polys is None else list(polys)
        if not (len(texts) == len(scores) == len(polys)):
            logger.warning(
                "PaddleOCR result skipped: list lengths differ (texts=%d, scores=%d, polys=%d)",
                len(texts),
                len(scores),
                len(polys),
            )
            continue
        for poly, text, score in zip(polys, texts, scores):
            regions.append((poly, text, float(score)))
    return regions


def polygon_to_bbox(polygon: Sequence[Sequence[float]]) -> BoundingBox:
    """Axis-aligned box around a polygon: x/y = min corner, w/h = extent."""
    pts = np.asarray(polygon, dtype=float).reshape(-1, 2)
    x = float(pts[:, 0].min())
    y = float(pts[:, 1].min())
    return BoundingBox(
        x=x,
        y=y,
        w=float(pts[:, 0].max()) - x,
        h=float(pts[:, 1].max()) - y,
    )


def regions_to_text_regions(
    raw_regions: Sequence[RawRegion],
    confidence_threshold: float = CONFIDENCE_THRESHOLD_OCR,
) -> List[TextRegion]:
    """Build TextRegions, dropping confidence < threshold (== threshold is kept)."""
    out: List[TextRegion] = []
    for polygon, text, confidence in raw_regions:
        if confidence < confidence_threshold:
            continue
        out.append(
            TextRegion(
                text=text,  # exact string, never normalized
                bounds=polygon_to_bbox(polygon),
                confidence=float(confidence),
            )
        )
    return out


def _resolve_remote_ocr_url() -> Optional[str]:
    for candidate in (
        os.environ.get("STAGE2B_REMOTE_URL"),
        os.environ.get("MIRROR_UI_REMOTE_URL"),
    ):
        if candidate and candidate.strip():
            return candidate.strip().rstrip("/")
    return None


def _resolve_remote_ocr_api_key() -> Optional[str]:
    for candidate in (
        os.environ.get("STAGE2B_REMOTE_API_KEY"),
        os.environ.get("MIRROR_UI_REMOTE_API_KEY"),
        os.environ.get("MIRROR_UI_LLM_API_KEY"),
    ):
        if candidate and candidate.strip():
            return candidate.strip()
    return None


def _extract_text_regions_remote(
    image_path: str,
    base_url: str,
    api_key: Optional[str] = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD_OCR,
    timeout_s: float = 60.0,
) -> List[TextRegion]:
    """Call POST {base_url}/v1/vision/ocr and deserialize TextRegions."""
    with open(image_path, "rb") as fh:
        image_bytes = fh.read()

    boundary = f"----MirrorUIOCR{uuid.uuid4().hex}"
    filename = os.path.basename(image_path) or "image.png"
    body = b"".join(
        [
            f"--{boundary}\r\n".encode("utf-8"),
            f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'.encode(
                "utf-8"
            ),
            b"Content-Type: image/png\r\n\r\n",
            image_bytes,
            f"\r\n--{boundary}--\r\n".encode("utf-8"),
        ]
    )
    url = f"{base_url.rstrip('/')}/v1/vision/ocr"
    headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Accept": "application/json",
    }
    if api_key:
        headers["X-API-Key"] = api_key

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            detail = ""
        if exc.code == 401:
            raise RuntimeError(
                f"Remote OCR authentication failed (HTTP 401) at {url}: "
                f"check API key configuration. {detail}".strip()
            ) from exc
        raise RuntimeError(
            f"Remote OCR server error (HTTP {exc.code}) at {url}: {detail or exc.reason}"
        ) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise RuntimeError(
            f"Remote OCR request timed out after {timeout_s}s at {url}"
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise RuntimeError(
                f"Remote OCR request timed out after {timeout_s}s at {url}"
            ) from exc
        raise RuntimeError(
            f"Remote OCR request failed at {url}: {exc.reason}"
        ) from exc

    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Remote OCR server returned invalid JSON from {url}: {exc}"
        ) from exc

    raw_items = payload.get("text_regions", []) if isinstance(payload, dict) else []
    out: List[TextRegion] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        conf = float(item.get("confidence", 0.0))
        if conf < confidence_threshold:
            continue
        bounds = item.get("bounds") or {}
        if not isinstance(bounds, dict):
            continue
        out.append(
            TextRegion(
                text=str(item.get("text", "")),
                bounds=BoundingBox(
                    x=float(bounds.get("x", 0.0)),
                    y=float(bounds.get("y", 0.0)),
                    w=float(bounds.get("w", 0.0)),
                    h=float(bounds.get("h", 0.0)),
                ),
                confidence=conf,
            )
        )
    return out


def extract_text_regions(
    image_path: str,
    ocr_engine: Optional[Any] = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD_OCR,
) -> List[TextRegion]:
    """
    Stage 2B entry point: read exact text and pixel boxes from a normalized image.

    Parameters:
        image_path: Path to the Stage 1 normalized PNG.
        ocr_engine: Optional pre-built engine (used by tests); default is remote OCR
            when STAGE2B_REMOTE_URL / MIRROR_UI_REMOTE_URL is set, else PaddleOCR 3.x.
        confidence_threshold: Minimum confidence to keep (default 0.6).

    Raises FileNotFoundError when the image does not exist.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at: {image_path}")
    if ocr_engine is None:
        remote_url = _resolve_remote_ocr_url()
        if remote_url:
            return _extract_text_regions_remote(
                image_path,
                base_url=remote_url,
                api_key=_resolve_remote_ocr_api_key(),
                confidence_threshold=confidence_threshold,
            )
    engine = ocr_engine if ocr_engine is not None else get_ocr_engine()
    raw = parse_paddle_result(engine.predict(image_path))
    return regions_to_text_regions(raw, confidence_threshold)
