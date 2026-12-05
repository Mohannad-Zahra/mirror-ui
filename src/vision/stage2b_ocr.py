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

import logging
import os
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


def extract_text_regions(
    image_path: str,
    ocr_engine: Optional[Any] = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD_OCR,
) -> List[TextRegion]:
    """
    Stage 2B entry point: read exact text and pixel boxes from a normalized image.

    Parameters:
        image_path: Path to the Stage 1 normalized PNG.
        ocr_engine: Optional pre-built engine (used by tests); default is PaddleOCR 3.x.
        confidence_threshold: Minimum confidence to keep (default 0.6).

    Raises FileNotFoundError when the image does not exist.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at: {image_path}")
    engine = ocr_engine if ocr_engine is not None else get_ocr_engine()
    raw = parse_paddle_result(engine.predict(image_path))
    return regions_to_text_regions(raw, confidence_threshold)
