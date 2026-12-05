"""
Backward-compatibility alias for src.vision.stage2b_ocr.
"""

from src.vision.stage2b_ocr import (
    extract_text_regions,
    parse_paddle_result,
    polygon_to_bbox,
    regions_to_text_regions,
)

__all__ = [
    "extract_text_regions",
    "parse_paddle_result",
    "polygon_to_bbox",
    "regions_to_text_regions",
]
