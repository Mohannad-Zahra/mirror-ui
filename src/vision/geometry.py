"""
Axis-aligned bounding box geometry helpers shared across Stages 3-7.
"""

from typing import Tuple

from src.common.types import BoundingBox


def area(box: BoundingBox) -> float:
    """Return non-negative area of a BoundingBox."""
    return max(0.0, box.w) * max(0.0, box.h)


def intersection(a: BoundingBox, b: BoundingBox) -> float:
    """Return intersection area between two BoundingBoxes."""
    x_left = max(a.x, b.x)
    y_top = max(a.y, b.y)
    x_right = min(a.x + a.w, b.x + b.w)
    y_bottom = min(a.y + a.h, b.y + b.h)
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    return (x_right - x_left) * (y_bottom - y_top)


def iou(a: BoundingBox, b: BoundingBox) -> float:
    """Return symmetric Intersection over Union in [0.0, 1.0]."""
    inter = intersection(a, b)
    if inter <= 0.0:
        return 0.0
    union = area(a) + area(b) - inter
    return inter / union if union > 0.0 else 0.0


def overlap_ratio(inner: BoundingBox, outer: BoundingBox) -> float:
    """Return intersection(inner, outer) / area(inner) in [0.0, 1.0]."""
    inner_area = area(inner)
    if inner_area <= 0.0:
        return 0.0
    return intersection(inner, outer) / inner_area


def center(box: BoundingBox) -> Tuple[float, float]:
    """Return (cx, cy) center coordinates of a BoundingBox."""
    return (box.x + box.w / 2.0, box.y + box.h / 2.0)
