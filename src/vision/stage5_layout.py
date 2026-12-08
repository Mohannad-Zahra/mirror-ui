"""
Stage 5: Layout Annotation (ISSUE-017 & ISSUE-018).

Infers resolution-independent semantic layout labels (direction, gap, align,
justify) for every parent node with >= 2 children and reorders children into
reading order.
"""

from typing import List, Sequence, Tuple

import numpy as np

from configs.config import DIRECTION_CV_THRESHOLD, GRID_BAND_TOLERANCE
from src.common.types import BoundingBox
from src.vision.geometry import center


def _cluster_1d(values: Sequence[float], tolerance: float) -> List[List[int]]:
    """Group indices whose 1D coordinate differs by at most ``tolerance``."""
    if not values:
        return []
    order = sorted(range(len(values)), key=lambda i: values[i])
    bands: List[List[int]] = [[order[0]]]
    anchor = values[order[0]]
    for idx in order[1:]:
        if abs(values[idx] - anchor) <= tolerance:
            bands[-1].append(idx)
        else:
            bands.append([idx])
            anchor = values[idx]
    return bands


def _grid_bands(
    children: Sequence[BoundingBox],
    band_tolerance: float = GRID_BAND_TOLERANCE,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Return (y_bands, x_bands) of child indices."""
    centers = [center(b) for b in children]
    mean_w = float(np.mean([b.w for b in children])) or 1.0
    mean_h = float(np.mean([b.h for b in children])) or 1.0
    y_bands = _cluster_1d([c[1] for c in centers], band_tolerance * mean_h)
    x_bands = _cluster_1d([c[0] for c in centers], band_tolerance * mean_w)
    return y_bands, x_bands


def classify_direction(
    children: Sequence[BoundingBox],
    cv_threshold: float = DIRECTION_CV_THRESHOLD,
    band_tolerance: float = GRID_BAND_TOLERANCE,
) -> str:
    """
    Classify child flow direction as ``"row"``, ``"column"``, ``"grid"``, or ``"none"``.
    """
    n = len(children)
    if n <= 1:
        return "none"

    centers = [center(b) for b in children]
    mean_w = float(np.mean([b.w for b in children])) or 1.0
    mean_h = float(np.mean([b.h for b in children])) or 1.0

    cv_y = float(np.std([c[1] for c in centers])) / mean_h
    cv_x = float(np.std([c[0] for c in centers])) / mean_w

    if cv_y < cv_threshold:
        return "row"
    if cv_x < cv_threshold:
        return "column"

    y_bands, x_bands = _grid_bands(children, band_tolerance=band_tolerance)
    if len(y_bands) >= 2 and len(x_bands) >= 2 and len(y_bands) * len(x_bands) == n:
        return "grid"

    return "row" if cv_y <= cv_x else "column"
