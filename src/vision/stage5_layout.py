"""
Stage 5: Layout Annotation (ISSUE-017 & ISSUE-018).

Infers resolution-independent semantic layout labels (direction, gap, align,
justify) for every parent node with >= 2 children and reorders children into
reading order.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from configs.config import (
    ALIGN_CV_THRESHOLD,
    DIRECTION_CV_THRESHOLD,
    GAP_THRESHOLDS_PX,
    GRID_BAND_TOLERANCE,
    JUSTIFY_EDGE_TOLERANCE_RATIO,
)
from src.common.types import BoundingBox, UIRNode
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
    if len(y_bands) >= 2 and len(x_bands) >= 2:
        total_cells = len(y_bands) * len(x_bands)
        min_for_incomplete_last = (len(y_bands) - 1) * len(x_bands) + 1
        y_bands_sorted = sorted(
            y_bands,
            key=lambda idxs: float(np.mean([children[i].y for i in idxs])),
        )
        full_prefix_rows = all(len(band) >= 2 for band in y_bands_sorted[:-1])
        if full_prefix_rows and min_for_incomplete_last <= n <= total_cells:
            return "grid"

    return "row" if cv_y <= cv_x else "column"


def mean_gap_px(children: Sequence[BoundingBox], direction: str) -> Optional[float]:
    """Compute mean consecutive trailing-to-leading edge gap in pixels (clamped >= 0)."""
    if len(children) < 2 or direction == "none":
        return None

    gaps: List[float] = []
    if direction == "row":
        ordered = sorted(children, key=lambda b: (b.x, b.y))
        for a, b in zip(ordered, ordered[1:]):
            gaps.append(max(0.0, b.x - (a.x + a.w)))
    elif direction == "column":
        ordered = sorted(children, key=lambda b: (b.y, b.x))
        for a, b in zip(ordered, ordered[1:]):
            gaps.append(max(0.0, b.y - (a.y + a.h)))
    else:  # grid
        y_bands, _ = _grid_bands(children)
        y_bands.sort(key=lambda idxs: float(np.mean([children[i].y for i in idxs])))
        for band in y_bands:
            row_boxes = sorted((children[i] for i in band), key=lambda b: b.x)
            for a, b in zip(row_boxes, row_boxes[1:]):
                gaps.append(max(0.0, b.x - (a.x + a.w)))
        for b1, b2 in zip(y_bands, y_bands[1:]):
            row1_bottom = max(children[i].y + children[i].h for i in b1)
            row2_top = min(children[i].y for i in b2)
            gaps.append(max(0.0, row2_top - row1_bottom))

    return float(np.mean(gaps)) if gaps else 0.0


def estimate_gap(
    children: Sequence[BoundingBox],
    direction: str,
    thresholds: Tuple[float, float, float] = GAP_THRESHOLDS_PX,
) -> str:
    """Map mean gap in pixels to semantic label: none | small | medium | large."""
    avg = mean_gap_px(children, direction)
    if avg is None:
        return "none"
    t_none, t_small, t_medium = thresholds
    if avg < t_none:
        return "none"
    if avg < t_small:
        return "small"
    if avg < t_medium:
        return "medium"
    return "large"


def classify_align(
    children: Sequence[BoundingBox],
    direction: str,
    cv_threshold: float = ALIGN_CV_THRESHOLD,
) -> str:
    """Classify cross-axis alignment: start | center | end | stretch."""
    if len(children) < 2 or direction in ("none", "grid"):
        return "start"

    if direction == "row":
        starts = [b.y for b in children]
        centers = [b.y + b.h / 2.0 for b in children]
        ends = [b.y + b.h for b in children]
        mean_cross = float(np.mean([b.h for b in children])) or 1.0
    else:  # column
        starts = [b.x for b in children]
        centers = [b.x + b.w / 2.0 for b in children]
        ends = [b.x + b.w for b in children]
        mean_cross = float(np.mean([b.w for b in children])) or 1.0

    cvs = [
        ("start", float(np.std(starts)) / mean_cross),
        ("center", float(np.std(centers)) / mean_cross),
        ("end", float(np.std(ends)) / mean_cross),
    ]
    best_label, best_cv = min(cvs, key=lambda item: item[1])
    if best_cv < cv_threshold:
        return best_label
    return "stretch"


def classify_justify(
    children: Sequence[BoundingBox],
    direction: str,
    parent: BoundingBox,
    edge_tol_ratio: float = JUSTIFY_EDGE_TOLERANCE_RATIO,
) -> str:
    """Classify main-axis distribution: start | center | end | between."""
    if len(children) < 2 or direction in ("none", "grid"):
        return "start"

    if direction == "row":
        p_start, p_extent = parent.x, parent.w
        c_min = min(b.x for b in children)
        c_max = max(b.x + b.w for b in children)
    else:  # column
        p_start, p_extent = parent.y, parent.h
        c_min = min(b.y for b in children)
        c_max = max(b.y + b.h for b in children)

    if p_extent <= 0.0:
        return "start"

    lead = max(0.0, c_min - p_start)
    trail = max(0.0, (p_start + p_extent) - c_max)
    tol = edge_tol_ratio * p_extent

    if lead <= tol and trail <= tol:
        if direction == "column":
            return "start"
        return "between"
    if abs(lead - trail) <= tol and lead > tol:
        return "center"
    return "start" if lead <= trail else "end"


def _sort_children_reading_order(children: List[UIRNode], direction: str) -> List[UIRNode]:
    if direction == "row":
        return sorted(children, key=lambda c: (c.bounds.x, c.bounds.y))
    if direction == "column":
        return sorted(children, key=lambda c: (c.bounds.y, c.bounds.x))
    if direction == "grid" and len(children) >= 2:
        mean_h = float(np.mean([c.bounds.h for c in children])) or 1.0
        band_tol = GRID_BAND_TOLERANCE * mean_h
        # Sort by y first, then snap to row bands for clean row-major order.
        by_y = sorted(children, key=lambda c: c.bounds.y)
        ordered: List[UIRNode] = []
        band: List[UIRNode] = [by_y[0]]
        anchor_cy = by_y[0].bounds.y + by_y[0].bounds.h / 2.0
        for child in by_y[1:]:
            cy = child.bounds.y + child.bounds.h / 2.0
            if abs(cy - anchor_cy) <= band_tol:
                band.append(child)
            else:
                ordered.extend(sorted(band, key=lambda c: c.bounds.x))
                band = [child]
                anchor_cy = cy
        ordered.extend(sorted(band, key=lambda c: c.bounds.x))
        return ordered
    return sorted(children, key=lambda c: (c.bounds.y, c.bounds.x))


def annotate_layout(root: UIRNode) -> UIRNode:
    """
    Iterative DFS pass annotating ``direction``, ``gap``, ``align``, ``justify``
    on every node in the tree and sorting children into reading order.
    """
    stack: List[UIRNode] = [root]
    while stack:
        node = stack.pop()
        if len(node.children) >= 2:
            boxes = [c.bounds for c in node.children]
            direction = classify_direction(boxes)
            node.direction = direction
            node.gap = estimate_gap(boxes, direction)
            node.align = classify_align(boxes, direction)
            node.justify = classify_justify(boxes, direction, node.bounds)
            node.children = _sort_children_reading_order(node.children, direction)
        else:
            node.direction = "none"
            node.gap = "none"
            node.justify = "start"
            if len(node.children) == 1 and node.bounds.w > 0:
                child = node.children[0]
                rel_left = max(0.0, child.bounds.x - node.bounds.x)
                rel_right = max(
                    0.0,
                    (node.bounds.x + node.bounds.w) - (child.bounds.x + child.bounds.w),
                )
                if abs(rel_left - rel_right) <= max(4.0, 0.10 * node.bounds.w) and rel_left > 0.05 * node.bounds.w:
                    node.align = "center"
                elif rel_right < rel_left and rel_right <= 0.15 * node.bounds.w and rel_left > 0.15 * node.bounds.w:
                    node.align = "end"
                else:
                    node.align = "start"
            else:
                node.align = "start"
        stack.extend(node.children)
    return root
