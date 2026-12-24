"""
Stage 2A-CV: deterministic OpenCV refinement of the VLM element list.

Why this exists
---------------
ScreenVLM is a 316M-parameter model. On flat, synthetic or wireframe-like pages it stops after a
handful of tags: measured on ``tests/fixtures/cards_page.png`` it emitted 4 tags (2 text boxes and
2 ``Image`` boxes) and then ``<|end_of_text|>``. The result was

  * a missing third card, the header bar, the inner image blocks and every button,
  * the two cards that were found labelled ``image`` instead of ``card``.

Rather than retrying a model that is confident about its own (short) answer, this stage adds
evidence the model does not use: flat-colour rectangles in the pixels. It does three things and
nothing else:

  1. **Recover** - a flat rectangular region that no VLM element covers becomes a new element.
  2. **Snap**    - a VLM box that matches a region (IoU >= 0.5) takes the region's exact edges.
  3. **Relabel** - a *generic* VLM label (image / container / section) is replaced only when the
     structure contradicts it: a region that encloses two or more other regions is a card, a
     full-width bar at the top is a header, a saturated wide-and-short leaf is a button. Specific
     VLM labels (button, input, ...) are never overwritten.

It is pure NumPy + OpenCV, has no model weights, and is opt-in (``run_pipeline(cv_refine=True)``)
so the published Stage 2A IoU numbers are not silently changed.

Limits (stated, not hidden): it only sees *flat-colour* rectangles. Photographs, gradients,
outlined-only boxes and rounded blobs are left to the VLM. On a JPEG with heavy noise fewer regions
are proposed; the stage then degrades to a no-op rather than inventing boxes.
"""

import colorsys
import logging
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.common.types import BoundingBox, Stage2AResult, StyleHints, TextRegion, UIElement
from src.vision.geometry import area, iou, overlap_ratio
from src.vision.stage2a_vlm import deduplicate_elements

log = logging.getLogger(__name__)

try:  # OpenCV is a hard requirement of Stage 1 already; keep the import guarded for tests
    import cv2

    HAS_OPENCV = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    HAS_OPENCV = False

# Quantisation step for "same colour". 3 keeps #F8FAFC (page) and #FFFFFF (card) apart while
# absorbing +-1 JPEG/antialias noise.
COLOR_BIN = 3
MAX_COLORS = 24
MIN_AREA_FRACTION = 0.0015      # of the page; smaller regions are text / glyph noise
MIN_REGION_W = 12
MIN_REGION_H = 8
RECT_FILL_MIN = 0.92            # filled external-contour area / bbox area
PAGE_BACKGROUND_FRACTION = 0.90  # a region this large is the page, not an element
DEDUP_IOU = 0.85
MATCH_IOU = 0.50
SNAP_TOLERANCE_PX = 1.0
MAX_ADDED = 60

# Labels the VLM uses when it does not really know; structure may overrule these.
GENERIC_TYPES = frozenset({"image", "container", "section"})
# Labels only structural evidence is allowed to assign.
STRUCTURAL_TYPES = frozenset({"card", "header", "footer", "button", "input"})

_OUTLINED_FILL_MIN = 0.85
_OUTLINED_BORDER_DIST = 18.0
_NUM_BG_BANDS = 5
_SKETCH_SAT_MAX = 0.08
_SKETCH_RECT_FILL_MIN = 0.78
_SKETCH_MIN_W_FRAC = 0.12
_SKETCH_MIN_H_FRAC = 0.06
_SKETCH_MAX_AREA_FRAC = 0.85


@dataclass
class CVRegion:
    """One flat-colour rectangle found in the pixels."""

    bounds: BoundingBox
    color: Tuple[int, int, int]
    type: str = "container"
    descendants: int = 0
    id: int = 0


@dataclass
class RefineReport:
    regions_proposed: int = 0
    added: int = 0
    relabeled: int = 0
    snapped: int = 0
    relabels: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regions_proposed": self.regions_proposed,
            "added": self.added,
            "relabeled": self.relabeled,
            "snapped": self.snapped,
            "relabels": list(self.relabels),
        }


def _hex(color: Tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*color)


def _parse_hex(value: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not value or not isinstance(value, str):
        return None
    s = value.strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return None


def _same_color(
    a: Tuple[int, int, int],
    b: Tuple[int, int, int],
    tol: int = COLOR_BIN * 2,
) -> bool:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tol


def _saturation(color: Tuple[int, int, int]) -> float:
    r, g, b = (c / 255.0 for c in color)
    return colorsys.rgb_to_hsv(r, g, b)[1]


def _luminance(color: Tuple[int, int, int]) -> float:
    r, g, b = (c / 255.0 for c in color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _detect_full_width_bands(
    rgb: np.ndarray,
    page_bg_value: Optional[int] = None,
) -> List[CVRegion]:
    """Detect full-width flat-colour horizontal bands from left/right margin strips.

    Scanning both margins row-by-row avoids clipping a hero or banner that crosses
    a fixed background-estimation band boundary and ignores foreground text or
    buttons placed inside the band.
    """
    height, width = rgb.shape[:2]
    if height < 40 or width < 8:
        return []

    strip_w = max(4, int(0.025 * width))
    strip_w = min(strip_w, width // 2)
    min_h = max(40, int(0.08 * height))
    max_h = int(0.70 * height)

    binned = (rgb // COLOR_BIN).astype(np.int32)
    packed = (binned[..., 0] << 16) | (binned[..., 1] << 8) | binned[..., 2]
    left_strips = packed[:, :strip_w]
    right_strips = packed[:, width - strip_w:]

    if page_bg_value is None:
        margins = np.concatenate([left_strips.ravel(), right_strips.ravel()])
        vals, cnts = np.unique(margins, return_counts=True)
        page_bg_value = int(vals[int(np.argmax(cnts))])

    row_vals = np.full(height, -1, dtype=np.int32)
    min_match = max(1, int(np.ceil(0.90 * strip_w)))
    for y in range(height):
        ls = left_strips[y]
        rs = right_strips[y]
        candidate = int(ls[0])
        if np.all(ls == candidate) and np.all(rs == candidate):
            row_vals[y] = candidate
            continue
        l_vals, l_cnts = np.unique(ls, return_counts=True)
        l_idx = int(np.argmax(l_cnts))
        if int(l_cnts[l_idx]) < min_match:
            continue
        l_mode = int(l_vals[l_idx])
        if int(np.count_nonzero(rs == l_mode)) >= min_match:
            row_vals[y] = l_mode

    bands: List[CVRegion] = []
    y = 0
    while y < height:
        val = int(row_vals[y])
        if val == -1 or val == page_bg_value:
            y += 1
            continue
        y_start = y
        while y < height and int(row_vals[y]) == val:
            y += 1
        y_end = y
        h = y_end - y_start
        if h < min_h or h > max_h:
            continue

        margin_rgb = np.concatenate(
            [rgb[y_start:y_end, :strip_w], rgb[y_start:y_end, width - strip_w:]],
            axis=1,
        )
        med = np.median(margin_rgb.reshape(-1, 3), axis=0)
        color = (
            int(round(float(med[0]))),
            int(round(float(med[1]))),
            int(round(float(med[2]))),
        )

        if y_start <= 0.03 * height and h <= 0.20 * height:
            region_type = "header"
        elif y_end >= 0.97 * height and h <= 0.30 * height:
            region_type = "footer"
        else:
            region_type = "section"

        bands.append(
            CVRegion(
                bounds=BoundingBox(0.0, float(y_start), float(width), float(h)),
                color=color,
                type=region_type,
            )
        )
    return bands


def _estimate_band_backgrounds(packed: np.ndarray) -> List[int]:
    """Estimate page background colour per horizontal band using left/right edge medians."""
    height = packed.shape[0]
    n_bands = max(1, min(_NUM_BG_BANDS, height))
    edges = np.linspace(0, height, n_bands + 1, dtype=int)

    # Fallback global body background from middle rows (rows 25%..75%).
    lo = int(0.25 * height)
    hi = max(int(0.75 * height), lo + 1)
    mid_vals, mid_counts = np.unique(
        np.concatenate([packed[lo:hi, 0], packed[lo:hi, -1]]),
        return_counts=True,
    )
    fallback_bg = int(mid_vals[int(np.argmax(mid_counts))])

    band_bgs: List[int] = []
    for i in range(n_bands):
        y0, y1 = int(edges[i]), int(edges[i + 1])
        if y1 <= y0:
            band_bgs.append(fallback_bg)
            continue
        strip = np.concatenate([packed[y0:y1, 0], packed[y0:y1, -1]])
        strip_vals, strip_counts = np.unique(strip, return_counts=True)
        top_idx = int(np.argmax(strip_counts))
        # Only override the body background when one colour clearly owns >= 65%
        # of the band edges (avoids swallowing a full-width header/footer bar).
        if float(strip_counts[top_idx]) / float(max(1, strip.size)) >= 0.65:
            band_bgs.append(int(strip_vals[top_idx]))
        else:
            band_bgs.append(fallback_bg)
    return band_bgs


def _propose_outlined_regions(
    rgb: np.ndarray,
    existing: Sequence[CVRegion],
) -> List[CVRegion]:
    """Detect bordered white/light cards and inputs via Canny + morphological close."""
    if not HAS_OPENCV:  # pragma: no cover
        return []
    height, width = rgb.shape[:2]
    page_area = float(width * height)
    min_bbox_area = max(300.0, MIN_AREA_FRACTION * page_area)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    kernel = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []

    proposed: List[CVRegion] = []
    for contour, node in zip(contours, hierarchy[0]):
        if node[3] != -1:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < MIN_REGION_W or h < MIN_REGION_H or w * h < min_bbox_area:
            continue
        if w * h >= PAGE_BACKGROUND_FRACTION * page_area:
            continue
        if cv2.contourArea(contour) / float(w * h) < _OUTLINED_FILL_MIN:
            continue
        bounds = BoundingBox(float(x), float(y), float(w), float(h))
        if any(iou(bounds, other.bounds) >= DEDUP_IOU for other in existing):
            continue
        if any(iou(bounds, other.bounds) >= DEDUP_IOU for other in proposed):
            continue

        # Verify border actually contrasts with interior median.
        pad = 2 if min(w, h) >= 12 else 1
        inner = rgb[y + pad:y + h - pad, x + pad:x + w - pad]
        if inner.size == 0:
            continue
        med_rgb = np.median(inner.reshape(-1, 3), axis=0)
        top_edge = rgb[y, x:x + w].astype(np.float32)
        bot_edge = rgb[y + h - 1, x:x + w].astype(np.float32)
        left_edge = rgb[y:y + h, x].astype(np.float32)
        right_edge = rgb[y:y + h, x + w - 1].astype(np.float32)
        side_diffs = [
            float(np.median(np.linalg.norm(edge - med_rgb, axis=1)))
            for edge in (top_edge, bot_edge, left_edge, right_edge)
            if edge.shape[0] > 0
        ]
        if sum(1 for d in side_diffs if d >= _OUTLINED_BORDER_DIST) < 3:
            continue

        color = (int(round(float(med_rgb[0]))), int(round(float(med_rgb[1]))), int(round(float(med_rgb[2]))))
        proposed.append(CVRegion(bounds=bounds, color=color))
    return proposed


def _propose_sketch_outlined_regions(
    rgb: np.ndarray,
    existing: Sequence[CVRegion],
) -> List[CVRegion]:
    """Detect outlined boxes in low-saturation sketches/wireframes via adaptive threshold."""
    if not HAS_OPENCV:  # pragma: no cover
        return []
    height, width = rgb.shape[:2]
    if width < 16 or height < 16:
        return []
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mean_sat = float(np.mean(hsv[..., 1])) / 255.0
    if mean_sat >= _SKETCH_SAT_MAX:
        return []

    page_area = float(width * height)
    min_w = _SKETCH_MIN_W_FRAC * width
    min_h = _SKETCH_MIN_H_FRAC * height
    max_area = _SKETCH_MAX_AREA_FRAC * page_area

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        8,
    )
    kernel = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []

    candidates: List[Tuple[float, BoundingBox]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        box_area = float(w * h)
        if w < min_w or h < min_h or box_area >= max_area or box_area <= 0.0:
            continue
        if cv2.contourArea(contour) / box_area < _SKETCH_RECT_FILL_MIN:
            continue
        candidates.append((box_area, BoundingBox(float(x), float(y), float(w), float(h))))

    # Largest first so the outer contour wins over its inner hole contour at DEDUP_IOU.
    candidates.sort(key=lambda item: -item[0])

    proposed: List[CVRegion] = []
    for _, bounds in candidates:
        if any(iou(bounds, other.bounds) >= DEDUP_IOU for other in existing):
            continue
        if any(iou(bounds, other.bounds) >= DEDUP_IOU for other in proposed):
            continue
        x, y, w, h = int(bounds.x), int(bounds.y), int(bounds.w), int(bounds.h)
        pad = 2 if min(w, h) >= 12 else 1
        inner = rgb[y + pad:y + h - pad, x + pad:x + w - pad]
        if inner.size == 0:
            continue
        med_rgb = np.median(inner.reshape(-1, 3), axis=0)
        color = (
            int(round(float(med_rgb[0]))),
            int(round(float(med_rgb[1]))),
            int(round(float(med_rgb[2]))),
        )
        proposed.append(CVRegion(bounds=bounds, color=color))
    return proposed


def _propose_ocr_guided_regions(
    rgb: np.ndarray,
    packed: np.ndarray,
    band_bgs: Sequence[int],
    ocr_regions: Sequence[TextRegion],
    existing_boxes: Sequence[BoundingBox],
) -> List[CVRegion]:
    """Recover solid-coloured enclosing rectangles for uncovered OCR regions."""
    if not HAS_OPENCV or not ocr_regions:
        return []
    height, width = rgb.shape[:2]
    page_area = float(width * height)
    min_bbox_area = max(300.0, MIN_AREA_FRACTION * page_area)
    n_bands = len(band_bgs)
    band_edges = np.linspace(0, height, n_bands + 1, dtype=int)

    def _band_bg_at(py: int) -> int:
        for i in range(n_bands):
            if band_edges[i] <= py < band_edges[i + 1]:
                return band_bgs[i]
        return band_bgs[-1]

    proposed: List[CVRegion] = []
    for tr in ocr_regions:
        if any(overlap_ratio(tr.bounds, b) >= MATCH_IOU for b in existing_boxes):
            continue
        if any(overlap_ratio(tr.bounds, r.bounds) >= MATCH_IOU for r in proposed):
            continue

        tx0 = max(0, min(width - 1, int(round(tr.bounds.x))))
        ty0 = max(0, min(height - 1, int(round(tr.bounds.y))))
        tx1 = max(tx0 + 1, min(width, int(round(tr.bounds.x + tr.bounds.w))))
        ty1 = max(ty0 + 1, min(height, int(round(tr.bounds.y + tr.bounds.h))))

        # Sample pixels immediately surrounding the OCR box.
        ring_samples: List[np.ndarray] = []
        if ty0 >= 2:
            ring_samples.append(packed[max(0, ty0 - 2):ty0, tx0:tx1].ravel())
        if ty1 + 2 <= height:
            ring_samples.append(packed[ty1:min(height, ty1 + 2), tx0:tx1].ravel())
        if tx0 >= 2:
            ring_samples.append(packed[ty0:ty1, max(0, tx0 - 2):tx0].ravel())
        if tx1 + 2 <= width:
            ring_samples.append(packed[ty0:ty1, tx1:min(width, tx1 + 2)].ravel())
        if not ring_samples:
            continue

        vals, cnts = np.unique(np.concatenate(ring_samples), return_counts=True)
        dom_val = int(vals[int(np.argmax(cnts))])
        cy = (ty0 + ty1) // 2
        if dom_val == _band_bg_at(cy):
            continue

        mask = (packed == dom_val).astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        cx = (tx0 + tx1) // 2
        for contour, node in zip(contours, hierarchy[0]):
            if node[3] != -1:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if not (x <= cx <= x + w and y <= cy <= y + h):
                continue
            if w < MIN_REGION_W or h < MIN_REGION_H or w * h < min_bbox_area:
                continue
            if w * h >= PAGE_BACKGROUND_FRACTION * page_area:
                continue
            if cv2.contourArea(contour) / float(w * h) < RECT_FILL_MIN:
                continue
            cand = BoundingBox(float(x), float(y), float(w), float(h))
            if any(iou(cand, b) >= DEDUP_IOU for b in existing_boxes):
                break
            if any(iou(cand, r.bounds) >= DEDUP_IOU for r in proposed):
                break
            sub = rgb[y:y + h, x:x + w]
            med = np.median(sub.reshape(-1, 3), axis=0)
            color = (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))
            proposed.append(CVRegion(bounds=cand, color=color))
            break

    return proposed


def propose_regions(rgb: np.ndarray) -> List[CVRegion]:
    """Find flat-colour and outlined near-rectangular regions. ``rgb`` is HxWx3 uint8."""
    if not HAS_OPENCV:  # pragma: no cover
        return []
    height, width = rgb.shape[:2]
    page_area = float(width * height)
    min_bbox_area = max(300.0, MIN_AREA_FRACTION * page_area)
    min_pixels = max(150, int(0.001 * page_area))

    binned = (rgb // COLOR_BIN).astype(np.int32)
    packed = (binned[..., 0] << 16) | (binned[..., 1] << 8) | binned[..., 2]
    values, counts = np.unique(packed, return_counts=True)
    order = np.argsort(-counts)

    # Estimate page background per horizontal band using left/right edge medians so
    # full-width dark heroes/sidebars do not corrupt the background estimate for other bands.
    band_bgs = _estimate_band_backgrounds(packed)
    band_edges = np.linspace(0, height, len(band_bgs) + 1, dtype=int)
    bg_mask = np.zeros((height, width), dtype=bool)
    for i, bg_val in enumerate(band_bgs):
        y0, y1 = int(band_edges[i]), int(band_edges[i + 1])
        bg_mask[y0:y1, :] = packed[y0:y1, :] == bg_val

    found: List[CVRegion] = []
    for idx in order[:MAX_COLORS]:
        if counts[idx] < min_pixels:
            break
        mask = ((packed == values[idx]) & (~bg_mask)).astype(np.uint8) * 255
        if int(np.count_nonzero(mask)) < min_pixels:
            continue
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        for contour, node in zip(contours, hierarchy[0]):
            # RETR_CCOMP keeps a component that sits inside another component's hole (an input
            # inside a card border of the same colour) at the top level; node[3] == -1 selects
            # outer boundaries and drops the hole boundaries.
            if node[3] != -1:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < MIN_REGION_W or h < MIN_REGION_H or w * h < min_bbox_area:
                continue
            if w * h >= PAGE_BACKGROUND_FRACTION * page_area:
                continue
            # The *external* contour encloses holes (text, child blocks), so a card full of
            # children is still measured as a solid rectangle.
            if cv2.contourArea(contour) / float(w * h) < RECT_FILL_MIN:
                continue
            # Sample interior median when box is large enough so a thin border ring
            # colour (e.g., on outlined white inputs/cards) does not mask the fill.
            if w >= 10 and h >= 10:
                pad = 2
                inner = rgb[y + pad:y + h - pad, x + pad:x + w - pad]
                med = np.median(inner.reshape(-1, 3), axis=0)
                color = (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))
            else:
                sub = mask[y:y + h, x:x + w]
                ys, xs = np.nonzero(sub)
                sample = rgb[y + ys[0], x + xs[0]]
                color = (int(sample[0]), int(sample[1]), int(sample[2]))
            found.append(CVRegion(BoundingBox(float(x), float(y), float(w), float(h)), color))

    # Outlined-box contour pass for bordered light/white cards and inputs.
    found.extend(_propose_outlined_regions(rgb, found))

    # Low-saturation sketch/wireframe outlined-box recovery pass.
    found.extend(_propose_sketch_outlined_regions(rgb, found))

    # Full-width horizontal band pass from left/right margin strips.
    full_width_bands = _detect_full_width_bands(rgb)
    if full_width_bands:
        filtered: List[CVRegion] = []
        for region in found:
            superseded = False
            if region.bounds.w >= 0.85 * width:
                for band in full_width_bands:
                    if (
                        _same_color(region.color, band.color)
                        and overlap_ratio(region.bounds, band.bounds) >= 0.80
                        and area(band.bounds) >= area(region.bounds)
                    ):
                        superseded = True
                        break
            if not superseded:
                filtered.append(region)
        found = filtered
        found.extend(full_width_bands)

    # Largest first; a card's border ring and its white interior propose nearly the same box -
    # keep the outer one.
    found.sort(key=lambda r: -area(r.bounds))
    kept: List[CVRegion] = []
    for region in found:
        if any(iou(region.bounds, other.bounds) >= DEDUP_IOU for other in kept):
            continue
        kept.append(region)
    for i, region in enumerate(kept):
        region.id = i
    return kept


def classify_regions(regions: List[CVRegion], image_size: Tuple[int, int]) -> None:
    """Assign a UI type to each region from geometry, colour and nesting only (in place)."""
    width, height = image_size
    page_area = float(width * height)
    for region in regions:
        b = region.bounds
        region.descendants = sum(
            1
            for other in regions
            if other is not region
            and area(other.bounds) < area(b)
            and overlap_ratio(other.bounds, b) >= 0.95
        )

    for region in regions:
        b = region.bounds
        full_width = b.w >= 0.90 * width
        area_frac = area(b) / page_area
        sat = _saturation(region.color)
        light = _luminance(region.color) >= 0.80
        if full_width and b.y <= 0.03 * height and b.h <= 0.20 * height:
            region.type = "header"
        elif full_width and (b.y + b.h) >= 0.97 * height and b.h <= 0.30 * height:
            region.type = "footer"
        elif b.w >= 0.85 * width:
            region.type = "section"
        elif region.descendants >= 2 and not full_width and area_frac <= 0.50:
            region.type = "card"
        elif (
            region.descendants == 0
            and b.w < 0.50 * width
            and 0.025 * height <= b.h <= 0.13 * height
            and 2.0 <= b.w / max(b.h, 1.0) <= 14.0
            and (sat >= 0.35 or not light)
        ):
            region.type = "button"
        elif (
            region.descendants == 0
            and light
            and 0.03 * height <= b.h <= 0.09 * height
            and b.w / max(b.h, 1.0) >= 3.5
            and area_frac < 0.06
        ):
            region.type = "input"
        elif (
            region.descendants == 0
            and area_frac >= 0.01
            and 0.3 <= b.w / max(b.h, 1.0) <= 5.0
        ):
            # A light, unsaturated panel is far more likely a card than a picture.
            region.type = "card" if (light and sat < 0.35) else "image"
        else:
            region.type = "container"


def _close(a: BoundingBox, b: BoundingBox, tol: float = SNAP_TOLERANCE_PX) -> bool:
    return (
        abs(a.x - b.x) <= tol
        and abs(a.y - b.y) <= tol
        and abs(a.w - b.w) <= tol
        and abs(a.h - b.h) <= tol
    )


def refine_elements(
    elements: Sequence[UIElement],
    rgb: np.ndarray,
    ocr_regions: Optional[Sequence[TextRegion]] = None,
) -> Tuple[List[UIElement], RefineReport]:
    """Recover, snap and relabel ``elements`` using flat-colour and outlined regions in ``rgb``."""
    height, width = rgb.shape[:2]
    regions = propose_regions(rgb)
    if ocr_regions and HAS_OPENCV:
        binned = (rgb // COLOR_BIN).astype(np.int32)
        packed = (binned[..., 0] << 16) | (binned[..., 1] << 8) | binned[..., 2]
        band_bgs = _estimate_band_backgrounds(packed)
        existing_boxes = [e.bounds for e in elements] + [r.bounds for r in regions]
        ocr_added = _propose_ocr_guided_regions(rgb, packed, band_bgs, ocr_regions, existing_boxes)
        if ocr_added:
            base_id = len(regions)
            for idx, r in enumerate(ocr_added):
                r.id = base_id + idx
                regions.append(r)

    classify_regions(regions, (width, height))
    full_width_sections = [
        r for r in regions
        if r.type == "section" and r.bounds.w >= 0.95 * width and r.bounds.x <= 1.0
    ]
    report = RefineReport(regions_proposed=len(regions))

    used: set = set()
    refined: List[UIElement] = []
    for element in elements:
        current = element
        already_snapped = False
        if element.type != "text_block" and regions:
            scores = [iou(element.bounds, r.bounds) for r in regions]
            best = int(np.argmax(scores))
            if scores[best] >= MATCH_IOU:
                region = regions[best]
                used.add(best)
                new_type = element.type
                if region.type in STRUCTURAL_TYPES and element.type in GENERIC_TYPES:
                    new_type = region.type
                if new_type != element.type:
                    report.relabeled += 1
                    report.relabels.append(
                        {"id": element.id, "from": element.type, "to": new_type}
                    )
                if not _close(element.bounds, region.bounds):
                    report.snapped += 1
                    already_snapped = True
                # Backfill style_hints.background only when None or empty.
                new_style = element.style_hints
                if not new_style.background:
                    new_style = StyleHints(
                        background=_hex(region.color),
                        border=new_style.border,
                        rounded=new_style.rounded,
                        shadow=new_style.shadow,
                    )
                current = UIElement(
                    id=element.id,
                    type=new_type,
                    bounds=BoundingBox(**region.bounds.__dict__),
                    style_hints=new_style,
                )

        # Extend clipped full-width section/container elements to the full
        # contiguous margin band of the same colour so foreground text and
        # buttons remain enclosed by Stage 4.
        if (
            current.type in ("section", "container")
            and current.bounds.w >= 0.85 * width
            and full_width_sections
        ):
            elem_bg = _parse_hex(current.style_hints.background)
            cy0 = current.bounds.y
            cy1 = current.bounds.y + current.bounds.h
            for band in full_width_sections:
                by0 = band.bounds.y
                by1 = band.bounds.y + band.bounds.h
                v_overlap = min(cy1, by1) - max(cy0, by0)
                if v_overlap <= 0:
                    continue
                if elem_bg is not None:
                    color_match = _same_color(elem_bg, band.color)
                else:
                    color_match = v_overlap >= 0.50 * max(current.bounds.h, 1.0)
                if not color_match:
                    continue
                nx0 = min(current.bounds.x, band.bounds.x)
                ny0 = min(cy0, by0)
                nx1 = max(current.bounds.x + current.bounds.w, band.bounds.x + band.bounds.w)
                ny1 = max(cy1, by1)
                extended = BoundingBox(nx0, ny0, nx1 - nx0, ny1 - ny0)
                if not _close(current.bounds, extended):
                    if not already_snapped:
                        report.snapped += 1
                        already_snapped = True
                    new_style = current.style_hints
                    if not new_style.background:
                        new_style = StyleHints(
                            background=_hex(band.color),
                            border=new_style.border,
                            rounded=new_style.rounded,
                            shadow=new_style.shadow,
                        )
                    current = UIElement(
                        id=current.id,
                        type=current.type,
                        bounds=extended,
                        style_hints=new_style,
                    )
                    cy0, cy1 = ny0, ny1
                used.add(band.id)

        refined.append(current)

    for region in regions:
        if region.id in used or report.added >= MAX_ADDED:
            continue
        # Already represented by an element that matched a different (near-duplicate) region.
        if any(
            e.type != "text_block" and iou(e.bounds, region.bounds) >= MATCH_IOU for e in refined
        ):
            continue
        refined.append(
            UIElement(
                id=f"cv_{report.added}",
                type=region.type,
                bounds=BoundingBox(**region.bounds.__dict__),
                style_hints=StyleHints(background=_hex(region.color)),
            )
        )
        report.added += 1

    return deduplicate_elements(refined), report


def refine_stage2a_result(
    result: Stage2AResult,
    image_path: str,
    ocr_regions: Optional[Sequence[TextRegion]] = None,
) -> Tuple[Stage2AResult, RefineReport]:
    """Apply :func:`refine_elements` to a successful Stage 2A result. Never raises."""
    if result.status != "success" or not HAS_OPENCV:
        return result, RefineReport()
    try:
        from PIL import Image

        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        elements, report = refine_elements(result.elements, rgb, ocr_regions=ocr_regions)
    except Exception as exc:  # a refinement failure must never lose the VLM result
        log.warning("Stage 2A CV refinement failed, keeping the VLM result: %s", exc)
        return result, RefineReport()
    return replace(result, elements=elements), report
