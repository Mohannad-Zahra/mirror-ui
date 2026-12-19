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

from src.common.types import BoundingBox, Stage2AResult, StyleHints, UIElement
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
STRUCTURAL_TYPES = frozenset({"card", "header", "footer", "button"})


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


def _saturation(color: Tuple[int, int, int]) -> float:
    r, g, b = (c / 255.0 for c in color)
    return colorsys.rgb_to_hsv(r, g, b)[1]


def _luminance(color: Tuple[int, int, int]) -> float:
    r, g, b = (c / 255.0 for c in color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def propose_regions(rgb: np.ndarray) -> List[CVRegion]:
    """Find flat-colour, near-rectangular regions. ``rgb`` is HxWx3 uint8."""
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

    # The page background is the colour that owns the left/right edges over the *middle* rows
    # (headers and footers sit outside them). Regions of that colour are "nothing", not
    # elements: without this the body area below a header becomes a phantom container. The
    # most frequent colour overall is NOT used: a big dark hero band can out-count the page.
    lo = int(0.25 * height)
    hi = max(int(0.75 * height), lo + 1)
    edge_values, edge_counts = np.unique(
        np.concatenate([packed[lo:hi, 0], packed[lo:hi, -1]]), return_counts=True
    )
    global_count = dict(zip(values.tolist(), counts.tolist()))
    near_top = edge_values[edge_counts >= 0.9 * edge_counts.max()]
    background_value = max(near_top.tolist(), key=lambda v: global_count.get(v, 0))

    found: List[CVRegion] = []
    for idx in order[:MAX_COLORS]:
        if counts[idx] < min_pixels:
            break
        if values[idx] == background_value:
            continue
        mask = (packed == values[idx]).astype(np.uint8) * 255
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
            sub = mask[y:y + h, x:x + w]
            ys, xs = np.nonzero(sub)
            sample = rgb[y + ys[0], x + xs[0]]
            color = (int(sample[0]), int(sample[1]), int(sample[2]))
            found.append(CVRegion(BoundingBox(float(x), float(y), float(w), float(h)), color))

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
        elif region.descendants >= 2 and not full_width and area_frac <= 0.50:
            region.type = "card"
        elif (
            region.descendants == 0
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
            and area_frac < 0.02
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
) -> Tuple[List[UIElement], RefineReport]:
    """Recover, snap and relabel ``elements`` using flat-colour regions found in ``rgb``."""
    height, width = rgb.shape[:2]
    regions = propose_regions(rgb)
    classify_regions(regions, (width, height))
    report = RefineReport(regions_proposed=len(regions))

    used: set = set()
    refined: List[UIElement] = []
    for element in elements:
        current = element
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
                current = UIElement(
                    id=element.id,
                    type=new_type,
                    bounds=BoundingBox(**region.bounds.__dict__),
                    style_hints=element.style_hints,
                )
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
) -> Tuple[Stage2AResult, RefineReport]:
    """Apply :func:`refine_elements` to a successful Stage 2A result. Never raises."""
    if result.status != "success" or not HAS_OPENCV:
        return result, RefineReport()
    try:
        from PIL import Image

        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        elements, report = refine_elements(result.elements, rgb)
    except Exception as exc:  # a refinement failure must never lose the VLM result
        log.warning("Stage 2A CV refinement failed, keeping the VLM result: %s", exc)
        return result, RefineReport()
    return replace(result, elements=elements), report
