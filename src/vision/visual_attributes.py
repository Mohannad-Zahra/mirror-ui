"""
Deterministic pixel-space visual attribute extractor.

Walks a back-scaled UIRNode tree in original image pixel coordinates, populates
UIR v1.0.0 ``node.style_hints`` in place (without overwriting an existing
non-empty ``background``), and returns a minimal ``visual_context`` dict
containing only pixel-sampled attributes (no duplicate geometry or derived
percentages).
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from configs.config import GRID_BAND_TOLERANCE
from src.common.types import BoundingBox, UIRNode

_PALETTE_BIN = 16
_PALETTE_TOP_K = 6
_BORDER_DIST_THRESHOLD = 18.0
_BORDER_MATCH_TOL = 24.0
_BORDER_SIDE_COVERAGE = 0.60
_ROUNDED_DIST_THRESHOLD = 20.0
_SHADOW_SM_DROP = 0.03
_SHADOW_MD_DROP = 0.12
_TEXT_INK_DIST_THRESHOLD = 22.0
_INK_BORDER_TYPES = frozenset({"card", "section", "input", "button", "container"})
_INK_BORDER_LUM_DROP = 35.0
_STRUCTURAL_TYPES = frozenset({
    "card", "section", "header", "footer", "container",
    "navbar", "sidebar", "modal", "form", "list", "table",
})
_LEAF_TEXT_TYPES = frozenset({
    "text_block", "button", "input", "link", "badge",
    "tab", "checkbox", "radio", "switch", "select", "textarea",
})
_FULL_WIDTH_BAR_TYPES = frozenset({"header", "footer", "navbar"})
_MAX_STRUCTURAL_FONT_PX = 36
_MAX_LEAF_FONT_PX = 72


def _to_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalize grayscale, RGBA, or non-uint8 arrays into HxWx3 uint8 RGB."""
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating) and a.size > 0 and float(np.nanmax(a)) <= 1.0:
            a = np.clip(a * 255.0, 0, 255).astype(np.uint8)
        else:
            a = np.clip(a, 0, 255).astype(np.uint8)

    if a.ndim == 2:
        return np.stack([a, a, a], axis=-1)
    if a.ndim == 3 and a.shape[2] == 1:
        return np.concatenate([a, a, a], axis=-1)
    if a.ndim == 3 and a.shape[2] >= 3:
        return a[:, :, :3]
    raise ValueError(f"Unsupported image array shape: {a.shape}")


def _rgb_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


def _parse_hex(value: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if "#" in s:
        s = s[s.index("#") + 1:].split()[0]
    else:
        return None
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return None
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return None


def _luminance(rgb: np.ndarray) -> float:
    return float(0.2126 * (rgb[0] / 255.0) + 0.7152 * (rgb[1] / 255.0) + 0.0722 * (rgb[2] / 255.0))


def _color_dist(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float32) - b.astype(np.float32)
    return float(np.sqrt(np.sum(diff * diff)))


def _median_rgb(pixels: np.ndarray) -> Tuple[int, int, int]:
    med = np.median(pixels.reshape(-1, 3), axis=0)
    return (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))


def _clamp_box(box: BoundingBox, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    x0 = max(0, min(img_w, int(round(box.x))))
    y0 = max(0, min(img_h, int(round(box.y))))
    x1 = max(x0, min(img_w, int(round(box.x + box.w))))
    y1 = max(y0, min(img_h, int(round(box.y + box.h))))
    return x0, y0, x1, y1


def _sample_canvas_background(rgb: np.ndarray) -> Tuple[int, int, int]:
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return (255, 255, 255)
    strip = max(1, min(4, min(h, w) // 20 or 1))
    edges = [
        rgb[:strip, :].reshape(-1, 3),
        rgb[-strip:, :].reshape(-1, 3),
        rgb[:, :strip].reshape(-1, 3),
        rgb[:, -strip:].reshape(-1, 3),
    ]
    return _median_rgb(np.concatenate(edges, axis=0))


def _extract_palette(rgb: np.ndarray, top_k: int = _PALETTE_TOP_K) -> List[Dict[str, Any]]:
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return []
    step = max(1, int(max(h, w) // 160))
    sample = rgb[::step, ::step].reshape(-1, 3)
    if sample.size == 0:
        return []

    binned = (sample // _PALETTE_BIN).astype(np.int32)
    packed = (binned[:, 0] << 16) | (binned[:, 1] << 8) | binned[:, 2]
    values, counts = np.unique(packed, return_counts=True)
    order = np.argsort(-counts)[:top_k]
    total = float(sample.shape[0])

    palette: List[Dict[str, Any]] = []
    for idx in order:
        val = int(values[idx])
        mask = packed == val
        color = _median_rgb(sample[mask])
        ratio = round(float(counts[idx]) / total, 4)
        palette.append({"hex": _rgb_hex(color), "ratio": ratio})
    return palette


def _sample_node_background(
    rgb: np.ndarray,
    box: Tuple[int, int, int, int],
    node: UIRNode,
) -> Tuple[int, int, int]:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return _sample_canvas_background(rgb)

    roi = rgb[y0:y1, x0:x1]
    keep = np.ones((h, w), dtype=bool)

    # Exclude child text bounding boxes from interior sampling.
    for ctn in node.child_text_nodes:
        cx0 = max(0, min(w, int(round(ctn.bounds.x)) - x0))
        cy0 = max(0, min(h, int(round(ctn.bounds.y)) - y0))
        cx1 = max(cx0, min(w, int(round(ctn.bounds.x + ctn.bounds.w)) - x0))
        cy1 = max(cy0, min(h, int(round(ctn.bounds.y + ctn.bounds.h)) - y0))
        if cx1 > cx0 and cy1 > cy0:
            keep[cy0:cy1, cx0:cx1] = False

    # Sample an interior ring inset by border thickness when box is large enough.
    if w >= 12 and h >= 12:
        outer_inset = 2 if min(w, h) >= 16 else 1
        ring_depth = max(2, min(6, min(w, h) // 6))
        ring = np.zeros((h, w), dtype=bool)
        iy0, iy1 = outer_inset, h - outer_inset
        ix0, ix1 = outer_inset, w - outer_inset
        ring[iy0:iy1, ix0:ix1] = True
        inner_y0 = iy0 + ring_depth
        inner_y1 = iy1 - ring_depth
        inner_x0 = ix0 + ring_depth
        inner_x1 = ix1 - ring_depth
        if inner_y1 > inner_y0 and inner_x1 > inner_x0:
            ring[inner_y0:inner_y1, inner_x0:inner_x1] = False
        ring_pixels = roi[ring & keep]
        if ring_pixels.shape[0] >= 4:
            return _median_rgb(ring_pixels)

    kept_pixels = roi[keep]
    if kept_pixels.shape[0] >= 1:
        return _median_rgb(kept_pixels)
    return _median_rgb(roi)


def _sample_exterior_color(
    rgb: np.ndarray,
    box: Tuple[int, int, int, int],
    canvas_bg: Tuple[int, int, int],
) -> Optional[np.ndarray]:
    h_img, w_img = rgb.shape[:2]
    x0, y0, x1, y1 = box
    strips: List[np.ndarray] = []
    if y0 >= 2:
        strips.append(rgb[max(0, y0 - 3):y0, x0:x1].reshape(-1, 3))
    if y1 + 2 <= h_img:
        strips.append(rgb[y1:min(h_img, y1 + 3), x0:x1].reshape(-1, 3))
    if x0 >= 2:
        strips.append(rgb[y0:y1, max(0, x0 - 3):x0].reshape(-1, 3))
    if x1 + 2 <= w_img:
        strips.append(rgb[y0:y1, x1:min(w_img, x1 + 3)].reshape(-1, 3))
    if not strips:
        return np.array(canvas_bg, dtype=np.uint8)
    combined = np.concatenate(strips, axis=0)
    if combined.size == 0:
        return None
    return np.median(combined, axis=0)


def _detect_border(
    rgb: np.ndarray,
    box: Tuple[int, int, int, int],
    interior_rgb: Tuple[int, int, int],
    exterior_rgb: Optional[np.ndarray],
) -> Optional[str]:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 8 or h < 8:
        return None

    interior = np.array(interior_rgb, dtype=np.float32)
    # Inset corners by 2px so rounded corners do not corrupt border checks.
    pad = 2 if min(w, h) >= 16 else 1
    sides = [
        rgb[y0:y0 + 2, x0 + pad:x1 - pad].reshape(-1, 3),   # top
        rgb[y1 - 2:y1, x0 + pad:x1 - pad].reshape(-1, 3),   # bottom
        rgb[y0 + pad:y1 - pad, x0:x0 + 2].reshape(-1, 3),   # left
        rgb[y0 + pad:y1 - pad, x1 - 2:x1].reshape(-1, 3),   # right
    ]

    candidate_colors: List[np.ndarray] = []
    valid_sides = 0
    for side in sides:
        if side.shape[0] < 2:
            continue
        dists_int = np.linalg.norm(side.astype(np.float32) - interior, axis=1)
        if float(np.max(dists_int)) < _BORDER_DIST_THRESHOLD:
            continue
        # Pick the pixels that stand out from interior (handles 1px border inside 2px strip).
        border_px = side[dists_int >= _BORDER_DIST_THRESHOLD]
        if border_px.shape[0] < max(1, int(side.shape[0] * 0.25)):
            continue
        med_border = np.median(border_px, axis=0)
        if _color_dist(med_border, interior) < _BORDER_DIST_THRESHOLD:
            continue
        if exterior_rgb is not None and _color_dist(med_border, exterior_rgb) < _BORDER_DIST_THRESHOLD:
            continue
        # Ensure border color is consistent along the side.
        per_row_or_px_match = np.mean(
            np.linalg.norm(side.astype(np.float32) - med_border, axis=1) <= _BORDER_MATCH_TOL
        )
        # For a 1px border inside a 2px strip, ~0.5 of pixels match; check >= 0.45.
        if per_row_or_px_match >= 0.45:
            valid_sides += 1
            candidate_colors.append(med_border)

    if valid_sides < 3 or not candidate_colors:
        return None

    final_med = np.median(np.stack(candidate_colors, axis=0), axis=0)
    # Require candidate sides to agree on the border color.
    agree = sum(1 for c in candidate_colors if _color_dist(c, final_med) <= _BORDER_MATCH_TOL)
    if agree < 3:
        return None

    return f"1px solid {_rgb_hex((int(round(final_med[0])), int(round(final_med[1])), int(round(final_med[2]))))}"


def _detect_ink_border(
    rgb: np.ndarray,
    box: Tuple[int, int, int, int],
    interior_rgb: Tuple[int, int, int],
) -> Optional[str]:
    """Detect thin dark ink borders around nodes on light/sketch backgrounds."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 10 or h < 10:
        return None
    interior_lum_255 = _luminance(np.array(interior_rgb, dtype=np.float32)) * 255.0
    if interior_lum_255 < 0.75 * 255.0:
        return None
    dark_thresh = interior_lum_255 - _INK_BORDER_LUM_DROP

    strip = 3
    edge_defs = (
        (rgb[y0:min(y1, y0 + strip), x0:x1], 0),          # top: min along rows
        (rgb[max(y0, y1 - strip):y1, x0:x1], 0),          # bottom: min along rows
        (rgb[y0:y1, x0:min(x1, x0 + strip)], 1),          # left: min along cols
        (rgb[y0:y1, max(x0, x1 - strip):x1], 1),          # right: min along cols
    )
    valid_edges = 0
    dark_pixels: List[np.ndarray] = []
    for patch, axis in edge_defs:
        if patch.size == 0:
            continue
        pf = patch.astype(np.float32)
        lum = 0.2126 * pf[:, :, 0] + 0.7152 * pf[:, :, 1] + 0.0722 * pf[:, :, 2]
        line_min = np.min(lum, axis=axis)
        if line_min.size == 0:
            continue
        if float(np.mean(line_min < dark_thresh)) >= _BORDER_SIDE_COVERAGE:
            valid_edges += 1
            dark_mask = lum < dark_thresh
            if np.any(dark_mask):
                dark_pixels.append(patch[dark_mask])

    if valid_edges < 3 or not dark_pixels:
        return None
    all_dark = np.concatenate(dark_pixels, axis=0)
    return f"1px solid {_rgb_hex(_median_rgb(all_dark))}"


def _detect_rounded(
    rgb: np.ndarray,
    box: Tuple[int, int, int, int],
    interior_rgb: Tuple[int, int, int],
    border_hex: Optional[str],
) -> str:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    min_dim = min(w, h)
    if min_dim < 10:
        return "none"

    roi = rgb[y0:y1, x0:x1].astype(np.float32)
    interior = np.array(interior_rgb, dtype=np.float32)
    border_rgb = _parse_hex(border_hex)
    border_arr = np.array(border_rgb, dtype=np.float32) if border_rgb is not None else None

    def _matches_node(px: np.ndarray) -> bool:
        if _color_dist(px, interior) <= _ROUNDED_DIST_THRESHOLD:
            return True
        if border_arr is not None and _color_dist(px, border_arr) <= _ROUNDED_DIST_THRESHOLD:
            return True
        return False

    max_probe = min_dim // 2
    corner_radii: List[int] = []
    # Probe top/bottom horizontal run from each corner until pixel matches node interior/border.
    for cy, dy, cx, dx in (
        (0, 1, 0, 1),
        (0, 1, w - 1, -1),
        (h - 1, -1, 0, 1),
        (h - 1, -1, w - 1, -1),
    ):
        r = 0
        for step in range(max_probe):
            px_h = roi[cy, cx + step * dx]
            px_v = roi[cy + step * dy, cx]
            if not _matches_node(px_h) and not _matches_node(px_v):
                r = step + 1
            else:
                break
        corner_radii.append(r)

    # Require at least 3 corners to show rounding so a single occluded corner doesn't mislead.
    nonzero = [r for r in corner_radii if r >= 2]
    if len(nonzero) < 3:
        return "none"

    med_r = float(np.median(corner_radii))
    if med_r < 2:
        return "none"
    if med_r <= 4:
        return "sm"
    if med_r <= 10:
        return "md"
    if med_r >= min_dim * 0.42:
        return "full"
    return "lg"


def _detect_shadow(
    rgb: np.ndarray,
    box: Tuple[int, int, int, int],
) -> str:
    h_img, w_img = rgb.shape[:2]
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 12 or h < 12:
        return "none"

    inset = min(6, w // 6)
    sx0, sx1 = x0 + inset, x1 - inset
    if sx1 <= sx0:
        return "none"

    # Measure luminance directly below the box against a baseline strip further below.
    near_y0, near_y1 = y1, min(h_img, y1 + 6)
    base_y0, base_y1 = min(h_img, y1 + 10), min(h_img, y1 + 18)

    drop_below = 0.0
    if near_y1 - near_y0 >= 2 and base_y1 - base_y0 >= 2:
        near_strip = rgb[near_y0:near_y1, sx0:sx1]
        base_strip = rgb[base_y0:base_y1, sx0:sx1]
        near_lum = _luminance(np.median(near_strip.reshape(-1, 3), axis=0))
        base_lum = _luminance(np.median(base_strip.reshape(-1, 3), axis=0))
        if base_lum >= 0.25:
            drop_below = base_lum - near_lum

    # Also check directly right of the box.
    inset_y = min(6, h // 6)
    sy0, sy1 = y0 + inset_y, y1 - inset_y
    near_x0, near_x1 = x1, min(w_img, x1 + 6)
    base_x0, base_x1 = min(w_img, x1 + 10), min(w_img, x1 + 18)
    drop_right = 0.0
    if sy1 > sy0 and near_x1 - near_x0 >= 2 and base_x1 - base_x0 >= 2:
        near_strip = rgb[sy0:sy1, near_x0:near_x1]
        base_strip = rgb[sy0:sy1, base_x0:base_x1]
        near_lum = _luminance(np.median(near_strip.reshape(-1, 3), axis=0))
        base_lum = _luminance(np.median(base_strip.reshape(-1, 3), axis=0))
        if base_lum >= 0.25:
            drop_right = base_lum - near_lum

    drop = max(drop_below, drop_right)
    if drop >= _SHADOW_MD_DROP:
        return "md"
    if drop >= _SHADOW_SM_DROP:
        return "sm"
    return "none"


def _sample_text_metrics(
    rgb: np.ndarray,
    box: Tuple[int, int, int, int],
    node: UIRNode,
    bg_rgb: Tuple[int, int, int],
) -> Dict[str, Any]:
    h_img, w_img = rgb.shape[:2]
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    has_text = bool((node.text and node.text.strip()) or node.child_text_nodes)
    if not has_text or w <= 0 or h <= 0:
        return {
            "text_color": None,
            "font_size_px": None,
            "font_weight": None,
            "text_align": None,
        }

    # Determine text sampling regions.
    if node.child_text_nodes:
        t_boxes = [_clamp_box(ctn.bounds, w_img, h_img) for ctn in node.child_text_nodes]
        t_boxes = [tb for tb in t_boxes if tb[2] > tb[0] and tb[3] > tb[1]]
    else:
        t_boxes = [box]

    bg_arr = np.array(bg_rgb, dtype=np.float32)
    ink_pixels_list: List[np.ndarray] = []
    font_heights: List[float] = []
    ink_x_spans: List[Tuple[int, int]] = []
    ink_densities: List[float] = []

    for tb in t_boxes:
        tx0, ty0, tx1, ty1 = tb
        roi = rgb[ty0:ty1, tx0:tx1]
        if roi.size == 0:
            continue
        dists = np.linalg.norm(roi.astype(np.float32) - bg_arr, axis=2)
        max_d = float(np.max(dists))
        if max_d < _TEXT_INK_DIST_THRESHOLD:
            continue
        thresh = max(_TEXT_INK_DIST_THRESHOLD, 0.55 * max_d)
        mask = dists >= thresh
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            continue
        ink_pixels_list.append(roi[mask])

        # Tight ink bounding box within this region.
        iy0, iy1 = int(ys.min()), int(ys.max()) + 1
        ix0, ix1 = int(xs.min()), int(xs.max()) + 1
        ink_h = iy1 - iy0
        ink_w = ix1 - ix0
        if node.child_text_nodes or node.type == "text_block":
            font_heights.append(float(ty1 - ty0))
        elif node.type in _LEAF_TEXT_TYPES:
            font_heights.append(float(ink_h) / 0.78)
        ink_x_spans.append((tx0 + ix0 - x0, tx0 + ix1 - x0))
        bbox_area = max(1, ink_w * ink_h)
        ink_densities.append(float(ys.size) / float(bbox_area))

    text_color: Optional[str] = None
    if ink_pixels_list:
        all_ink = np.concatenate(ink_pixels_list, axis=0)
        text_color = _rgb_hex(_median_rgb(all_ink))

    font_size_px: Optional[int] = None
    if font_heights:
        est = int(round(float(np.median(font_heights)) * 0.78))
        font_size_px = max(8, est)
    elif node.child_text_nodes:
        med_h = float(np.median([ctn.bounds.h for ctn in node.child_text_nodes]))
        font_size_px = max(8, int(round(med_h * 0.78)))
    elif node.type == "text_block" and node.bounds.h > 0:
        font_size_px = max(8, int(round(node.bounds.h * 0.78)))

    if font_size_px is not None:
        max_px = _MAX_STRUCTURAL_FONT_PX if node.type in _STRUCTURAL_TYPES else _MAX_LEAF_FONT_PX
        font_size_px = max(8, min(max_px, font_size_px))

    font_weight: Optional[str] = None
    if ink_densities and font_size_px is not None:
        density = float(np.median(ink_densities))
        if density >= 0.42:
            font_weight = "bold"
        elif density >= 0.30:
            font_weight = "semibold"
        else:
            font_weight = "normal"

    text_align: Optional[str] = None
    if ink_x_spans and w >= 8:
        min_x = min(sp[0] for sp in ink_x_spans)
        max_x = max(sp[1] for sp in ink_x_spans)
        left_margin = max(0.0, float(min_x))
        right_margin = max(0.0, float(w - max_x))
        if abs(left_margin - right_margin) <= max(4.0, 0.12 * w):
            text_align = "center"
        elif left_margin < right_margin:
            text_align = "left"
        else:
            text_align = "right"

    return {
        "text_color": text_color,
        "font_size_px": font_size_px,
        "font_weight": font_weight,
        "text_align": text_align,
    }


def _estimate_grid_columns(node: UIRNode) -> Optional[int]:
    if node.direction != "grid" or len(node.children) < 2:
        return None
    centers = sorted(c.bounds.x + c.bounds.w / 2.0 for c in node.children)
    mean_w = float(np.mean([c.bounds.w for c in node.children])) or 1.0
    tol = GRID_BAND_TOLERANCE * mean_w
    bands = 1
    anchor = centers[0]
    for cx in centers[1:]:
        if abs(cx - anchor) > tol:
            bands += 1
            anchor = cx
    return bands


def extract_visual_attributes(rgb_image: np.ndarray, uir_root: UIRNode) -> Dict[str, Any]:
    """
    Extract pixel-grounded visual attributes for ``uir_root`` in original pixel space.

    Populates ``node.style_hints`` in place (never overwriting an already-populated
    non-empty ``background``) and returns a minimal ``visual_context`` dict with
    canvas background, top-6 dominant color palette, and per-node typographic /
    grid attributes.
    """
    rgb = _to_rgb_uint8(rgb_image)
    img_h, img_w = rgb.shape[:2]
    canvas_bg_rgb = _sample_canvas_background(rgb)
    palette = _extract_palette(rgb)

    nodes_ctx: Dict[str, Dict[str, Any]] = {}
    stack: List[UIRNode] = [uir_root]
    while stack:
        node = stack.pop()
        if node.id.startswith("band_"):
            node.style_hints.background = None
            node.style_hints.border = None
            node.style_hints.rounded = "none"
            node.style_hints.shadow = "none"
            nodes_ctx[node.id] = {
                "text_color": None,
                "font_size_px": None,
                "font_weight": None,
                "text_align": None,
                "grid_columns": _estimate_grid_columns(node),
            }
            for child in reversed(node.children):
                stack.append(child)
            continue

        box = _clamp_box(node.bounds, img_w, img_h)
        sampled_bg = _sample_node_background(rgb, box, node)
        exterior = _sample_exterior_color(rgb, box, canvas_bg_rgb)

        existing_bg = node.style_hints.background
        if not existing_bg:
            node.style_hints.background = _rgb_hex(sampled_bg)
            effective_bg_rgb = sampled_bg
        else:
            effective_bg_rgb = _parse_hex(existing_bg) or sampled_bg

        if not node.style_hints.border:
            detected_border = _detect_border(rgb, box, effective_bg_rgb, exterior)
            if not detected_border and node.type in _INK_BORDER_TYPES:
                detected_border = _detect_ink_border(rgb, box, effective_bg_rgb)
            node.style_hints.border = detected_border

        if not node.style_hints.rounded:
            rounded = _detect_rounded(rgb, box, effective_bg_rgb, node.style_hints.border)
            is_full_width_bar = (
                node.type in _FULL_WIDTH_BAR_TYPES
                or (img_w > 0 and (box[2] - box[0]) >= 0.85 * img_w)
            )
            if is_full_width_bar and rounded == "full":
                rounded = "none"
            node.style_hints.rounded = rounded

        if not node.style_hints.shadow:
            node.style_hints.shadow = _detect_shadow(rgb, box)

        metrics = _sample_text_metrics(rgb, box, node, sampled_bg)
        metrics["grid_columns"] = _estimate_grid_columns(node)
        nodes_ctx[node.id] = metrics

        for child in reversed(node.children):
            stack.append(child)

    return {
        "canvas": {"background_hex": _rgb_hex(canvas_bg_rgb)},
        "palette": palette,
        "nodes": nodes_ctx,
    }
