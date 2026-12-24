"""
ISSUE-041 (GitHub #42): glue between the UIR, the renderer's boxes and `visual_metrics`.

`visual_metrics` compares two pictures and two sets of boxes; it does not know where either comes
from. This module knows:

  * **reference boxes** — the UIR's `bounds`, in source-image pixels;
  * **candidate boxes** — `[data-uir-id]` boxes read from the DOM by `playwright_shoot.mjs`
    (`collect_boxes`), in viewport pixels;
  * **the two pictures** — the profile image and the screenshot.

The one thing that has to happen between them is a scale: a phone profile (1170×2532) is rendered at
1280×800, so a box at `y = 1266` in the profile belongs at `y = 400` in the render. That scale is per
axis (see `scale_boxes`) and it is applied to the *reference*, never to the render: the render's
boxes are what the browser actually did, and a comparison that moves them is measuring itself.

Synthetic `component_list` nodes are skipped on the UIR side: `componentize()` (ISSUE-029) invents
them and they have no bounds of their own. Their instances (`items[].node_id`) are the nodes a
render can be tagged with, and each one gets its own box from the DOM.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from src.codegen.visual_metrics import (Box, ComparisonResult, VisualComparator, box_from_dict,
                                        scale_boxes)

log = logging.getLogger(__name__)

STATE_VISUAL_COMPOSITE = "visual_composite"
STATE_VISUAL_ACCEPT = "visual_accept"
STATE_VISUAL_BRIEF = "visual_brief"


def reference_boxes_from_uir(ui_tree: Mapping[str, Any]) -> Dict[str, Box]:
    """Every node in the UIR that has both an id and bounds, in document order.

    `component_list` nodes are skipped: they are the fan-out's synthetic grouping, not something the
    page renders. A node with no bounds cannot be compared, and inventing one would produce a diff
    about nothing.
    """
    root = ui_tree.get("root", ui_tree) if isinstance(ui_tree, Mapping) else {}
    out: Dict[str, Box] = {}

    def walk(node: Any) -> None:
        if not isinstance(node, Mapping):
            return
        bounds = node.get("bounds")
        node_id = node.get("id")
        if (node_id and isinstance(bounds, Mapping) and {"x", "y", "w", "h"} <= set(bounds)
                and node.get("type") != "component_list"):
            try:
                out[str(node_id)] = box_from_dict(bounds)
            except (TypeError, ValueError):               # pragma: no cover - schema catches this first
                log.warning("node %s has unusable bounds: %r", node_id, bounds)
        for child in node.get("children") or []:
            walk(child)

    walk(root)
    return out


def source_size(ui_tree: Mapping[str, Any], *, fallback: Optional[tuple] = None) -> tuple:
    """The UIR records the profile's size; without it the bounds cannot be placed anywhere."""
    dims = ui_tree.get("image_dimensions") if isinstance(ui_tree, Mapping) else None
    if isinstance(dims, Mapping) and dims.get("width") and dims.get("height"):
        return (int(dims["width"]), int(dims["height"]))
    if fallback:
        return fallback
    raise ValueError("the UIR has no image_dimensions, so its bounds cannot be scaled")


def load_image(path: Path | str) -> np.ndarray:
    """RGB uint8, read once. Pillow, not cv2: the file is a phone screenshot or a PNG render."""
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def resize_to(image: np.ndarray, size: tuple) -> np.ndarray:
    """Bring the screenshot onto the profile's pixel grid, for the pixel-level metric only.

    The geometry is *not* rescaled with it: boxes were already scaled to the render's viewport, and
    scaling them a second time is how a comparison starts measuring its own arithmetic.
    """
    from PIL import Image

    width, height = int(size[0]), int(size[1])
    if image.shape[1] == width and image.shape[0] == height:
        return image
    with Image.fromarray(image) as picture:
        return np.asarray(picture.resize((width, height), Image.LANCZOS), dtype=np.uint8)


def candidate_boxes_from_state(render_boxes: Optional[Mapping[str, Any]]) -> Dict[str, Box]:
    """`{"header": {"x": 0, "y": 0, "w": 1280, "h": 64}}` — what the browser reported."""
    out: Dict[str, Box] = {}
    for node_id, raw in (render_boxes or {}).items():
        if isinstance(raw, Mapping) and {"x", "y", "w", "h"} <= set(raw):
            out[str(node_id)] = box_from_dict(raw)
        elif isinstance(raw, (list, tuple)) and len(raw) == 4:
            out[str(node_id)] = tuple(float(v) for v in raw)     # type: ignore[assignment]
    return out


def compare_render(ui_tree: Mapping[str, Any], render_screenshot: Path | str,
                   render_boxes: Optional[Mapping[str, Any]], *,
                   input_image: Optional[Path | str] = None,
                   render_size: Optional[tuple] = None,
                   comparator: Optional[VisualComparator] = None,
                   decide: bool = True,
                   rendered_texts: Optional[Any] = None,
                   dom_styles: Optional[Mapping[str, Any]] = None,
                   visual_context: Optional[Mapping[str, Any]] = None) -> ComparisonResult:
    """Score one render against the profile it was generated from.

    `decide=True` is the accept/reject check and is the only path that asks DreamSim. Everything
    before that decision uses `compare()`, which never touches it.
    """
    _ = (dom_styles, visual_context)
    comparator = comparator or VisualComparator()
    candidate = load_image(render_screenshot)
    rendered_size = (candidate.shape[1], candidate.shape[0])

    reference: Optional[np.ndarray] = None
    profile_size = None
    warnings: list = []
    if input_image is not None:
        profile = load_image(input_image)
        profile_size = (profile.shape[1], profile.shape[0])
        reference = profile
        if _aspect_differs(rendered_size, profile_size):
            # The pixel metric needs one grid, so the render gets stretched to the profile's — and a
            # stretched render is compared against a picture that was never on screen. The number is
            # still the best available, but it travels with the reason not to trust it alone.
            warnings.append(
                f"aspect mismatch: the render is {rendered_size[0]}x{rendered_size[1]} and the "
                f"profile is {profile_size[0]}x{profile_size[1]}; the pixel score compares a "
                f"stretched image (set the render viewport from the profile)")
        candidate = resize_to(candidate, profile_size)

    if not render_size or None in tuple(render_size):
        render_size = (candidate.shape[1], candidate.shape[0])

    reference_boxes = reference_boxes_from_uir(ui_tree)
    if reference_boxes:
        scale = profile_size or source_size(ui_tree, fallback=render_size)
        reference_boxes = scale_boxes(reference_boxes, scale, render_size)
    candidate_boxes = candidate_boxes_from_state(render_boxes)

    if reference is None:
        # No profile image: the geometry can still be scored, but there is nothing to compare
        # pixel-wise. Recording a perfect SSIM here would be a lie with a number attached.
        log.warning("no input image given: the comparison is geometry-only")
        result = comparator.compare(
            np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8),
            reference_boxes=reference_boxes,
            candidate_boxes=candidate_boxes,
            canvas_size=render_size,
            uir_doc=ui_tree if rendered_texts is not None else None,
            rendered_texts=rendered_texts,
        )
        metrics = {
            k: (None if k in ("ssim", "cw_ssim", "lpips", "clip", "dreamsim",
                              "color_sim", "delta_e_mean", "bg_color_sim", "palette_sim") else v)
            for k, v in result.metrics.items()
        }
        available = {k: v for k, v in metrics.items() if v is not None}
        total = sum(result.weights.get(k, 0.0) for k in available) or 1.0
        composite = sum(v * result.weights.get(k, 0.0) for k, v in available.items()) / total
        return ComparisonResult(
            composite=float(np.clip(composite, 0.0, 1.0)), metrics=metrics,
            weights=dict(result.weights), matching=result.matching,
            threshold=result.threshold,
            warnings=tuple(warnings + ["no input image: geometry-only score"]),
            stretch_violations=result.stretch_violations,
            missing_texts=result.missing_texts,
        )

    return comparator.compare_arrays(
        reference, candidate, reference_boxes=reference_boxes,
        candidate_boxes=candidate_boxes, warnings=warnings,
        decide=decide, canvas_size=render_size,
        uir_doc=ui_tree if rendered_texts is not None else None,
        rendered_texts=rendered_texts,
    )


def _aspect_differs(a: tuple, b: tuple, tolerance: float = 0.01) -> bool:
    """A 1% difference is rounding; 1280x800 against 1170x2532 is a different picture."""
    if not a[0] or not a[1] or not b[0] or not b[1]:
        return False
    ratio_a, ratio_b = a[0] / a[1], b[0] / b[1]
    return abs(ratio_a - ratio_b) / max(ratio_a, ratio_b) > tolerance
