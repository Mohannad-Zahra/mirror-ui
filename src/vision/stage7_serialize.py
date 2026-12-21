"""
Stage 7: UIR Validation, Back-Scaling, Serialization & Debug Overlay
(ISSUE-022, ISSUE-023, ISSUE-024).
"""

import copy
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from jsonschema import Draft202012Validator
from PIL import Image, ImageDraw

from configs.config import (
    BOUNDS_TOLERANCE_PX,
    DIRECTION_VOCABULARY,
    SCHEMA_VERSION,
    UI_TYPE_VOCABULARY,
)
from src.common.types import BoundingBox, Stage1Result, UIRNode
from src.vision.stage4_containment import detect_cycles

log = logging.getLogger(__name__)

_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "docs" / "schemas" / "ui_tree.schema.json"
_SCHEMA_VALIDATOR: Optional[Draft202012Validator] = None


def _get_validator() -> Draft202012Validator:
    global _SCHEMA_VALIDATOR
    if _SCHEMA_VALIDATOR is None:
        schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
        _SCHEMA_VALIDATOR = Draft202012Validator(schema)
    return _SCHEMA_VALIDATOR

_REQUIRED_NODE_FIELDS = (
    "id",
    "type",
    "bounds",
    "text",
    "child_text_nodes",
    "style_hints",
    "direction",
    "gap",
    "align",
    "justify",
    "parent_id",
    "children",
    "repeated_pattern",
)


@dataclass
class ValidationIssue:
    node_id: Optional[str]
    check: str
    field: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    hard_errors: List[ValidationIssue] = field(default_factory=list)
    soft_warnings: List[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.hard_errors

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "hard_errors": [e.to_dict() for e in self.hard_errors],
            "soft_warnings": [w.to_dict() for w in self.soft_warnings],
        }


class ValidationError(ValueError):
    """Raised when Stage 7 hard UIR validation fails."""

    def __init__(self, report: ValidationReport):
        self.report = report
        details = "; ".join(
            f"node '{e.node_id}' field '{e.field}' ({e.check}): {e.message}"
            for e in report.hard_errors
        )
        super().__init__(f"UIR validation failed: {details}")


def _collect_nodes(
    nodes_or_root: Union[UIRNode, Dict[str, Any], Sequence[Union[UIRNode, Dict[str, Any]]]],
) -> List[Any]:
    """Flatten a UIRNode tree or list of nodes/dicts without assuming acyclicity."""
    if isinstance(nodes_or_root, (list, tuple)):
        seeds = list(nodes_or_root)
    else:
        seeds = [nodes_or_root]

    collected: List[Any] = []
    seen_obj_ids: Set[int] = set()
    stack = list(reversed(seeds))
    while stack:
        cur = stack.pop()
        if id(cur) in seen_obj_ids:
            continue
        seen_obj_ids.add(id(cur))
        collected.append(cur)
        kids = cur.get("children", []) if isinstance(cur, dict) else getattr(cur, "children", [])
        if isinstance(kids, list):
            for c in reversed(kids):
                stack.append(c)
    return collected


def _get(node: Any, key: str, default: Any = None) -> Any:
    return node.get(key, default) if isinstance(node, dict) else getattr(node, key, default)


def _has_field(node: Any, key: str) -> bool:
    return (key in node) if isinstance(node, dict) else hasattr(node, key)


def validate_uir(
    nodes_or_root: Union[UIRNode, Dict[str, Any], Sequence[Union[UIRNode, Dict[str, Any]]]],
    image_size: Tuple[int, int],
    tolerance_px: float = BOUNDS_TOLERANCE_PX,
    apply_soft_fixes: bool = True,
) -> ValidationReport:
    """
    Run the 7 hard checks and 1 soft check (type vocabulary -> ``"container"``)
    over a UIR tree or flat node collection.
    """
    report = ValidationReport()
    nodes = _collect_nodes(nodes_or_root)
    img_w, img_h = image_size

    seen_ids: Set[str] = set()
    root_count = 0
    parent_map: Dict[str, Optional[str]] = {}

    for idx, node in enumerate(nodes):
        nid = _get(node, "id")
        label_id = str(nid) if nid else f"index_{idx}"

        # 1. required_fields
        for req in _REQUIRED_NODE_FIELDS:
            if not _has_field(node, req):
                report.hard_errors.append(
                    ValidationIssue(label_id, "required_fields", req, f"missing required field '{req}'")
                )

        # 7. unique_ids
        if not isinstance(nid, str) or not nid:
            report.hard_errors.append(
                ValidationIssue(label_id, "unique_ids", "id", "id must be a non-empty string")
            )
        else:
            if nid in seen_ids:
                report.hard_errors.append(
                    ValidationIssue(nid, "unique_ids", "id", f"duplicate node id {nid!r}")
                )
            seen_ids.add(nid)

        # 2. bounds_in_image
        bounds = _get(node, "bounds")
        if bounds is None or (isinstance(bounds, dict) and not {"x", "y", "w", "h"} <= set(bounds)):
            report.hard_errors.append(
                ValidationIssue(label_id, "bounds_in_image", "bounds", "bounds missing or incomplete")
            )
        else:
            bx = _get(bounds, "x")
            by = _get(bounds, "y")
            bw = _get(bounds, "w")
            bh = _get(bounds, "h")
            if any(v is None for v in (bx, by, bw, bh)):
                report.hard_errors.append(
                    ValidationIssue(label_id, "bounds_in_image", "bounds", "bounds values cannot be null")
                )
            elif (
                bw <= 0
                or bh <= 0
                or bx < -tolerance_px
                or by < -tolerance_px
                or (bx + bw) > (img_w + tolerance_px)
                or (by + bh) > (img_h + tolerance_px)
            ):
                report.hard_errors.append(
                    ValidationIssue(
                        label_id,
                        "bounds_in_image",
                        "bounds",
                        f"bounds ({bx}, {by}, {bw}, {bh}) outside image ({img_w}x{img_h})",
                    )
                )

        # 5. text_type
        if _has_field(node, "text"):
            text_val = _get(node, "text")
            if text_val is not None and not isinstance(text_val, str):
                report.hard_errors.append(
                    ValidationIssue(label_id, "text_type", "text", f"text must be str or null, got {type(text_val).__name__}")
                )

        # 6. direction_vocab
        if _has_field(node, "direction"):
            direction = _get(node, "direction")
            if direction not in DIRECTION_VOCABULARY:
                report.hard_errors.append(
                    ValidationIssue(label_id, "direction_vocab", "direction", f"invalid direction {direction!r}")
                )

        # Track roots and parent pointers
        pid = _get(node, "parent_id")
        if pid is None:
            root_count += 1
        if isinstance(nid, str) and nid and nid not in parent_map:
            parent_map[nid] = pid

        # Soft check: type_vocab -> replace off-vocabulary with "container"
        if _has_field(node, "type"):
            ntype = _get(node, "type")
            if ntype not in UI_TYPE_VOCABULARY:
                msg = f"unsupported type {ntype!r}; normalized to 'container'"
                log.warning("Stage 7: node '%s': %s", label_id, msg)
                report.soft_warnings.append(ValidationIssue(label_id, "type_vocab", "type", msg))
                if apply_soft_fixes:
                    if isinstance(node, dict):
                        node["type"] = "container"
                    else:
                        node.type = "container"

    # 3. single_root
    if root_count != 1:
        report.hard_errors.append(
            ValidationIssue(None, "single_root", "parent_id", f"expected exactly 1 root node, found {root_count}")
        )

    # 4. acyclic (and valid parent references)
    for nid, pid in parent_map.items():
        if pid is not None and pid not in parent_map:
            report.hard_errors.append(
                ValidationIssue(nid, "acyclic", "parent_id", f"unknown parent_id {pid!r}")
            )
    for cycle in detect_cycles(parent_map):
        report.hard_errors.append(
            ValidationIssue(cycle[0], "acyclic", "parent_id", f"cycle detected: {cycle}")
        )

    return report


def _scale_box(box: BoundingBox, inv_ratio: float, img_w: int, img_h: int) -> BoundingBox:
    x = max(0.0, min(float(img_w), box.x * inv_ratio))
    y = max(0.0, min(float(img_h), box.y * inv_ratio))
    w = max(0.01, min(float(img_w) - x, box.w * inv_ratio))
    h = max(0.01, min(float(img_h) - y, box.h * inv_ratio))
    return BoundingBox(x=round(x, 2), y=round(y, 2), w=round(w, 2), h=round(h, 2))


def back_scale(
    root: UIRNode,
    resize_ratio: float,
    image_size: Tuple[int, int],
) -> UIRNode:
    """
    Return a deep copy of ``root`` with all node and ``child_text_nodes`` bounds
    scaled from normalized space back to original pixel space (``/ resize_ratio``).
    """
    if resize_ratio <= 0.0:
        raise ValueError(f"resize_ratio must be positive, got {resize_ratio}")
    scaled = copy.deepcopy(root)
    inv = 1.0 / float(resize_ratio)
    img_w, img_h = image_size
    stack = [scaled]
    while stack:
        node = stack.pop()
        node.bounds = _scale_box(node.bounds, inv, img_w, img_h)
        for ctn in node.child_text_nodes:
            ctn.bounds = _scale_box(ctn.bounds, inv, img_w, img_h)
        stack.extend(node.children)
    return scaled


def scale_uir_tree(root: UIRNode, stage1: Stage1Result) -> UIRNode:
    """Back-scale ``root`` from normalized space to original pixel space."""
    return back_scale(root, stage1.resize_ratio, stage1.original_size)


def serialize_uir(
    root: UIRNode,
    stage1: Stage1Result,
    output_dir: Union[str, Path],
    save_debug_image: bool = False,
    original_image: Optional[Any] = None,
    *,
    pre_scaled: bool = False,
    return_scaled: bool = False,
) -> Union[Tuple[str, ValidationReport], Tuple[str, ValidationReport, UIRNode]]:
    """
    Back-scale coordinates to original pixel space, validate hard/soft rules
    and ``docs/schemas/ui_tree.schema.json``, and write ``ui_tree.json``.
    """
    scaled_root = root if pre_scaled else scale_uir_tree(root, stage1)
    report = validate_uir(scaled_root, stage1.original_size, apply_soft_fixes=True)
    if not report.ok:
        raise ValidationError(report)

    orig_w, orig_h = stage1.original_size
    doc = {
        "schema_version": SCHEMA_VERSION,
        "modality": stage1.input_type,
        "image_dimensions": {"width": int(orig_w), "height": int(orig_h)},
        "root": scaled_root.to_dict(),
    }

    schema_errors = list(_get_validator().iter_errors(doc))
    if schema_errors:
        for err in schema_errors:
            report.hard_errors.append(
                ValidationIssue(None, "jsonschema", ".".join(str(p) for p in err.absolute_path) or "(root)", err.message)
            )
        raise ValidationError(report)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ui_tree.json"
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    if save_debug_image and original_image is not None:
        draw_uir_overlay(original_image, scaled_root, out_dir / "debug_overlay.png")

    if return_scaled:
        return str(out_path), report, scaled_root
    return str(out_path), report


_DEPTH_PALETTE = (
    "#007AFF",  # depth 0 (root)
    "#34C759",  # depth 1
    "#FF9500",  # depth 2
    "#AF52DE",  # depth 3
    "#FF3B30",  # depth 4+
)


def draw_uir_overlay(
    original_image: Image.Image,
    root: UIRNode,
    output_path: Union[str, Path],
) -> None:
    """
    Draw original-pixel-space UIR bounding boxes labeled ``id · type`` onto
    ``original_image`` and save to ``output_path``.
    """
    canvas = original_image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)

    stack: List[Tuple[UIRNode, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        color = _DEPTH_PALETTE[min(depth, len(_DEPTH_PALETTE) - 1)]
        b = node.bounds
        x0, y0 = b.x, b.y
        x1, y1 = b.x + b.w, b.y + b.h
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)

        label = f"{node.id} · {node.type}"
        tag_top = max(0.0, y0 - 14.0)
        draw.rectangle([x0, tag_top, x0 + len(label) * 7 + 6, y0], fill=color)
        draw.text((x0 + 3, tag_top + 1), label, fill="white")

        for child in reversed(node.children):
            stack.append((child, depth + 1))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG")
