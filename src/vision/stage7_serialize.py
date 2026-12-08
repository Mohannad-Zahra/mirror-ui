"""
Stage 7: UIR Validation, Back-Scaling, Serialization & Debug Overlay
(ISSUE-022, ISSUE-023, ISSUE-024).
"""

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from configs.config import (
    BOUNDS_TOLERANCE_PX,
    DIRECTION_VOCABULARY,
    UI_TYPE_VOCABULARY,
)
from src.common.types import UIRNode
from src.vision.stage4_containment import detect_cycles

log = logging.getLogger(__name__)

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
