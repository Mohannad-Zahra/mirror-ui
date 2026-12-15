"""
RICO view-hierarchy / semantic-annotation loader and Tree Edit Distance (zss).
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

import zss

from configs.config import MAX_IMAGE_DIMENSION
from src.common.types import BoundingBox, EnrichedUIElement, StyleHints, UIRNode


def _parse_rico_node(
    raw: Dict[str, Any],
    scale: float,
    counter: List[int],
    parent_id: Optional[str] = None,
) -> Optional[UIRNode]:
    bounds_raw = raw.get("bounds")
    if not isinstance(bounds_raw, list) or len(bounds_raw) != 4:
        return None
    l, t, r, b = (float(v) * scale for v in bounds_raw)
    w, h = r - l, b - t
    if w <= 1.0 or h <= 1.0 or l < 0.0 or t < 0.0:
        return None

    idx = counter[0]
    counter[0] += 1
    nid = f"rico_{idx}"
    label = str(raw.get("componentLabel") or raw.get("class") or raw.get("klass") or "container")

    children: List[UIRNode] = []
    for child_raw in raw.get("children") or []:
        if isinstance(child_raw, dict):
            child = _parse_rico_node(child_raw, scale, counter, parent_id=nid)
            if child is not None:
                children.append(child)

    return UIRNode(
        id=nid,
        type=label,
        bounds=BoundingBox(l, t, w, h),
        style_hints=StyleHints(),
        text=raw.get("text") or None,
        parent_id=parent_id,
        children=children,
    )


def _flatten_elements(root: UIRNode) -> List[EnrichedUIElement]:
    out: List[EnrichedUIElement] = []
    stack = [root]
    while stack:
        node = stack.pop()
        out.append(
            EnrichedUIElement(
                id=node.id,
                type=node.type,
                bounds=node.bounds,
                style_hints=node.style_hints,
                text=node.text,
            )
        )
        stack.extend(reversed(node.children))
    return out


def parse_rico_dict(
    data: Mapping[str, Any],
) -> Optional[Tuple[List[EnrichedUIElement], UIRNode, Tuple[int, int]]]:
    """Parse one RICO annotation mapping and scale it to Stage 1's 1280px normalized space."""
    root_raw = (data.get("activity") or {}).get("root", data)
    if not isinstance(root_raw, dict):
        return None
    bounds_raw = root_raw.get("bounds")
    if not isinstance(bounds_raw, list) or len(bounds_raw) != 4:
        return None
    orig_w = float(bounds_raw[2]) - float(bounds_raw[0])
    orig_h = float(bounds_raw[3]) - float(bounds_raw[1])
    if orig_w <= 0 or orig_h <= 0:
        return None

    longest = max(orig_w, orig_h)
    scale = MAX_IMAGE_DIMENSION / longest if longest > MAX_IMAGE_DIMENSION else 1.0
    norm_size = (int(round(orig_w * scale)), int(round(orig_h * scale)))

    gt_tree = _parse_rico_node(root_raw, scale, [0], parent_id=None)
    if gt_tree is None:
        return None
    elements = _flatten_elements(gt_tree)
    if len(elements) < 2:
        return None
    return elements, gt_tree, norm_size


def load_rico_sample(path: Path) -> Optional[Tuple[List[EnrichedUIElement], UIRNode, Tuple[int, int]]]:
    """Load one RICO JSON file and scale it to Stage 1's 1280px normalized space."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return parse_rico_dict(data)


def iter_rico_trees(
    rico_dir: Path,
    limit: Optional[int] = None,
) -> Iterator[Tuple[List[EnrichedUIElement], UIRNode, Tuple[int, int]]]:
    """Yield ``(flat_elements, gt_tree, norm_image_size)`` for RICO JSON files."""
    count = 0
    for json_path in sorted(Path(rico_dir).rglob("*.json")):
        sample = load_rico_sample(json_path)
        if sample is None:
            continue
        yield sample
        count += 1
        if limit is not None and count >= limit:
            break


def _to_zss(node: UIRNode) -> zss.Node:
    z = zss.Node(node.id)
    for child in node.children:
        z.addkid(_to_zss(child))
    return z


def tree_edit_distance(a: UIRNode, b: UIRNode) -> float:
    """Zhang-Shasha tree edit distance keyed on node IDs."""
    return float(zss.simple_distance(_to_zss(a), _to_zss(b)))
