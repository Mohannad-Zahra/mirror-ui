"""
Stage 4: Containment Detection & Tree Construction (ISSUE-014 & ISSUE-015).

Converts the flat list of enriched elements (plus orphaned text_block nodes)
into a cycle-free UIRNode tree using bounding-box containment geometry.
"""

from typing import Dict, List, Optional, Sequence, Tuple

from configs.config import CONTAINMENT_THRESHOLD
from src.common.types import BoundingBox, EnrichedUIElement, StyleHints, UIRNode
from src.vision.geometry import area, overlap_ratio


def find_parents(
    elements: Sequence[EnrichedUIElement],
    threshold: float = CONTAINMENT_THRESHOLD,
) -> Dict[str, Optional[str]]:
    """
    Assign each element its smallest qualifying enclosing parent element ID.

    Elements are processed smallest-first; candidates C != E must satisfy
    ``area(C) >= area(E)`` and ``overlap_ratio(E, C) >= threshold``.
    Ties in candidate area break by earlier position in ``elements``.
    """
    if not elements:
        return {}

    areas = [area(el.bounds) for el in elements]
    order = sorted(range(len(elements)), key=lambda i: (areas[i], i))
    parent_of: Dict[str, Optional[str]] = {}

    for i in order:
        elem = elements[i]
        elem_area = areas[i]
        best_idx: Optional[int] = None
        best_area = float("inf")

        for j in range(len(elements)):
            if j == i:
                continue
            cand_area = areas[j]
            if cand_area < elem_area:
                continue
            if overlap_ratio(elem.bounds, elements[j].bounds) >= threshold:
                if cand_area < best_area or (cand_area == best_area and (best_idx is None or j < best_idx)):
                    best_area = cand_area
                    best_idx = j

        parent_of[elem.id] = elements[best_idx].id if best_idx is not None else None

    return parent_of


def _synthetic_root_id(taken_ids: set) -> str:
    candidate = "root"
    idx = 2
    while candidate in taken_ids:
        candidate = f"root_{idx}"
        idx += 1
    return candidate


def build_containment_tree(
    elements: Sequence[EnrichedUIElement],
    image_size: Tuple[int, int],
    threshold: float = CONTAINMENT_THRESHOLD,
) -> UIRNode:
    """
    Build a UIRNode containment tree from flat EnrichedUIElements.

    If containment produces 0 or >= 2 natural roots, wraps them in a synthetic
    ``container`` root spanning ``image_size`` (width, height).
    """
    nodes: Dict[str, UIRNode] = {el.id: UIRNode.from_enriched(el) for el in elements}
    parent_of = find_parents(elements, threshold=threshold)

    roots: List[UIRNode] = []
    for el in elements:
        node = nodes[el.id]
        pid = parent_of.get(el.id)
        node.parent_id = pid
        if pid is not None and pid in nodes:
            nodes[pid].children.append(node)
        else:
            node.parent_id = None
            roots.append(node)

    for node in nodes.values():
        node.children.sort(key=lambda c: (c.bounds.y, c.bounds.x))
    roots.sort(key=lambda c: (c.bounds.y, c.bounds.x))

    if len(roots) == 1:
        return roots[0]

    width, height = image_size
    root_id = _synthetic_root_id(set(nodes))
    synthetic = UIRNode(
        id=root_id,
        type="container",
        bounds=BoundingBox(0.0, 0.0, float(width), float(height)),
        style_hints=StyleHints(),
        parent_id=None,
        children=roots,
    )
    for child in roots:
        child.parent_id = root_id
    return synthetic
