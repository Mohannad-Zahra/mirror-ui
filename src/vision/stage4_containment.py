"""
Stage 4: Containment Detection & Tree Construction (ISSUE-014 & ISSUE-015).

Converts the flat list of enriched elements (plus orphaned text_block nodes)
into a cycle-free UIRNode tree using bounding-box containment geometry.
"""

import logging
from typing import Dict, List, Optional, Sequence, Set, Tuple

from configs.config import CONTAINMENT_THRESHOLD
from src.common.types import BoundingBox, EnrichedUIElement, StyleHints, UIRNode
from src.vision.geometry import area, intersection, overlap_ratio

log = logging.getLogger(__name__)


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


def classify_overlap(
    a: BoundingBox,
    b: BoundingBox,
    threshold: float = CONTAINMENT_THRESHOLD,
) -> str:
    """Classify spatial relationship between two boxes: contains, contained, overlap, or disjoint."""
    inter = intersection(a, b)
    if inter <= 0.0:
        return "disjoint"
    if overlap_ratio(b, a) >= threshold:
        return "contains"
    if overlap_ratio(a, b) >= threshold:
        return "contained"
    return "overlap"


def detect_cycles(parent_of: Dict[str, Optional[str]]) -> List[List[str]]:
    """
    Detect all directed cycles in a ``parent_of`` mapping via iterative DFS.
    Returns a list of cycles (each a list of node IDs in the cycle).
    """
    state: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    cycles: List[List[str]] = []

    for start in parent_of:
        if state.get(start, 0) != 0:
            continue
        path: List[str] = []
        pos_in_path: Dict[str, int] = {}
        cur: Optional[str] = start

        while cur is not None and cur in parent_of:
            st = state.get(cur, 0)
            if st == 2:
                break
            if st == 1:
                idx = pos_in_path[cur]
                cycles.append(path[idx:])
                break
            state[cur] = 1
            pos_in_path[cur] = len(path)
            path.append(cur)
            cur = parent_of.get(cur)

        for nid in path:
            state[nid] = 2

    return cycles


def resolve_cycles(
    parent_of: Dict[str, Optional[str]],
    elements: Sequence[EnrichedUIElement],
    threshold: float = CONTAINMENT_THRESHOLD,
) -> Dict[str, Optional[str]]:
    """
    Resolve any containment cycles by demoting cycle members to siblings under
    their smallest shared enclosing ancestor (excluding all cycle members).
    """
    resolved = dict(parent_of)
    by_id = {el.id: el for el in elements}
    areas = {el.id: area(el.bounds) for el in elements}
    idx_map = {el.id: idx for idx, el in enumerate(elements)}
    # Never re-introduce a parent edge that already participated in a cycle.
    banned_parents: Dict[str, Set[str]] = {el.id: {el.id} for el in elements}

    while True:
        cycles = detect_cycles(resolved)
        if not cycles:
            break
        for cycle in cycles:
            for member_id in cycle:
                old_pid = resolved.get(member_id)
                if old_pid is not None:
                    banned_parents[member_id].add(old_pid)
                banned_parents[member_id].update(cycle)
            for member_id in cycle:
                member = by_id[member_id]
                member_area = areas[member_id]
                banned = banned_parents[member_id]
                best_pid: Optional[str] = None
                best_area = float("inf")
                best_idx = len(elements)
                for cand in elements:
                    if cand.id in banned:
                        continue
                    cand_area = areas[cand.id]
                    if cand_area < member_area:
                        continue
                    if overlap_ratio(member.bounds, cand.bounds) >= threshold:
                        c_idx = idx_map[cand.id]
                        if cand_area < best_area or (cand_area == best_area and c_idx < best_idx):
                            best_area = cand_area
                            best_pid = cand.id
                            best_idx = c_idx
                resolved[member_id] = best_pid
            log.warning(
                "Stage 4: resolved containment cycle %s -> siblings under %s",
                cycle,
                resolved[cycle[0]],
            )
    return resolved


def build_containment_tree(
    elements: Sequence[EnrichedUIElement],
    image_size: Tuple[int, int],
    threshold: float = CONTAINMENT_THRESHOLD,
) -> UIRNode:
    """
    Build a cycle-free UIRNode containment tree from flat EnrichedUIElements.

    If containment produces 0 or >= 2 natural roots, wraps them in a synthetic
    ``container`` root spanning ``image_size`` (width, height).
    """
    nodes: Dict[str, UIRNode] = {el.id: UIRNode.from_enriched(el) for el in elements}
    parent_of = find_parents(elements, threshold=threshold)
    if detect_cycles(parent_of):
        parent_of = resolve_cycles(parent_of, elements, threshold=threshold)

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
