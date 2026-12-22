"""
Stage 4: Containment Detection & Tree Construction (ISSUE-014 & ISSUE-015).

Converts the flat list of enriched elements (plus orphaned text_block nodes)
into a cycle-free UIRNode tree using bounding-box containment geometry.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from configs.config import CONTAINMENT_THRESHOLD
from src.common.types import BoundingBox, EnrichedUIElement, StyleHints, UIRNode
from src.vision.geometry import area, intersection, iou, overlap_ratio

log = logging.getLogger(__name__)

# Leaf control/content types that must not parent structural siblings.
LEAF_TYPES: Set[str] = {
    "button",
    "input",
    "icon",
    "text_block",
    "checkbox",
    "radio",
    "switch",
    "avatar",
    "divider",
    "badge",
    "link",
    "select",
    "textarea",
}
_LEAF_ALLOWED_CHILDREN: Set[str] = {"text_block", "icon"}
_BANDABLE_CONTAINER_TYPES: Set[str] = {
    "container",
    "section",
    "card",
    "form",
    "list",
    "modal",
}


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
            cand = elements[j]
            if cand.type in LEAF_TYPES and elem.type not in _LEAF_ALLOWED_CHILDREN:
                continue
            cand_area = areas[j]
            if cand_area < elem_area:
                continue
            if overlap_ratio(elem.bounds, cand.bounds) >= threshold:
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


def prune_empty_ghost_text_blocks(
    elements: Sequence[EnrichedUIElement],
    image_size: Tuple[int, int],
) -> List[EnrichedUIElement]:
    """Drop empty ``text_block`` elements that heavily overlap a non-``text_block`` element
    of similar/smaller area, or exceed 10% of the page area with no OCR text attached."""
    width, height = image_size
    page_area = float(width * height) if width > 0 and height > 0 else 0.0
    non_text = [el for el in elements if el.type != "text_block"]
    non_text_areas = [area(el.bounds) for el in non_text]

    kept: List[EnrichedUIElement] = []
    for el in elements:
        is_empty_tb = (
            el.type == "text_block"
            and not (el.text and el.text.strip())
            and not el.child_text_nodes
        )
        if not is_empty_tb:
            kept.append(el)
            continue

        el_area = area(el.bounds)
        if page_area > 0.0 and el_area > 0.10 * page_area:
            log.debug("Stage 4: pruning oversized empty text_block %s (area=%.0f)", el.id, el_area)
            continue

        overlaps_real = False
        for other, other_area in zip(non_text, non_text_areas):
            if other_area <= 1.25 * el_area:
                if iou(el.bounds, other.bounds) >= 0.60 or overlap_ratio(other.bounds, el.bounds) >= 0.80:
                    overlaps_real = True
                    break
        if overlaps_real:
            log.debug("Stage 4: pruning empty overlapping ghost text_block %s", el.id)
            continue

        kept.append(el)
    return kept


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
    elements = prune_empty_ghost_text_blocks(elements, image_size)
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

    if len(roots) == 1 and roots[0].type != "image":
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


def _collect_taken_ids(root: UIRNode) -> Set[str]:
    ids: Set[str] = set()
    stack = [root]
    while stack:
        cur = stack.pop()
        ids.add(cur.id)
        stack.extend(cur.children)
    return ids


def _union_bounds(nodes: Sequence[UIRNode]) -> BoundingBox:
    x0 = min(n.bounds.x for n in nodes)
    y0 = min(n.bounds.y for n in nodes)
    x1 = max(n.bounds.x + n.bounds.w for n in nodes)
    y1 = max(n.bounds.y + n.bounds.h for n in nodes)
    return BoundingBox(x=x0, y=y0, w=max(0.01, x1 - x0), h=max(0.01, y1 - y0))


def _is_horizontally_distributed(band: Sequence[UIRNode]) -> bool:
    """Return True when siblings in a Y-band are X-separated (not stacked)."""
    if len(band) < 2:
        return False
    ordered = sorted(band, key=lambda n: (n.bounds.x, n.bounds.y))
    separated_pairs = 0
    for a, b in zip(ordered, ordered[1:]):
        if b.bounds.x >= a.bounds.x + 0.5 * a.bounds.w:
            separated_pairs += 1
    return separated_pairs >= len(ordered) - 1


def _infer_band_direction(band: Sequence[UIRNode]) -> str:
    """Return 'grid' for uniform-width multi-card/sibling bands, else 'row'."""
    widths = [n.bounds.w for n in band]
    mean_w = sum(widths) / float(len(widths)) if widths else 0.0
    if mean_w > 0:
        var = sum((w - mean_w) ** 2 for w in widths) / float(len(widths))
        cv = (var ** 0.5) / mean_w
        if cv < 0.15 and (len(band) >= 3 or all(n.type == "card" for n in band)):
            return "grid"
    return "row"


def _partition_y_bands(children: Sequence[UIRNode]) -> List[List[UIRNode]]:
    """Partition children into non-overlapping horizontal Y-bands."""
    ordered = sorted(children, key=lambda c: (c.bounds.y, c.bounds.x))
    bands: List[List[UIRNode]] = [[ordered[0]]]
    band_y1 = ordered[0].bounds.y + ordered[0].bounds.h

    for child in ordered[1:]:
        cy0 = child.bounds.y
        cy1 = child.bounds.y + child.bounds.h
        if cy0 < band_y1:
            bands[-1].append(child)
            band_y1 = max(band_y1, cy1)
        else:
            bands.append([child])
            band_y1 = cy1
    return bands


def group_horizontal_bands(
    root: UIRNode,
    rgb_image: Optional[Any] = None,
) -> UIRNode:
    """
    Stage 4.5 synthetic horizontal banding pass.

    For any container with >= 3 children whose Y-intervals form >= 2
    non-overlapping horizontal Y-bands, wraps any Y-band containing >= 2
    horizontally distributed (X-separated) siblings into a synthetic
    ``type="section"`` node (``id="band_{band_idx}"``).
    """
    _ = rgb_image
    taken_ids = _collect_taken_ids(root)
    band_counter = 0

    def _next_band_id() -> str:
        nonlocal band_counter
        while f"band_{band_counter}" in taken_ids:
            band_counter += 1
        bid = f"band_{band_counter}"
        taken_ids.add(bid)
        band_counter += 1
        return bid

    def _visit(node: UIRNode) -> None:
        # Recurse into existing children first (post-order).
        for child in list(node.children):
            _visit(child)

        if node.type not in _BANDABLE_CONTAINER_TYPES or len(node.children) < 3:
            return

        bands = _partition_y_bands(node.children)
        if len(bands) < 2:
            return

        new_children: List[UIRNode] = []
        changed = False
        for band in bands:
            if len(band) >= 2 and _is_horizontally_distributed(band):
                band_sorted = sorted(band, key=lambda n: (n.bounds.x, n.bounds.y))
                bid = _next_band_id()
                synthetic = UIRNode(
                    id=bid,
                    type="section",
                    bounds=_union_bounds(band_sorted),
                    style_hints=StyleHints(),
                    direction=_infer_band_direction(band_sorted),
                    parent_id=node.id,
                    children=band_sorted,
                )
                for member in band_sorted:
                    member.parent_id = bid
                new_children.append(synthetic)
                changed = True
            else:
                new_children.extend(band)

        if changed:
            node.children = new_children

    _visit(root)
    return root
