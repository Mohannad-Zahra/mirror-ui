"""
Stage 3: Spatial Fusion (ISSUE-012 & ISSUE-013).

Merges Stage 2A VLM UI elements and Stage 2B OCR text regions using
overlap-ratio matching (intersection / text_region_area) so text inside large
containers still matches and ambiguity breaks toward the smallest containing
element.
"""

import logging
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from configs.config import (
    IOU_AMBIGUITY_MARGIN,
    IOU_ASSIGNMENT_THRESHOLD,
    IOU_ORPHAN_THRESHOLD,
    TEXT_SAME_LINE_Y_TOLERANCE_PX,
)
from src.common.types import (
    BoundingBox,
    EnrichedUIElement,
    Stage2AResult,
    StyleHints,
    TextRegion,
    UIElement,
)
from src.vision.geometry import area, center, overlap_ratio

log = logging.getLogger(__name__)

DEGENERATE_TEXT_BLOCK_AREA_FRAC = 0.70

STRUCTURAL_CONTAINER_TYPES = frozenset({
    "card",
    "header",
    "footer",
    "section",
    "container",
    "navbar",
    "sidebar",
    "modal",
    "form",
    "list",
})


def overlap_matrix(
    elements: Sequence[UIElement],
    regions: Sequence[TextRegion],
) -> List[List[float]]:
    """Compute an n x m matrix of overlap_ratio(region[j], element[i])."""
    return [
        [overlap_ratio(region.bounds, elem.bounds) for region in regions]
        for elem in elements
    ]


def assign_regions(
    elements: Sequence[UIElement],
    regions: Sequence[TextRegion],
    assignment_threshold: float = IOU_ASSIGNMENT_THRESHOLD,
    orphan_threshold: float = IOU_ORPHAN_THRESHOLD,
    ambiguity_margin: float = IOU_AMBIGUITY_MARGIN,
) -> Tuple[Dict[int, List[int]], List[int]]:
    """
    Assign each OCR region to at most one VLM element.

    Returns:
        (elem_to_region_idxs, orphan_region_idxs)
    """
    matrix = overlap_matrix(elements, regions)
    elem_to_regions: Dict[int, List[int]] = {i: [] for i in range(len(elements))}
    orphans: List[int] = []

    if not elements:
        return elem_to_regions, list(range(len(regions)))

    elem_areas = [area(el.bounds) for el in elements]

    for j in range(len(regions)):
        scores = [matrix[i][j] for i in range(len(elements))]
        candidates = [i for i, s in enumerate(scores) if s >= assignment_threshold]

        if not candidates:
            max_score = max(scores, default=0.0)
            if max_score >= orphan_threshold:
                log.debug(
                    "Stage 3: OCR region %d (%r) fell in [%.2f, %.2f) gap (max=%.3f); treating as orphan",
                    j,
                    regions[j].text,
                    orphan_threshold,
                    assignment_threshold,
                    max_score,
                )
            orphans.append(j)
            continue

        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            text_block_cands = [i for i in candidates if elements[i].type == "text_block"]
            non_container_cands = [
                i for i in candidates if elements[i].type not in STRUCTURAL_CONTAINER_TYPES
            ]
            if text_block_cands:
                pool = text_block_cands
            elif non_container_cands:
                pool = non_container_cands
            else:
                pool = candidates
            best_score = max(scores[i] for i in pool)
            near_best = [
                i for i in pool if (best_score - scores[i]) <= ambiguity_margin
            ]
            # Prefer smallest containing element; break ties by lower index.
            chosen = min(near_best, key=lambda i: (elem_areas[i], i))

        elem_to_regions[chosen].append(j)

    return elem_to_regions, orphans


def _deduplicate_ids(elements: Sequence[UIElement]) -> List[str]:
    """Ensure every element has a unique non-empty ID."""
    seen: Dict[str, int] = {}
    unique_ids: List[str] = []
    for idx, el in enumerate(elements):
        base = el.id if el.id else f"elem_{idx}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        unique_ids.append(base if count == 1 else f"{base}_{count}")
    return unique_ids


def _merge_phrase_group(group: Sequence[TextRegion]) -> TextRegion:
    """Merge a consecutive horizontal phrase group into one TextRegion."""
    if len(group) == 1:
        return group[0]
    ordered = sorted(group, key=lambda r: (r.bounds.x, r.bounds.y))
    x0 = min(r.bounds.x for r in ordered)
    y0 = min(r.bounds.y for r in ordered)
    x1 = max(r.bounds.x + r.bounds.w for r in ordered)
    y1 = max(r.bounds.y + r.bounds.h for r in ordered)
    confs = [r.confidence for r in ordered if r.confidence is not None]
    conf = min(confs) if confs else None
    return TextRegion(
        text=" ".join(r.text for r in ordered),
        bounds=BoundingBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0),
        confidence=conf,
    )


def _filter_degenerate_text_blocks(
    elements: Sequence[UIElement],
    regions: Sequence[TextRegion],
    image_size: Optional[Tuple[int, int]] = None,
) -> List[UIElement]:
    """Drop degenerate full-page ``text_block`` elements so OCR attaches to leaf elements."""
    if not elements:
        return []
    if image_size is not None and image_size[0] > 0 and image_size[1] > 0:
        page_area = float(image_size[0] * image_size[1])
    else:
        max_x = max(
            [el.bounds.x + el.bounds.w for el in elements]
            + [r.bounds.x + r.bounds.w for r in regions],
            default=0.0,
        )
        max_y = max(
            [el.bounds.y + el.bounds.h for el in elements]
            + [r.bounds.y + r.bounds.h for r in regions],
            default=0.0,
        )
        page_area = max_x * max_y
    if page_area <= 0.0:
        return list(elements)

    kept: List[UIElement] = []
    for el in elements:
        if el.type == "text_block" and area(el.bounds) >= DEGENERATE_TEXT_BLOCK_AREA_FRAC * page_area:
            log.debug(
                "Stage 3: dropping degenerate full-page text_block %r (area_frac=%.2f)",
                el.id,
                area(el.bounds) / page_area,
            )
            continue
        kept.append(el)
    return kept


def fuse_elements(
    elements: Sequence[UIElement],
    regions: Sequence[TextRegion],
    assignment_threshold: float = IOU_ASSIGNMENT_THRESHOLD,
    orphan_threshold: float = IOU_ORPHAN_THRESHOLD,
    ambiguity_margin: float = IOU_AMBIGUITY_MARGIN,
    same_line_y_tol: float = TEXT_SAME_LINE_Y_TOLERANCE_PX,
    image_size: Optional[Tuple[int, int]] = None,
) -> Tuple[List[EnrichedUIElement], List[TextRegion]]:
    """
    Fuse Stage 2A UIElements with Stage 2B TextRegions.

    Returns:
        (enriched_elements, orphaned_text_regions)
    """
    elements = _filter_degenerate_text_blocks(elements, regions, image_size=image_size)
    elem_to_regions, orphan_idxs = assign_regions(
        elements,
        regions,
        assignment_threshold=assignment_threshold,
        orphan_threshold=orphan_threshold,
        ambiguity_margin=ambiguity_margin,
    )
    unique_ids = _deduplicate_ids(elements)
    enriched: List[EnrichedUIElement] = []

    for i, el in enumerate(elements):
        matched = [regions[j] for j in elem_to_regions[i]]
        text_val = None
        child_nodes: List[TextRegion] = []

        if len(matched) == 1:
            text_val = matched[0].text
        elif len(matched) > 1:
            y_centers = [center(r.bounds)[1] for r in matched]
            if (max(y_centers) - min(y_centers)) <= same_line_y_tol:
                ordered = sorted(matched, key=lambda r: (r.bounds.x, r.bounds.y))
                mean_char_h = sum(r.bounds.h for r in ordered) / float(len(ordered))
                gap_limit = 1.5 * mean_char_h if mean_char_h > 0 else float("inf")
                groups: List[List[TextRegion]] = [[ordered[0]]]
                for curr in ordered[1:]:
                    prev = groups[-1][-1]
                    gap = curr.bounds.x - (prev.bounds.x + prev.bounds.w)
                    if gap < gap_limit:
                        groups[-1].append(curr)
                    else:
                        groups.append([curr])
                if len(groups) == 1:
                    text_val = " ".join(r.text for r in ordered)
                else:
                    child_nodes = [_merge_phrase_group(g) for g in groups]
            else:
                child_nodes = sorted(matched, key=lambda r: (r.bounds.y, r.bounds.x))

        enriched.append(
            EnrichedUIElement(
                id=unique_ids[i],
                type=el.type,
                bounds=el.bounds,
                style_hints=el.style_hints,
                text=text_val,
                child_text_nodes=child_nodes,
            )
        )

    orphans = [regions[j] for j in orphan_idxs]
    return enriched, orphans


def orphans_to_text_blocks(
    orphans: Sequence[TextRegion],
    taken_ids: Optional[Iterable[str]] = None,
) -> List[EnrichedUIElement]:
    """Convert unmatched OCR regions into standalone ``text_block`` elements."""
    used = set(taken_ids or ())
    blocks: List[EnrichedUIElement] = []
    idx = 0
    for region in orphans:
        while f"text_{idx}" in used:
            idx += 1
        eid = f"text_{idx}"
        used.add(eid)
        idx += 1
        blocks.append(
            EnrichedUIElement(
                id=eid,
                type="text_block",
                bounds=region.bounds,
                style_hints=StyleHints(),
                text=region.text,
                child_text_nodes=[],
            )
        )
    return blocks


def run_stage3(
    stage2a_result: Stage2AResult,
    stage2b_regions: Sequence[TextRegion],
    image_size: Optional[Tuple[int, int]] = None,
) -> Tuple[List[EnrichedUIElement], List[TextRegion]]:
    """
    Stage 3 entry point: fuse Stage 2A elements with Stage 2B OCR text regions.
    """
    return fuse_elements(stage2a_result.elements, stage2b_regions, image_size=image_size)
