"""Unit tests for Stage 3 spatial fusion (ISSUE-012)."""

from src.common.types import BoundingBox, StyleHints, TextRegion, UIElement
from src.vision.geometry import area, intersection, iou, overlap_ratio
from src.vision.stage3_fusion import assign_regions, fuse_elements, overlap_matrix


def _el(eid: str, etype: str, x: float, y: float, w: float, h: float) -> UIElement:
    return UIElement(id=eid, type=etype, bounds=BoundingBox(x, y, w, h), style_hints=StyleHints())


def _tr(text: str, x: float, y: float, w: float, h: float, conf: float = 0.95) -> TextRegion:
    return TextRegion(text=text, bounds=BoundingBox(x, y, w, h), confidence=conf)


def test_geometry_helpers():
    a = BoundingBox(0, 0, 100, 50)
    b = BoundingBox(50, 0, 100, 50)
    assert area(a) == 5000.0
    assert intersection(a, b) == 2500.0
    assert abs(iou(a, b) - (2500.0 / 7500.0)) < 1e-6
    assert overlap_ratio(BoundingBox(10, 10, 20, 10), a) == 1.0


def test_single_match_sets_text_on_button():
    btn = _el("btn_0", "button", 10, 10, 100, 40)
    txt = _tr("Submit", 15, 14, 90, 32)  # inside button, overlap_ratio == 1.0
    assert overlap_matrix([btn], [txt])[0][0] == 1.0

    enriched, orphans = fuse_elements([btn], [txt])
    assert orphans == []
    assert enriched[0].text == "Submit"
    assert enriched[0].child_text_nodes == []


def test_multiline_regions_inside_card_become_ordered_child_text_nodes():
    card = _el("card_0", "card", 0, 0, 300, 200)
    desc = _tr("Card description", 20, 140, 200, 20)
    title = _tr("Card Title", 20, 100, 120, 24)

    enriched, orphans = fuse_elements([card], [desc, title])
    assert orphans == []
    assert enriched[0].text is None
    assert [n.text for n in enriched[0].child_text_nodes] == ["Card Title", "Card description"]


def test_same_line_regions_concatenate_left_to_right():
    btn = _el("btn_0", "button", 0, 0, 200, 50)
    r2 = _tr("Now", 110, 12, 50, 20)    # y_center = 22
    r1 = _tr("Sign Up", 20, 10, 80, 20)  # y_center = 20 (diff = 2px < 5px)

    enriched, orphans = fuse_elements([btn], [r2, r1])
    assert orphans == []
    assert enriched[0].text == "Sign Up Now"
    assert enriched[0].child_text_nodes == []


def test_ambiguous_match_picks_smaller_element_within_margin():
    outer = _el("sec_0", "section", 0, 0, 400, 300)
    inner = _el("btn_0", "button", 50, 50, 120, 40)
    txt = _tr("Save", 60, 58, 100, 24)  # overlap_ratio == 1.0 for both

    enriched, orphans = fuse_elements([outer, inner], [txt])
    assert orphans == []
    assert enriched[0].text is None
    assert enriched[1].text == "Save"


def test_unmatched_region_becomes_orphan():
    btn = _el("btn_0", "button", 0, 0, 100, 40)
    far_txt = _tr("Footer note", 200, 200, 120, 20)

    _, orphan_idxs = assign_regions([btn], [far_txt])
    assert orphan_idxs == [0]

    enriched, orphans = fuse_elements([btn], [far_txt])
    assert enriched[0].text is None
    assert [o.text for o in orphans] == ["Footer note"]


def test_gap_between_0_3_and_0_5_is_treated_as_orphan():
    box = _el("box", "container", 0, 0, 100, 40)
    # 40% inside box -> between 0.3 and 0.5
    txt = _tr("Edge", 60, 10, 100, 20)
    enriched, orphans = fuse_elements([box], [txt])
    assert enriched[0].text is None
    assert len(orphans) == 1


def test_duplicate_vlm_ids_are_deduplicated():
    e1 = _el("btn", "button", 0, 0, 50, 30)
    e2 = _el("btn", "button", 60, 0, 50, 30)
    enriched, _ = fuse_elements([e1, e2], [])
    assert [e.id for e in enriched] == ["btn", "btn_2"]
