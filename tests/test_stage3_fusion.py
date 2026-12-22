"""Unit tests for Stage 3 spatial fusion (ISSUE-012)."""

from src.common.types import BoundingBox, Stage2AResult, StyleHints, TextRegion, UIElement
from src.vision.geometry import area, intersection, iou, overlap_ratio
from src.vision.stage3_fusion import (
    assign_regions,
    fuse_elements,
    orphans_to_text_blocks,
    overlap_matrix,
    run_stage3,
)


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


def test_enriched_ui_element_to_dict_matches_uir_fields():
    btn = _el("btn_0", "button", 10, 20, 100, 40)
    enriched, _ = fuse_elements([btn], [_tr("Go", 20, 25, 40, 20)])
    d = enriched[0].to_dict()
    assert set(d) == {"id", "type", "bounds", "style_hints", "text", "child_text_nodes"}
    assert d["text"] == "Go"
    assert d["child_text_nodes"] == []


def test_run_stage3_integration_3_elements_5_regions():
    stage2a = Stage2AResult(
        elements=[
            _el("card_0", "card", 0, 0, 300, 200),
            _el("btn_0", "button", 20, 140, 120, 40),
            _el("icon_0", "icon", 250, 10, 30, 30),
        ]
    )
    regions = [
        _tr("Welcome", 20, 20, 100, 24),       # card_0
        _tr("Back", 125, 22, 60, 24),          # card_0 (same line as Welcome -> "Welcome Back")
        _tr("Click", 30, 148, 80, 22),         # ambiguous card_0 vs btn_0 -> btn_0 (smaller)
        _tr("Subtitle", 20, 60, 120, 20),      # card_0 (different line -> child_text_nodes!)
        _tr("Copyright", 10, 300, 150, 20),    # orphan
    ]
    # Note: Welcome (y_center=32), Back (y_center=34), Subtitle (y_center=70) -> spread > 5px
    # so card_0 gets 3 child_text_nodes ordered by (y, x).
    enriched, orphans = run_stage3(stage2a, regions)
    assert len(enriched) == 3
    assert enriched[0].text is None
    assert [n.text for n in enriched[0].child_text_nodes] == ["Welcome", "Back", "Subtitle"]
    assert enriched[1].text == "Click"
    assert enriched[2].text is None
    assert [o.text for o in orphans] == ["Copyright"]

    blocks = orphans_to_text_blocks(orphans, taken_ids=[e.id for e in enriched])
    assert len(blocks) == 1
    assert blocks[0].type == "text_block"
    assert blocks[0].text == "Copyright"
    assert blocks[0].id == "text_0"


def test_ocr_prefers_inner_text_block_over_outer_container_even_with_lower_overlap():
    card = _el("card_0", "card", 0, 0, 260, 120)
    # Inner text_block covers 88% of the OCR box (outside the 0.05 margin vs card's 1.0)
    tb = _el("tb_0", "text_block", 24, 24, 88, 28)
    txt = _tr("Users", 20, 24, 100, 28)

    enriched, orphans = fuse_elements([card, tb], [txt])
    assert orphans == []
    assert enriched[0].text is None
    assert enriched[1].text == "Users"


def test_degenerate_full_page_text_block_is_dropped_before_ocr_assignment():
    full_tb = _el("elem_3", "text_block", 0, 0, 1344, 756)
    btn_new = _el("btn_new", "button", 1120, 24, 120, 40)
    search_inp = _el("inp_search", "input", 40, 24, 240, 40)

    regions = [
        _tr("New", 1140, 32, 60, 24),
        _tr("Search", 56, 32, 80, 24),
        _tr("Tasks", 40, 100, 90, 28),
    ]

    enriched, orphans = fuse_elements(
        [full_tb, btn_new, search_inp],
        regions,
        image_size=(1344, 756),
    )
    by_id = {e.id: e for e in enriched}
    assert "elem_3" not in by_id
    assert by_id["btn_new"].text == "New"
    assert by_id["inp_search"].text == "Search"
    assert [o.text for o in orphans] == ["Tasks"]

    blocks = orphans_to_text_blocks(orphans, taken_ids=list(by_id))
    assert len(blocks) == 1
    assert blocks[0].type == "text_block"
    assert blocks[0].text == "Tasks"


