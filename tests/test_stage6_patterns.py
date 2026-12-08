"""Unit tests for Stage 6 pattern detection (ISSUE-020)."""

import json
from pathlib import Path

from src.codegen.componentization import verify_repeated_patterns
from src.common.structural_signature import compute_signature
from src.common.types import BoundingBox, StyleHints, UIRNode
from src.vision.stage6_patterns import detect_patterns, subtree_signatures

VECTORS_PATH = Path(__file__).parent / "fixtures" / "structural_signature_vectors.json"


def _node(nid: str, ntype: str, text=None, children=None, bg=None) -> UIRNode:
    return UIRNode(
        id=nid,
        type=ntype,
        bounds=BoundingBox(0, 0, 100, 50),
        style_hints=StyleHints(background=bg),
        text=text,
        children=children or [],
    )


def _card(idx: int, btn_text: str) -> UIRNode:
    return _node(
        f"card_{idx}",
        "container",
        children=[
            _node(f"img_{idx}", "image"),
            _node(f"title_{idx}", "text_block", text="Item"),
            _node(f"desc_{idx}", "text_block", text="Details"),
            _node(f"btn_{idx}", "button", text=btn_text),
        ],
    )


def test_three_sibling_cards_are_flagged_with_variable_props():
    cards = [_card(1, "Buy"), _card(2, "Rent"), _card(3, "View")]
    other = _node("footer", "footer", text="End")
    root = _node("root", "container", children=[*cards, other])

    detect_patterns(root)

    for c in cards:
        rp = c.repeated_pattern
        assert rp is not None
        assert rp.is_repeated is True
        assert rp.instance_count == 3
        assert rp.suggested_component_name == "Card"
        assert rp.variable_props == ["children[3].text"]

    assert other.repeated_pattern is None
    assert root.repeated_pattern is None


def _build_from_compact(tree, counter) -> UIRNode:
    counter[0] += 1
    nid = f"n_{counter[0]}"
    return _node(nid, tree[0], children=[_build_from_compact(c, counter) for c in tree[1:]])


def test_subtree_signatures_match_compute_signature_and_vectors():
    data = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    for vec in data["vectors"]:
        uir = _build_from_compact(vec["tree"], [0])
        sigs = subtree_signatures(uir)
        assert sigs[uir.id] == vec["expected"]
        assert sigs[uir.id] == compute_signature(uir.to_dict())

    login_doc = json.loads(Path(data["login_form"]["source"]).read_text(encoding="utf-8"))
    login_root = UIRNode.from_dict(login_doc["root"])
    sigs = subtree_signatures(login_root)
    assert sigs[login_root.id] == data["login_form"]["root_expected"]
    for nid, expected in data["login_form"]["node_expected"].items():
        assert sigs[nid] == expected


def test_subtree_hash_tool_agrees_with_zero_discrepancies():
    cards = [_card(1, "A"), _card(2, "B")]
    root = _node("root", "container", children=cards)
    detect_patterns(root)

    doc = {
        "schema_version": "1.0.0",
        "modality": "screenshot",
        "image_dimensions": {"width": 800, "height": 600},
        "root": root.to_dict(),
    }
    report = verify_repeated_patterns(doc)
    assert report["discrepancies"] == []
    assert len(report["groups"]) == 1


def test_single_card_child_is_not_flagged_repeated():
    only_card = _card(1, "Buy")
    root = _node("root", "container", children=[only_card])
    detect_patterns(root)
    assert only_card.repeated_pattern is None


def test_nested_repeated_sections_containing_repeated_cards():
    sec1 = _node("sec1", "section", children=[_card(1, "A"), _card(2, "B")])
    sec2 = _node("sec2", "section", children=[_card(3, "C"), _card(4, "D")])
    root = _node("root", "container", children=[sec1, sec2])

    detect_patterns(root)

    assert sec1.repeated_pattern is not None
    assert sec1.repeated_pattern.instance_count == 2
    assert sec1.repeated_pattern.suggested_component_name == "Section"
    for c in (*sec1.children, *sec2.children):
        assert c.repeated_pattern is not None
        assert c.repeated_pattern.instance_count == 2
        assert c.repeated_pattern.suggested_component_name == "Card"
