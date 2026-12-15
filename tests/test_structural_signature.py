"""
Tests for src.common.structural_signature (ISSUE-002).

The worked examples here are mirrored verbatim in
docs/architecture/structural_signature_spec.md section 6.
"""

import json
from pathlib import Path

import pytest

from src.common.structural_signature import compute_signature


def n(type_, *children, **extra):
    node = {"id": "x", "type": type_, "children": list(children)}
    node.update(extra)
    return node


FIXTURES = Path(__file__).parent / "fixtures" / "structural_signature_vectors.json"
VECTORS = json.loads(FIXTURES.read_text(encoding="utf-8"))
LOGIN_TREE = json.loads(
    (Path(__file__).parent.parent / VECTORS["login_form"]["source"]).read_text(encoding="utf-8")
)["root"]


def build(spec):
    """Build a node from compact fixture form: [type, child, child, ...]."""
    return n(spec[0], *[build(c) for c in spec[1:]])


def find(node, node_id):
    if node["id"] == node_id:
        return node
    for child in node["children"]:
        hit = find(child, node_id)
        if hit:
            return hit
    return None


@pytest.mark.parametrize("vec", VECTORS["vectors"], ids=[v["name"] for v in VECTORS["vectors"]])
def test_shared_vectors(vec):
    assert compute_signature(build(vec["tree"])) == vec["expected"]


def test_login_form_root():
    assert compute_signature(LOGIN_TREE) == VECTORS["login_form"]["root_expected"]


@pytest.mark.parametrize("node_id,expected", VECTORS["login_form"]["node_expected"].items())
def test_login_form_nodes(node_id, expected):
    assert compute_signature(find(LOGIN_TREE, node_id)) == expected


def test_login_oauth_buttons_group():
    grid = find(LOGIN_TREE, "oauth_grid")
    sigs = [compute_signature(c) for c in grid["children"]]
    assert sigs == ["button(icon)", "button(icon)"]

def test_leaf_is_bare_type():
    assert compute_signature(n("button")) == "button"


def test_missing_children_key_is_leaf():
    assert compute_signature({"type": "image"}) == "image"


def test_null_children_is_leaf():
    assert compute_signature({"type": "image", "children": None}) == "image"


def test_empty_container_has_no_parentheses():
    assert compute_signature(n("container")) == "container"


def test_single_child():
    assert compute_signature(n("container", n("text_block"))) == "container(text_block)"


def test_nested_dfs_and_order_sensitivity():
    tree = n("section", n("container", n("image"), n("text_block")), n("button"))
    assert compute_signature(tree) == "section(container(image,text_block),button)"
    swapped = n("section", n("button"), n("container", n("image"), n("text_block")))
    assert compute_signature(swapped) == "section(button,container(image,text_block))"


def test_non_structural_fields_ignored():
    a = n("container", n("text_block", text="Hello"), id="a", parent_id="p1",
          bounds={"x": 0, "y": 0, "w": 1, "h": 1}, style_hints={"background": "red"})
    b = n("container", n("text_block", text="World"), id="b", parent_id="p2",
          child_text_nodes=[{"text": "orphan"}], repeated_pattern={"is_repeated": True})
    assert compute_signature(a) == compute_signature(b) == "container(text_block)"


def test_child_text_nodes_are_not_children():
    node = n("card", child_text_nodes=[{"text": "a"}, {"text": "b"}])
    assert compute_signature(node) == "card"


def test_orphaned_text_node_as_root():
    assert compute_signature(n("text_block", parent_id=None)) == "text_block"


def test_deep_tree_does_not_recurse():
    node = n("text_block")
    for _ in range(5000):
        node = n("container", node)
    sig = compute_signature(node)
    assert sig.startswith("container(container(") and sig.endswith("text_block" + ")" * 5000)


@pytest.mark.parametrize("bad", [None, "container", 5, [], ])
def test_non_dict_node_raises(bad):
    with pytest.raises(ValueError):
        compute_signature(bad)


@pytest.mark.parametrize("bad_type", [None, "", 3])
def test_invalid_type_raises(bad_type):
    with pytest.raises(ValueError):
        compute_signature({"type": bad_type})
    with pytest.raises(ValueError):
        compute_signature(n("container", {"type": bad_type}))


def test_invalid_children_raises():
    with pytest.raises(ValueError):
        compute_signature({"type": "container", "children": "nope"})
