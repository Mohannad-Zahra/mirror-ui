"""
Tests for ISSUE-054 (new): `data-uir-id` — the map from a UIR node to the box it landed in.

The correction loop cannot say "the header is 40px too tall" from an image diff, so every element
generated from a UIR node carries that node's id. The model is asked to write it; this module
measures whether it did, and tags a file's root element when it can do so safely.

Nothing here needs a model: the tagging is plain string work on the fan-out's own output.
"""

import asyncio
import re

import pytest

from src.codegen.codegen_agent import SYSTEM_PROMPT
from src.codegen.fanout import generate_tree
from src.codegen.uir_tagging import (DYNAMIC_TAG, TAG, TagCoverage, add_root_tag, log_missing_ids,
                                     tag_coverage, tag_root_elements, tagged_ids, uir_ids)


def run(coro):
    return asyncio.run(coro)


TREE = {
    "id": "page", "type": "container", "children": [
        {"id": "header", "type": "header", "children": [
            {"id": "logo", "type": "icon"},
            {"id": "brand", "type": "text_block", "text": "MirrorUI"},
        ]},
        # componentization (ISSUE-029) turns a repeated group into one of these: the `id` is
        # synthetic, the instances' `node_id`s are the real UIR nodes.
        {"id": "cart.ProductCard", "type": "component_list", "component": "ProductCard",
         "items": [{"node_id": "card_1", "props": {}}, {"node_id": "card_2", "props": {}}]},
    ],
}


# --- which ids count ---------------------------------------------------------

def test_every_real_uir_node_is_counted_in_document_order():
    assert uir_ids(TREE) == ["page", "header", "logo", "brand", "card_1", "card_2"]


def test_the_synthetic_component_list_node_is_not_a_uir_node():
    ids = uir_ids(TREE)
    assert "cart.ProductCard" not in ids
    # ...but the instances it renders are, because each one is a node of its own.
    assert {"card_1", "card_2"} <= set(ids)


def test_ids_are_deduplicated():
    tree = {"id": "a", "type": "container", "items": [{"node_id": "a"}],
            "children": [{"id": "a", "type": "text_block"}]}
    assert uir_ids(tree) == ["a"]


# --- reading the generated code ----------------------------------------------

def test_only_written_tags_count():
    files = {
        "src/App.jsx": '<div data-uir-id="page">x</div>',
        "src/components/Header.jsx": "<header data-uir-id='header'>y</header>",
        "src/components/Logo.jsx": "<div>no tag</div>",
    }
    assert tagged_ids(files) == {"page", "header"}


def test_a_component_template_tagging_its_prop_is_not_a_literal_id():
    source = "export default function ProductCard({ uirId }) {\n  return <div data-uir-id={uirId} />;\n}"
    assert DYNAMIC_TAG.search(source)
    assert tagged_ids({"ProductCard.jsx": source}) == set()


def test_coverage_counts_what_is_missing_and_what_percent():
    files = {"App.jsx": '<div data-uir-id="page"><span data-uir-id="header" /></div>'}
    coverage = tag_coverage(TREE, files)
    assert coverage.total == 6
    assert coverage.tagged == ("page", "header")
    assert coverage.missing == ("logo", "brand", "card_1", "card_2")
    assert coverage.percent == pytest.approx(33.33, abs=0.01)


def test_an_instance_rendered_with_the_uirid_prop_counts_as_tagged():
    """The list component tags each instance dynamically; the ids live as data, not as attributes."""
    tree = {"id": "cart", "type": "component_list", "items": [{"node_id": "card_1"},
                                                              {"node_id": "card_2"}]}
    files = {"src/App.jsx": (
        "export default function Cart({ items }) {\n"
        "  return <div data-uir-id={uirId}>{items.map(i => \n"
        "    <ProductCard key={i.node_id} uirId={i.node_id} />)}\n"
        "  </div>;\n"
        "}\n")}
    coverage = tag_coverage(tree, dict(files, **{
        "src/data.js": 'export const items = [{ node_id: "card_1" }, { node_id: "card_2" }];'}))
    assert coverage.tagged == ("card_1", "card_2")
    assert coverage.percent == 100.0


def test_coverage_of_nothing_is_not_a_division_by_zero():
    assert tag_coverage({"id": None, "type": "container"}, {}).percent == 100.0


# --- tagging a root element --------------------------------------------------

def test_a_plain_root_element_gets_the_tag():
    out = add_root_tag("export default function App() { return <div>hi</div>; }", "page")
    assert '<div data-uir-id="page">hi</div>' in out


def test_the_tag_goes_before_the_other_attributes():
    source = 'export default function Header() {\n  return <header className="p-4">x</header>;\n}'
    out = add_root_tag(source, "header")
    assert out.startswith('export default function Header() {\n  return <header data-uir-id="header" className="p-4">')


def test_a_multi_line_opening_tag_is_tagged_on_its_first_line():
    source = 'export default function Hero() {\n  return (\n  <section\n    className="grid"\n  >x</section>\n  );\n}'
    out = add_root_tag(source, "hero")
    assert '<section data-uir-id="hero"\n' in out
    assert out.count(TAG) == 1


def test_an_element_inside_a_comment_is_not_mistaken_for_the_root():
    """A comment can contain `<div>`; inserting there produces a file that fails the syntax gate."""
    source = "// the wrapper used to be <div>\nexport default function App() { return <main>x</main>; }"
    out = add_root_tag(source, "page")
    assert out == ('// the wrapper used to be <div>\n'
                   'export default function App() { return <main data-uir-id="page">x</main>; }')


def test_a_string_containing_a_tag_is_not_mistaken_for_the_root():
    source = 'const hint = "<div>";\nexport default function App() { return <p>{hint}</p>; }'
    assert '<p data-uir-id="page">' in add_root_tag(source, "page")


def test_a_less_than_in_javascript_is_not_mistaken_for_a_tag():
    """`for (let i = 0; i<items.length; i++)` looks exactly like `<items`. A tag inserted there
    turns a working component into a syntax error — the failure this whole module exists to avoid."""
    source = ('export default function Header({ items }) {\n'
              '  for (let i = 0; i<items.length; i++) {}\n'
              '  return <header className="x">h</header>;\n}')
    out = add_root_tag(source, "header")
    assert out is not None
    assert out.count(TAG) == 1
    assert '<header data-uir-id="header" className="x">' in out
    assert "i<items.length" in out, "the loop must be untouched"


def test_a_map_inside_the_return_is_not_the_root():
    """`return links.map(l => <a/>)` returns an expression, not an element. Falling through to the
    arrow search would tag the first item, and every link would then claim to be the whole nav."""
    source = ('export default function Nav({ links }) {\n'
              '  return links.map(l => <a href={l}>{l}</a>);\n}')
    assert add_root_tag(source, "nav") is None


def test_an_early_return_does_not_hand_the_file_to_the_arrow_search():
    source = ('export default function Nav({ links }) {\n'
              '  if (!links) return null;\n'
              '  return links.map(l => <a href={l}>{l}</a>);\n}')
    assert add_root_tag(source, "nav") is None


def test_an_arrow_body_still_works_when_it_is_a_block():
    out = add_root_tag("export default () => { return <div>y</div>; }", "page")
    assert '<div data-uir-id="page">' in out


def test_a_helper_component_above_the_default_export_is_not_the_root():
    """A helper's `return` is not this file's root; tagging it would measure an icon as a header."""
    source = ('function Icon() { return <svg viewBox="0 0 8 8" />; }\n'
              'export default function Header() { return <header>x</header>; }')
    out = add_root_tag(source, "header")
    assert '<header data-uir-id="header">' in out
    assert '<svg viewBox="0 0 8 8" />' in out, "the helper must stay exactly as it was"
    assert out.count(TAG) == 1


def test_an_early_return_does_not_stop_the_search():
    source = ('export default function App({ user }) {\n'
              '  if (!user) return null;\n'
              '  return <div>hello</div>;\n}')
    out = add_root_tag(source, "page")
    assert '<div data-uir-id="page">' in out
    assert "return null;" in out


def test_an_arrow_body_is_the_root():
    assert add_root_tag("export default () => <section>z</section>;", "hero").startswith(
        'export default () => <section data-uir-id="hero">')


def test_a_file_without_a_default_export_is_refused():
    assert add_root_tag("export function App() { return <div/>; }", "page") is None


@pytest.mark.parametrize("source", [
    "export default function A() { return <>a<div/></>; }",      # a fragment has no element to tag
    "export default function A() { return <Card />; }",          # a component: the attr becomes a prop
    'export default function A() { return <div data-uir-id="x" />; }',   # already tagged
    "export default function A({uirId}) { return <div data-uir-id={uirId} />; }",
    "",                                                          # nothing to tag
])
def test_it_refuses_rather_than_corrupting_the_file(source):
    assert add_root_tag(source, "page") is None


# --- the pass over a whole page ---------------------------------------------

def test_the_root_tag_is_added_where_the_model_forgot_it():
    files = {
        "src/App.jsx": "export default function App() {\n  return <div><Header /></div>;\n}",
        "src/components/Header.jsx": '<header data-uir-id="header">x</header>',
        "src/components/Card.jsx": "return <Card />;",
    }
    tagged, report = tag_root_elements(files, {
        "src/App.jsx": "page",
        "src/components/Header.jsx": "header",
        "src/components/Card.jsx": "card_1",
    })
    assert tagged["src/App.jsx"].startswith("export default function App() {\n  return <div data-uir-id=\"page\">")
    assert tagged["src/components/Header.jsx"] == files["src/components/Header.jsx"]   # untouched
    assert tagged["src/components/Card.jsx"] == files["src/components/Card.jsx"]       # refused
    assert report.applied == {"src/App.jsx": "page"}
    assert "already tagged by the model" in report.skipped["src/components/Header.jsx"]
    assert "not a plain DOM element" in report.skipped["src/components/Card.jsx"]


def test_the_input_files_are_not_mutated():
    files = {"src/App.jsx": "return <div />;"}
    original = dict(files)
    tag_root_elements(files, {"src/App.jsx": "page"})
    assert files == original


def test_a_file_with_no_recorded_node_is_left_alone():
    _, report = tag_root_elements({"src/components/Orphan.jsx": "return <div />;"}, {})
    assert "no UIR node" in report.skipped["src/components/Orphan.jsx"]


def test_the_summary_line_is_readable():
    files = {"src/App.jsx": '<div data-uir-id="page" />'}
    _, report = tag_root_elements(files, {"src/App.jsx": "page"})
    report.coverage = tag_coverage(TREE, files)
    summary = report.summary()
    assert "1/6 UIR nodes tagged" in summary and "%" in summary


def test_missing_ids_are_logged_not_swallowed(caplog):
    """A metric that silently reports nothing is how a correction loop loses its aim."""
    with caplog.at_level("WARNING"):
        log_missing_ids(TagCoverage(total=3, tagged=("a",), missing=("b", "c")))
    assert "2 of 3 UIR nodes are not tagged" in caplog.text
    assert "b, c" in caplog.text


# --- the prompt that asks for it ---------------------------------------------

def test_the_prompt_asks_for_the_tag_and_forbids_inventing_ids():
    assert "data-uir-id" in SYSTEM_PROMPT
    assert "Never invent an id" in SYSTEM_PROMPT


def test_the_prompt_explains_the_instance_prop():
    assert "uirId={item.node_id}" in SYSTEM_PROMPT
    assert "`uirId`" in SYSTEM_PROMPT


# --- end to end through the fan-out -----------------------------------------

class UntaggedModel:
    """A model that ignores the tagging rule — the case the coverage number exists for."""

    def __init__(self):
        self.calls = []

    def __call__(self, role):
        async def chat(messages):
            prompt = messages[-1]["content"]
            self.calls.append(prompt)
            uid = self._uid(prompt)
            name = self._name(uid)
            kids = re.findall(r"`(\w+)` for node", prompt)
            body = " ".join(f"<{k} />" for k in kids) or "<div />"
            return f"export default function {name}() {{ return <section>{body}</section>; }}"
        return chat

    @staticmethod
    def _uid(prompt):
        m = re.search(r"UIR node `([^`]+)`", prompt)
        return m.group(1) if m else "?"

    @staticmethod
    def _name(uid):
        return "".join(p.capitalize() for p in re.split(r"[_\-.]", uid) if p)


def test_the_fanout_tags_the_files_itself_and_reports_coverage():
    tree = {"id": "page", "type": "container", "component": "App", "children": [
        {"id": "header", "type": "header", "component": "Header", "children": [
            {"id": "brand", "type": "text_block", "text": "MirrorUI"}]},
    ]}
    result = run(generate_tree(tree, UntaggedModel()))
    assert set(result.files) >= {"src/App.jsx", "src/components/Header.jsx"}
    for path, source in result.files.items():
        assert TAG in source, f"{path} has no {TAG}"
    line = [w for w in result.warnings if w.startswith("data-uir-id:")]
    assert line, result.warnings
    assert "UIR nodes tagged" in line[0]
