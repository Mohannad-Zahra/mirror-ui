"""
Tests for ISSUE-034 (GitHub #35): fan-out / fan-in parallel code generation.

Everything here runs offline: `chat_for_role` is a fake that records who was called, in what
order, and how many calls were in flight at once — which is exactly what the acceptance criteria
are about (3 siblings, 3 concurrent calls, parent code as context, an App.jsx importing all).
"""

import asyncio
import json
import re

import pytest

from src.codegen.codegen_agent import build_codegen_prompt
from src.codegen.fanout import (DEFAULT_MAX_CONCURRENCY, FileAssemblyTool, component_name,
                               default_max_concurrency, depth_levels, generate_tree, import_path,
                               node_id, reachable_files, walk)


def run(coro):
    return asyncio.run(coro)


# --- fixtures ----------------------------------------------------------------

# Componentization (ISSUE-029) names components; these fixtures do it explicitly so a test can
# say "CardA was imported" instead of guessing the naming rule.
NAMES = {"root_page": "RootPage", "cards_section": "CardsSection",
         "card_a": "CardA", "card_b": "CardB", "card_c": "CardC"}


def card(cid, text="Card"):
    return {"id": cid, "type": "card", "component": NAMES.get(cid), "text": text,
            "child_text_nodes": [], "children": []}


def section(sid, kids):
    return {"id": sid, "type": "section", "component": NAMES.get(sid), "text": None,
            "child_text_nodes": [], "children": kids}


def page(kids):
    return {"id": "root_page", "type": "container", "component": NAMES["root_page"], "text": None,
            "child_text_nodes": [], "children": kids}


THREE_CARDS = page([section("cards_section", [card("card_a"), card("card_b"), card("card_c")])])


class Recorder:
    """Fake model: answers with a component whose name we can trace, and records the schedule."""

    def __init__(self, *, body=None, fail=(), delay=0.0, render=False):
        self.calls = []          # (role, node_id, messages)
        self.in_flight = 0
        self.peak = 0
        self.render = render
        self.body = body or (lambda name: f"export default function {name}(){{ return <div />; }}")
        self.fail = set(fail)
        self.delay = delay

    def __call__(self, role):
        async def chat(messages):
            prompt = messages[-1]["content"]
            uid = _node_from_prompt(prompt)
            self.calls.append((role, uid, messages))
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            try:
                if self.delay:
                    await asyncio.sleep(self.delay)
                if uid in self.fail:
                    raise RuntimeError(f"model exploded on {uid}")
                kids = re.findall(r"`(\w+)` for node", prompt) if self.render else []
                return self.body(_name_for(uid)) if not kids else _rendering(_name_for(uid), kids)
            finally:
                self.in_flight -= 1
        return chat


def _node_from_prompt(prompt):
    m = re.search(r"Write the component for the UIR node `([^`]+)`", prompt)
    if m:
        return m.group(1)
    m = re.search(r'^## UIR\n```json\n(.*?)\n```', prompt, re.S | re.M)
    return json.loads(m.group(1)).get("id") if m else "?"


def _name_for(uid):
    return NAMES.get(uid) or component_name({"id": uid, "type": "card"})


def _rendering(name, children):
    """Fake shell that actually renders its children, the way the prompt asks it to."""
    body = " ".join(f"<{c} />" for c in children) or "<div />"
    return f"export default function {name}(){{ return <div>{body}</div>; }}"


# --- tree helpers ------------------------------------------------------------

def test_walk_is_document_order_and_yields_parent_ids():
    pairs = list(walk(THREE_CARDS))
    assert [node_id(n) for _, n in pairs] == ["root_page", "cards_section", "card_a", "card_b", "card_c"]
    assert pairs[0][0] is None
    assert pairs[2][0] == "cards_section"


def test_depth_levels_put_siblings_in_one_wave():
    levels = depth_levels(THREE_CARDS)
    assert [[node_id(n) for _, _, n in wave] for wave in levels] == [
        ["root_page"], ["cards_section"], ["card_a", "card_b", "card_c"]]


def test_component_names_are_unique_per_page():
    taken = set()
    names = [component_name({"type": "card"}, taken) for _ in range(3)]
    assert names == ["Card", "Card2", "Card3"]
    assert component_name({"type": "card", "component": "ProductCard"}) == "ProductCard"
    assert component_name({"type": "nav bar"}) == "NavBar"


def test_nodes_without_ids_still_get_a_stable_key():
    a = {"type": "text_block", "text": "Hello"}
    assert node_id(a) == node_id(dict(a))
    assert node_id(a).startswith("text_block-")


# --- acceptance criteria -----------------------------------------------------

def test_three_sibling_cards_are_dispatched_concurrently():
    """AC 1: 3 sibling components dispatch 3 concurrent CodeGenAgent calls."""
    rec = Recorder(delay=0.02)
    run(generate_tree(THREE_CARDS, rec))

    siblings = [c for c in rec.calls if c[1] in ("card_a", "card_b", "card_c")]
    assert len(siblings) == 3
    assert rec.peak >= 3, f"expected 3 concurrent calls, peak was {rec.peak}"


def test_each_call_receives_the_parent_generated_jsx():
    """AC 2: every child gets the parent container's already-generated JSX as context."""
    rec = Recorder()
    run(generate_tree(THREE_CARDS, rec))

    section_prompt = next(c[2][-1]["content"] for c in rec.calls if c[1] == "cards_section")
    assert "## Parent component" in section_prompt
    assert "export default function RootPage" in section_prompt  # the root shell

    card_prompt = next(c[2][-1]["content"] for c in rec.calls if c[1] == "card_a")
    assert "## Parent component" in card_prompt
    assert "export default function CardsSection" in card_prompt


def test_shell_is_told_which_children_to_render():
    """The shell must reference the children by name or the fan-in cannot link the files."""
    rec = Recorder()
    run(generate_tree(THREE_CARDS, rec))

    shell = next(c[2][-1]["content"] for c in rec.calls if c[1] == "cards_section")
    assert "## Children (generated separately)" in shell
    assert "`CardA`" in shell and "`CardB`" in shell and "`CardC`" in shell
    assert "Do not re-implement a child" in shell


def test_generation_is_top_down():
    rec = Recorder()
    run(generate_tree(THREE_CARDS, rec))
    order = [c[1] for c in rec.calls]
    assert order.index("root_page") < order.index("cards_section") < order.index("card_a")


def test_final_app_imports_all_generated_components():
    """AC 3: the assembled App.jsx imports every generated component (directly or transitively)."""
    result = run(generate_tree(THREE_CARDS, Recorder(render=True)))

    app = result.files["App.jsx"]
    assert 'import CardsSection from "./src/components/CardsSection";' in app
    # Section renders the three cards, so App reaches them through it — no redundant imports.
    assert "CardA" not in app
    reachable = reachable_files("App.jsx", result.files)
    assert {f"src/components/{n}.jsx" for n in ("CardsSection", "CardA", "CardB", "CardC")} <= reachable
    assert not [w for w in result.warnings if "direct import" in w]


def test_every_generated_file_is_written_under_src_components():
    result = run(generate_tree(THREE_CARDS, Recorder(render=True)))
    assert sorted(result.files) == ["App.jsx"] + sorted(
        f"src/components/{n}.jsx" for n in ("CardA", "CardB", "CardC", "CardsSection"))
    for path, code in result.files.items():
        assert "export default function" in code, f"{path} has no component"


def test_node_code_is_stored_by_node_id():
    rec = Recorder()
    result = run(generate_tree(THREE_CARDS, rec))

    assert set(result.node_code) == {"root_page", "cards_section", "card_a", "card_b", "card_c"}
    assert result.component_names["card_b"] == "CardB"
    assert result.parent_of["card_b"] == "cards_section"

    state = result.state()
    assert set(state) == {"node_code", "component_names", "parent_of"}
    assert state["node_code"]["card_c"].startswith("export default function CardC")


def test_state_is_merged_into_an_existing_session():
    rec = Recorder()
    session = {"ui_tree": {"root": {}}}
    run(generate_tree(THREE_CARDS, rec, state=session))
    assert session["ui_tree"] == {"root": {}}
    assert "node_code" in session


# --- concurrency control -----------------------------------------------------

def test_concurrency_cap_is_respected():
    many = page([section("s", [card(f"c{i}") for i in range(6)])])
    rec = Recorder(delay=0.02)
    run(generate_tree(many, rec, max_concurrency=2))
    assert rec.peak <= 2, f"cap not honoured, peak was {rec.peak}"


def test_concurrency_env_parsing(monkeypatch):
    assert default_max_concurrency(env={}) == DEFAULT_MAX_CONCURRENCY
    assert default_max_concurrency(env={"MIRROR_UI_CODEGEN_CONCURRENCY": "5"}) == 5
    with pytest.raises(ValueError):
        default_max_concurrency(env={"MIRROR_UI_CODEGEN_CONCURRENCY": "many"})
    with pytest.raises(ValueError):
        default_max_concurrency(env={"MIRROR_UI_CODEGEN_CONCURRENCY": "0"})


def test_max_concurrency_below_one_is_rejected():
    with pytest.raises(ValueError):
        run(generate_tree(THREE_CARDS, Recorder(), max_concurrency=0))


# --- failure handling --------------------------------------------------------

def test_one_failing_sibling_does_not_sink_the_page():
    rec = Recorder(fail={"card_b"})
    result = run(generate_tree(THREE_CARDS, rec))

    assert "card_b" in result.failures and "model exploded" in result.failures["card_b"]
    assert "card_a" in result.node_code and "card_c" in result.node_code
    assert "export default" in result.root_file
    assert "CardB" not in result.root_file  # no import of code that does not exist


def test_strict_mode_raises_on_the_first_failure():
    rec = Recorder(fail={"card_b"})
    with pytest.raises(RuntimeError, match="model exploded"):
        run(generate_tree(THREE_CARDS, rec, strict=True))


def test_events_are_emitted_for_every_node():
    rec = Recorder()
    events = []
    run(generate_tree(THREE_CARDS, rec, on_event=lambda e, p: events.append((e, p))))
    kinds = {e for e, _ in events}
    assert kinds == {"node_start", "node_done", "wave_done"}
    assert sum(1 for e, _ in events if e == "node_done") == 5
    assert [p["level"] for e, p in events if e == "wave_done"] == [0, 1, 2]


# --- assembly ----------------------------------------------------------------

def test_assembly_adds_imports_after_the_last_import():
    parent = 'import React from "react";\n\nexport default function Section(){ return <div><CardA /></div>; }'
    out = FileAssemblyTool().run({"id": "s"}, parent, [card("a") | {"component_name": "CardA"}],
                                 {"a": "export default function CardA(){}"})
    lines = out["code"].splitlines()
    assert lines[0] == 'import React from "react";'
    assert lines[1] == 'import CardA from "./CardA";'
    assert out["imports"] == ['import CardA from "./CardA";']


def test_import_paths_are_relative_to_the_importing_file():
    """App.jsx is at the project root; a component imports its siblings next to it."""
    assert import_path("App.jsx", "CardA") == "./src/components/CardA"
    assert import_path("src/components/Section.jsx", "CardA") == "./CardA"


def test_nested_imports_use_component_relative_paths():
    """A component imports its siblings next to it; App.jsx reaches into src/components/."""
    result = run(generate_tree(THREE_CARDS, Recorder(render=True)))

    section = result.files["src/components/CardsSection.jsx"]
    assert 'import CardA from "./CardA";' in section
    assert 'import CardB from "./CardB";' in section
    assert 'import CardC from "./CardC";' in section
    assert "./src/components" not in section  # no absolute-ish path from inside the folder


def test_assembly_does_not_duplicate_an_existing_import():
    parent = 'import CardA from "../CardA";\nexport default function S(){ return <CardA />; }'
    out = FileAssemblyTool().run({"id": "s"}, parent, [card("a") | {"component_name": "CardA"}],
                                 {"a": "x"})
    assert out["imports"] == []
    assert out["code"].count("CardA") == 3  # the import, the JSX use, nothing new


def test_assembly_flags_children_the_shell_never_rendered():
    parent = "export default function S(){ return <div>empty</div>; }"
    out = FileAssemblyTool().run({"id": "s"}, parent, [card("a") | {"component_name": "CardA"}],
                                 {"a": "export default function CardA(){}"})
    assert out["unreferenced"] == ["CardA"]


def test_assembly_skips_children_that_failed():
    parent = "export default function S(){ return <div />; }"
    out = FileAssemblyTool().run({"id": "s"}, parent, [card("a") | {"component_name": "CardA"}], {})
    assert out["imports"] == []
    assert out["unreferenced"] == []


def test_assembly_appends_export_default_when_missing():
    out = FileAssemblyTool().run({"id": "s"}, "function S(){ return <div />; }", [], {})
    assert out["code"].rstrip().endswith("export default App;")
    assert any("export default" in w for w in out["warnings"])


def test_assembly_puts_imports_after_a_leading_comment():
    parent = "// generated by Mirror-UI\nfunction S(){ return <div />; }"
    out = FileAssemblyTool().run({"id": "s"}, parent, [card("a") | {"component_name": "CardA"}],
                                 {"a": "x"})
    assert out["code"].splitlines()[0] == "// generated by Mirror-UI"
    assert out["code"].splitlines()[1] == 'import CardA from "./CardA";'


def test_a_parent_that_failed_does_not_orphan_its_children():
    """If the section fails, its cards are generated but nothing links them: App.jsx must."""
    result = run(generate_tree(THREE_CARDS, Recorder(fail={"cards_section"})))

    assert "cards_section" in result.failures
    assert 'from "./src/components/CardsSection"' not in result.files["App.jsx"]
    reachable = reachable_files("App.jsx", result.files)
    assert reachable == set(result.files), "no generated file may be unreachable from App.jsx"
    assert any("could not reach" in w for w in result.warnings)
    for name in ("CardA", "CardB", "CardC"):
        assert f'import {name} from "./src/components/{name}";' in result.files["App.jsx"]


def test_unreferenced_children_are_reported_even_though_they_are_imported():
    """Imports are not the same as usage: the loop needs to know a section was dropped."""
    result = run(generate_tree(THREE_CARDS, Recorder(render=False)))
    assert any("never references" in w and "CardsSection" in w for w in result.warnings)
    assert any("never references" in w and "CardA" in w for w in result.warnings)
    assert reachable_files("App.jsx", result.files) == set(result.files)


# --- prompt integration ------------------------------------------------------

def test_children_section_is_absent_for_a_leaf():
    messages = build_codegen_prompt({"id": "x", "type": "button", "text": "Go"})
    assert "## Children" not in messages[-1]["content"]


def test_children_section_is_absent_when_names_are_unknown():
    messages = build_codegen_prompt({"id": "s", "type": "section", "children": [card("a")]},
                                    children=[card("a")])
    assert "## Children" not in messages[-1]["content"]


def test_component_entries_are_passed_through():
    rec = Recorder()
    entries = {"card_a": {"name": "ProductCard", "props": [{"name": "title"}]}}
    run(generate_tree(THREE_CARDS, rec, component_entries=entries))
    prompt = next(c[2][-1]["content"] for c in rec.calls if c[1] == "card_a")
    assert "Write the reusable component `ProductCard`" in prompt


def test_rag_examples_are_requested_per_node():
    rec = Recorder()
    seen = []
    run(generate_tree(THREE_CARDS, rec, rag_examples=lambda n: seen.append(n["id"]) or []))
    assert set(seen) == {"root_page", "cards_section", "card_a", "card_b", "card_c"}
