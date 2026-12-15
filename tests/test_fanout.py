"""
Tests for ISSUE-034 (GitHub #35): fan-out / fan-in parallel code generation.

Everything here runs offline: `chat_for_role` is a fake that records who was called, in what
order, and how many calls were in flight at once — which is exactly what the acceptance criteria
are about (3 siblings, 3 concurrent calls, parent code as context, an App.jsx importing all).

The follow-up review is pinned too: the call budget (leaves are inlined, not generated), a prompt
that does not contradict itself, a correct `export default`, multi-line imports, the Vite file
layout, and no mutation of the caller's UIR.
"""

import asyncio
import json
import re
import threading

import pytest

from src.codegen.codegen_agent import build_codegen_prompt
from src.codegen.fanout import (APP_FILE, COMPONENTS_DIR, DEFAULT_MAX_CONCURRENCY, FileAssemblyTool,
                                component_name, default_max_concurrency, generate_tree, import_path,
                                node_id, path_for, plan_components, prompt_node, reachable_files,
                                walk)


def run(coro):
    return asyncio.run(coro)


# --- fixtures ----------------------------------------------------------------

# Componentization (ISSUE-029) names components; these fixtures do it explicitly so a test can
# say "CardA was imported" instead of guessing the naming rule.
NAMES = {"root_page": "App", "cards_section": "CardsSection",
         "card_a": "CardA", "card_b": "CardB", "card_c": "CardC"}


def card(cid, text="Card"):
    """A card is structural: it contains a label. Leaves are what the parent writes inline."""
    return {"id": cid, "type": "card", "component": NAMES.get(cid), "text": text,
            "child_text_nodes": [], "children": [
                {"id": f"{cid}_label", "type": "text_block", "text": text}]}


def section(sid, kids):
    return {"id": sid, "type": "section", "component": NAMES.get(sid), "text": None,
            "child_text_nodes": [], "children": kids}


def page(kids):
    return {"id": "root_page", "type": "container", "component": NAMES["root_page"], "text": None,
            "child_text_nodes": [], "children": kids}


THREE_CARDS = page([section("cards_section", [card("card_a"), card("card_b"), card("card_c")])])

# A login-form shaped page: a handful of containers, many leaves (inputs, labels, icons).
LOGIN_PAGE = page([
    section("header", [
        {"id": "logo", "type": "icon", "children": []},
        {"id": "brand", "type": "text_block", "text": "MirrorUI", "children": []},
    ]),
    section("auth", [card("login_card", "Sign in")]),
])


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
                name = _prompt_component_name(prompt) or _name_for(uid)
                return self.body(name) if not kids else _rendering(name, kids)
            finally:
                self.in_flight -= 1
        return chat


def _node_from_prompt(prompt):
    m = re.search(r"Write the component (?:`[^`]+` )?for the UIR node `([^`]+)`", prompt)
    if m:
        return m.group(1)
    m = re.search(r'^## UIR\n```json\n(.*?)\n```', prompt, re.S | re.M)
    return json.loads(m.group(1)).get("id") if m else "?"


def _prompt_component_name(prompt):
    """The name the prompt asks for, if it names one."""
    m = re.search(r"Write the (?:reusable )?component `([^`]+)`", prompt)
    return m.group(1) if m else None


def _name_for(uid):
    return NAMES.get(uid) or component_name({"id": uid, "type": "card"})


def _rendering(name, children):
    """Fake shell that actually renders its children, the way the prompt asks it to."""
    body = " ".join(f"<{c} />" for c in children) or "<div />"
    return f"export default function {name}(){{ return <div>{body}</div>; }}"


# --- tree helpers ------------------------------------------------------------

def test_walk_is_document_order_and_yields_parent_ids():
    pairs = list(walk(THREE_CARDS))
    assert [node_id(n) for _, n in pairs][:5] == [
        "root_page", "cards_section", "card_a", "card_a_label", "card_b"]
    assert pairs[0][0] is None
    assert pairs[2][0] == "cards_section"


def test_plan_puts_siblings_in_one_wave():
    _, waves = plan_components(THREE_CARDS)
    assert waves == [["root_page"], ["cards_section"], ["card_a", "card_b", "card_c"]]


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


# --- call budget (review #1) -------------------------------------------------

def test_leaves_are_inlined_not_generated():
    """One call per icon/divider/label is 8 wasted minutes on a login page."""
    rec = Recorder()
    result = run(generate_tree(LOGIN_PAGE, rec))

    generated = {c[1] for c in rec.calls}
    assert "logo" not in generated and "brand" not in generated  # leaves, written inline
    assert generated == {"root_page", "header", "auth", "login_card"}
    assert "components/Logo.jsx" not in " ".join(result.files)
    assert "Logo3" not in " ".join(result.component_names.values())


def test_split_leaves_is_available_when_a_page_needs_it():
    rec = Recorder()
    run(generate_tree(LOGIN_PAGE, rec, split_leaves=True))
    assert {"logo", "brand"} <= {c[1] for c in rec.calls}


def test_max_depth_stops_splitting_below_a_level():
    rec = Recorder()
    run(generate_tree(THREE_CARDS, rec, max_depth=1))
    assert {c[1] for c in rec.calls} == {"root_page", "cards_section"}


def test_componentized_leaf_still_gets_its_own_component():
    """A repeated pattern named by ISSUE-029 must stay a component even though it is a leaf."""
    rec = Recorder()
    entries = {"logo": {"name": "BrandMark", "props": []}}
    run(generate_tree(LOGIN_PAGE, rec, component_entries=entries))
    assert "logo" in {c[1] for c in rec.calls}


# --- prompt must not contradict itself (review #2) ---------------------------

def test_split_children_are_pruned_from_the_prompt_uir():
    """The shell is told not to implement its children — so it must not be shown their markup."""
    planned, _ = plan_components(LOGIN_PAGE)

    root_prompt = prompt_node(LOGIN_PAGE, planned)
    auth_ref = root_prompt["children"][1]
    assert auth_ref["id"] == "auth"
    assert "children" not in auth_ref, "a split child must appear as a reference, not a subtree"


def test_inline_leaves_stay_visible_in_the_prompt():
    """Leaves are written by the parent, so the parent must see them in full."""
    planned, _ = plan_components(LOGIN_PAGE)
    header_prompt = prompt_node(planned["header"].node, planned)

    assert [c["id"] for c in header_prompt["children"]] == ["logo", "brand"]
    assert header_prompt["children"][1]["text"] == "MirrorUI"


def test_prompt_shows_no_grandchildren_of_split_children():
    """No markup for anything the model is not writing itself: that is what caused duplicates."""
    planned, _ = plan_components(LOGIN_PAGE)
    text = json.dumps(prompt_node(LOGIN_PAGE, planned))
    assert "auth" in text                # referenced by id
    assert '"children"' in text          # the root's own list
    assert "Sign in" not in text         # the card's content belongs to the card's call
    assert "logo" not in text            # and the header's leaves belong to the header's call


def test_prompt_lists_only_the_split_children():
    messages = build_codegen_prompt({"id": "s", "type": "section"},
                                    children=[{"id": "a", "component_name": "CardA"}])
    assert "`CardA` for node `a`" in messages[-1]["content"]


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
    assert "export default function App" in section_prompt  # the root shell

    card_prompt = next(c[2][-1]["content"] for c in rec.calls if c[1] == "card_a")
    assert "## Parent component" in card_prompt
    assert "export default function CardsSection" in card_prompt


def test_shell_is_told_which_children_to_render():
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

    app = result.files[APP_FILE]
    assert 'import CardsSection from "./components/CardsSection";' in app
    # Section renders the three cards, so App reaches them through it — no redundant imports.
    assert "CardA" not in app
    reachable = reachable_files(APP_FILE, result.files)
    assert {f"src/components/{n}.jsx" for n in ("CardsSection", "CardA", "CardB", "CardC")} <= reachable
    assert not [w for w in result.warnings if "direct import" in w]


def test_export_default_names_the_file_own_component():
    """A wrong default export crashes the page at render (review #3)."""
    out = FileAssemblyTool().run({"id": "s", "component_name": "CardsSection"},
                                 "function CardsSection(){ return <div />; }", [], {})
    assert out["code"].rstrip().endswith("export default CardsSection;")
    assert "App;" not in out["code"]


def test_a_component_with_no_children_still_gets_a_default_export():
    """Half-fix regression: a node with no split children never reaches the assembler, so it used
    to ship without any default export at all and the import resolved to undefined."""
    entries = {"logo": {"name": "BrandMark", "props": []}}
    result = run(generate_tree(LOGIN_PAGE, Recorder(body=lambda n: "function X(){ return <div />; }"),
                               component_entries=entries))

    for path, code in result.files.items():
        assert "export default" in code, f"{path} ships without a default export"
    # The model named its function X, so the export points at X — not at BrandMark, which the
    # file never declares.
    mark = result.files["src/components/BrandMark.jsx"]
    assert "export default X;" in mark


def test_bogus_bare_default_export_is_repointed():
    """`export default App;` inside Section.jsx is a ReferenceError at render time."""
    body = lambda n: f"function {n}(){{ return <div />; }}\n\nexport default App;"
    result = run(generate_tree(THREE_CARDS, Recorder(body=body)))

    assert "export default CardsSection;" in result.files["src/components/CardsSection.jsx"]
    assert "export default App;" in result.files["src/App.jsx"]  # the root really is App
    assert any("repointed" in w for w in result.warnings)


def test_a_renamed_arrow_component_is_exported_under_its_own_name():
    """`const SiteHeader = () => ...` with no export: `export default Header;` would not exist."""
    from src.codegen.fanout import ensure_default_export

    code, warning = ensure_default_export("const SiteHeader = () => <div />;", "Header")
    assert code.strip().endswith("export default SiteHeader;")
    assert warning and "SiteHeader" in warning


def test_a_renamed_function_component_is_exported_under_its_own_name():
    from src.codegen.fanout import ensure_default_export

    code, _ = ensure_default_export("function TopNav() { return <div />; }", "Header")
    assert code.strip().endswith("export default TopNav;")


def test_named_exports_are_valid_export_targets():
    """`export const TopNav = ...` / `export function TopNav() {}` are declarations, not defaults."""
    from src.codegen.fanout import ensure_default_export, export_target

    for code in ("export const TopNav = () => <div />;",
                 "export function TopNav() { return <div />; }"):
        fixed, warning = ensure_default_export(code, "Header")
        assert fixed.strip().endswith("export default TopNav;"), code
        assert warning and "TopNav" in warning
        assert export_target(code, "Header") == "TopNav"


def test_a_file_declaring_the_requested_name_keeps_it_even_with_export():
    from src.codegen.fanout import ensure_default_export

    fixed, _ = ensure_default_export("export function Header(){ return <div />; }", "Header")
    assert fixed.strip().endswith("export default Header;")


def test_export_default_function_is_not_rewritten_into_a_second_default():
    from src.codegen.fanout import ensure_default_export

    code = "export default function Whatever(){ return <div />; }"
    fixed, warning = ensure_default_export(code, "Header")
    assert fixed == code and warning is None
    assert fixed.count("export default") == 1


def test_a_bogus_export_is_repointed_at_a_declared_component():
    from src.codegen.fanout import ensure_default_export

    code, warning = ensure_default_export(
        "function TopNav(){ return <div />; }\n\nexport default App;", "Header")
    assert "export default TopNav;" in code
    assert "App" not in code
    assert warning and "TopNav" in warning


def test_export_target_falls_back_sensibly():
    from src.codegen.fanout import export_target

    assert export_target("const Hero = () => null;", "Header") == "Hero"
    assert export_target("function header(){ return 1; }", "Header") == "header"
    assert export_target("// only a comment", "Header") == "Header"
    assert export_target("function Header(){}", "Header") == "Header"


def test_the_prompt_names_the_component_to_write():
    """Telling the model the name makes the rename-then-forget-the-export case rare."""
    rec = Recorder()
    run(generate_tree(THREE_CARDS, rec))
    prompt = next(c[2][-1]["content"] for c in rec.calls if c[1] == "cards_section")
    assert "Write the component `CardsSection` for the UIR node `cards_section`" in prompt
    assert "export default CardsSection" in prompt


def test_every_file_exports_a_name_it_actually_declares():
    """End to end: whatever the model calls its component, the export must resolve."""
    body = lambda n: f"function Model{n}(){{ return <div />; }}"   # renamed, no export
    result = run(generate_tree(THREE_CARDS, Recorder(body=body)))

    for path, code in result.files.items():
        imported = re.search(r"export default ([A-Za-z_$][\w$]*);", code)
        assert imported, f"{path} has no default export"
        assert re.search(rf"function {re.escape(imported.group(1))}\b", code), \
            f"{path} exports {imported.group(1)} but never declares it"


def test_a_declared_default_export_is_left_alone():
    """`export default function Whatever() {}` is valid: the import name does not matter."""
    from src.codegen.fanout import ensure_default_export

    code = "function Helper(){ return <div />; }\n\nexport default Helper;\n"
    fixed, warning = ensure_default_export(code, "CardsSection")
    assert fixed == code and warning is None

    decl = "export default function Whatever(){ return <div />; }"
    fixed, warning = ensure_default_export(decl, "CardsSection")
    assert fixed == decl and warning is None


def test_the_root_shell_is_called_app():
    """`src/App.jsx` must contain `App`, not `Container`: the file name and the component agree."""
    from src.codegen.fanout import ROOT_COMPONENT_NAME

    result = run(generate_tree(THREE_CARDS, Recorder(render=True)))
    assert ROOT_COMPONENT_NAME == "App"
    assert result.component_names["root_page"] == "App"
    assert "export default function App" in result.files["src/App.jsx"]
    assert "function Container" not in result.files["src/App.jsx"]


def test_a_componentized_root_keeps_its_own_name():
    """If ISSUE-029 named the root, that name wins — only the default is `App`."""
    entries = {"root_page": {"name": "LandingPage", "props": []}}
    result = run(generate_tree(THREE_CARDS, Recorder(render=True), component_entries=entries))
    assert result.component_names["root_page"] == "LandingPage"
    assert "function LandingPage" in result.files["src/App.jsx"]


def test_generated_files_all_export_themselves():
    result = run(generate_tree(THREE_CARDS, Recorder(render=True)))
    for path, code in result.files.items():
        assert "export default" in code, f"{path} has no default export"


def test_node_code_is_stored_by_node_id():
    result = run(generate_tree(THREE_CARDS, Recorder()))

    assert set(result.node_code) == {"root_page", "cards_section", "card_a", "card_b", "card_c"}
    assert result.component_names["card_b"] == "CardB"
    assert result.parent_of["card_b"] == "cards_section"

    state = result.state()
    assert set(state) == {"node_code", "component_names", "parent_of"}
    assert state["node_code"]["card_c"].startswith("export default function CardC")


def test_state_is_merged_into_an_existing_session():
    session = {"ui_tree": {"root": {}}}
    run(generate_tree(THREE_CARDS, Recorder(), state=session))
    assert session["ui_tree"] == {"root": {}}
    assert "node_code" in session


# --- layout (review #5) ------------------------------------------------------

def test_vite_layout():
    assert APP_FILE == "src/App.jsx"
    assert path_for("root", "App", "root") == "src/App.jsx"
    assert path_for("x", "CardA", "root") == "src/components/CardA.jsx"
    assert import_path(APP_FILE, "CardA") == "./components/CardA"
    assert import_path("src/components/Section.jsx", "CardA") == "./CardA"


def test_files_are_written_under_src():
    result = run(generate_tree(THREE_CARDS, Recorder(render=True)))
    assert sorted(result.files) == ["src/App.jsx"] + sorted(
        f"{COMPONENTS_DIR}/{n}.jsx" for n in ("CardA", "CardB", "CardC", "CardsSection"))


# --- concurrency control -----------------------------------------------------

def test_concurrency_cap_is_respected():
    many = page([section("s", [card(f"c{i}") for i in range(6)])])
    rec = Recorder(delay=0.02)
    run(generate_tree(many, rec, max_concurrency=2))
    assert rec.peak <= 2, f"cap not honoured, peak was {rec.peak}"


def test_concurrency_env_parsing():
    assert default_max_concurrency(env={}) == DEFAULT_MAX_CONCURRENCY
    assert default_max_concurrency(env={"MIRROR_UI_CODEGEN_CONCURRENCY": "5"}) == 5
    with pytest.raises(ValueError):
        default_max_concurrency(env={"MIRROR_UI_CODEGEN_CONCURRENCY": "many"})
    with pytest.raises(ValueError):
        default_max_concurrency(env={"MIRROR_UI_CODEGEN_CONCURRENCY": "0"})


def test_max_concurrency_below_one_is_rejected():
    with pytest.raises(ValueError):
        run(generate_tree(THREE_CARDS, Recorder(), max_concurrency=0))


def test_rag_examples_do_not_block_the_wave():
    """Embedding a query is sync work: it must not stall the sibling calls."""
    threads = []

    def slow_rag(node):
        threads.append(threading.current_thread().name)
        return []

    run(generate_tree(THREE_CARDS, Recorder(delay=0.01), rag_examples=slow_rag))
    assert threads and all(t != threading.main_thread().name for t in threads)


# --- failure handling --------------------------------------------------------

def test_one_failing_sibling_does_not_sink_the_page():
    result = run(generate_tree(THREE_CARDS, Recorder(fail={"card_b"})))

    assert "card_b" in result.failures and "model exploded" in result.failures["card_b"]
    assert "card_a" in result.node_code and "card_c" in result.node_code
    assert "export default" in result.root_file
    assert "CardB" not in result.root_file  # no import of code that does not exist


def test_strict_mode_raises_on_the_first_failure():
    with pytest.raises(RuntimeError, match="model exploded"):
        run(generate_tree(THREE_CARDS, Recorder(fail={"card_b"}), strict=True))


def test_a_parent_that_failed_does_not_orphan_its_children():
    """If the section fails, its cards are generated but nothing links them: App.jsx must."""
    result = run(generate_tree(THREE_CARDS, Recorder(fail={"cards_section"})))

    assert "cards_section" in result.failures
    assert 'from "./components/CardsSection"' not in result.files[APP_FILE]
    reachable = reachable_files(APP_FILE, result.files)
    assert reachable == set(result.files), "no generated file may be unreachable from App.jsx"
    assert any("could not reach" in w for w in result.warnings)
    for name in ("CardA", "CardB", "CardC"):
        assert f'import {name} from "./components/{name}";' in result.files[APP_FILE]


def test_events_are_emitted_for_every_node():
    events = []
    run(generate_tree(THREE_CARDS, Recorder(), on_event=lambda e, p: events.append((e, p))))
    kinds = {e for e, _ in events}
    assert kinds == {"node_start", "node_done", "wave_done"}
    assert sum(1 for e, _ in events if e == "node_done") == 5
    assert [p["level"] for e, p in events if e == "wave_done"] == [0, 1, 2]


# --- assembly ----------------------------------------------------------------

def test_assembly_adds_imports_after_the_last_import():
    parent = 'import React from "react";\n\nexport default function Section(){ return <div><CardA /></div>; }'
    out = FileAssemblyTool().run({"id": "s", "component_name": "Section"}, parent,
                                 [card("a") | {"component_name": "CardA"}],
                                 {"a": "export default function CardA(){}"})
    lines = out["code"].splitlines()
    assert lines[0] == 'import React from "react";'
    assert lines[1] == 'import CardA from "./CardA";'
    assert out["imports"] == ['import CardA from "./CardA";']


def test_multi_line_imports_are_not_split(review_guard=None):
    """Inserting after the first line of a multi-line import breaks the file (review #4)."""
    parent = 'import {\n  useState,\n} from "react";\n\nexport default function S(){ return <div><CardA /></div>; }'
    out = FileAssemblyTool().run({"id": "s", "component_name": "S"}, parent,
                                 [card("a") | {"component_name": "CardA"}], {"a": "x"})
    lines = out["code"].splitlines()
    assert lines[3] == 'import CardA from "./CardA";'
    assert lines[:3] == ["import {", "  useState,", '} from "react";']


def test_assembly_does_not_duplicate_an_existing_import():
    parent = 'import CardA from "../CardA";\nexport default function S(){ return <CardA />; }'
    out = FileAssemblyTool().run({"id": "s", "component_name": "S"}, parent,
                                 [card("a") | {"component_name": "CardA"}], {"a": "x"})
    assert out["imports"] == []
    assert out["code"].count("CardA") == 3  # the import, the JSX use, nothing new


def test_reference_check_uses_word_boundaries():
    """`Card` must not look referenced just because `CardList` appears (nit)."""
    parent = "export default function S(){ return <CardList />; }"
    out = FileAssemblyTool().run({"id": "s", "component_name": "S"}, parent,
                                 [card("a") | {"component_name": "Card"}], {"a": "x"})
    assert out["unreferenced"] == ["Card"]
    assert out["imports"] == ['import Card from "./Card";']


def test_assembly_flags_children_the_shell_never_rendered():
    parent = "export default function S(){ return <div>empty</div>; }"
    out = FileAssemblyTool().run({"id": "s", "component_name": "S"}, parent,
                                 [card("a") | {"component_name": "CardA"}],
                                 {"a": "export default function CardA(){}"})
    assert out["unreferenced"] == ["CardA"]


def test_assembly_skips_children_that_failed():
    parent = "export default function S(){ return <div />; }"
    out = FileAssemblyTool().run({"id": "s", "component_name": "S"}, parent,
                                 [card("a") | {"component_name": "CardA"}], {})
    assert out["imports"] == []
    assert out["unreferenced"] == []


def test_assembly_puts_imports_after_a_leading_comment():
    parent = "// generated by Mirror-UI\nfunction S(){ return <div><CardA /></div>; }"
    out = FileAssemblyTool().run({"id": "s", "component_name": "S"}, parent,
                                 [card("a") | {"component_name": "CardA"}], {"a": "x"})
    assert out["code"].splitlines()[0] == "// generated by Mirror-UI"
    assert out["code"].splitlines()[1] == 'import CardA from "./CardA";'


# --- no mutation of the caller's tree (review #6) ----------------------------

def test_input_uir_is_not_mutated():
    tree = page([section("cards_section", [card("card_a")])])
    before = json.dumps(tree, sort_keys=True)
    run(generate_tree(tree, Recorder()))
    assert json.dumps(tree, sort_keys=True) == before


def test_two_runs_produce_the_same_names():
    tree = page([section("s", [card("a"), card("b")])])
    first = run(generate_tree(tree, Recorder()))
    second = run(generate_tree(tree, Recorder()))
    assert first.component_names == second.component_names


# --- prompt integration ------------------------------------------------------

def test_children_section_is_absent_for_a_leaf():
    messages = build_codegen_prompt({"id": "x", "type": "button", "text": "Go"})
    assert "## UIR" in messages[-1]["content"]
    assert "## Children" not in messages[-1]["content"]


def test_component_entries_are_passed_through():
    rec = Recorder()
    entries = {"card_a": {"name": "ProductCard", "props": [{"name": "title"}]}}
    run(generate_tree(THREE_CARDS, rec, component_entries=entries))
    prompt = next(c[2][-1]["content"] for c in rec.calls if c[1] == "card_a")
    assert "Write the reusable component `ProductCard`" in prompt


def test_assembly_rewrites_wrong_relative_import_path():
    parent = (
        'import React from "react";\n'
        'import CardA from "./CardA";\n'
        "export default function S(){ return <div><CardA /></div>; }"
    )
    out = FileAssemblyTool().run(
        {"id": "s", "component_name": "S"},
        parent,
        [card("a") | {"component_name": "CardA"}],
        child_code={"a": "export default function CardA(){}"},
        child_paths={"a": "./components/CardA"},
    )
    assert 'import React from "react";' in out["code"]
    assert 'import CardA from "./components/CardA";' in out["code"]
    assert 'from "./CardA"' not in out["code"]
    assert out["imports"] == []
    assert any("rewrote import `CardA`" in w for w in out["warnings"])


def test_assembly_replaces_failed_child_relative_import_with_noop_stub():
    parent = (
        'import CardA from "./CardA";\n'
        "export default function S(){ return <div><CardA /></div>; }"
    )
    out = FileAssemblyTool().run(
        {"id": "s", "component_name": "S"},
        parent,
        [card("a") | {"component_name": "CardA"}],
        child_code={},
    )
    assert 'import CardA from "./CardA"' not in out["code"]
    assert "const CardA = () => null; // fallback for failed child" in out["code"]
    assert out["imports"] == []
    assert any("CardA" in w and "no-op stub" in w for w in out["warnings"])
