"""Tests for src/codegen/codegen_agent.py (ISSUE-033 / GitHub #34)."""

import asyncio
import json
import os
from dataclasses import dataclass

import pytest

from src.codegen.codegen_agent import (MAX_PARENT_CODE_CHARS, MAX_PROMPT_CHARS, MAX_RAG_EXAMPLES,
                                       MAX_SUBTREE_CHARS, MAX_TOTAL_RAG_CHARS, OUTPUT_INSTRUCTIONS,
                                       SYSTEM_PROMPT, _KEEP_FIELDS, _truncate_parent_code, _uir_json,
                                       build_codegen_prompt, clean_model_output, generate_jsx,
                                       generate_jsx_async, max_prompt_chars, openai_chat,
                                       prompt_text, role_for, slim_uir)


def node(id, type, text=None, children=(), **extra):
    """A minimal valid-looking UIR node (bounds/parent_id included so slim_uir has something to drop)."""
    n = {"id": id, "type": type, "bounds": {"x": 0, "y": 0, "w": 100, "h": 40}, "text": text,
         "child_text_nodes": [], "style_hints": {"background": None, "border": None, "rounded": None,
                                                  "shadow": None},
         "direction": "none", "gap": "none", "align": "start", "justify": "start",
         "parent_id": None, "repeated_pattern": None, "children": list(children)}
    n.update(extra)
    return n


# The acceptance-criterion node from the spec.
SIGN_UP = node("btn_signup", "button", "Sign Up",
               style_hints={"background": "#2563eb", "border": None, "rounded": "md", "shadow": None})

PARENT_CODE = "export default function LoginForm() {\n  return <form className=\"flex flex-col gap-4\">{/* children */}</form>;\n}"

RAG_HIT = {"id": "comp-button-primary", "component_type": "button", "level": "component",
           "description": "primary button with solid background and rounded corners",
           "code": '<button className="rounded-lg bg-blue-600 px-4 py-2 text-white">{label}</button>'}


# ---------------------------------------------------------------- slim_uir
class TestSlimUir:
    def test_drops_geometry_and_nulls(self):
        s = slim_uir(SIGN_UP)
        assert "bounds" not in s and "parent_id" not in s and "repeated_pattern" not in s
        assert s["style_hints"] == {"background": "#2563eb", "rounded": "md"}
        assert s["text"] == "Sign Up"

    def test_keeps_children_recursively(self):
        tree = node("form", "form", children=[node("t", "text_block", "Welcome Back"), SIGN_UP],
                    direction="column", gap="medium")
        s = slim_uir(tree)
        assert [c["id"] for c in s["children"]] == ["t", "btn_signup"]
        assert s["direction"] == "column" and s["gap"] == "medium"

    def test_does_not_modify_input(self):
        before = json.dumps(SIGN_UP, sort_keys=True)
        slim_uir(SIGN_UP)
        assert json.dumps(SIGN_UP, sort_keys=True) == before

    def test_keeps_child_text_nodes_when_present(self):
        n = node("card", "card", child_text_nodes=[{"text": "Title", "bounds": {}}])
        assert slim_uir(n)["child_text_nodes"] == [{"text": "Title", "bounds": {}}]

    def test_every_kept_field_exists_in_the_uir_schema(self):
        """Guards against inventing fields (or dropping real ones) relative to the frozen contract."""
        from pathlib import Path
        schema = json.loads((Path(__file__).parent.parent / "docs/schemas/ui_tree.schema.json")
                            .read_text(encoding="utf-8"))
        schema_fields = set(schema["$defs"]["UIRNodeBase"]["properties"])
        # `component` / `items` are produced by componentize() on top of the frozen schema.
        extra_allowed = {"component", "items"}
        assert (set(_KEEP_FIELDS) - schema_fields - extra_allowed) == set()


# ---------------------------------------------------------------- prompt assembly (criterion 4)
class TestPromptAssembly:
    def test_all_sections_present(self):
        text = prompt_text(build_codegen_prompt(SIGN_UP, parent_code=PARENT_CODE, rag_examples=[RAG_HIT]))
        assert '"Sign Up"' in text                      # (2) UIR
        assert "#2563eb" in text
        assert "export default function LoginForm" in text   # (3) parent code
        assert "bg-blue-600 px-4 py-2" in text              # (4) RAG example code
        assert OUTPUT_INSTRUCTIONS in text                  # (5) output instructions

    def test_section_order(self):
        user = build_codegen_prompt(SIGN_UP, parent_code=PARENT_CODE, rag_examples=[RAG_HIT])[1]["content"]
        order = [user.index(s) for s in ("## Task", "## UIR", "## Parent component", "## Reference examples",
                                         "## Output format")]
        assert order == sorted(order)

    def test_system_message_is_role_and_rules(self):
        msgs = build_codegen_prompt(SIGN_UP)
        assert [m["role"] for m in msgs] == ["system", "user"]
        assert "React" in msgs[0]["content"] and "Tailwind" in msgs[0]["content"]
        assert "md -> rounded-md" in msgs[0]["content"]

    def test_optional_sections_omitted(self):
        user = build_codegen_prompt(SIGN_UP)[1]["content"]
        assert "## Parent component" not in user and "## Reference examples" not in user

    def test_string_examples_pass_through(self):
        user = build_codegen_prompt(SIGN_UP, rag_examples=["EXAMPLE-ONE", "EXAMPLE-TWO"])[1]["content"]
        assert "EXAMPLE-ONE" in user and "EXAMPLE-TWO" in user

    def test_component_task_mentions_name_and_props(self):
        comp = {"name": "ProductCard", "props": [{"name": "title"}, {"name": "imageSrc"}], "template": SIGN_UP}
        user = build_codegen_prompt(SIGN_UP, component=comp)[1]["content"]
        assert "ProductCard" in user and "title" in user and "imageSrc" in user

    def test_unicode_text_kept_verbatim(self):
        arabic = node("b", "button", "سجّل الآن")
        assert "سجّل الآن" in build_codegen_prompt(arabic)[1]["content"]

    def test_rag_hit_without_few_shot_is_formatted(self):
        user = build_codegen_prompt(SIGN_UP, rag_examples=[RAG_HIT])[1]["content"]
        assert "similar working component" in user and RAG_HIT["code"] in user

    def test_rag_examples_are_capped(self):
        hits = [dict(RAG_HIT, code=f"<button>E{i}</button>") for i in range(6)]
        user = build_codegen_prompt(SIGN_UP, rag_examples=hits)[1]["content"]
        assert user.count("similar working component") == MAX_RAG_EXAMPLES

    def test_degraded_subtree_is_still_valid_json(self):
        deep = node("root", "section")
        cursor = deep
        for i in range(400):
            child = node(f"n{i}", "text_block", "word " * 60)
            cursor["children"].append(child)
            cursor = child

        uir = build_codegen_prompt(deep)[1]["content"].split("## UIR")[1].split("## Output format")[0]
        payload = uir.split("```json")[1].rsplit("```", 1)[0]
        parsed = json.loads(payload)  # must never be a sliced string
        assert "children" in parsed
        assert "_note" in parsed and "context window" in parsed["_note"]

    def test_degraded_subtree_keeps_component_and_items(self):
        items = [{"props": {"title": f"Card {i}"}} for i in range(40)]
        heavy = node("list", "component_list", component={"name": "ProductCard"}, items=items,
                     children=[node(f"c{i}", "card", "a long title " * 40) for i in range(80)])

        uir = build_codegen_prompt(heavy)[1]["content"].split("## UIR")[1].split("## Output format")[0]
        assert "component_list" in uir
        assert "ProductCard" in uir or "items" in uir

    def test_deep_subtree_is_degraded_instead_of_blowing_the_context(self):
        deep = node("root", "section")
        cursor = deep
        for i in range(400):
            child = node(f"n{i}", "text_block", "word " * 60)
            cursor["children"].append(child)
            cursor = child

        user = build_codegen_prompt(deep)[1]["content"]
        uir = user.split("## UIR")[1].split("## Output format")[0]
        assert len(uir) < MAX_SUBTREE_CHARS + 1500
        assert "_note" in uir and "context window" in uir


# ---------------------------------------------------------------- role routing (ISSUE-032)
class TestRoleRouting:
    def test_root_and_shell_types_route_to_the_heavy_role(self):
        assert role_for(node("root", "container"), is_root=True) == "codegen_shell"
        assert role_for(node("s", "section")) == "codegen_shell"
        assert role_for(node("n", "navbar")) == "codegen_shell"

    def test_leaf_types_route_to_the_light_role(self):
        assert role_for(SIGN_UP) == "codegen_leaf"
        assert role_for(node("i", "input")) == "codegen_leaf"


# ---------------------------------------------------------------- clean_model_output
class TestCleanModelOutput:
    CODE = 'export default function A() {\n  return <button className="rounded-md">Sign Up</button>;\n}'

    def test_plain_code_is_unchanged(self):
        assert clean_model_output(self.CODE) == self.CODE

    def test_surrounding_whitespace_is_trimmed(self):
        assert clean_model_output("\n\n  " + self.CODE + "\n\n") == self.CODE

    def test_jsx_fence_removed(self):
        assert clean_model_output(f"```jsx\n{self.CODE}\n```") == self.CODE

    def test_fence_without_language_removed(self):
        assert clean_model_output(f"```\n{self.CODE}\n```") == self.CODE

    @pytest.mark.parametrize("tag", ["jsx", "tsx", "js", "javascript", "html", "JS", ""])
    def test_any_fence_language_is_unwrapped(self, tag):
        reply = f"Here:\n```{tag}\n{self.CODE}\n```\nHope this helps!"
        assert clean_model_output(reply) == self.CODE

    def test_crlf_fence_is_unwrapped(self):
        reply = f"```javascript\r\n{self.CODE}\r\n```\r\nDone."
        assert clean_model_output(reply) == self.CODE

    def test_prose_around_fence_removed(self):
        reply = f"Here is the component you asked for:\n\n```jsx\n{self.CODE}\n```\n\nIt uses Tailwind classes."
        assert clean_model_output(reply) == self.CODE

    def test_first_code_block_wins(self):
        reply = f"```jsx\n{self.CODE}\n```\nUsage:\n```jsx\n<A />\n```"
        assert clean_model_output(reply) == self.CODE

    def test_prose_line_before_unfenced_code_removed(self):
        assert clean_model_output("Sure! Here's the code:\n" + self.CODE) == self.CODE

    def test_empty_reply_raises(self):
        with pytest.raises(ValueError):
            clean_model_output("   \n  ")

    def test_none_raises(self):
        with pytest.raises(ValueError):
            clean_model_output(None)

    def test_prose_after_unfenced_code_is_a_known_limitation(self):
        """Documented, not fixed: without a fence there is no reliable end-of-code marker.

        The trailing prose keeps the file syntactically invalid, which is exactly what the Babel
        gate (ISSUE-035/037) is for — it fails fast and the repair round removes it. Guessing where
        the component ends would risk truncating a real one.
        """
        reply = self.CODE + "\n\nThis component renders a rounded sign-up button."
        assert clean_model_output(reply).endswith("renders a rounded sign-up button.")

    def test_unrecognisable_reply_is_passed_through_for_the_syntax_gate(self):
        assert clean_model_output("<button>Sign Up</button>") == "<button>Sign Up</button>"


# ---------------------------------------------------------------- generate_jsx with a fake model (criteria 1-3)
class TestGenerateJsx:
    def test_button_end_to_end_with_fake_model(self):
        seen = {}

        def fake_chat(messages):
            seen["messages"] = messages
            return ("Here you go:\n```jsx\nexport default function SignUp() {\n"
                    '  return <button className="bg-[#2563eb] rounded-md px-4 py-2 text-white">Sign Up</button>;\n'
                    "}\n```\nLet me know if you need changes!")

        jsx = generate_jsx(SIGN_UP, chat=fake_chat, rag_examples=[RAG_HIT])
        assert "<button" in jsx and "rounded-md" in jsx      # criterion 1
        assert ">Sign Up<" in jsx                              # criterion 2: exact text
        assert not jsx.startswith("Here") and "Let me know" not in jsx and "```" not in jsx  # criterion 3
        assert seen["messages"][0]["role"] == "system"


# ---------------------------------------------------------------- pipeline transport (ISSUE-032)
@dataclass
class _Reply:
    text: str


class _FakeRouter:
    def __init__(self, text):
        self.text = text
        self.calls = []

    async def complete(self, role, messages, **kwargs):
        self.calls.append((role, messages))
        return _Reply(self.text)


class TestAsyncPath:
    def test_async_chat_is_awaited_and_output_is_cleaned(self):
        seen = {}

        async def fake_chat(messages):
            seen["messages"] = messages
            return "Here you go:\n```javascript\nexport default function A(){return null}\n```\nEnjoy!"

        jsx = asyncio.run(generate_jsx_async(SIGN_UP, chat=fake_chat))

        assert jsx == "export default function A(){return null}"
        assert seen["messages"][0]["role"] == "system"

    def test_async_path_passes_the_same_prompt_as_the_sync_one(self):
        captured = {}

        async def fake_chat(messages):
            captured["messages"] = messages
            return "x"

        asyncio.run(generate_jsx_async(SIGN_UP, chat=fake_chat, parent_code=PARENT_CODE))
        sync_messages = build_codegen_prompt(SIGN_UP, parent_code=PARENT_CODE)
        assert captured["messages"] == sync_messages


# ---------------------------------------------------------------- prompt budgeting (#128)
class TestPromptBudgeting:
    def test_max_prompt_chars_reads_env_override(self):
        assert max_prompt_chars({}) == MAX_PROMPT_CHARS
        assert max_prompt_chars({"MIRROR_UI_MAX_PROMPT_CHARS": "4500"}) == 4500
        with pytest.raises(ValueError):
            max_prompt_chars({"MIRROR_UI_MAX_PROMPT_CHARS": "0"})

    def test_truncate_parent_code_line_boundary_and_single_line_fallback(self):
        short = "export default function A() { return <div />; }"
        assert _truncate_parent_code(short, max_chars=200) == short

        multi = "\n".join(f"const line_{i} = {i};" for i in range(40))
        truncated = _truncate_parent_code(multi, max_chars=120)
        assert len(truncated) <= 120
        assert truncated.endswith("// ... parent code truncated")
        assert "const line_0 = 0;" in truncated

        one_long_line = "x" * 200
        fallback = _truncate_parent_code(one_long_line, max_chars=80)
        assert len(fallback) <= 80
        assert fallback.endswith("// ... parent code truncated")

    def test_uir_json_respects_custom_max_chars(self):
        deep = node("root", "container", children=[
            node(f"c{i}", "button", f"Button {i}", children=[node(f"gc{i}", "text_block", f"Sub {i}")])
            for i in range(15)
        ])
        out = _uir_json(deep, max_chars=600)
        parsed = json.loads(out)
        assert len(out) <= 600
        assert "_note" in parsed

    def test_build_codegen_prompt_enforces_total_rag_cap(self):
        ex1 = "A" * 1600
        ex2 = "B" * 1600  # cumulative 3200 > MAX_TOTAL_RAG_CHARS (3000)
        user = build_codegen_prompt(SIGN_UP, rag_examples=[ex1, ex2])[1]["content"]
        assert ex1 in user
        assert ex2 not in user

    def test_build_codegen_prompt_truncates_parent_code(self):
        long_parent = "\n".join(f"const line_{i} = 'value_{i}';" for i in range(250))
        assert len(long_parent) > MAX_PARENT_CODE_CHARS
        user = build_codegen_prompt(SIGN_UP, parent_code=long_parent)[1]["content"]
        assert "// ... parent code truncated" in user

    def test_build_codegen_prompt_single_pass_drops_rag_then_shrinks_parent(self, monkeypatch):
        monkeypatch.setenv("MIRROR_UI_MAX_PROMPT_CHARS", "6800")
        big_parent = "\n".join(f"const p_{i} = {i};" for i in range(100))
        big_rag = "R" * 1500
        msgs = build_codegen_prompt(SIGN_UP, parent_code=big_parent, rag_examples=[big_rag])
        user = msgs[1]["content"]
        assert "## Reference examples" not in user
        assert "// ... parent code truncated" in user

    def test_generate_jsx_async_continues_once_on_length_truncation(self):
        from src.codegen.llm_client import LLMResponse

        replies = [
            LLMResponse(role="codegen_leaf", model="m", text="export default function A() {\n  return <button>",
                        latency_ms=1.0, finish_reason="length"),
            LLMResponse(role="codegen_leaf", model="m", text="Sign Up</button>;\n}",
                        latency_ms=1.0, finish_reason="stop"),
        ]
        seen_calls = []

        async def fake_chat(messages):
            seen_calls.append(messages)
            return replies.pop(0)

        jsx = asyncio.run(generate_jsx_async(SIGN_UP, chat=fake_chat))
        assert len(seen_calls) == 2
        assert "export default function A()" in jsx
        assert "<button>Sign Up</button>" in jsx


# ---------------------------------------------------------------- live model (skipped unless a server is set)
LLM_URL, LLM_MODEL = os.environ.get("MIRROR_UI_LLM_URL"), os.environ.get("MIRROR_UI_LLM_MODEL")


@pytest.mark.skipif(not (LLM_URL and LLM_MODEL), reason="set MIRROR_UI_LLM_URL and MIRROR_UI_LLM_MODEL")
def test_live_model_sign_up_button():
    jsx = generate_jsx(SIGN_UP, chat=openai_chat(LLM_URL, LLM_MODEL))
    assert "<button" in jsx and "Sign Up" in jsx and "```" not in jsx
