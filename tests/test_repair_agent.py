"""
Tests for ISSUE-036 (GitHub #37): RepairAgent.

The model is faked everywhere — the point of these tests is the contract around it: the prompt says
which lines to look at, the reply is cleaned, a reply that rewrites the file is rejected before it
reaches the validator, and a rejected attempt ends as `syntax_failed` instead of shipping a page
nobody reviewed.

The three end-to-end tests at the bottom drive the real Babel gate, so they skip when Node or
`tools/node_modules/@babel/parser` is missing.
"""

import asyncio
import shutil
from pathlib import Path

import pytest

from src.codegen.repair import (DEFAULT_MAX_CHANGED_RATIO, REPAIR_ROLE, build_repair_prompt,
                                change_allowance, changed_extent, changed_line_numbers,
                                changed_ratio, error_window, make_repair, number_lines,
                                repair_file, strip_line_numbers)
from src.codegen.syntax_gate import STATUS_PASSED, STATUS_SYNTAX_FAILED, run_syntax_loop, validate_files

TOOLS_DIR = Path(__file__).parent.parent / "tools"
NODE = shutil.which("node")
HAS_BABEL = NODE is not None and (TOOLS_DIR / "node_modules" / "@babel" / "parser").exists()
needs_babel = pytest.mark.skipif(not HAS_BABEL, reason="Node.js and/or tools/node_modules not installed")


def run(coro):
    return asyncio.run(coro)


BROKEN = ('export default function Card() {\n'
          '  return (\n'
          '    <div className="p-4">\n'
          '      <p>expensive\n'
          '    </div>\n'
          '  );\n'
          '}\n')
FIXED = ('export default function Card() {\n'
         '  return (\n'
         '    <div className="p-4">\n'
         '      <p>expensive</p>\n'
         '    </div>\n'
         '  );\n'
         '}\n')
ERRORS = [{"line": 4, "col": 6, "code": "MissingClosingTagElement",
           "message": "Expected corresponding JSX closing tag for <p>."}]


class FakeChat:
    """Returns one canned reply and records the prompt and the role it was asked for."""

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def chat_for_role(self, role):
        assert role == REPAIR_ROLE

        async def chat(messages):
            self.prompts.append(messages)
            return self.reply

        return chat

    @property
    def prompt_text(self):
        return self.prompts[-1][-1]["content"]


# --- prompt ------------------------------------------------------------------

def test_the_prompt_shows_line_numbers_and_the_exact_errors():
    messages = build_repair_prompt("src/components/Card.jsx", BROKEN, ERRORS)
    user = messages[-1]["content"]

    assert "## File: src/components/Card.jsx" in user
    assert "line 4, col 6: MissingClosingTagElement: Expected corresponding JSX closing tag" in user
    assert "4|       <p>expensive" in user
    assert "```" in user and "without markdown fences" in user


def test_the_prompt_forbids_rewriting_the_file():
    system = build_repair_prompt("a.jsx", BROKEN, ERRORS)[0]["content"]
    assert "Fix ONLY the errors listed" in system
    assert "byte-identical" in system
    assert "no markdown fences" in system.lower()


def test_line_numbers_round_trip():
    numbered = number_lines(BROKEN)
    assert numbered.splitlines()[3] == "4|       <p>expensive"
    assert strip_line_numbers(numbered).strip() == BROKEN.strip()


def test_strip_line_numbers_leaves_normal_code_alone():
    plain = 'const x = 1;\nconst y = 2;\n'
    assert strip_line_numbers(plain) == plain


# --- the guards --------------------------------------------------------------

def test_an_unchanged_file_is_a_failed_attempt():
    outcome = run(repair_file("a.jsx", BROKEN, ERRORS, FakeChat(BROKEN).chat_for_role(REPAIR_ROLE)))
    assert outcome.rejected and "unchanged" in outcome.reason


def test_a_rewrite_is_rejected_before_it_reaches_the_validator():
    """AC 2: a repair that rewrites the component is not a repair."""
    rewrite = "import React from 'react';\n" + "\n".join(f"// rewritten {i}" for i in range(20)) + "\n"
    outcome = run(repair_file("a.jsx", BROKEN, ERRORS, FakeChat(rewrite).chat_for_role(REPAIR_ROLE),
                              max_changed_ratio=0.30))

    assert outcome.rejected
    assert outcome.changed_ratio > 0.30
    assert "rewrote" in outcome.reason


def test_the_ratio_limit_is_configurable():
    reply = BROKEN.replace("expensive", "cheap")
    strict = run(repair_file("a.jsx", BROKEN, ERRORS, FakeChat(reply).chat_for_role(REPAIR_ROLE),
                             max_changed_ratio=0.0, min_changed_lines=0))
    assert strict.rejected


def test_a_correct_fix_on_a_tiny_component_is_accepted():
    """Fan-out produces 3-6 line leaf components: one changed line is already 33% there."""
    tiny = ('export default function A() {\n'
            '  return <div></span>;\n'          # the tag the model has to fix
            '}')
    fixed = tiny.replace("</span>", "</div>")
    extent, allowed, ratio = change_allowance(tiny, fixed)
    assert (extent, allowed) == (1, 3)
    assert ratio > 0.30, "the percentage alone would have rejected this"

    outcome = run(repair_file("a.jsx", tiny, [{"line": 2, "col": 10,
                                               "code": "MissingClosingTagElement",
                                               "message": "Expected closing tag"}],
                              FakeChat(fixed).chat_for_role(REPAIR_ROLE)))
    assert outcome.accepted, outcome.reason
    assert outcome.changed_extent == 1


def test_appending_a_whole_block_is_not_a_small_repair():
    """An insertion used to count as one line, so pasted code sailed under the limit."""
    extra = "\n".join(f"  const v{i} = {i};" for i in range(12))
    bloated = BROKEN.replace("  return (", f"{extra}\n  return (")
    assert changed_line_numbers(BROKEN, bloated) == [2], "one original line for the window"
    assert changed_extent(BROKEN, bloated) == 12
    assert changed_ratio(BROKEN, bloated) > 0.30

    outcome = run(repair_file("a.jsx", BROKEN, ERRORS,
                              FakeChat(bloated).chat_for_role(REPAIR_ROLE),
                              max_changed_ratio=0.30))
    assert outcome.rejected
    assert "rewrote 12 line(s)" in outcome.reason


def test_truncated_repair_response_is_rejected():
    from src.codegen.llm_client import LLMResponse

    truncated = LLMResponse(role=REPAIR_ROLE, model="m", text=FIXED[:20],
                            latency_ms=1.0, finish_reason="length")
    outcome = run(repair_file("a.jsx", BROKEN, ERRORS, FakeChat(truncated).chat_for_role(REPAIR_ROLE)))
    assert outcome.rejected
    assert "truncated" in outcome.reason


def test_changes_outside_the_error_window_are_rejected_when_enforced():
    source = "l1\nl2\nl3\nl4\nl5\nl6\nl7\nl8\nl9\nl10\n"
    reply = source.replace("l1", "L1")  # only line 1, error is on line 10
    outcome = run(repair_file("a.jsx", source, [{"line": 10, "code": "UnexpectedToken"}],
                              FakeChat(reply).chat_for_role(REPAIR_ROLE), enforce_window=True))
    assert outcome.rejected and "outside the error window" in outcome.reason


def test_an_empty_reply_is_rejected():
    outcome = run(repair_file("a.jsx", BROKEN, ERRORS, FakeChat("   ").chat_for_role(REPAIR_ROLE)))
    assert outcome.rejected and "empty" in outcome.reason


def test_a_fenced_reply_is_cleaned():
    """The model fences its answer despite being told not to."""
    outcome = run(repair_file("a.jsx", BROKEN, ERRORS,
                              FakeChat("```jsx\n" + FIXED + "```").chat_for_role(REPAIR_ROLE)))
    assert outcome.accepted
    assert outcome.code.strip() == FIXED.strip()


def test_a_numbered_reply_is_un_numbered():
    outcome = run(repair_file("a.jsx", BROKEN, ERRORS,
                              FakeChat(number_lines(FIXED)).chat_for_role(REPAIR_ROLE)))
    assert outcome.accepted
    assert outcome.code.strip() == FIXED.strip()


def test_a_small_correct_repair_is_accepted():
    """AC 1 at the unit level: only the implicated line changes."""
    outcome = run(repair_file("a.jsx", BROKEN, ERRORS, FakeChat(FIXED).chat_for_role(REPAIR_ROLE)))
    assert outcome.accepted, outcome.reason
    assert outcome.changed_lines == [4]
    assert outcome.changed_ratio <= DEFAULT_MAX_CHANGED_RATIO


# --- helpers -----------------------------------------------------------------

def test_changed_ratio_and_lines():
    assert changed_ratio(FIXED, FIXED) == 0.0
    assert changed_line_numbers(FIXED, FIXED) == []
    assert changed_line_numbers(BROKEN, FIXED) == [4]
    assert 0 < changed_ratio(BROKEN, FIXED) < 0.5


def test_error_window_covers_the_reported_lines():
    window = error_window([{"line": 10}], window=2)
    assert {8, 9, 10, 11, 12} <= window
    assert 7 not in window and 13 not in window


# --- the adapter used by the syntax gate -------------------------------------

def test_make_repair_returns_only_accepted_files():
    chat = FakeChat(FIXED)
    repair = make_repair(chat.chat_for_role)
    fixed = run(repair({"src/components/Card.jsx": {"code": BROKEN, "errors": ERRORS}}))
    assert set(fixed) == {"src/components/Card.jsx"}
    assert fixed["src/components/Card.jsx"].strip() == FIXED.strip()


def test_make_repair_drops_a_rejected_answer():
    chat = FakeChat("totally different file\n" * 40)
    events = []
    repair = make_repair(chat.chat_for_role, max_changed_ratio=0.30,
                         on_event=lambda e, p: events.append((e, p)))
    fixed = run(repair({"src/components/Card.jsx": {"code": BROKEN, "errors": ERRORS}}))
    assert fixed == {}
    assert events and events[0][0] == "repair_rejected"


def test_a_repair_that_never_works_ends_as_syntax_failed():
    """AC 4 of ISSUE-035 seen from this side: attempts exhausted -> syntax_failed."""
    # Preserve most tokens so the repair reaches the validator, which still flags the error.
    still_broken = BROKEN.replace("p-4", "p-5")
    chat = FakeChat(still_broken)
    calls = []

    async def fake_validator(paths, cwd=None):
        calls.append(1)
        for path in paths:
            source = (Path(cwd) / path).read_text(encoding="utf-8")
            if "<p>expensive</p>" not in source:
                return {path: ERRORS}
        return {p: [] for p in paths}

    repair = make_repair(chat.chat_for_role)
    outcome = run(run_syntax_loop({"src/components/Card.jsx": BROKEN}, repair,
                                  validator=fake_validator, max_iterations=3))
    assert outcome.status == STATUS_SYNTAX_FAILED
    assert len(calls) > 1


# --- real Babel round-trip ---------------------------------------------------

@needs_babel
def test_real_babel_accepts_the_repaired_file():
    """AC 1: the repaired JSX parses when Babel re-reads it."""
    chat = FakeChat(FIXED)
    outcome = run(run_syntax_loop({"src/components/Card.jsx": BROKEN},
                                  make_repair(chat.chat_for_role), max_iterations=2))
    assert outcome.passed, outcome.summary()
    assert outcome.reports["src/components/Card.jsx"].status == "repaired"


@needs_babel
def test_real_babel_confirms_the_fix_on_re_validation():
    """AC 3: the validator re-runs after the repair and reports the file clean."""
    chat = FakeChat(FIXED)
    repair = make_repair(chat.chat_for_role)
    payload = run(validate_files({"src/components/Card.jsx": BROKEN})).repair_payload()
    assert payload and payload["src/components/Card.jsx"]["errors"]

    fixed = run(repair(payload))
    again = run(validate_files(fixed))
    assert again.status == STATUS_PASSED
    assert not again.failing()


@needs_babel
def test_real_babel_rejects_a_rewrite_even_if_it_happens_to_parse():
    """AC 2 end to end: rewriting the whole file is refused, not merged."""
    rewrite = "export default function SomethingElse(){ return <div>completely different</div>; }\n"
    chat = FakeChat(rewrite)
    repaired = run(make_repair(chat.chat_for_role, max_changed_ratio=0.30)(
        {"src/components/Card.jsx": {"code": BROKEN, "errors": ERRORS}}))
    assert repaired == {}


@needs_babel
def test_a_real_misclassification_is_repaired_end_to_end():
    """`<div a="1", b="2">` is auto-fixable, so the model is never called for it."""
    source = 'export default function A(){ return <div className="p-4", id="x">hi</div>; }\n'
    chat = FakeChat(FIXED)
    outcome = run(run_syntax_loop({"a.jsx": source}, make_repair(chat.chat_for_role)))

    assert outcome.passed
    assert outcome.reports["a.jsx"].status == "auto_fixed"
    assert chat.prompts == [], "an auto-fixable file must not reach the model"
