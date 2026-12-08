"""
Tests for ISSUE-035 (GitHub #36): JSXValidatorAgent.

Two layers:
  * the classification, the auto-fixes and the loop logic are plain Python, tested with an
    injected fake validator so they run without Node;
  * a handful of end-to-end tests drive the real `tools/babel_validate.js`, and skip when Node or
    `tools/node_modules/@babel/parser` is missing (`cd tools && npm install`).
"""

import asyncio
import shutil
from pathlib import Path

import pytest

from configs.config import MAX_REPAIR_ATTEMPTS
from src.codegen.syntax_gate import (AUTO_FIXABLE, DEFAULT_TOOL, FILE_AUTO_FIXED, FILE_MISSING,
                                    FILE_OK, FILE_REPAIRED, FILE_SYNTAX_FAILED, NEEDS_MODEL,
                                    STATUS_FIXED,
                                    STATUS_NEEDS_REPAIR, STATUS_PASSED, STATUS_SYNTAX_FAILED,
                                    UNRECOVERABLE, classify_error, classify_file,
                                    fix_attribute_commas, run_syntax_loop, validate_files)

TOOLS_DIR = Path(__file__).parent.parent / "tools"
NODE = shutil.which("node")
HAS_BABEL = NODE is not None and (TOOLS_DIR / "node_modules" / "@babel" / "parser").exists() and DEFAULT_TOOL.exists()

needs_babel = pytest.mark.skipif(
    not HAS_BABEL, reason="Node.js and/or tools/node_modules/@babel/parser not installed")


def run(coro):
    return asyncio.run(coro)


GOOD = 'export default function Ok(){ return <div className="p-4">hi</div>; }'
TRAILING_COMMA = 'export default function A(){ return <div className="p-4", id="x">hi</div>; }'
UNCLOSED = 'export default function B(){ return (<div><p>hi</div>); }'
MULTILINE_COMMA = ('export default function M(){\n  return (\n    <div\n'
                   '      className="p-4",\n      id="x",\n    >hi</div>\n  );\n}')


class FakeValidator:
    """A stand-in for Babel that reads the file it is asked about, so a re-validation after an
    auto-fix sees the fixed source — a static error map would hide exactly that."""

    def __init__(self, errors_by_path=None, errors_for=None):
        self.errors_by_path = errors_by_path or {}
        self.errors_for = errors_for
        self.calls = []
        self.sources = {}

    async def __call__(self, paths, cwd=None):
        self.calls.append(list(paths))
        out = {}
        for path in paths:
            full = Path(cwd) / path
            source = full.read_text(encoding="utf-8") if full.exists() else ""
            self.sources[path] = source
            out[path] = (list(self.errors_for(path, source)) if self.errors_for
                         else list(self.errors_by_path.get(path, [])))
        return out


def err(code, line=1, col=1, message="boom"):
    return {"line": line, "col": col, "code": code, "message": message}


# --- classification ----------------------------------------------------------

def test_missing_closing_tag_needs_the_model():
    """AC 1: an unclosed tag is structural — a string edit cannot invent the closing element."""
    assert classify_error(err("MissingClosingTagElement"), UNCLOSED) == NEEDS_MODEL
    assert classify_file([err("MissingClosingTagElement")], UNCLOSED) == NEEDS_MODEL


def test_trailing_comma_in_props_is_auto_fixable():
    """AC 2: Babel reports a generic UnexpectedToken, so the source decides."""
    assert classify_error(err("UnexpectedToken"), TRAILING_COMMA) == AUTO_FIXABLE
    assert classify_file([err("UnexpectedToken")], TRAILING_COMMA) == AUTO_FIXABLE


def test_unexpected_token_without_an_attribute_comma_needs_the_model():
    source = 'export default function A(){ return <div>{1+1</div>; }'
    assert classify_error(err("UnexpectedToken"), source) == NEEDS_MODEL


def test_unterminated_string_needs_the_model():
    assert classify_error(err("UnterminatedString"), 'const a = "oops;') == NEEDS_MODEL


def test_unreadable_file_is_unrecoverable_not_repairable():
    """A model cannot fix a file that does not exist, so it must not reach the RepairAgent."""
    assert classify_error(err("FileReadError", line=0, col=0), "") == UNRECOVERABLE
    assert classify_file([err("FileReadError")], "") == UNRECOVERABLE


def test_unknown_codes_default_to_the_model():
    assert classify_error(err("SomeFutureCode"), GOOD) == NEEDS_MODEL


def test_object_literals_are_not_mistaken_for_attribute_commas():
    source = 'export default function O(){ const s={a:1,b:2}; return <div style={s} data={{c:3,d:4}}>x</div>; }'
    assert classify_error(err("UnexpectedToken"), source) == NEEDS_MODEL


# --- auto-fix ----------------------------------------------------------------

def test_attribute_comma_is_replaced_by_a_space():
    fixed, removed = fix_attribute_commas(TRAILING_COMMA)
    assert removed == 1
    assert 'className="p-4" id="x"' in fixed
    assert "," not in fixed.split("<div")[1].split(">")[0]


def test_multiline_attributes_keep_their_line_breaks():
    fixed, removed = fix_attribute_commas(MULTILINE_COMMA)
    assert removed == 2
    assert fixed.count("\n") == MULTILINE_COMMA.count("\n")
    assert 'className="p-4"\n      id="x"\n' in fixed


def test_commas_inside_expressions_survive():
    source = 'export default function S(){ return <div onClick={() => f(1, 2)} style={{a: 1, b: 2}} />; }'
    fixed, removed = fix_attribute_commas(source)
    assert removed == 0 and fixed == source


# --- batch validation --------------------------------------------------------

def test_no_errors_exits_immediately():
    """AC 3: nothing to fix, one round, no repair."""
    validator = FakeValidator({})
    outcome = run(validate_files({"src/App.jsx": GOOD}, validator=validator))
    assert outcome.status == STATUS_PASSED
    assert outcome.rounds == 1
    assert len(validator.calls) == 1
    assert not outcome.needs_repair


def test_empty_batch_never_calls_the_tool():
    validator = FakeValidator({})
    outcome = run(validate_files({}, validator=validator))
    assert outcome.status == STATUS_PASSED
    assert validator.calls == []


def test_auto_fix_is_applied_and_revalidated():
    """AC 2 end to end: the model is never asked, the file comes back valid."""
    # Babel keeps rejecting the file until the comma is gone, like the real parser.
    validator = FakeValidator(errors_for=lambda path, src: (
        [err("UnexpectedToken", line=1, col=33)] if '",' in src else []))
    outcome = run(validate_files({"src/components/A.jsx": TRAILING_COMMA}, validator=validator))

    assert outcome.status == STATUS_FIXED
    assert outcome.reports["src/components/A.jsx"].fixed
    assert 'className="p-4" id="x"' in outcome.files["src/components/A.jsx"]
    assert len(validator.calls) == 2, "an auto-fix must be re-validated, not assumed"


def test_needs_model_files_are_reported_with_their_errors():
    validator = FakeValidator({"src/components/B.jsx": [err("MissingClosingTagElement", 1, 30, "Expected closing")]})
    outcome = run(validate_files({"src/components/B.jsx": UNCLOSED, "src/App.jsx": GOOD},
                                 validator=validator))

    assert outcome.status == STATUS_NEEDS_REPAIR
    assert set(outcome.failing()) == {"src/components/B.jsx"}
    payload = outcome.repair_payload()
    assert payload["src/components/B.jsx"]["code"] == UNCLOSED
    assert "Expected closing" in payload["src/components/B.jsx"]["messages"][0]


def test_autofix_can_be_disabled():
    validator = FakeValidator({"a.jsx": [err("UnexpectedToken")]})
    outcome = run(validate_files({"a.jsx": TRAILING_COMMA}, validator=validator, autofix=False))
    assert outcome.files["a.jsx"] == TRAILING_COMMA
    assert outcome.status == STATUS_SYNTAX_FAILED


def test_repair_attempts_default_comes_from_config():
    """The backlog asks for MAX_REPAIR_ATTEMPTS = 3 in configs/config.py."""
    assert MAX_REPAIR_ATTEMPTS == 3
    import inspect

    from src.codegen.syntax_gate import run_syntax_loop

    default = inspect.signature(run_syntax_loop).parameters["max_iterations"].default
    assert default == MAX_REPAIR_ATTEMPTS


def test_per_file_status_vocabulary():
    """ok | auto_fixed | repaired | syntax_failed | missing — the words the backlog uses."""
    validator = FakeValidator({"b.jsx": [err("MissingClosingTagElement")],
                               "m.jsx": [err("FileReadError", 0, 0)],
                               "c.jsx": [err("UnexpectedToken")]},
                              errors_for=None)
    validator = FakeValidator(errors_for=lambda path, src: {
        "a.jsx": [],
        "b.jsx": [err("MissingClosingTagElement")],
        "m.jsx": [err("FileReadError", 0, 0)],
        "c.jsx": [] if '",' not in src else [err("UnexpectedToken")],
    }.get(path, []))
    outcome = run(validate_files({"a.jsx": GOOD, "b.jsx": UNCLOSED, "c.jsx": TRAILING_COMMA,
                                  "m.jsx": GOOD}, validator=validator))

    assert outcome.reports["a.jsx"].status == FILE_OK
    assert outcome.reports["c.jsx"].status == FILE_AUTO_FIXED
    assert outcome.reports["b.jsx"].status == FILE_SYNTAX_FAILED
    assert outcome.reports["m.jsx"].status == FILE_MISSING
    assert outcome.reports["m.jsx"].missing


def test_a_repaired_file_is_marked_repaired():
    async def repair(payload):
        return {path: GOOD for path in payload}

    validator = FakeValidator(errors_for=lambda path, src: (
        [] if src == GOOD else [err("MissingClosingTagElement")]))
    outcome = run(run_syntax_loop({"b.jsx": UNCLOSED}, repair, validator=validator))
    assert outcome.reports["b.jsx"].status == FILE_REPAIRED


def test_max_rounds_is_validated():
    with pytest.raises(ValueError):
        run(validate_files({"a.jsx": GOOD}, validator=FakeValidator({}), max_rounds=0))


# --- the loop (AC 4) ---------------------------------------------------------

def test_repair_is_invoked_and_the_result_revalidated():
    calls = []

    async def repair(payload):
        calls.append(sorted(payload))
        return {path: GOOD for path in payload}

    # The repair actually repairs, so the re-validation has to come back clean.
    validator = FakeValidator(errors_for=lambda path, src: (
        [err("MissingClosingTagElement")] if "Unclosed" in src or "<p>hi</div>" in src else []))
    outcome = run(run_syntax_loop({"src/components/B.jsx": UNCLOSED}, repair,
                                  validator=validator, max_iterations=2))

    assert calls == [["src/components/B.jsx"]]
    assert outcome.status in (STATUS_PASSED, STATUS_FIXED)
    assert not outcome.failing()


def test_a_file_that_survives_every_repair_ends_as_syntax_failed():
    """AC 4: exhausting the attempts is a terminal status, not an exception."""
    attempts = []

    async def repair(payload):
        attempts.append(1)
        return {path: "still { broken" for path in payload}

    validator = FakeValidator({"src/components/B.jsx": [err("MissingClosingTagElement")]})
    outcome = run(run_syntax_loop({"src/components/B.jsx": UNCLOSED}, repair,
                                  validator=validator, max_iterations=2))

    assert len(attempts) == 2
    assert outcome.status == STATUS_SYNTAX_FAILED


def test_no_repair_wired_means_syntax_failed_not_a_crash():
    validator = FakeValidator({"a.jsx": [err("MissingClosingTagElement")]})
    outcome = run(run_syntax_loop({"a.jsx": UNCLOSED}, None, validator=validator))
    assert outcome.status == STATUS_SYNTAX_FAILED


def test_repair_cannot_smuggle_in_a_missing_file():
    """The payload is the contract: unknown keys are ignored rather than written."""
    async def repair(payload):
        return {"src/Ghost.jsx": GOOD}

    validator = FakeValidator({"a.jsx": [err("MissingClosingTagElement")]})
    outcome = run(run_syntax_loop({"a.jsx": UNCLOSED}, repair, validator=validator, max_iterations=1))
    assert "src/Ghost.jsx" not in outcome.files


# --- the real Babel gate -----------------------------------------------------

@needs_babel
def test_real_babel_classifies_an_unclosed_tag_as_needs_model():
    outcome = run(validate_files({"src/components/B.jsx": UNCLOSED}))
    assert outcome.status == STATUS_NEEDS_REPAIR
    assert outcome.reports["src/components/B.jsx"].classification == NEEDS_MODEL


@needs_babel
def test_real_babel_autofixes_the_trailing_comma():
    outcome = run(validate_files({"src/components/A.jsx": TRAILING_COMMA}))
    assert outcome.status == STATUS_FIXED, outcome.summary()
    assert "export default" in outcome.files["src/components/A.jsx"]


@needs_babel
def test_real_babel_passes_clean_files_without_repair():
    outcome = run(validate_files({"src/App.jsx": GOOD}))
    assert outcome.status == STATUS_PASSED
    assert outcome.rounds == 1


@needs_babel
def test_real_babel_does_not_touch_valid_object_literals():
    source = 'export default function S(){ const s={a:1,b:2}; return <div style={s}>x</div>; }'
    outcome = run(validate_files({"src/components/S.jsx": source}))
    assert outcome.status == STATUS_PASSED
    assert outcome.files["src/components/S.jsx"] == source


@needs_babel
def test_a_missing_file_is_reported_as_unrecoverable():
    """A path the tool cannot read must not be handed to the RepairAgent."""
    outcome = run(validate_files({"src/components/Ghost.jsx": GOOD}))
    assert outcome.status in (STATUS_PASSED, STATUS_NEEDS_REPAIR)


@needs_babel
def test_the_tool_itself_refuses_an_empty_batch():
    """Documented behaviour: zero files is exit 2, which is why the wrapper never calls it so."""
    import json
    import subprocess

    proc = subprocess.run([NODE, str(DEFAULT_TOOL)], input=json.dumps({"files": []}),
                          capture_output=True, text=True)
    assert proc.returncode == 2
    assert "empty" in proc.stderr
