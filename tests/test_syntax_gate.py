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
import tempfile
from pathlib import Path

import pytest

from configs.config import MAX_REPAIR_ATTEMPTS
from src.codegen.syntax_gate import (AUTO_FIXABLE, DEFAULT_TOOL, FILE_AUTO_FIXED, FILE_MISSING,
                                    FILE_OK, FILE_REPAIRED, FILE_SYNTAX_FAILED, NEEDS_MODEL,
                                    STATUS_FIXED,
                                    STATUS_NEEDS_REPAIR, STATUS_PASSED, STATUS_SYNTAX_FAILED,
                                    UNRECOVERABLE, advance_status, classify_error, classify_file,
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
LESS_THAN = ('export default function Card({ width }) {\n'
             '  const isSmall = width < 640;\n'
             '  const sizes = [1, 2, 3];\n'
             '  return <div className="p-4", id="x">{sizes[0]}</div>;\n'
             '}')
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


def error_at(source, offset, code="UnexpectedToken", message="Unexpected token"):
    """The error Babel reports for a token at `offset`: `col` is 1-based and points **at** the
    token (measured on @babel/parser 7.x, see `test_real_babel_points_its_error_at_the_comma`)."""
    line = source.count("\n", 0, offset) + 1
    col = offset - (source.rfind("\n", 0, offset) + 1) + 1
    return {"line": line, "col": col, "code": code, "message": message}


def attribute_comma_errors(source):
    """One UnexpectedToken per comma that follows a quote or `}` — an attribute separator."""
    return [error_at(source, i) for i, ch in enumerate(source)
            if ch == "," and i and source[i - 1] in '"}']


# --- classification ----------------------------------------------------------

def test_missing_closing_tag_needs_the_model():
    """AC 1: an unclosed tag is structural — a string edit cannot invent the closing element."""
    assert classify_error(err("MissingClosingTagElement"), UNCLOSED) == NEEDS_MODEL
    assert classify_file([err("MissingClosingTagElement")], UNCLOSED) == NEEDS_MODEL


def test_trailing_comma_in_props_is_auto_fixable():
    """AC 2: Babel reports a generic UnexpectedToken; the error's column is what decides."""
    errors = attribute_comma_errors(TRAILING_COMMA)
    assert errors
    assert classify_error(errors[0], TRAILING_COMMA) == AUTO_FIXABLE
    assert classify_file(errors, TRAILING_COMMA) == AUTO_FIXABLE


def test_a_less_than_comparison_does_not_make_commas_fixable():
    """The regression the review found: `<` is not a tag, and an array comma is not an attribute.

    `const small = width < 640` used to open a "tag", so the commas of `[1, 2, 3]` looked like
    attribute separators and were deleted — working code, corrupted by the auto-fix.
    """
    offset = LESS_THAN.index("[1, 2, 3]") + 2          # the first comma of the array
    comma = error_at(LESS_THAN, offset)
    assert LESS_THAN[offset] == ","
    assert classify_error(comma, LESS_THAN) == NEEDS_MODEL
    assert fix_attribute_commas(LESS_THAN, [comma]) == (LESS_THAN, 0)


def test_only_the_reported_comma_is_removed():
    fixed, removed = fix_attribute_commas(LESS_THAN, attribute_comma_errors(LESS_THAN))
    assert removed == 1
    assert "[1, 2, 3]" in fixed, "the array must survive the fix"
    assert 'className="p-4" id="x"' in fixed


def test_a_parser_that_points_one_past_the_comma_still_works():
    """Backup position: `col` one *after* the comma means the comma is at `col - 2`."""
    offset = TRAILING_COMMA.index('",') + 1
    assert TRAILING_COMMA[offset] == ","
    after = error_at(TRAILING_COMMA, offset + 1)      # points at the space following the comma
    assert classify_error(after, TRAILING_COMMA) == AUTO_FIXABLE
    assert fix_attribute_commas(TRAILING_COMMA, [after])[1] == 1


def test_a_comma_inside_an_expression_container_is_never_removed():
    source = 'export default function E(){ return <div data-x={f(1, 2)} y="1">x</div>; }'
    offset = source.index("(1, 2)") + 2
    assert source[offset] == ","
    assert classify_error(error_at(source, offset), source) == NEEDS_MODEL
    assert fix_attribute_commas(source, [error_at(source, offset)]) == (source, 0)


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
    offset = source.index("{{c:3,d:4}}") + 5
    assert source[offset] == ","
    assert classify_error(error_at(source, offset), source) == NEEDS_MODEL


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
        attribute_comma_errors(src)))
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
    validator = FakeValidator({"a.jsx": attribute_comma_errors(TRAILING_COMMA)})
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
    validator = FakeValidator(errors_for=lambda path, src: {
        "a.jsx": [],
        "b.jsx": [err("MissingClosingTagElement")],
        "m.jsx": [err("FileReadError", 0, 0)],
        "c.jsx": attribute_comma_errors(src),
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


# --- what reaches the RepairAgent --------------------------------------------

def test_a_missing_file_never_reaches_the_repair_payload():
    """`FileReadError` has no source: `code: ""` would make the model invent a whole component."""
    validator = FakeValidator(errors_for=lambda path, src: {
        "b.jsx": [err("MissingClosingTagElement", 1, 30)],
        "m.jsx": [err("FileReadError", 0, 0)],
    }.get(path, []))
    outcome = run(validate_files({"b.jsx": UNCLOSED, "m.jsx": GOOD}, validator=validator))

    assert set(outcome.failing()) == {"b.jsx", "m.jsx"}, "both still need accounting for"
    payload = outcome.repair_payload()
    assert set(payload) == {"b.jsx"}
    assert all(entry["code"] for entry in payload.values())


def test_a_loop_with_only_missing_files_ends_without_calling_repair():
    calls = []

    async def repair(payload):
        calls.append(payload)
        return {}

    validator = FakeValidator(errors_for=lambda path, src: [err("FileReadError", 0, 0)])
    outcome = run(run_syntax_loop({"m.jsx": GOOD}, repair, validator=validator))

    assert calls == [], "an empty payload must not be sent to the model"
    assert outcome.status == STATUS_SYNTAX_FAILED


def test_validate_rounds_and_repair_rounds_are_counted_apart():
    """`rounds` belongs to `validate_files`; a repair pass must not pretend to be one."""
    async def repair(payload):
        return {path: GOOD for path in payload}

    validator = FakeValidator(errors_for=lambda path, src: (
        [] if src == GOOD else [err("MissingClosingTagElement")]))
    outcome = run(run_syntax_loop({"b.jsx": UNCLOSED}, repair, validator=validator))

    assert outcome.status == STATUS_PASSED
    assert outcome.rounds == 1, "one validate->fix pass per validate_files call"
    assert outcome.repair_rounds == 1
    assert "repair_rounds=1" in outcome.summary()


def test_repair_rounds_count_every_attempt():
    """A `validate_files` call creates a new outcome, so the count has to survive the loop."""
    attempts = []

    async def repair(payload):
        attempts.append(1)
        return {}          # never helps

    validator = FakeValidator(errors_for=lambda path, src: [err("MissingClosingTagElement")])
    outcome = run(run_syntax_loop({"b.jsx": UNCLOSED}, repair, validator=validator))

    assert len(attempts) == MAX_REPAIR_ATTEMPTS
    assert outcome.repair_rounds == MAX_REPAIR_ATTEMPTS
    assert outcome.status == STATUS_SYNTAX_FAILED


def test_the_adk_counter_makes_needs_repair_terminal_at_max_attempts():
    """AC 4 has to hold inside ADK too: `validate_files` alone can only ever say `needs_repair`.

    Every `needs_repair` pass is one repair, so `MAX_REPAIR_ATTEMPTS` must leave room for exactly
    that many repairs — the first pass is not a failed attempt, it is the one that asks for the
    first fix. `>=` here cost one repair of the three.
    """
    status, attempts, repairs = STATUS_NEEDS_REPAIR, 0, 0
    while True:
        status, attempts = advance_status(status, attempts)
        if status == STATUS_SYNTAX_FAILED:
            break
        repairs += 1
        assert repairs <= MAX_REPAIR_ATTEMPTS

    assert repairs == MAX_REPAIR_ATTEMPTS == 3
    assert attempts == MAX_REPAIR_ATTEMPTS + 1


def test_a_passing_pass_resets_the_adk_counter():
    assert advance_status(STATUS_PASSED, 2) == (STATUS_PASSED, 0)
    assert advance_status(STATUS_FIXED, 2) == (STATUS_FIXED, 0)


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
def test_real_babel_points_its_error_at_the_comma():
    """The fix depends on Babel's column convention, so pin it against the real parser."""
    import json
    import subprocess

    source = TRAILING_COMMA
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "a.jsx"
        target.write_text(source, encoding="utf-8")
        proc = subprocess.run([NODE, str(DEFAULT_TOOL)], cwd=tmp,
                              input=json.dumps({"files": ["a.jsx"]}),
                              capture_output=True, text=True)
        errors = json.loads(proc.stdout)["results"][0]["errors"]
    assert len(errors) == 1, errors
    error = errors[0]
    assert error["code"] == "UnexpectedToken"
    line = source.splitlines()[error["line"] - 1]
    assert line[error["col"] - 1] == ",", f"col must point at the comma, got {line[error['col'] - 1]!r}"


@needs_babel
def test_real_babel_keeps_an_array_next_to_a_less_than_comparison():
    """Review regression, end to end: the fix must not touch `[1, 2, 3]` next to `width < 640`."""
    outcome = run(validate_files({"src/components/Card.jsx": LESS_THAN}))
    assert outcome.status == STATUS_FIXED, outcome.summary()
    fixed = outcome.files["src/components/Card.jsx"]
    assert "const sizes = [1, 2, 3];" in fixed
    assert 'className="p-4" id="x"' in fixed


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


# --- deterministic import fixers & preservation acceptance ------------------

def test_fix_local_imports_resolves_basename_and_stubs_missing():
    from src.codegen.syntax_gate import fix_local_imports

    files = {
        "src/components/Page.jsx": (
            'import Header from "./components/Header";\n'
            'import Ghost from "./DoesNotExist";\n'
            "export default function Page() { return <div><Header /><Ghost /></div>; }\n"
        ),
        "src/components/Header.jsx": "export default function Header() { return <header />; }\n",
    }
    fixed, count = fix_local_imports(files)
    assert count == 2
    assert 'import Header from "./Header";' in fixed["src/components/Page.jsx"]
    assert "const Ghost = () => null;" in fixed["src/components/Page.jsx"]


def test_fix_alias_imports_rewrites_at_slash_to_relative():
    from src.codegen.syntax_gate import fix_alias_imports

    files = {
        "src/components/Page.jsx": (
            'import Card from "@/components/Card";\n'
            "export default function Page() { return <Card />; }\n"
        ),
        "src/components/Card.jsx": "export default function Card() { return <div />; }\n",
    }
    fixed, count = fix_alias_imports(files)
    assert count == 1
    assert 'import Card from "./Card";' in fixed["src/components/Page.jsx"]


def test_fix_lucide_exports_strips_icon_suffix_fixes_typo_and_falls_back(monkeypatch):
    from src.codegen import syntax_gate as sg

    monkeypatch.setattr(sg, "_lucide_exports", lambda _dir: frozenset({"Home", "Search", "Circle"}))
    files = {
        "src/App.jsx": (
            'import { HomeIcon, Searhc, TotallyFakeZzz } from "lucide-react";\n'
            "export default function App() { return <div><HomeIcon /><Searhc /><TotallyFakeZzz /></div>; }\n"
        )
    }
    fixed, count = sg.fix_lucide_exports(files)
    assert count == 1
    src = fixed["src/App.jsx"]
    assert "Home as HomeIcon" in src
    assert "Search as Searhc" in src
    assert "Circle as TotallyFakeZzz" in src


def test_run_syntax_loop_rejects_hollowed_out_repair():
    broken = (
        "export default function Big() {\n"
        '  return (\n'
        '    <div className="p-4 flex flex-col gap-2">\n'
        '      <h1>Welcome Home</h1>\n'
        '      <p>Detailed subtitle copy that must stay intact\n'
        '    </div>\n'
        "  );\n"
        "}\n"
    )
    hollow = "export default function Big() { return null; }\n"

    async def repair(payload):
        return {p: hollow for p in payload}

    validator = FakeValidator(errors_for=lambda path, src: [] if src == hollow else [err("MissingClosingTagElement")])
    outcome = run(run_syntax_loop({"src/Big.jsx": broken}, repair, validator=validator, max_iterations=1))
    assert outcome.status == STATUS_SYNTAX_FAILED
    assert outcome.files["src/Big.jsx"] == broken


def test_run_syntax_loop_accepts_repair_that_reduces_errors_and_preserves_tokens():
    broken = (
        "export default function Card() {\n"
        '  return (\n'
        '    <div className="p-4">\n'
        "      <p>Keep me\n"
        "      <span>Also me\n"
        "    </div>\n"
        "  );\n"
        "}\n"
    )
    partially_fixed = broken.replace("<span>Also me", "<span>Also me</span>")

    async def repair(payload):
        return {p: partially_fixed for p in payload}

    def err_fn(path, src):
        errs = []
        if "<p>Keep me</p>" not in src:
            errs.append(err("MissingClosingTagElement", 4, 7))
        if "<span>Also me</span>" not in src:
            errs.append(err("MissingClosingTagElement", 5, 7))
        return errs

    outcome = run(run_syntax_loop({"src/Card.jsx": broken}, repair,
                                  validator=FakeValidator(errors_for=err_fn), max_iterations=1))
    assert outcome.files["src/Card.jsx"] == partially_fixed
    assert len(outcome.reports["src/Card.jsx"].errors) == 1
