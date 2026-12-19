"""
ISSUE-035 (GitHub #36): JSXValidatorAgent — syntax gate with classification and auto-fix.
(the backlog calls this file `src/codegen/syntax_gate.py`, hence the name)

Runs `tools/babel_validate.js` over a batch of generated files, decides which errors a string
edit can fix and which need the model (ISSUE-036's RepairAgent), applies the cheap fixes itself,
and reports a terminal status for the ADK loop.

What Babel actually reports (measured on @babel/parser 7.x, `errorRecovery: true`):

    MissingClosingTagElement   <div><p>x</div>      -> needs the model
    UnterminatedJsxContent     <div><p>hi</div>     -> needs the model
    UnterminatedString         className="p-4       -> needs the model
    UnexpectedToken            <a b="1", c="2">     -> depends on the source at (line, col)
    FileReadError              file does not exist  -> not a code problem at all

Two things the issue text assumed are false and are handled here explicitly:

  * missing semicolons are **not** errors in JavaScript (ASI inserts them), so Babel never reports
    them and there is nothing to auto-fix;
  * a trailing comma between JSX attributes is reported as a *generic* `UnexpectedToken`, so the
    reason code alone cannot classify it — the source has to be inspected. What is inspected is
    the **error's own column**: on @babel/parser 7.x `col` is 1-based and points at the offending
    token, so `col - 1` is the comma itself (measured on `<div a="1", b="2">`, on a comma at the
    end of a line, and on `<div a="1",>`). Scanning the whole file for "commas at tag level"
    instead was a real bug: `const small = width < 640` opens a "tag" as far as a scanner is
    concerned, and the commas of `const sizes = [1, 2, 3]` were deleted, corrupting working code.
    Only the comma Babel points at is ever removed.

The gate also passes files that will fail at render (no `export default`, `class=` instead of
`className`, an empty file). Those are not syntax errors and are deliberately out of scope here;
`src.codegen.fanout` repairs the missing export, and a semantic pass is a separate issue.

Everything is plain Python so it can be tested without ADK; `JSXValidatorAgent` in `adk_agents.py`
is the thin wrapper that moves session state in and out.
"""

import asyncio
import json
import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from configs.config import MAX_REPAIR_ATTEMPTS
from src.codegen.import_gate import (IMPORT_CODES, REASON_UNRESOLVED_IMPORT, check_imports,
                                     shim_unresolved_imports)

log = logging.getLogger(__name__)

# --- Babel reason codes -------------------------------------------------------

REASON_MISSING_CLOSING_TAG = "MissingClosingTagElement"
REASON_UNTERMINATED_JSX = "UnterminatedJsxContent"
REASON_UNTERMINATED_STRING = "UnterminatedString"
REASON_UNEXPECTED_TOKEN = "UnexpectedToken"
REASON_FILE_READ = "FileReadError"

# Codes a string edit cannot fix: the structure of the element itself is wrong.
NEEDS_MODEL_CODES = frozenset({
    REASON_MISSING_CLOSING_TAG, REASON_UNTERMINATED_JSX, REASON_UNTERMINATED_STRING,
})

DEFAULT_TOOL = Path(__file__).resolve().parents[2] / "tools" / "babel_validate.js"

STATUS_PASSED = "passed"
STATUS_FIXED = "auto_fixed"
STATUS_NEEDS_REPAIR = "needs_repair"
STATUS_SYNTAX_FAILED = "syntax_failed"

AUTO_FIXABLE = "auto_fixable"
NEEDS_MODEL = "needs_model"
UNRECOVERABLE = "unrecoverable"

# Per-file final status, the words the backlog uses.
FILE_OK = "ok"
FILE_AUTO_FIXED = "auto_fixed"
FILE_REPAIRED = "repaired"
FILE_SYNTAX_FAILED = "syntax_failed"
FILE_MISSING = "missing"


class BabelToolError(RuntimeError):
    """The tool itself failed (bad stdin, missing node, unreadable script) — not a syntax error."""


# --- running the tool ---------------------------------------------------------

async def run_babel_validator(paths: Sequence[str], *, node: str = "node",
                             tool: Optional[Path] = None, cwd: Optional[str] = None,
                             timeout: float = 120.0) -> Dict[str, List[Dict[str, Any]]]:
    """`{path: [errors]}` for every file. Paths are used as given, so they must be readable from
    `cwd` (the tool resolves them against its working directory)."""
    if not paths:
        # The tool refuses an empty batch with exit 2 by design; a validator that was handed no
        # files has nothing to fail.
        return {}
    tool = Path(tool or DEFAULT_TOOL)
    proc = await asyncio.create_subprocess_exec(
        node, str(tool), cwd=cwd,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(json.dumps({"files": list(paths)}).encode()),
                                          timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        raise BabelToolError(f"babel_validate.js did not finish within {timeout:.0f}s") from None

    if proc.returncode == 2:
        raise BabelToolError(f"babel_validate.js rejected the request: {err.decode().strip()}")
    if proc.returncode not in (0, 1):
        raise BabelToolError(f"babel_validate.js crashed (exit {proc.returncode}): {err.decode().strip()}")

    try:
        payload = json.loads(out.decode() or "{}")
    except json.JSONDecodeError as exc:
        raise BabelToolError(f"babel_validate.js returned invalid JSON: {exc}") from None
    return {r["file"]: r.get("errors") or [] for r in payload.get("results", [])}


# --- classification -----------------------------------------------------------

def _line(source: str, number: int) -> str:
    lines = source.splitlines()
    if 1 <= number <= len(lines):
        return lines[number - 1]
    return ""


def _starts_tag(source: str, i: int) -> bool:
    """`<` opens a JSX tag only if a name, a fragment or a closing slash follows it.

    `width < 640` has a space after `<`, so it is a comparison, not a tag. This is the guard that
    keeps the structural scan (no error positions available) from wandering into normal JS.
    """
    if source[i] != "<":
        return False
    nxt = source[i + 1:i + 2]
    return nxt != "" and (nxt.isalpha() or nxt in "_$/>" or nxt == ">")


def _tag_state(source: str, offset: int) -> Tuple[bool, int, Optional[str]]:
    """`(in_tag, braces, in_string)` just before `offset` — the state a comma sits in."""
    in_string: Optional[str] = None
    braces = 0
    in_tag = False
    i = 0
    while i < offset and i < len(source):
        char = source[i]
        if in_string:
            if char == "\\":
                i += 2
                continue
            if char == in_string:
                in_string = None
        elif char in "\"'`":
            in_string = char
        elif char == "<" and not in_tag and _starts_tag(source, i):
            in_tag = True
            braces = 0
        elif char == ">":
            if in_tag and braces == 0:
                in_tag = False
        elif in_tag and char == "{":
            braces += 1
        elif in_tag and char == "}":
            braces = max(0, braces - 1)
        i += 1
    return in_tag, braces, in_string


def _attribute_comma_offset(source: str, error: Dict[str, Any]) -> Optional[int]:
    """Absolute offset of the comma this error points at, or None.

    Babel's `col` is 1-based and, measured on @babel/parser 7.x, points **at** the offending
    token, so the candidate is `col - 1`. The backup is `col - 2` — the comma a parser would name
    if it reported the position *after* the comma — and the character there has to be a comma
    either way: nothing is ever removed on a guess.
    """
    line_number = error.get("line") or 0
    col = error.get("col") or 0
    if line_number < 1 or col < 1:
        return None
    lines = source.splitlines(keepends=True)
    if line_number > len(lines):
        return None
    base = sum(len(line) for line in lines[:line_number - 1])
    text = lines[line_number - 1]
    for candidate in (col - 1, col - 2):
        if 0 <= candidate < len(text) and text[candidate] == ",":
            offset = base + candidate
            in_tag, braces, in_string = _tag_state(source, offset)
            # Tag level, not inside `{...}` and not inside a string: the only places a comma is
            # an attribute separator. A comma in `<div a={f(1), b}>` belongs to the expression.
            return offset if in_tag and braces == 0 and in_string is None else None
    return None


def comma_offsets(source: str, errors: Iterable[Dict[str, Any]]) -> List[int]:
    """Absolute offsets of every comma the errors point at, ascending, deduplicated."""
    found = set()
    for error in errors:
        if error.get("code") != REASON_UNEXPECTED_TOKEN:
            continue
        offset = _attribute_comma_offset(source, error)
        if offset is not None:
            found.add(offset)
    return sorted(found)


def _has_attribute_comma(source: str) -> bool:
    """True when a comma sits where a JSX attribute separator belongs — a *guess*, see
    `fix_attribute_commas`: it is only for callers that have no error positions at hand."""
    in_string: Optional[str] = None
    braces = 0
    in_tag = False
    i = 0
    while i < len(source):
        char = source[i]
        if in_string:
            if char == in_string:
                in_string = None
        elif char in "\"'`":
            in_string = char
        elif char == "<" and not in_tag and _starts_tag(source, i):
            in_tag = True
            braces = 0
        elif char == ">":
            if in_tag and braces == 0:
                in_tag = False
        elif in_tag and char == "{":
            braces += 1
        elif in_tag and char == "}":
            braces = max(0, braces - 1)
        elif char == "," and in_tag and braces == 0:
            return True
        i += 1
    return False


def classify_error(error: Dict[str, Any], source: str) -> str:
    """`auto_fixable` | `needs_model` | `unrecoverable` for one Babel error entry."""
    code = error.get("code")
    if code == REASON_FILE_READ:
        return UNRECOVERABLE
    if code in NEEDS_MODEL_CODES:
        return NEEDS_MODEL
    if code == REASON_UNRESOLVED_IMPORT:
        # An unknown UI library that only supplies components is fixed by inlining fallbacks; any
        # other unresolved import (hooks, namespaces, aliases) needs the model.
        return AUTO_FIXABLE if error.get("shim") else NEEDS_MODEL
    if code == REASON_UNEXPECTED_TOKEN:
        # A trailing comma between attributes is the one generic UnexpectedToken that a string
        # edit can fix. The decision is made on the error's own position, never on "does the file
        # contain a comma in a tag-like place" — that question is what corrupted files.
        return AUTO_FIXABLE if _attribute_comma_offset(source, error) is not None else NEEDS_MODEL
    return NEEDS_MODEL  # unknown code: never guess with the model's source


def classify_file(errors: Iterable[Dict[str, Any]], source: str) -> str:
    """The file's overall class: worst-of the individual errors."""
    kinds = {classify_error(e, source) for e in errors}
    if not kinds:
        return STATUS_PASSED
    for kind in (UNRECOVERABLE, NEEDS_MODEL, AUTO_FIXABLE):
        if kind in kinds:
            return kind
    return NEEDS_MODEL


# --- auto-fixes ---------------------------------------------------------------

def _remove_commas_at(source: str, offsets: Iterable[int]) -> Tuple[str, int]:
    """Delete exactly the commas at `offsets`. Returns (source, count_removed)."""
    skip = {o for o in offsets if 0 <= o < len(source) and source[o] == ","}
    if not skip:
        return source, 0
    out: List[str] = []
    removed = 0
    i = 0
    while i < len(source):
        if i in skip:
            removed += 1
            # `<a b="1", c="2">` -> `<a b="1" c="2">`: the comma was the separator, so one space
            # must take its place (dropping it yields `b="1"c="2"`, which does not parse).
            i += 1
            j = i
            while j < len(source) and source[j] in " \t":
                j += 1
            if j < len(source) and source[j] not in "\r\n" and out and not out[-1].isspace():
                out.append(" ")
            i = j
            continue
        out.append(source[i])
        i += 1
    return "".join(out), removed


def fix_attribute_commas(source: str,
                          errors: Optional[Iterable[Dict[str, Any]]] = None) -> Tuple[str, int]:
    """Remove a comma that separates JSX attributes. Returns (source, count_removed).

    With `errors` — the path `validate_files` always takes — only the commas those errors point
    at are removed, so a comma anywhere else in the file is untouchable.

    Without them the file is scanned structurally, which can only ever be a guess: a `<` in
    `const small = width < 640` is not a tag, and no scanner can be sure. Keep this form for
    `apply_auto_fixes` and unit tests; never for a file that is about to be shipped.
    """
    if errors is not None:
        return _remove_commas_at(source, comma_offsets(source, errors))
    out: List[str] = []
    removed = 0
    in_string: Optional[str] = None
    braces = 0
    in_tag = False
    i = 0
    while i < len(source):
        char = source[i]
        if in_string:
            out.append(char)
            if char == in_string and source[i - 1] != "\\":
                in_string = None
            i += 1
            continue
        if char in "\"'`":
            in_string = char
        elif char == "<":
            if not in_tag:
                in_tag = True
                braces = 0
        elif char == ">":
            if in_tag and braces == 0:
                in_tag = False
        elif in_tag and char == "{":
            braces += 1
        elif in_tag and char == "}":
            braces = max(0, braces - 1)
        elif char == "," and in_tag and braces == 0:
            removed += 1
            # `<a b="1", c="2">` -> `<a b="1" c="2">`: the comma becomes the separator, so one
            # space must take its place (dropping it yields `b="1"c="2"`, which does not parse).
            i += 1
            j = i
            while j < len(source) and source[j] in " \t":
                j += 1
            if j < len(source) and source[j] not in "\r\n" and out and not out[-1].isspace():
                out.append(" ")
            i = j
            continue
        out.append(char)
        i += 1
    return "".join(out), removed


# --- the batch ----------------------------------------------------------------

@dataclass
class FileReport:
    path: str
    errors: List[Dict[str, Any]] = field(default_factory=list)
    classification: str = STATUS_PASSED
    fixed: bool = False
    repaired: bool = False
    rounds: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def missing(self) -> bool:
        return any(e.get("code") == REASON_FILE_READ for e in self.errors)

    @property
    def status(self) -> str:
        """`ok` | `auto_fixed` | `repaired` | `syntax_failed` | `missing`."""
        if self.missing:
            return FILE_MISSING
        if self.errors:
            return FILE_SYNTAX_FAILED
        if self.repaired:
            return FILE_REPAIRED
        if self.fixed:
            return FILE_AUTO_FIXED
        return FILE_OK

    def messages(self) -> List[str]:
        return [f"{e.get('line')}:{e.get('col')} {e.get('code')}: {e.get('message')}"
                for e in self.errors]


@dataclass
class ValidationOutcome:
    status: str
    files: Dict[str, str]
    reports: Dict[str, FileReport] = field(default_factory=dict)
    rounds: int = 0          # validate->fix passes inside one `validate_files` call
    repair_rounds: int = 0   # repair attempts `run_syntax_loop` made on top of those

    @property
    def passed(self) -> bool:
        return self.status in (STATUS_PASSED, STATUS_FIXED)

    @property
    def needs_repair(self) -> bool:
        return self.status == STATUS_NEEDS_REPAIR

    def failing(self) -> Dict[str, FileReport]:
        """Everything the loop still has to account for: broken, or unreadable."""
        return {p: r for p, r in self.reports.items() if r.classification in (NEEDS_MODEL, UNRECOVERABLE)}

    def repairable(self) -> Dict[str, FileReport]:
        """Only the files a model can actually help with.

        `unrecoverable` means `FileReadError`: there is no source at all, so a repair payload
        would carry `code: ""` and the model would invent a whole component and "fix" it. Those
        files stay `missing` and are never handed to the RepairAgent.
        """
        return {p: r for p, r in self.reports.items() if r.classification == NEEDS_MODEL}

    def repair_payload(self) -> Dict[str, Any]:
        """What ISSUE-036 needs: the current source of each *repairable* file plus its errors."""
        return {p: {"code": self.files.get(p, ""), "errors": r.errors, "messages": r.messages()}
                for p, r in self.repairable().items()}

    def summary(self) -> str:
        parts = [f"{len(self.files)} file(s)", f"status={self.status}", f"rounds={self.rounds}"]
        if self.repair_rounds:
            parts.append(f"repair_rounds={self.repair_rounds}")
        broken = [p for p, r in self.reports.items() if not r.ok]
        if broken:
            parts.append("failing: " + ", ".join(sorted(broken)))
        return " | ".join(parts)


async def validate_files(files: Dict[str, str], *, validator: Optional[Callable[..., Awaitable]] = None,
                        node: str = "node", tool: Optional[Path] = None,
                        max_rounds: int = 2, autofix: bool = True,
                         check_import_targets: bool = True) -> ValidationOutcome:
    """Validate a batch, auto-fix what a string edit can fix, and report what needs the model.

    files:      {relative path: jsx source}. Paths are preserved exactly, so `src/App.jsx` stays
                `src/App.jsx` in the reports and in the returned content.
    validator:  injected `async (paths, cwd=...) -> {path: [errors]}`; defaults to the Node tool.
    max_rounds: how many validate->fix passes to run before giving up (default 2: fix, re-check).
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")
    validator = validator or run_babel_validator
    content = dict(files)
    reports = {path: FileReport(path=path) for path in content}
    autofixed: set = set()
    outcome = ValidationOutcome(status=STATUS_PASSED, files=content, reports=reports)

    if not content:
        return outcome  # nothing generated, nothing to validate: the loop exits immediately

    with tempfile.TemporaryDirectory(prefix="mirror-ui-validate-") as workdir:
        for round_number in range(1, max_rounds + 1):
            outcome.rounds = round_number
            for path, source in content.items():
                target = Path(workdir) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(source, encoding="utf-8")

            result = await validator(list(content), cwd=workdir)
            any_fixed = False
            for path, source in list(content.items()):
                errors = list(result.get(path) or [])
                if check_import_targets and not any(e.get("code") == REASON_FILE_READ for e in errors):
                    errors.extend(check_imports(path, source, content))
                report = reports[path]
                report.errors = errors
                report.rounds = round_number
                report.classification = classify_file(errors, source)
                if not errors:
                    report.classification = STATUS_PASSED
                    # "fixed" means *we* edited this file, not "it happened to be clean in round 2".
                    report.fixed = path in autofixed
                    continue
                if report.classification == AUTO_FIXABLE and autofix:
                    fixed_source, removed = fix_attribute_commas(source, errors)
                    if any(e.get("code") in IMPORT_CODES for e in errors):
                        fixed_source, shimmed = shim_unresolved_imports(fixed_source)
                        removed += len(shimmed)
                        if shimmed:
                            log.info("%s: inlined fallbacks for uninstalled package(s) %s", path, shimmed)
                    if removed and fixed_source != source:
                        content[path] = fixed_source
                        autofixed.add(path)
                        any_fixed = True
                        log.info("%s: removed %d JSX attribute comma(s)", path, removed)
                        continue  # re-validated next round
            if not any_fixed:
                break

    # Final classification of whatever is still broken.
    still_broken = {p: r for p, r in reports.items() if r.errors}
    if not still_broken:
        fixed_any = any(r.fixed for r in reports.values())
        outcome.status = STATUS_FIXED if fixed_any else STATUS_PASSED
    elif any(r.classification in (NEEDS_MODEL, UNRECOVERABLE) for r in still_broken.values()):
        outcome.status = STATUS_NEEDS_REPAIR
    else:
        outcome.status = STATUS_SYNTAX_FAILED
    outcome.files = content
    return outcome


def advance_status(status: str, attempts: int,
                   *, max_attempts: int = MAX_REPAIR_ATTEMPTS) -> Tuple[str, int]:
    """One validator pass in the ADK loop -> `(status, attempts)`.

    The plain-Python loop counts its own attempts, so it reaches `syntax_failed` on its own. The
    ADK path calls `validate_files` once per pass and cannot count anything by itself: a file the
    model never fixes would report `needs_repair` until the `LoopAgent` hits *its* iteration
    limit, and the status the caller sees would still be `needs_repair`. So the counter lives in
    session state and `needs_repair` bumps it; once `MAX_REPAIR_ATTEMPTS` repairs have been asked
    for and the file is *still* broken, it is declared `syntax_failed` — the terminal status the
    caller is promised. Three attempts means three repairs: the first `needs_repair` pass is the
    one that produces the first repair, not a failed attempt.
    """
    if status != STATUS_NEEDS_REPAIR:
        return status, 0
    attempts += 1
    # `attempts` counts passes that ended in `needs_repair`, and each of those triggers a repair.
    # The first pass has not had a repair yet, so the file is only out of attempts *after* the
    # max_attempts-th one: `>` not `>=`, otherwise three allowed repairs become two.
    if attempts > max_attempts:
        return STATUS_SYNTAX_FAILED, attempts
    return STATUS_NEEDS_REPAIR, attempts


# The backlog's names for the same four operations (ISSUE-035 "suggested shape").
run_babel = run_babel_validator
classify = classify_error
apply_auto_fixes = fix_attribute_commas


async def run_syntax_loop(files: Dict[str, str], repair: Optional[Callable[[Dict[str, Any]], Awaitable[Dict[str, str]]]] = None,
                          *, max_iterations: int = MAX_REPAIR_ATTEMPTS,
                          **validate_kwargs) -> ValidationOutcome:
    """Validate, hand the failures to `repair`, validate again — the ISSUE-035 loop.

    repair:     `async (repair_payload) -> {path: corrected source}`; None means "no RepairAgent
                wired yet", so a failing batch simply reports `needs_repair`.
    max_iterations: repair attempts before the loop gives up and reports `syntax_failed`, which is
                the status that reaches the caller after ISSUE-036 has failed to fix a file.
    """
    if max_iterations < 0:
        raise ValueError("max_iterations must be >= 0")
    outcome = await validate_files(files, **validate_kwargs)
    iterations = 0
    exhausted = False   # no repairable file left: nothing further to try
    while outcome.needs_repair and repair is not None and iterations < max_iterations:
        iterations += 1
        payload = outcome.repair_payload()
        if not payload:
            # Only `missing` files left: no source to patch, so no repair can help. The status
            # below turns this into `syntax_failed` instead of looping on an empty payload.
            log.warning("nothing repairable in %s", sorted(outcome.failing()))
            exhausted = True
            break
        repaired = await repair(payload) or {}
        content = dict(outcome.files)
        changed = set()
        for path, source in repaired.items():
            if path in content and isinstance(source, str) and source.strip() \
                    and source != content[path]:
                content[path] = source
                changed.add(path)
        outcome = await validate_files(content, **validate_kwargs)
        # Each `validate_files` call starts a fresh outcome, so the attempt count comes from the
        # loop, not from the object it just replaced.
        outcome.repair_rounds = iterations
        for path in changed:
            report = outcome.reports.get(path)
            if report is not None and report.ok:
                report.repaired = True
    if outcome.needs_repair and (repair is None or exhausted or iterations >= max_iterations):
        # Nothing left to try: a file that survives every repair attempt ends the loop here.
        outcome.status = STATUS_SYNTAX_FAILED
    return outcome


validate_and_repair = run_syntax_loop
