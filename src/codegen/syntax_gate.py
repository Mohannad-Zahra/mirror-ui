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
import posixpath
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from configs.config import MAX_REPAIR_ATTEMPTS
from src.codegen.import_gate import (IMPORT_CODES, REASON_UNRESOLVED_EXPORT,
                                     REASON_UNRESOLVED_IMPORT, REASON_UNRESOLVED_LOCAL,
                                     TEMPLATE_DIR, _lucide_exports, check_imports,
                                     parse_imports, shim_unresolved_imports)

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
    if code == REASON_UNRESOLVED_LOCAL:
        # Wrong relative paths or missing local component files can be fixed deterministically by
        # basename resolution or local fallback stub injection.
        return AUTO_FIXABLE
    if code == REASON_UNRESOLVED_EXPORT:
        # Unknown lucide-react icon exports can be mapped to the closest valid export (or Circle).
        return AUTO_FIXABLE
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


# --- deterministic import fixers ---------------------------------------------

def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _closest_lucide_export(name: str, exports: Iterable[str]) -> str:
    export_set = set(exports)
    if name in export_set:
        return name
    stripped = name[:-4] if name.endswith("Icon") and len(name) > 4 else name
    if stripped in export_set:
        return stripped
    low_map = {e.lower(): e for e in export_set}
    if name.lower() in low_map:
        return low_map[name.lower()]
    if stripped.lower() in low_map:
        return low_map[stripped.lower()]
    target = stripped.lower()
    best_name = ""
    best_dist = 3  # accept only distance <= 2
    for candidate in export_set:
        if abs(len(candidate) - len(stripped)) > 2:
            continue
        dist = _levenshtein(target, candidate.lower())
        if dist < best_dist:
            best_dist = dist
            best_name = candidate
            if dist == 1:
                break
    if best_name:
        return best_name
    return "Circle" if "Circle" in export_set else next(iter(sorted(export_set)), "Circle")


def _build_basename_index(files: Iterable[str]) -> Dict[str, List[str]]:
    index: Dict[str, List[str]] = {}
    for f in files:
        norm = f.replace("\\", "/")
        stem = posixpath.splitext(posixpath.basename(norm))[0]
        index.setdefault(stem, []).append(norm)
    return index


def _relative_spec(from_file: str, to_file: str) -> str:
    rel = posixpath.relpath(to_file.replace("\\", "/"), posixpath.dirname(from_file.replace("\\", "/")) or ".")
    if not rel.startswith("."):
        rel = "./" + rel
    for ext in (".jsx", ".js", ".tsx", ".ts"):
        if rel.endswith(ext):
            return rel[:-len(ext)]
    return rel


def fix_alias_imports(files: Dict[str, str]) -> Tuple[Dict[str, str], int]:
    """Rewrite ``@/`` path alias imports to relative paths when they match a generated file."""
    fixed_files = dict(files)
    total = 0
    known = {f.replace("\\", "/") for f in files}
    basename_idx = _build_basename_index(known)
    suffixes = ("", ".jsx", ".js", ".tsx", ".ts", "/index.jsx", "/index.js", "/index.tsx")

    for path, source in list(fixed_files.items()):
        refs = parse_imports(source)
        edits: List[Tuple[int, int, str]] = []
        for ref in refs:
            if not ref.spec.startswith("@/"):
                continue
            tail = ref.spec[2:]
            target = None
            for base in (f"src/{tail}", tail):
                for sfx in suffixes:
                    cand = f"{base}{sfx}"
                    if cand in known:
                        target = cand
                        break
                if target:
                    break
            if target is None:
                stem = posixpath.splitext(posixpath.basename(tail))[0]
                matches = basename_idx.get(stem) or []
                if len(matches) == 1:
                    target = matches[0]
            if target is None:
                continue
            new_spec = _relative_spec(path, target)
            snippet = source[ref.start:ref.end]
            replaced = snippet.replace(ref.spec, new_spec, 1)
            if replaced != snippet:
                edits.append((ref.start, ref.end, replaced))
        if edits:
            out = source
            for start, end, repl in sorted(edits, key=lambda e: e[0], reverse=True):
                out = out[:start] + repl + out[end:]
            fixed_files[path] = out
            total += len(edits)
    return fixed_files, total


def fix_local_imports(files: Dict[str, str]) -> Tuple[Dict[str, str], int]:
    """Resolve wrong relative imports by basename against `files`, or inject a local stub."""
    fixed_files = dict(files)
    total = 0
    known = {f.replace("\\", "/") for f in files}
    basename_idx = _build_basename_index(known)
    suffixes = ("", ".jsx", ".js", ".tsx", ".ts", ".json", "/index.jsx", "/index.js", "/index.tsx")

    def _exists(importer: str, spec: str) -> bool:
        base = posixpath.normpath(posixpath.join(posixpath.dirname(importer.replace("\\", "/")), spec))
        return any(f"{base}{sfx}" in known for sfx in suffixes)

    for path, source in list(fixed_files.items()):
        refs = parse_imports(source)
        edits: List[Tuple[int, int, str]] = []
        for ref in refs:
            if not ref.is_relative:
                continue
            ext = posixpath.splitext(ref.spec)[1]
            if ext and ext not in (".jsx", ".js", ".tsx", ".ts"):
                continue
            if _exists(path, ref.spec):
                continue
            stem = posixpath.splitext(posixpath.basename(ref.spec))[0]
            matches = [m for m in (basename_idx.get(stem) or []) if m != path.replace("\\", "/")]
            if matches:
                target = sorted(matches)[0]
                new_spec = _relative_spec(path, target)
                snippet = source[ref.start:ref.end]
                replaced = snippet.replace(ref.spec, new_spec, 1)
                if replaced != snippet:
                    edits.append((ref.start, ref.end, replaced))
            else:
                names = list(dict.fromkeys(ref.locals))
                if names:
                    stubs = "\n".join(f"const {n} = () => null;" for n in names)
                    repl = f'// mirror-ui: stubbed missing local import "{ref.spec}"\n{stubs}'
                else:
                    repl = f'// mirror-ui: removed missing local import "{ref.spec}"'
                edits.append((ref.start, ref.end, repl))
        if edits:
            out = source
            for start, end, repl in sorted(edits, key=lambda e: e[0], reverse=True):
                out = out[:start] + repl + out[end:]
            fixed_files[path] = out
            total += len(edits)
    return fixed_files, total


def fix_lucide_exports(files: Dict[str, str], *, template_dir: Optional[Path] = None) -> Tuple[Dict[str, str], int]:
    """Map hallucinated `lucide-react` icon imports to valid exports (fallback: `Circle`)."""
    exports = _lucide_exports(str(template_dir or TEMPLATE_DIR))
    if not exports:
        return dict(files), 0

    fixed_files = dict(files)
    total = 0
    for path, source in list(fixed_files.items()):
        refs = parse_imports(source)
        edits: List[Tuple[int, int, str]] = []
        for ref in refs:
            if ref.package != "lucide-react" or not ref.named:
                continue
            changed_any = False
            new_items: List[str] = []
            seen_locals: set = set()
            for imported, local in ref.named:
                mapped = _closest_lucide_export(imported, exports)
                if mapped != imported:
                    changed_any = True
                if local in seen_locals:
                    continue
                seen_locals.add(local)
                if mapped == local:
                    new_items.append(mapped)
                else:
                    new_items.append(f"{mapped} as {local}")
            if changed_any:
                repl = f'import {{ {", ".join(new_items)} }} from "{ref.spec}";'
                edits.append((ref.start, ref.end, repl))
        if edits:
            out = source
            for start, end, repl in sorted(edits, key=lambda e: e[0], reverse=True):
                out = out[:start] + repl + out[end:]
            fixed_files[path] = out
            total += len(edits)
    return fixed_files, total


def _token_retention(before: str, after: str) -> float:
    """Fraction of non-whitespace tokens from `before` still present in `after` (0.0 - 1.0)."""
    tok_before = re.findall(r"\S+", before)
    if not tok_before:
        return 1.0
    tok_after = Counter(re.findall(r"\S+", after))
    kept = 0
    for tok, count in Counter(tok_before).items():
        kept += min(count, tok_after.get(tok, 0))
    return kept / len(tok_before)


def _has_default_export(source: str) -> bool:
    return re.search(r"^\s*export\s+default\s+", source, re.M) is not None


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
            if autofix:
                alias_fixed, alias_count = fix_alias_imports(content)
                if alias_count:
                    for p, src in alias_fixed.items():
                        if src != content[p]:
                            content[p] = src
                            autofixed.add(p)
                    any_fixed = True
                local_fixed, local_count = fix_local_imports(content)
                if local_count:
                    for p, src in local_fixed.items():
                        if src != content[p]:
                            content[p] = src
                            autofixed.add(p)
                    any_fixed = True
                lucide_fixed, lucide_count = fix_lucide_exports(content)
                if lucide_count:
                    for p, src in lucide_fixed.items():
                        if src != content[p]:
                            content[p] = src
                            autofixed.add(p)
                    any_fixed = True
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
        prev_content = dict(outcome.files)
        prev_errors = {p: len(r.errors) for p, r in outcome.reports.items()}
        candidate = dict(prev_content)
        changed = set()
        for path, source in repaired.items():
            if path in candidate and isinstance(source, str) and source.strip() \
                    and source != candidate[path]:
                # Content-preservation guard: prevent the model from hollowing out JSX just to
                # reach zero parse errors.
                if _has_default_export(prev_content[path]) and not _has_default_export(source):
                    log.info("%s: repair rejected (dropped default export)", path)
                    continue
                retention = _token_retention(prev_content[path], source)
                if retention < 0.60:
                    log.info("%s: repair rejected (token retention %.2f < 0.60)", path, retention)
                    continue
                candidate[path] = source
                changed.add(path)
        if not changed:
            outcome.repair_rounds = iterations
            continue
        new_outcome = await validate_files(candidate, **validate_kwargs)
        # Error-reduction acceptance: keep a file's repair only if its error count strictly dropped.
        accepted_any = False
        merged = dict(prev_content)
        accepted_paths = set()
        for path in changed:
            before_n = prev_errors.get(path, 0)
            after_report = new_outcome.reports.get(path)
            after_n = len(after_report.errors) if after_report is not None else before_n
            if after_n < before_n:
                merged[path] = new_outcome.files[path]
                accepted_paths.add(path)
                accepted_any = True
            else:
                log.info("%s: repair rejected (errors %d -> %d)", path, before_n, after_n)
        if accepted_any:
            if accepted_paths == changed:
                outcome = new_outcome
            else:
                outcome = await validate_files(merged, **validate_kwargs)
            for path in accepted_paths:
                report = outcome.reports.get(path)
                if report is not None and report.ok:
                    report.repaired = True
        outcome.repair_rounds = iterations
    if outcome.needs_repair and (repair is None or exhausted or iterations >= max_iterations):
        # Nothing left to try: a file that survives every repair attempt ends the loop here.
        outcome.status = STATUS_SYNTAX_FAILED
    return outcome


validate_and_repair = run_syntax_loop
