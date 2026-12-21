"""
ISSUE-036 (GitHub #37): RepairAgent — LLM repair of the files the syntax gate rejected.

Input is one failing file plus the exact Babel errors for it; the model is asked to fix **only**
those errors and to leave every other line byte-identical. The reply is cleaned, sanity-checked
against the original (a repair that rewrites the file is not a repair), and handed back to
`src.codegen.syntax_gate` for re-validation.

Three guards, because a 3B–7B coder model happily rewrites a whole component when asked to close one
tag:

  1. **no change** — the model returned the file unchanged: a failed attempt, not a repair;
  2. **too much change** — `difflib` says more than `max_changed_ratio` of the lines moved
     (default 30%): the reply is rejected, because acceptance criterion 2 is "does not modify lines
     not implicated by the error";
  3. **out of scope** — with `enforce_window=True`, every changed line must be within
     `window` lines of a reported error, so a repair cannot quietly restyle the component.

A rejected reply counts as a failed attempt; that is exactly what `run_syntax_loop` expects, so a
model that keeps rewriting the file ends in `status="syntax_failed"` instead of shipping a page that
nobody reviewed.

No tool calls: the router refuses to build a tool-calling payload (ISSUE-032), and the prompt asks
for plain text.
"""

import difflib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from src.codegen.codegen_agent import clean_model_output
from src.codegen.llm_client import LLMResponse

log = logging.getLogger(__name__)

REPAIR_ROLE = "repair"
# Relaxed default so `syntax_gate.run_syntax_loop` governs acceptance via error-reduction +
# token-preservation; callers can still pass a stricter `max_changed_ratio` explicitly.
DEFAULT_MAX_CHANGED_RATIO = 0.85
DEFAULT_WINDOW = 3
# A percentage alone locks small files: fan-out produces many 3-6 line leaf components, where a
# single changed line is already 33% and a correct one-line fix was rejected. The floor is what
# makes a leaf component repairable at all.
MIN_CHANGED_LINES = 3

_NUMBERED = re.compile(r"^\s*(\d+)\s*[|:]\s?", re.M)

SYSTEM_PROMPT = (
    "You repair errors in React components. You are given one file and the exact errors for it "
    "(JSX parse errors, or imports that do not resolve).\n"
    "Rules:\n"
    "- Fix ONLY the errors listed. Change nothing else: no renaming, no reformatting, no "
    "comments, no 'improvements'.\n"
    "- For an import error: the package is not installed. Delete that import and replace what it "
    "supplied with plain HTML elements + Tailwind classes (or an installed package named in the "
    "error). Never add a package that is not named in the error.\n"
    "- Keep every line that is not implicated by an error byte-identical.\n"
    "- Return the complete corrected file as plain text: no markdown fences, no line numbers, no "
    "explanation before or after the code."
)


# --- prompt -------------------------------------------------------------------

def number_lines(source: str) -> str:
    """`1| ...` per line, so the model can match error line 12 to the right place."""
    lines = source.splitlines() or [""]
    width = len(str(len(lines)))
    return "\n".join(f"{i:>{width}}| {line}" for i, line in enumerate(lines, 1))


def strip_line_numbers(text: str) -> str:
    """Drop the numbering again if the model echoed it back (it often does)."""
    lines = text.splitlines()
    numbered = [line for line in lines if _NUMBERED.match(line)]
    if not numbered or len(numbered) < max(1, int(0.6 * len([l for l in lines if l.strip()]))):
        return text
    return "\n".join(_NUMBERED.sub("", line, count=1) for line in lines)


def build_repair_prompt(path: str, source: str, errors: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Chat messages for one repair call."""
    listed = []
    for e in errors:
        where = f"line {e.get('line')}" + (f", col {e.get('col')}" if e.get("col") else "")
        code = e.get("code") or "ParseError"
        listed.append(f"- {where}: {code}: {e.get('message', '')}".rstrip())
    if not listed:
        listed.append("- (no structured error given; the file does not parse as JSX)")

    user = (f"## File: {path}\n\n"
            f"## Errors (Babel)\n" + "\n".join(listed) + "\n\n"
            f"## File with line numbers\n```\n{number_lines(source)}\n```\n\n"
            "## Output\nReturn the complete corrected file, without the line numbers and without "
            "markdown fences.")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# --- checks -------------------------------------------------------------------

def _changed_blocks(before: str, after: str) -> List[Tuple[str, int, int, int, int]]:
    matcher = difflib.SequenceMatcher(a=before.splitlines(), b=after.splitlines(), autojunk=False)
    return [block for block in matcher.get_opcodes() if block[0] != "equal"]


def changed_line_numbers(before: str, after: str) -> List[int]:
    """1-based line numbers **of the original file** that differ.

    This is the numbering the scope window speaks: a line the model added has no original line
    number, so an insertion is reported as the line it was inserted after.
    """
    changed: List[int] = []
    for _tag, i1, i2, _j1, _j2 in _changed_blocks(before, after):
        changed.extend(range(i1 + 1, i2 + 1) or [i1 + 1])
    return changed


def changed_extent(before: str, after: str) -> int:
    """How many lines the repair really rewrote: the longer side of every changed block.

    Counting only original lines made an insertion cost exactly one line, so a model could paste
    twelve new lines into a 23-line file, score 0.04 and pass the guard. A block that adds 12 lines
    and removes none is 12 lines of change.
    """
    return sum(max(i2 - i1, j2 - j1)
               for _tag, i1, i2, j1, j2 in _changed_blocks(before, after))


def changed_ratio(before: str, after: str) -> float:
    """Share of the original lines the repair rewrote (0.0 — 1.0)."""
    total = max(len(before.splitlines()), 1)
    return min(1.0, changed_extent(before, after) / total)


def change_allowance(before: str, after: str, max_changed_ratio: float = DEFAULT_MAX_CHANGED_RATIO,
                     min_lines: int = MIN_CHANGED_LINES) -> Tuple[int, int, float]:
    """`(extent, allowed_lines, ratio)` for one repair — the numbers the guard decides on.

    `allowed_lines = max(ratio * lines, MIN_CHANGED_LINES)`: the percentage is the intent, the
    floor is what keeps a one-line fix on a three-line component acceptable.
    """
    total = max(len(before.splitlines()), 1)
    extent = changed_extent(before, after)
    allowed = max(max_changed_ratio * total, min_lines)
    return extent, allowed, min(1.0, extent / total)


def error_window(errors: Iterable[Dict[str, Any]], window: int = DEFAULT_WINDOW) -> set:
    allowed: set = set()
    for e in errors:
        line = int(e.get("line") or 0)
        if line:
            allowed.update(range(line - window, line + window + 1))
    return allowed


# --- one file -----------------------------------------------------------------

@dataclass
class RepairOutcome:
    path: str
    code: str
    accepted: bool
    reason: str = ""
    changed_ratio: float = 0.0
    changed_lines: List[int] = field(default_factory=list)
    changed_extent: int = 0

    @property
    def rejected(self) -> bool:
        return not self.accepted


async def repair_file(path: str, source: str, errors: Sequence[Dict[str, Any]],
                      chat: Callable[[List[Dict[str, str]]], Awaitable[Union[str, LLMResponse]]], *,
                      max_changed_ratio: Optional[float] = None,
                      min_changed_lines: int = MIN_CHANGED_LINES,
                      enforce_window: bool = False, window: int = DEFAULT_WINDOW) -> RepairOutcome:
    """Ask the model to repair one file and decide whether the answer is usable."""
    prompt = build_repair_prompt(path, source, errors)
    reply = await chat(prompt)
    if isinstance(reply, LLMResponse):
        raw = reply.text
        finish_reason = reply.finish_reason
    else:
        raw = str(reply)
        finish_reason = getattr(reply, "finish_reason", None)
    if finish_reason == "length":
        return RepairOutcome(path=path, code=source, accepted=False,
                             reason="repair output was truncated (finish_reason=length)")
    try:
        cleaned = strip_line_numbers(clean_model_output(raw))
    except ValueError as e:  # empty reply
        return RepairOutcome(path=path, code=source, accepted=False, reason=str(e))
    if not cleaned.strip():
        return RepairOutcome(path=path, code=source, accepted=False, reason="model returned empty code")

    ratio_limit = DEFAULT_MAX_CHANGED_RATIO if max_changed_ratio is None else max_changed_ratio
    extent, allowed, ratio = change_allowance(source, cleaned, ratio_limit,
                                              min_lines=min_changed_lines)
    changed = changed_line_numbers(source, cleaned)
    if cleaned.strip() == source.strip():
        return RepairOutcome(path, source, False, "the model returned the file unchanged",
                             ratio, changed, extent)
    if max_changed_ratio is not None and extent > allowed:
        return RepairOutcome(
            path, source, False,
            f"the repair rewrote {extent} line(s) ({ratio:.0%}, limit {max_changed_ratio:.0%} "
            f"or {min_changed_lines:g} lines, whichever is larger)",
            ratio, changed, extent)
    if enforce_window and changed:
        allowed_lines = error_window(errors, window)
        outside = sorted(set(changed) - allowed_lines)
        if outside:
            return RepairOutcome(
                path, source, False,
                f"the repair touched lines {outside[:5]} outside the error window (±{window})",
                ratio, changed, extent)

    return RepairOutcome(path, cleaned, True, "", ratio, changed, extent)


# --- batch adapter ------------------------------------------------------------

def make_repair(chat_for_role: Callable[[str], Callable[[List[Dict[str, str]]], Awaitable[Union[str, LLMResponse]]]], *,
                role: str = REPAIR_ROLE, max_changed_ratio: Optional[float] = None,
                enforce_window: bool = False, window: int = DEFAULT_WINDOW,
                on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None) -> Callable:
    """`repair` callable for `syntax_gate.run_syntax_loop`.

    payload: `{path: {"code": ..., "errors": [...]}}` (see `ValidationOutcome.repair_payload()`).
    Returns only the files whose repair was accepted; a rejected reply is simply absent, which the
    loop counts as a failed attempt and eventually reports as `syntax_failed`.
    """
    chat = chat_for_role(role)

    async def repair(payload: Dict[str, Any]) -> Dict[str, str]:
        fixed: Dict[str, str] = {}
        for path, item in payload.items():
            source = item.get("code") or ""
            errors = item.get("errors") or []
            outcome = await repair_file(path, source, errors, chat,
                                        max_changed_ratio=max_changed_ratio,
                                        enforce_window=enforce_window, window=window)
            if on_event:
                on_event("repair_accepted" if outcome.accepted else "repair_rejected",
                         {"path": path, "reason": outcome.reason, "changed_ratio": outcome.changed_ratio})
            if outcome.accepted:
                fixed[path] = outcome.code
            else:
                log.info("%s: repair rejected (%s)", path, outcome.reason)
        return fixed

    return repair
