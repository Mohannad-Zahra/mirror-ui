"""
ISSUE-043 (GitHub #44): write the winning candidate to disk and say what happened.

Everything before this point works in memory: the fan-out produces a `files` dict, the loop replaces
some of it, and the score that justified the replacement lives in session state. This is the module
that turns that into files a human can open, plus the one page of JSON that makes the run auditable.

Three decisions, each because the alternative fails quietly:

  * **The written files are the best candidate, not the last one.** A correction loop usually ends on
    a worse iteration than its best (the correction moved the page), so "write what is in
    `codegen_files`" ships the worst page of the run. The report says which iteration was written —
    `best_iteration` — so that a discrepancy between the score and what is on disk is a fact rather
    than a suspicion.

  * **A path from a model is not a path.** File names come from generated component names, so
    `../` in an "output path" is model output reaching the filesystem. `safe_relative` refuses
    absolute paths, drive letters and any path that resolves outside the output directory, and the
    refusal is a reported failure (`exit_code=1`) rather than a silently skipped file.

  * **`exit_code` is about the pipeline, not about disk.** 0 means a JSX snapshot was produced and
    the syntax gate passed at least once — which is exactly what the caller's shell script asks when
    it branches on `$?`. Files written with exit 1 is a legal outcome: it means "here is what we
    have, and it does not compile", which is more useful than an empty directory.

The report contains the four keys the issue asks for (`best_score`, `total_iterations`,
`components_generated`, `exit_code`) and a few that make it readable (`candidate_source`,
`stop_reason`, `missing_imports`, `warnings`, `files`).
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.codegen.syntax_gate import STATUS_FIXED, STATUS_PASSED

REPORT_FILENAME = "codegen_report.json"
DEFAULT_OUTPUT_DIR = "out/generated"

# Session-state keys written by ISSUE-042's planner. They are spelled out rather than imported so
# this module works on a tree where the loop has not run (or does not exist yet); a test keeps them
# honest against `src.codegen.correction` when it is there.
STATE_BEST_FILES = "best_files"
STATE_BEST_SCORE = "best_score"
STATE_BEST_ITERATION = "best_iteration"
STATE_BEST_ACCEPTED = "best_accepted"
STATE_CORRECTION_ITERATIONS = "correction_iterations"
STATE_CORRECTION_STOP = "correction_stop_reason"
STATE_VISUAL_COMPOSITE = "visual_composite"

# A validation status that means "the page compiled at least once" (ISSUE-035).
COMPILING_STATUSES = frozenset({STATUS_PASSED, STATUS_FIXED})

_IMPORT = re.compile(r"""^\s*import\s+(?:[\w{}\s,*]+)\s+from\s+["']([^"']+)["']""", re.M)


# --- paths --------------------------------------------------------------------

class UnsafePath(ValueError):
    """A path that would write outside the output directory."""


def safe_relative(path: str) -> str:
    """Normalise a project-relative file name, or refuse it.

    Both separators are refused for absolute-ness, because a path generated on Windows
    (`C:\\...` or `..\\..\\x`) is still a path generated on Windows when the reader is on Linux.
    """
    raw = str(path or "").replace("\\", "/").strip()
    if not raw:
        raise UnsafePath("empty path")
    if PurePosixPath(raw).is_absolute() or PureWindowsPath(raw).is_absolute() or raw.startswith("/"):
        raise UnsafePath(f"{path!r} is absolute")
    if PureWindowsPath(raw).drive:
        raise UnsafePath(f"{path!r} has a drive")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise UnsafePath(f"{path!r} escapes the output directory")
    return "/".join(parts)


def target_path(output_dir: str, relative: str) -> Path:
    """The absolute path for one file, verified to stay under `output_dir` after resolution."""
    root = Path(output_dir).resolve()
    candidate = (root / safe_relative(relative)).resolve()
    if root != candidate and root not in candidate.parents:
        raise UnsafePath(f"{relative!r} resolves outside {output_dir!r}")
    return candidate


# --- the candidate ------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    """The snapshot that will be written, and why that one."""

    files: Dict[str, str]
    score: Optional[float]
    iteration: Optional[int]
    source: str          # "best" | "current"
    accepted: bool = False


def choose_candidate(state: Mapping[str, Any]) -> Candidate:
    """`best_files` when the loop ran, `codegen_files` when it did not — and the report says which.

    The fallback is not a convenience: ISSUE-043 can be used without ISSUE-042 (a single render with
    no correction loop), and refusing to write anything in that case would make the whole pipeline
    depend on the loop having run. What must not happen is the fallback being *silent* — a report
    claiming `best_score: 0.9` for files that were never scored is the kind of thing that gets
    quoted in a presentation.
    """
    best = dict(state.get(STATE_BEST_FILES) or {})
    if best:
        score = state.get(STATE_BEST_SCORE)
        return Candidate(files=best,
                         score=None if score is None else float(score),
                         iteration=state.get(STATE_BEST_ITERATION),
                         source="best", accepted=bool(state.get(STATE_BEST_ACCEPTED)))
    current = dict(state.get("codegen_files") or {})
    composite = state.get(STATE_VISUAL_COMPOSITE)
    return Candidate(files=current,
                     score=None if composite is None else float(composite),
                     iteration=state.get(STATE_CORRECTION_ITERATIONS),
                     source="current")


def components_generated(files: Mapping[str, str]) -> List[str]:
    """The component files, by name, in the order a reader would expect to see them."""
    return sorted(Path(path).stem for path in files if path.endswith((".jsx", ".tsx", ".js", ".ts")))


def compiled_at_least_once(state: Mapping[str, Any]) -> bool:
    """Did the page ever compile? The syntax gate's verdict is the answer; a render implies it too.

    `render_status == "rendered"` counts because ISSUE-040 refuses to render a page that did not
    pass the gate — so a render is a stronger statement than a status that may have been overwritten
    by a later failing iteration.
    """
    if str(state.get("validation_status") or "") in COMPILING_STATUSES:
        return True
    return str(state.get("render_status") or "") == "rendered"


def missing_imports(files: Mapping[str, str]) -> List[str]:
    """Relative imports in the page shell that no written file answers.

    Only relative specifiers are checked: `react` is not ours to write. The resolution is Vite's —
    `./components/Hero` means `src/components/Hero.{jsx,js,tsx,ts}` relative to the importing file,
    and nothing else — so an import that points at the wrong directory is reported rather than
    silently forgiven for having the right last segment.
    """
    shell_path, shell = "src/App.jsx", files.get("src/App.jsx")
    if shell is None:
        shell_path, shell = next(((path, code) for path, code in sorted(files.items())
                                  if path.endswith("App.jsx")), ("src/App.jsx", ""))
    missing: List[str] = []
    for spec in _IMPORT.findall(shell or ""):
        if not spec.startswith("."):
            continue
        # Relative to the file that imports, which is the shell's own directory and not always
        # `src/` — a page shell under `src/pages/` resolves `./components/Hero` inside `src/pages/`.
        base = PurePosixPath(shell_path).parent / spec
        wanted = {str(base.with_suffix(ext)) for ext in (".jsx", ".js", ".tsx", ".ts")}
        wanted.add(str(base))
        if not any(candidate in files for candidate in wanted):
            missing.append(spec)
    return missing


# --- writing ------------------------------------------------------------------

@dataclass
class AssemblyResult:
    files: Dict[str, str] = field(default_factory=dict)        # relative path -> source written
    written: List[str] = field(default_factory=list)
    output_dir: str = ""
    report: Dict[str, Any] = field(default_factory=dict)
    report_path: Optional[str] = None
    exit_code: int = 1
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_state(self) -> Dict[str, Any]:
        return {"assembly_output_dir": self.output_dir,
                "assembly_report_path": self.report_path,
                "assembly_exit_code": self.exit_code,
                "assembly_written": list(self.written),
                "assembly_warnings": list(self.warnings),
                "assembly_errors": list(self.errors)}


def build_report(candidate: Candidate, state: Mapping[str, Any], *,
                 written: Sequence[str], missing: Sequence[str],
                 exit_code: int, warnings: Sequence[str] = ()) -> Dict[str, Any]:
    """The four required keys, plus what a person needs to read them correctly."""
    return {
        "best_score": None if candidate.score is None else round(candidate.score, 4),
        "total_iterations": int(state.get(STATE_CORRECTION_ITERATIONS) or state.get("iteration") or 0),
        "components_generated": components_generated(candidate.files),
        "exit_code": int(exit_code),
        "best_iteration": candidate.iteration,
        "accepted": candidate.accepted,
        "candidate_source": candidate.source,
        "stop_reason": state.get(STATE_CORRECTION_STOP),
        "files": sorted(written),
        "missing_imports": list(missing),
        "warnings": list(warnings),
    }


def assemble(state: Mapping[str, Any], output_dir: str = DEFAULT_OUTPUT_DIR, *,
             write: bool = True) -> AssemblyResult:
    """Pick the candidate, write it, write the report, and decide the exit code.

    `write=False` is the dry run: the report is built and returned without touching the disk, which
    is what a caller wants when it is about to ask "is this run worth keeping?".
    """
    candidate = choose_candidate(state)
    result = AssemblyResult(files=dict(candidate.files), output_dir=str(output_dir),
                            exit_code=0 if compiled_at_least_once(state) and candidate.files else 1)

    safe: Dict[str, str] = {}
    for path, code in candidate.files.items():
        try:
            normalised = safe_relative(path)
            if normalised in safe:
                # `src/App.jsx` and `src/./App.jsx` are one file on disk; writing both would make
                # the winner depend on dict order, which is exactly the kind of thing that is only
                # noticed when two runs disagree.
                result.warnings.append(f"{path!r} and another entry name {normalised!r}; kept the first")
                continue
            safe[normalised] = code
        except UnsafePath as e:
            # Refused, counted, and the run fails: a file that cannot be written safely is not a
            # warning, because the page will be missing it.
            result.errors.append(f"{path}: {e}")
    result.files = safe
    missing = missing_imports(safe)
    if missing:
        result.warnings.append("App.jsx imports files that were not generated: " + ", ".join(missing))
    if not safe:
        result.errors.append("no files to write")
        result.exit_code = 1
    if result.errors:
        result.exit_code = 1

    result.report = build_report(candidate, state, written=sorted(safe), missing=missing,
                                 exit_code=result.exit_code, warnings=result.warnings)
    if not write:
        return result

    root = Path(output_dir)
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        # Nowhere to write and nowhere to put the report: the caller gets the reason, not a traceback.
        result.errors.append(f"{output_dir}: {e}")
        result.exit_code = 1
        return result
    for relative, code in sorted(safe.items()):
        try:
            destination = target_path(str(root), relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(code, encoding="utf-8", newline="")
        except (OSError, UnsafePath) as e:
            # `src/App.jsx` existing as a *directory*, a read-only tree, a name too long for the
            # filesystem: one bad file is reported, the rest are still written and the report is
            # still produced. A partial directory with an audit trail beats a traceback.
            result.errors.append(f"{relative}: {e}")
            result.exit_code = 1
            continue
        result.written.append(relative)

    result.report["exit_code"] = result.exit_code
    result.report["files"] = sorted(result.written)
    report_path = root / REPORT_FILENAME
    report_path.write_text(json.dumps(result.report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8", newline="")
    result.report_path = str(report_path)
    return result


def read_report(output_dir: str) -> Dict[str, Any]:
    """Read `codegen_report.json` back. Used by the CLI and by the tests that check the file."""
    return json.loads((Path(output_dir) / REPORT_FILENAME).read_text(encoding="utf-8"))
