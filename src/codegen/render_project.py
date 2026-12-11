"""
ISSUE-053 (GitHub — render template): the project the generated files are rendered *in*.

The fan-out (ISSUE-034) produces code, not a project: `src/App.jsx` plus `src/components/*.jsx`.
Vite needs a shell around that — `index.html`, an entry module and a Tailwind stylesheet — and no
render issue owned it. Without the shell every screenshot is blank or unstyled, and a correction
loop built on unstyled screenshots "fixes" components that were never broken.

    tools/react_template/           staged render root            what the browser gets
    ├── index.html          ──▶     tools/.render/          ──▶
    ├── vite.config.js              ├── index.html
    └── src/                        ├── vite.config.js
        ├── main.jsx                └── src/
        ├── index.css                   ├── main.jsx      (imports ./index.css, ./App.jsx)
        └── App.jsx (placeholder)       ├── index.css     (@import "tailwindcss")
                                        ├── App.jsx       ← generated
                                        └── components/   ← generated

`package.json` is part of the shell, not a detail: it carries `"type": "module"`, without which
Vite loads `vite.config.js` as CommonJS and the config fails on its own `import` statements.

Why a staged copy instead of writing into the template, and why it has to sit under `tools/`:

    `@import "tailwindcss"` and `@vitejs/plugin-react` are resolved by walking up from the render
    root to the nearest `node_modules`. Measured: a copy of the template at `/tmp/x` fails with
    "Cannot find package '@vitejs/plugin-react'", while a copy under `tools/` compiles. So the
    render root must live under `tools/` — `_assert_resolvable()` refuses anything else, because
    the alternative failure is a *booting* server serving an unstyled page.

    Staging into a scratch directory (`tools/.render`, gitignored) keeps the template pristine in
    git and keeps an iteration from seeing the previous iteration's components.

**One render at a time.** Every stage goes into the same `tools/.render`, so two pipeline runs
concurrently (or a test running during a run) would overwrite each other's files, and the screenshot
would show a mixture of two iterations. That is acceptable while the loop is serial — `#41` renders
one iteration at a time — but it is a constraint, not an accident: a parallel version needs
`tools/.render/<run_id>/` and a `project_dir` per run.

No `npm install` per render: `tools/react_template` is a workspace member, so React, Vite and
Tailwind are installed once at `tools/node_modules`. This module is Python rather than a Node tool
because its caller is `BrowserRenderAgent` (ISSUE-040) and its input is `codegen_files`.
"""

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

log = logging.getLogger(__name__)

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"

TEMPLATE_DIR = TOOLS_DIR / "react_template"

# The staged render root. Gitignored, rebuilt from the template on every stage.
WORK_DIR = TOOLS_DIR / ".render"

# Ours, never the model's: overwriting one of these breaks the page in ways the model cannot see.
SHELL_FILES = ("index.html", "package.json", "vite.config.js", "src/main.jsx", "src/index.css")

# Compared lowercased: on Windows and macOS `SRC/main.jsx` *is* `src/main.jsx`, so a case-sensitive
# check would let generated code overwrite the entry module.
_SHELL_LOWER = frozenset(name.lower() for name in SHELL_FILES)

# The fan-out produces `src/App.jsx` and `src/components/*`, nothing else. Everything outside
# `src/` is either ours or read by Vite/Tailwind itself — `postcss.config.js`, `tailwind.config.js`
# and `vite.config.ts` would all be loaded, and `.mirror-ui-generated.json` is our own manifest.
GENERATED_ROOT = "src"

APP_FILE = "src/App.jsx"

# Records what a stage wrote, so the next stage can remove exactly that.
MANIFEST_NAME = ".mirror-ui-generated.json"


class ProjectLayoutError(ValueError):
    """The generated files cannot be rendered — missing App, bad path, or a bad render root."""


@dataclass
class StagedProject:
    """A project on disk holding the shell plus one iteration's generated files."""

    root: Path
    files: Dict[str, Path] = field(default_factory=dict)
    cleared: List[str] = field(default_factory=list)

    @property
    def index_html(self) -> Path:
        return self.root / "index.html"

    @property
    def app(self) -> Path:
        return self.root / APP_FILE

    def relative(self) -> List[str]:
        return sorted(self.files)

    def __str__(self) -> str:                                    # pragma: no cover - debugging aid
        return f"<project {self.root} ({len(self.files)} file(s))>"


def _normalize(path: str) -> str:
    """`\\` → `/`, drop `./`, and refuse anything that would escape the project."""
    cleaned = str(path).replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned:
        raise ProjectLayoutError("an empty file path cannot be written")
    if cleaned.startswith("/") or (len(cleaned) > 1 and cleaned[1] == ":"):
        raise ProjectLayoutError(f"absolute path in the generated files: {path!r}")
    parts = [part for part in cleaned.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ProjectLayoutError(f"path escapes the project directory: {path!r}")
    return "/".join(parts)


def plan_layout(files: Dict[str, str]) -> Dict[str, str]:
    """`{generated path: content}` → `{normalized path: content}`, validated and deduplicated."""
    if not files:
        raise ProjectLayoutError("no generated files: there is nothing to render")
    planned: Dict[str, str] = {}
    for path, source in files.items():
        normalized = _normalize(path)
        if normalized in planned:
            raise ProjectLayoutError(f"two generated files map to the same path: {normalized}")
        if not isinstance(source, str) or not source.strip():
            # Vite renders an empty module without complaining: a blank page, no error.
            raise ProjectLayoutError(f"{normalized} is empty, so Vite would render nothing")
        if not normalized.lower().startswith(f"{GENERATED_ROOT}/"):
            raise ProjectLayoutError(
                f"{normalized} is outside {GENERATED_ROOT}/: the fan-out only writes "
                f"{APP_FILE} and {GENERATED_ROOT}/components/*")
        if normalized.lower() in _SHELL_LOWER:
            raise ProjectLayoutError(
                f"{normalized} is part of the render shell, not generated code")
        planned[normalized] = source
    return planned


def _assert_resolvable(root: Path, tools_dir: Path = TOOLS_DIR) -> None:
    """The render root must sit inside `tools/`, or module resolution silently fails."""
    try:
        root.resolve().relative_to(tools_dir.resolve())
    except ValueError:
        raise ProjectLayoutError(
            f"render root {root} is outside {tools_dir}: 'tailwindcss' and '@vitejs/plugin-react' "
            "resolve by walking up to tools/node_modules, and outside it the page renders "
            "unstyled instead of failing") from None


def copy_template(dest: Path, *, template: Optional[Path] = None) -> List[str]:
    """Copy the shell into `dest`. Returns the paths written, relative to `dest`."""
    template = Path(template or TEMPLATE_DIR)
    missing = [name for name in SHELL_FILES if not (template / name).is_file()]
    if missing:
        raise ProjectLayoutError(
            f"render template incomplete ({template}): missing {', '.join(missing)}")
    written: List[str] = []
    for name in SHELL_FILES:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(template / name, target)
        written.append(name)
    return written


def clear_generated(project_dir: Path) -> List[str]:
    """Delete the files the last `stage_project` wrote. Returns the paths removed."""
    import json

    project_dir = Path(project_dir)
    manifest = project_dir / MANIFEST_NAME
    removed: List[str] = []
    if not manifest.is_file():
        return removed
    try:
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):                                # pragma: no cover - corrupt state
        recorded = {"files": []}
    for name in recorded.get("files", []):
        target = project_dir / name
        if target.is_file() and target.resolve().is_relative_to(project_dir.resolve()):
            target.unlink()
            removed.append(name)
            parent = target.parent
            # Prune a directory that only existed for this iteration (e.g. src/components).
            while parent != project_dir and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
                parent = parent.parent
    manifest.unlink()
    return removed


def stage_project(files: Dict[str, str], project_dir: Optional[Path] = None, *,
                  template: Optional[Path] = None,
                  archive: Optional[Path] = None,
                  clean: bool = True) -> StagedProject:
    """Put one iteration's generated files into the render root and return it.

    files:  `{relative path: jsx source}` exactly as `codegen_files` holds it (`src/App.jsx`,
            `src/components/Card.jsx`, …). Paths are normalized, never reinterpreted.
    project_dir: where to stage; defaults to `tools/.render`. Must be inside `tools/`.
    archive: optional directory that also receives a copy of the generated files (per-run
            artifacts, ISSUE-041), so an iteration's source survives the next stage.
    clean:  remove what the previous stage wrote, so stale components cannot appear in the
            screenshot.

    Raises `ProjectLayoutError` when the map cannot produce a renderable project.
    """
    project_dir = Path(project_dir or WORK_DIR)
    _assert_resolvable(project_dir)
    planned = plan_layout(files)

    app_key = _normalize(APP_FILE)
    if app_key not in planned:
        raise ProjectLayoutError(
            f"no {app_key} among {sorted(planned)[:5]} — the page shell cannot render anything")

    cleared = clear_generated(project_dir) if clean else []
    project_dir.mkdir(parents=True, exist_ok=True)
    copy_template(project_dir, template=template)

    project = StagedProject(root=project_dir, cleared=cleared)
    for normalized, source in sorted(planned.items()):
        target = project_dir / normalized
        target.parent.mkdir(parents=True, exist_ok=True)
        # newline="" keeps the source byte-for-byte: a line ending rewritten by Python would make
        # the rendered file differ from the one that passed the syntax gate.
        target.write_text(source, encoding="utf-8", newline="")
        project.files[normalized] = target

    _write_manifest(project_dir, planned)

    if archive is not None:
        archive = Path(archive)
        for normalized, source in sorted(planned.items()):
            target = archive / normalized
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8", newline="")

    log.info("staged %d generated file(s) at %s (cleared %d)",
             len(project.files), project_dir, len(cleared))
    return project


def _write_manifest(project_dir: Path, planned: Dict[str, str]) -> None:
    import json

    manifest = project_dir / MANIFEST_NAME
    manifest.write_text(
        json.dumps({"files": sorted(planned)}, indent=2) + "\n", encoding="utf-8")


def renderable(files: Iterable[str] | Dict[str, str]) -> bool:
    """True when `files` could be rendered, without touching the filesystem."""
    try:
        planned = plan_layout(files if isinstance(files, dict) else {p: "x" for p in files})
    except ProjectLayoutError:
        return False
    return _normalize(APP_FILE) in planned
