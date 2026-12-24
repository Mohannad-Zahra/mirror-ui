"""
ISSUE-040 (GitHub #41): `BrowserRenderAgent` — stage the files, boot Vite, shoot the page, and
always stop Vite.

The two Node tools either side of this module each answer one question: `vite_render.mjs` says
"this project compiles, here is its URL", `playwright_shoot.mjs` says "here is a PNG at this
resolution". Neither knows the order, and each of them is a separate process that can die at any
point. Putting them in the right order and cleaning up after both is this module's whole job — and
it is plain Python, so the order is testable without a model and without a browser.

Two decisions worth stating:

* **`render_failed` is one status, not three.** A layout that cannot render, a project that will not
  compile and a page that will not shoot are all "this iteration produced no screenshot". They are
  distinguished by `stage` (`layout` / `boot` / `shoot`) and by the `stderr` that comes with them,
  because the caller's next move is the same in all three cases and a status per failure mode would
  only invite a chain of `if`s.

* **The shutdown is a `finally`, not a success path.** `vite_render.mjs` stays alive until its stdin
  closes; a screenshot that throws would otherwise leave a dev server holding its port, and the next
  iteration would fail with `EADDRINUSE` for a reason nobody would connect to this one.

The screenshot's real dimensions are read back out of the tool's own answer and compared with the
viewport that was asked for. The profile decides the render size (ISSUE-041 compares against the
input image), so a silently scaled PNG would corrupt every score downstream without ever erroring.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from src.codegen.render_project import (ProjectLayoutError, TOOLS_DIR, WORK_DIR, renderable,
                                        stage_project)
from src.codegen.syntax_gate import STATUS_FIXED, STATUS_PASSED

log = logging.getLogger(__name__)

STATUS_RENDERED = "rendered"
STATUS_RENDER_FAILED = "render_failed"

# Which step produced no screenshot. Part of the outcome, never a status of its own.
STAGE_LAYOUT = "layout"
STAGE_BOOT = "boot"
STAGE_SHOOT = "shoot"
STAGE_DONE = "done"

DEFAULT_VIEWPORT = (1280, 800)
DEFAULT_TIMEOUT_MS = 60_000

# The shooter retries `MAX_ATTEMPTS = 3` times, each with its own `timeout_ms`. Waiting only one
# timeout on this side would kill a run that the tool was about to complete on its second attempt.
SHOOT_WAIT_FACTOR = 4

# Boot reports one line as soon as the server answers; the timeout is the tool's, so this is only
# the grace period for the process itself (node start-up, module loading).
BOOT_GRACE_S = 15.0
STOP_TIMEOUT_S = 15.0

Viewport = Tuple[int, int]

Launcher = Callable[[Path, int], Awaitable[Tuple[Dict[str, Any], Any]]]
Shooter = Callable[[Dict[str, Any], float], Awaitable[Dict[str, Any]]]


class RenderError(RuntimeError):
    """The render step could not even be attempted (bad viewport, unreadable image, no node)."""


@dataclass(frozen=True)
class RenderOutcome:
    """What one render attempt produced: a PNG, or the reason there is none."""

    status: str
    stage: str
    url: Optional[str] = None
    screenshot: Optional[Path] = None
    width: Optional[int] = None       # the PNG's real width
    height: Optional[int] = None      # the PNG's real height (the content's, when full_page)
    viewport: Optional[Viewport] = None   # what was asked for
    boxes: Dict[str, Any] = field(default_factory=dict)   # node id -> {x, y, w, h} from the DOM
    console_errors: Tuple[str, ...] = ()
    rendered_texts: Tuple[str, ...] = ()
    dom_styles: Dict[str, Any] = field(default_factory=dict)
    is_blank_page: bool = False
    error: Optional[str] = None
    detail: str = ""
    stderr: str = ""
    elapsed_ms: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == STATUS_RENDERED

    def to_state(self) -> Dict[str, Any]:
        """The `state_delta` for session state — flat strings/numbers, so it survives serialization."""
        return {
            "render_status": self.status,
            "render_stage": self.stage,
            "render_url": self.url,
            "render_screenshot": str(self.screenshot) if self.screenshot else None,
            "render_width": self.width,
            "render_height": self.height,
            "render_viewport_width": self.viewport[0] if self.viewport else self.width,
            "render_viewport_height": self.viewport[1] if self.viewport else self.height,
            "render_boxes": dict(self.boxes),
            "render_console_errors": list(self.console_errors),
            "render_rendered_texts": list(self.rendered_texts),
            "render_dom_styles": dict(self.dom_styles),
            "render_is_blank_page": bool(self.is_blank_page),
            "render_error": self.error,
            "render_detail": self.detail,
            "render_stderr": self.stderr,
            "render_elapsed_ms": self.elapsed_ms,
        }

    def message(self) -> str:
        """One line for the event that carries this outcome."""
        if self.ok:
            size = f"{self.width}x{self.height}"
            if self.viewport and self.viewport != (self.width, self.height):
                size += f" (viewport {self.viewport[0]}x{self.viewport[1]})"
            return f"rendered {size} in {self.elapsed_ms}ms -> {self.screenshot}"
        where = f" at {self.stage}" if self.stage else ""
        return f"render failed{where}: {self.error or 'no reason given'}"


def may_render(validation_status: Optional[str]) -> bool:
    """Only a page that passed its own syntax gate is worth rendering (ISSUE-035).

    `auto_fixed` counts as passed: the gate already rewrote the file and re-validated it. Anything
    else — `needs_repair`, `syntax_failed`, or nothing at all, because the validator never ran —
    must not reach Vite: the dev server answers 200 for a page it cannot transform, so a render
    here would produce a screenshot of a blank page and blame a component that is only broken
    syntax-wise.
    """
    return validation_status in (STATUS_PASSED, STATUS_FIXED)


def viewport_from_image(path: Path) -> Viewport:
    """The render size for an iteration is the input profile's size — that is what gets compared."""
    try:
        from PIL import Image
    except ImportError as exc:                              # pragma: no cover - Pillow is in requirements
        raise RenderError("Pillow is required to read the viewport from an image") from exc
    try:
        with Image.open(path) as image:
            return image.size
    except (OSError, ValueError) as exc:
        # A profile that cannot be read is a configuration error: falling back to 1280x800 would
        # turn "same resolution as the input image" into a claim that is quietly false.
        raise RenderError(f"cannot read the profile image {path}: {exc}") from exc


# --- the two tools, as processes ---------------------------------------------


class _ServerHandle:
    """A running `vite_render.mjs`, and the only supported way to stop it: close its stdin."""

    def __init__(self, proc: "asyncio.subprocess.Process") -> None:
        self.proc = proc
        self.stopped = False

    async def stop(self) -> None:
        if self.stopped:
            return
        self.stopped = True
        if self.proc.returncode is None:
            try:
                self.proc.stdin.close()
            except Exception:                              # pragma: no cover - already closed
                pass
        try:
            await asyncio.wait_for(self.proc.wait(), timeout=STOP_TIMEOUT_S)
        except asyncio.TimeoutError:                       # pragma: no cover - defensive
            log.warning("vite_render did not exit after stdin closed; killing it")
            self.proc.kill()
            await self.proc.wait()


def _node() -> str:
    import shutil

    node = shutil.which("node")
    if not node:
        raise RenderError("node is not on PATH — the render tools cannot run")
    return node


async def _spawn(script: str, request: Dict[str, Any], *, tools_dir: Path,
                 keep_stdin: bool) -> "asyncio.subprocess.Process":
    proc = await asyncio.create_subprocess_exec(
        _node(), str(Path(tools_dir) / script), cwd=str(tools_dir),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE)
    proc.stdin.write(json.dumps(request).encode() + b"\n")
    await proc.stdin.drain()
    if not keep_stdin:
        # One request, one answer: the shooter reads a single line, so EOF is not a stop signal.
        proc.stdin.close()
    return proc


async def _launch_vite(project_dir: Path, timeout_ms: int, *,
                       tools_dir: Path = TOOLS_DIR) -> Tuple[Dict[str, Any], _ServerHandle]:
    proc = await _spawn("vite_render.mjs", {"project_dir": str(project_dir), "timeout_ms": timeout_ms},
                        tools_dir=tools_dir, keep_stdin=True)
    handle = _ServerHandle(proc)
    try:
        line = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout_ms / 1000 + BOOT_GRACE_S)
    except asyncio.TimeoutError:
        await handle.stop()
        return {"error": "timeout", "stderr": f"vite_render printed nothing in {timeout_ms}ms"}, handle
    if not line:
        stderr = await _drain_stderr(proc)
        await handle.stop()
        return {"error": "vite_render exited without answering", "stderr": stderr}, handle
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        await handle.stop()
        return {"error": "vite_render printed something that is not JSON",
                "stderr": line.decode("utf-8", "replace")[:2000]}, handle
    if not payload.get("url"):
        # Nothing was left running (the tool exits 1 when it cannot serve), but stopping is cheap
        # and makes the invariant "a failed boot leaves no process" true from this side too.
        await handle.stop()
    return payload, handle


async def _run_shoot(request: Dict[str, Any], wait_s: float, *,
                     tools_dir: Path = TOOLS_DIR) -> Dict[str, Any]:
    proc = await _spawn("playwright_shoot.mjs", request, tools_dir=tools_dir, keep_stdin=False)
    try:
        line = await asyncio.wait_for(proc.stdout.readline(), timeout=wait_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return {"error": "timeout", "detail": f"playwright_shoot printed nothing in {wait_s:.0f}s"}
    if not line:
        stderr = await _drain_stderr(proc)
        return {"error": "playwright_shoot exited without answering", "detail": stderr}
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return {"error": "playwright_shoot printed something that is not JSON",
                "detail": line.decode("utf-8", "replace")[:2000]}


async def _drain_stderr(proc: "asyncio.subprocess.Process") -> str:
    """The last few KB of a dead tool's stderr — that is what the correction loop has to go on."""
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
        data = await proc.stderr.read()
    except (asyncio.TimeoutError, Exception):               # pragma: no cover - defensive
        return ""
    return data.decode("utf-8", "replace")[-4000:]


# --- the orchestration --------------------------------------------------------


async def render_staged(project_dir: Path, *, viewport: Viewport = DEFAULT_VIEWPORT,
                        screenshot_path: Path, timeout_ms: int = DEFAULT_TIMEOUT_MS,
                        full_page: bool = False, collect_boxes: bool = False,
                        launcher: Optional[Launcher] = None,
                        shooter: Optional[Shooter] = None) -> RenderOutcome:
    """Boot, shoot, stop — in that order, whatever happens in between.

    `launcher` / `shooter` exist so the order and the cleanup can be tested without node; the
    defaults are the real processes.
    """
    launcher = launcher or _launch_vite
    shooter = shooter or _run_shoot
    shot_path = Path(screenshot_path)
    shot_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = checked_viewport(viewport)
    started = time.monotonic()

    payload, server = await launcher(Path(project_dir), timeout_ms)
    elapsed = lambda: int((time.monotonic() - started) * 1000)   # noqa: E731 - local, obvious

    if not payload.get("url"):
        # Stopped here as well as inside `_launch_vite`: the invariant "a failed boot leaves no
        # process behind" belongs to this function, not to the launcher it happened to call.
        await server.stop()
        log.warning("vite could not serve %s: %s", project_dir, payload.get("error"))
        # A compile failure explains itself in `error`, not in `stderr` (the tool's own stderr is
        # usually empty — Vite reports through the promise). The loop needs the text either way.
        return RenderOutcome(status=STATUS_RENDER_FAILED, stage=STAGE_BOOT,
                             error=str(payload.get("error") or "no url"),
                             stderr=str(payload.get("stderr") or payload.get("error") or ""),
                             detail=str(payload.get("detail") or ""), elapsed_ms=elapsed())

    url = payload["url"]
    request = {"url": url, "viewport_width": width, "viewport_height": height,
               "output_path": str(shot_path), "timeout_ms": timeout_ms, "full_page": full_page,
               # ISSUE-041 reads `[data-uir-id]` boxes from the same page load; a second boot would
               # cost another Vite start and could photograph a different render.
               "collect_boxes": collect_boxes}
    try:
        answer = await shooter(request, (timeout_ms / 1000) * SHOOT_WAIT_FACTOR)
    finally:
        # `finally`, not an `else`: the box keeps a port, and an exception here is exactly the case
        # where a leaked server would be hardest to find later.
        await server.stop()

    console_errors = tuple(
        str(x) for x in (answer.get("console_errors") or answer.get("page_errors") or ())
    )
    rendered_texts = tuple(str(x) for x in (answer.get("rendered_texts") or ()))
    dom_styles = dict(answer.get("dom_styles") or {})
    is_blank_page = bool(answer.get("is_blank_page", False))

    if answer.get("error"):
        log.warning("screenshot of %s failed: %s", url, answer.get("error"))
        return RenderOutcome(status=STATUS_RENDER_FAILED, stage=STAGE_SHOOT, url=url,
                             console_errors=console_errors,
                             rendered_texts=rendered_texts,
                             dom_styles=dom_styles,
                             is_blank_page=is_blank_page,
                             error=str(answer["error"]), detail=str(answer.get("detail") or ""),
                             elapsed_ms=elapsed())

    got = (answer.get("width"), answer.get("height"))
    # A full-page shot is as tall as the content by definition, so comparing the height there would
    # fail every full-page render (1280x800 asked, 1280x2400 delivered). The width still has to be
    # the viewport's: a scaled *width* is exactly the silent corruption this check exists for.
    expected = (width,) if full_page else (width, height)
    actual = (got[0],) if full_page else got
    if actual != expected:
        asked = f"asked for width {width}" if full_page else f"asked for {width}x{height}"
        return RenderOutcome(
            status=STATUS_RENDER_FAILED, stage=STAGE_SHOOT, url=url,
            error="viewport_mismatch",
            detail=f"{asked}, the file is {got[0]}x{got[1]}",
            elapsed_ms=elapsed())

    log.info("rendered %s at %dx%d in %dms", url, got[0], got[1], elapsed())
    return RenderOutcome(status=STATUS_RENDERED, stage=STAGE_DONE, url=url,
                         screenshot=Path(answer.get("screenshot_path") or shot_path),
                         # The file's real dimensions, not the ones that were asked for: a
                         # full-page shot is taller than its viewport, and ISSUE-041 needs the
                         # height it actually has.
                         width=got[0], height=got[1], viewport=(width, height),
                         boxes=dict(answer.get("boxes") or {}),
                         console_errors=console_errors,
                         rendered_texts=rendered_texts,
                         dom_styles=dom_styles,
                         is_blank_page=is_blank_page,
                         elapsed_ms=elapsed(),
                         # The boot's own numbers (port, modules, boot_ms) belong to the outcome
                         # too: "it booted in 4s and compiled 3 modules" is what says the page was
                         # real rather than a blank frame.
                         extra={**{k: v for k, v in payload.items() if k != "url"},
                                **{k: v for k, v in answer.items()
                                   if k not in ("screenshot_path", "width", "height")}})


_WORK_DIR: Optional[Path] = None


def render_work_dir() -> Path:
    """Where renders are written: **one** directory per process, created on first use.

    A fresh `mkdtemp()` per invocation looked harmless and quietly left a directory of PNGs behind
    for every iteration. One render at a time is already an invariant of this pipeline (see
    `render_project`), so one directory is enough: ISSUE-041 reads the path from session state, and
    each iteration overwrites `render.png` in place — an earlier iteration's PNG survives as an ADK
    Artifact version, which is the copy that matters.
    """
    global _WORK_DIR
    if _WORK_DIR is None:
        import tempfile

        _WORK_DIR = Path(tempfile.mkdtemp(prefix="mirror-ui-render-"))
    return _WORK_DIR


async def render_page(files: Dict[str, str], *, viewport: Viewport = DEFAULT_VIEWPORT,
                      screenshot_path: Path, project_dir: Optional[Path] = None,
                      archive: Optional[Path] = None, timeout_ms: int = DEFAULT_TIMEOUT_MS,
                      full_page: bool = False, collect_boxes: bool = False,
                      launcher: Optional[Launcher] = None,
                      shooter: Optional[Shooter] = None) -> RenderOutcome:
    """Stage one iteration's files, then render them. `files` is `codegen_files` as it stands."""
    started = time.monotonic()
    if not renderable(files):
        return RenderOutcome(status=STATUS_RENDER_FAILED, stage=STAGE_LAYOUT,
                             error="no src/App.jsx among the generated files",
                             detail=f"{len(files)} file(s) given",
                             elapsed_ms=int((time.monotonic() - started) * 1000))
    try:
        project = stage_project(files, project_dir or WORK_DIR, archive=archive)
    except ProjectLayoutError as exc:
        return RenderOutcome(status=STATUS_RENDER_FAILED, stage=STAGE_LAYOUT, error=str(exc),
                             elapsed_ms=int((time.monotonic() - started) * 1000))
    return await render_staged(project.root, viewport=viewport, screenshot_path=screenshot_path,
                               timeout_ms=timeout_ms, full_page=full_page,
                               collect_boxes=collect_boxes,
                               launcher=launcher, shooter=shooter)


def checked_viewport(viewport: Viewport) -> Viewport:
    try:
        width, height = (int(viewport[0]), int(viewport[1]))
    except (TypeError, ValueError, IndexError) as exc:
        raise RenderError(f"viewport must be (width, height), got {viewport!r}") from exc
    if width <= 0 or height <= 0:
        raise RenderError(f"viewport must be positive, got {width}x{height}")
    return width, height
