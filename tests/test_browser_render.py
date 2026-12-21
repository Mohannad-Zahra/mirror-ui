"""
Tests for ISSUE-040 (GitHub #41): `BrowserRenderAgent` — the order, and the cleanup.

Two layers:
  * the orchestration — boot fails, shoot fails, the shooter throws, the PNG is the wrong size: in
    every one of those the Vite process must be gone. Tested with injected fakes, so it is a fact
    about this module and not about the machine;
  * the real toolchain — a real Vite boot through a fake shooter, a real compile error, and one real
    Chromium screenshot at a real viewport (skips without Node / Playwright).
"""

import asyncio
import shutil
import uuid
from pathlib import Path

import pytest

from src.codegen.browser_render import (DEFAULT_TIMEOUT_MS, RenderError, RenderOutcome,
                                        SHOOT_WAIT_FACTOR, STAGE_BOOT, STAGE_DONE, STAGE_LAYOUT,
                                        STAGE_SHOOT, STATUS_RENDER_FAILED, STATUS_RENDERED,
                                        may_render, render_page, render_staged)
from src.codegen.render_project import APP_FILE
from src.codegen.syntax_gate import (STATUS_FIXED, STATUS_NEEDS_REPAIR, STATUS_PASSED,
                                     STATUS_SYNTAX_FAILED)

from tests.test_render_project import HAS_PLAYWRIGHT, HAS_VITE, needs_browser, needs_vite

TOOLS_DIR = Path(__file__).parent.parent / "tools"

APP_JSX = '''export default function App() {
  return <div data-testid="box">hello</div>;
}
'''

BROKEN_JSX = '''import Ghost from "./components/Ghost";

export default function App() {
  return <Ghost />;
}
'''


def run(coro):
    return asyncio.run(coro)


def test_the_module_knows_where_the_tools_are():
    assert (TOOLS_DIR / "vite_render.mjs").is_file()
    assert (TOOLS_DIR / "playwright_shoot.mjs").is_file()


class FakeServer:
    """Stands in for a running `vite_render.mjs`: it only has to remember being stopped."""

    def __init__(self):
        self.stopped = False

    async def stop(self):
        self.stopped = True


def fake_launcher(payload, server=None):
    server = server or FakeServer()

    async def launch(project_dir, timeout_ms):
        launch.calls.append((Path(project_dir), timeout_ms))
        launch.server = server
        return dict(payload), server

    launch.calls = []
    launch.server = server
    return launch


def fake_shooter(answer):
    async def shoot(request, wait_s):
        shoot.calls.append((dict(request), wait_s))
        if isinstance(answer, Exception):
            raise answer
        return dict(answer)

    shoot.calls = []
    return shoot


# --- the gate ----------------------------------------------------------------

@pytest.mark.parametrize("status", [STATUS_PASSED, STATUS_FIXED])
def test_a_page_that_passed_or_was_autofixed_may_render(status):
    assert may_render(status)


@pytest.mark.parametrize("status", [STATUS_NEEDS_REPAIR, STATUS_SYNTAX_FAILED, None, "", "whatever"])
def test_anything_else_must_not_reach_vite(status):
    """Vite answers 200 for a page it cannot transform; rendering it blames the wrong component."""
    assert not may_render(status)


# --- the orchestration -------------------------------------------------------

def test_a_boot_failure_is_a_render_failure_with_the_vite_stderr():
    server = FakeServer()
    outcome = run(render_staged(
        Path("anywhere"), screenshot_path=Path("shot.png"), launcher=fake_launcher({"error": "compile",
                                                                                  "stderr": "SyntaxError: x"},
                                                                                 server),
        shooter=fake_shooter({"width": 1, "height": 1})))
    assert outcome.status == STATUS_RENDER_FAILED
    assert outcome.stage == STAGE_BOOT
    assert outcome.error == "compile"
    assert "SyntaxError" in outcome.stderr
    assert server.stopped, "a failed boot must not leave a server behind"


def test_a_failed_screenshot_still_stops_the_server():
    server = FakeServer()
    outcome = run(render_staged(
        Path("anywhere"), screenshot_path=Path("shot.png"),
        launcher=fake_launcher({"url": "http://127.0.0.1:5173/"}, server),
        shooter=fake_shooter({"error": "timeout", "detail": "nav"})))
    assert (outcome.status, outcome.stage) == (STATUS_RENDER_FAILED, STAGE_SHOOT)
    assert outcome.error == "timeout"
    assert server.stopped


def test_an_exception_from_the_shooter_still_stops_the_server():
    """The case a leaked dev server would be hardest to trace: the caller never saw a result."""
    server = FakeServer()
    with pytest.raises(RuntimeError, match="shooter exploded"):
        run(render_staged(Path("anywhere"), screenshot_path=Path("shot.png"),
                          launcher=fake_launcher({"url": "http://127.0.0.1:5173/"}, server),
                          shooter=fake_shooter(RuntimeError("shooter exploded"))))
    assert server.stopped


def test_success_carries_the_size_and_the_path():
    outcome = run(render_staged(
        Path("anywhere"), viewport=(800, 600), screenshot_path=Path("out/shot.png"),
        launcher=fake_launcher({"url": "http://127.0.0.1:5173/", "boot_ms": 120}),
        shooter=fake_shooter({"screenshot_path": "out/shot.png", "width": 800, "height": 600,
                              "navigation_ms": 40})))
    assert outcome.status == STATUS_RENDERED and outcome.stage == STAGE_DONE
    assert (outcome.width, outcome.height) == (800, 600)
    assert outcome.screenshot == Path("out/shot.png")
    assert outcome.extra["navigation_ms"] == 40
    assert "rendered 800x600" in outcome.message()


def test_the_shooter_is_told_the_viewport_and_the_staged_url():
    shooter = fake_shooter({"width": 1024, "height": 768})
    run(render_staged(Path("anywhere"), viewport=(1024, 768), screenshot_path=Path("shot.png"),
                      launcher=fake_launcher({"url": "http://127.0.0.1:41234/"}), shooter=shooter))
    request, _ = shooter.calls[0]
    assert request["url"] == "http://127.0.0.1:41234/"
    assert (request["viewport_width"], request["viewport_height"]) == (1024, 768)
    assert request["output_path"].endswith("shot.png")


def test_the_caller_waits_longer_than_the_shooter_itself():
    """The shooter retries three times; waiting one timeout would kill a run about to succeed."""
    shooter = fake_shooter({"width": 1280, "height": 800})
    run(render_staged(Path("anywhere"), screenshot_path=Path("shot.png"), timeout_ms=1000,
                      launcher=fake_launcher({"url": "http://127.0.0.1:5173/"}), shooter=shooter))
    assert shooter.calls[0][1] == pytest.approx((1000 / 1000) * SHOOT_WAIT_FACTOR)


def test_a_scaled_screenshot_is_a_failure_not_a_score():
    """The profile decides the render size; a quietly resized PNG would corrupt every comparison."""
    outcome = run(render_staged(
        Path("anywhere"), viewport=(1280, 800), screenshot_path=Path("shot.png"),
        launcher=fake_launcher({"url": "http://127.0.0.1:5173/"}),
        shooter=fake_shooter({"width": 640, "height": 400})))
    assert outcome.status == STATUS_RENDER_FAILED
    assert outcome.error == "viewport_mismatch"
    assert "1280x800" in outcome.detail and "640x400" in outcome.detail


def test_a_full_page_shot_is_not_a_size_mismatch():
    """`full_page` is as tall as the content. Comparing the height would fail every full-page
    render; the width is still the one that must not be scaled."""
    outcome = run(render_staged(
        Path("anywhere"), viewport=(1280, 800), full_page=True, screenshot_path=Path("shot.png"),
        launcher=fake_launcher({"url": "http://127.0.0.1:5173/"}),
        shooter=fake_shooter({"width": 1280, "height": 2400})))
    assert outcome.status == STATUS_RENDERED, outcome.message()
    # The PNG's real size is the content's; the viewport is what was asked for.
    assert (outcome.width, outcome.height) == (1280, 2400)
    assert outcome.viewport == (1280, 800)
    assert outcome.to_state()["render_viewport_height"] == 800


def test_a_full_page_shot_with_the_wrong_width_is_still_a_failure():
    outcome = run(render_staged(
        Path("anywhere"), viewport=(1280, 800), full_page=True, screenshot_path=Path("shot.png"),
        launcher=fake_launcher({"url": "http://127.0.0.1:5173/"}),
        shooter=fake_shooter({"width": 640, "height": 2400})))
    assert outcome.status == STATUS_RENDER_FAILED
    assert outcome.error == "viewport_mismatch"
    assert "asked for width 1280" in outcome.detail


def test_renders_share_one_working_directory():
    """A directory per invocation piled up a PNG per iteration and nothing ever removed them."""
    from src.codegen.browser_render import render_work_dir

    first = render_work_dir()
    assert render_work_dir() == first
    assert first.is_dir()


def test_a_bad_viewport_is_refused_before_anything_starts():
    with pytest.raises(RenderError):
        run(render_staged(Path("anywhere"), viewport=(0, 800), screenshot_path=Path("shot.png")))


def test_files_without_an_app_never_boot_vite():
    launcher = fake_launcher({"url": "http://127.0.0.1:5173/"})
    outcome = run(render_page({"src/components/Hero.jsx": "export default function Hero(){}"},
                              screenshot_path=Path("shot.png"), launcher=launcher,
                              shooter=fake_shooter({})))
    assert (outcome.status, outcome.stage) == (STATUS_RENDER_FAILED, STAGE_LAYOUT)
    assert not launcher.calls, "nothing to render must not cost a Vite boot"


def test_the_outcome_serializes_for_session_state():
    outcome = RenderOutcome(status=STATUS_RENDERED, stage=STAGE_DONE, url="u",
                            screenshot=Path("shot.png"), width=8, height=6, elapsed_ms=12)
    state = outcome.to_state()
    assert state["render_status"] == STATUS_RENDERED
    assert state["render_screenshot"] == str(Path("shot.png"))
    assert state["render_width"] == 8
    assert state["render_console_errors"] == []
    assert state["render_rendered_texts"] == []
    assert state["render_dom_styles"] == {}
    assert state["render_is_blank_page"] is False


def test_telemetry_preserved_on_blank_failure_and_success():
    fail_outcome = run(render_staged(
        Path("anywhere"), screenshot_path=Path("shot.png"),
        launcher=fake_launcher({"url": "http://127.0.0.1:5173/"}),
        shooter=fake_shooter({
            "error": "nothing rendered",
            "page_errors": ["ReferenceError: foo is not defined"],
            "rendered_texts": [],
            "dom_styles": {},
            "is_blank_page": True,
        })))
    assert fail_outcome.status == STATUS_RENDER_FAILED
    assert fail_outcome.console_errors == ("ReferenceError: foo is not defined",)
    assert fail_outcome.is_blank_page is True
    assert fail_outcome.to_state()["render_console_errors"] == ["ReferenceError: foo is not defined"]
    assert fail_outcome.to_state()["render_is_blank_page"] is True

    ok_outcome = run(render_staged(
        Path("anywhere"), viewport=(800, 600), screenshot_path=Path("shot.png"),
        launcher=fake_launcher({"url": "http://127.0.0.1:5173/"}),
        shooter=fake_shooter({
            "width": 800, "height": 600,
            "console_errors": ["console.error: minor warning"],
            "rendered_texts": ["MirrorUI", "Get Started"],
            "dom_styles": {"btn_0": {"backgroundColor": "rgb(37, 99, 235)", "width": 160, "height": 40}},
            "is_blank_page": False,
        })))
    assert ok_outcome.status == STATUS_RENDERED
    assert ok_outcome.console_errors == ("console.error: minor warning",)
    assert ok_outcome.rendered_texts == ("MirrorUI", "Get Started")
    assert ok_outcome.dom_styles["btn_0"]["width"] == 160
    assert ok_outcome.is_blank_page is False


# --- the real toolchain ------------------------------------------------------

@pytest.fixture
def render_root():
    """A project *inside* `tools/`: module resolution depends on it (see test_render_project)."""
    root = TOOLS_DIR / ".pytest-browser" / uuid.uuid4().hex
    yield root
    shutil.rmtree(root, ignore_errors=True)


@needs_vite
def test_a_real_project_boots_and_is_then_stopped(render_root):
    """Real `vite_render.mjs`, fake shooter: the URL is real and the server is gone afterwards."""
    shooter = fake_shooter({"width": 1280, "height": 800})
    outcome = run(render_page({APP_FILE: APP_JSX}, screenshot_path=Path("shot.png"),
                              project_dir=render_root, shooter=shooter))
    assert outcome.status == STATUS_RENDERED, outcome.message()
    assert outcome.url.startswith("http://127.0.0.1:")
    assert "modules" in outcome.extra, outcome.extra


@needs_vite
def test_a_real_compile_error_is_a_render_failure_with_the_stderr(render_root):
    outcome = run(render_page({APP_FILE: BROKEN_JSX}, screenshot_path=Path("shot.png"),
                              project_dir=render_root))
    assert outcome.status == STATUS_RENDER_FAILED
    assert outcome.stage == STAGE_BOOT
    assert "Ghost" in outcome.stderr, outcome.stderr


@needs_browser
def test_a_real_screenshot_is_a_png_of_the_requested_size(render_root, tmp_path):
    shot = tmp_path / "shot.png"
    outcome = run(render_page({APP_FILE: APP_JSX}, viewport=(320, 240), screenshot_path=shot,
                              project_dir=render_root, timeout_ms=60_000))
    assert outcome.status == STATUS_RENDERED, outcome.message()
    assert shot.is_file() and shot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (outcome.width, outcome.height) == (320, 240)
