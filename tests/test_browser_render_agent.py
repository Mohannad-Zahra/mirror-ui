"""
Tests for the ADK shell of ISSUE-040 (GitHub #41): `BrowserRenderAgent`.

The orchestration itself is tested in `test_browser_render.py` without ADK. What is tested here is
the *agent*: it refuses a page the syntax gate has not cleared, it records `render_failed` without
stopping the loop, and it stores the PNG as an ADK Artifact with a version.

`google-adk` is not in `requirements.txt` (it is a codegen extra), so this file skips instead of
failing when the package is absent.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("google.adk", reason="the ADK wrappers need google-adk (requirements-codegen.txt)")

from src.codegen.adk_agents import (STATE_RENDER_ARTIFACT, STATE_RENDER_VIEWPORT, BrowserRenderAgent,
                                    save_render_artifact)
from src.codegen.browser_render import STAGE_DONE, STAGE_BOOT, STATUS_RENDER_FAILED, STATUS_RENDERED, RenderOutcome
from src.codegen.adk_agents import STATE_CODEGEN_FILES, STATE_RENDER_VIEWPORT, STATE_VALIDATION_STATUS
from src.codegen.syntax_gate import STATUS_NEEDS_REPAIR, STATUS_PASSED

from src.codegen import adk_agents

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def run(coro):
    return asyncio.run(coro)


class FakeArtifactService:
    def __init__(self):
        self.saved = []
        self.versions = 0

    async def save_artifact(self, *, app_name, user_id, filename, artifact, session_id=None):
        self.versions += 1
        self.saved.append({"app": app_name, "user": user_id, "session": session_id,
                           "filename": filename, "artifact": artifact})
        return self.versions


def make_ctx(state, artifacts=None):
    return SimpleNamespace(session=SimpleNamespace(state=dict(state), app_name="app",
                                                   user_id="u1", id="s1"),
                           artifact_service=artifacts)


def events(agent, ctx):
    return run(_collect(agent, ctx))


async def _collect(agent, ctx):
    return [event async for event in agent._run_async_impl(ctx)]


def test_a_page_that_failed_its_syntax_gate_is_never_rendered(monkeypatch):
    def explode(*a, **k):                                    # pragma: no cover - must not be called
        raise AssertionError("render_page must not run for an unvalidated page")

    monkeypatch.setattr(adk_agents, "render_page", explode)
    ctx = make_ctx({STATE_CODEGEN_FILES: {"src/App.jsx": "x"},
                    STATE_VALIDATION_STATUS: STATUS_NEEDS_REPAIR})
    [event] = events(BrowserRenderAgent(), ctx)
    assert event.error_code == "RENDER_SKIPPED"
    assert event.actions.escalate
    assert "needs_repair" in event.error_message


def test_a_render_failure_is_recorded_and_does_not_stop_the_loop(monkeypatch):
    async def failing(*a, **k):
        return RenderOutcome(status=STATUS_RENDER_FAILED, stage=STAGE_BOOT,
                             error="compile", stderr="SyntaxError: x", elapsed_ms=5)

    monkeypatch.setattr(adk_agents, "render_page", failing)
    ctx = make_ctx({STATE_CODEGEN_FILES: {"src/App.jsx": "x"}, STATE_VALIDATION_STATUS: STATUS_PASSED})
    [event] = events(BrowserRenderAgent(), ctx)
    assert event.error_code == "RENDER_FAILED"
    assert "SyntaxError" in event.actions.state_delta["render_stderr"]
    assert event.actions.state_delta["render_status"] == STATUS_RENDER_FAILED
    assert event.actions.state_delta[STATE_RENDER_ARTIFACT] is None
    assert not event.actions.escalate, "a bad iteration still belongs to the loop"


def test_the_screenshot_becomes_an_artifact_with_a_version(monkeypatch, tmp_path):
    shot = tmp_path / "render.png"
    shot.write_bytes(PNG)

    async def ok(*a, **k):
        (k["screenshot_path"]).parent.mkdir(parents=True, exist_ok=True)
        k["screenshot_path"].write_bytes(PNG)
        return RenderOutcome(status=STATUS_RENDERED, stage=STAGE_DONE, url="http://127.0.0.1:1/",
                             screenshot=k["screenshot_path"], width=320, height=240, elapsed_ms=9)

    monkeypatch.setattr(adk_agents, "render_page", ok)
    artifacts = FakeArtifactService()
    ctx = make_ctx({STATE_CODEGEN_FILES: {"src/App.jsx": "x"}, STATE_VALIDATION_STATUS: STATUS_PASSED,
                    STATE_RENDER_VIEWPORT: (320, 240)}, artifacts)
    [event] = events(BrowserRenderAgent(), ctx)

    assert event.actions.state_delta["render_status"] == STATUS_RENDERED
    assert event.actions.state_delta[STATE_RENDER_ARTIFACT] == "render.png@1"
    [saved] = artifacts.saved
    assert (saved["app"], saved["user"], saved["session"], saved["filename"]) == \
        ("app", "u1", "s1", "render.png")
    assert saved["artifact"] is not None, "the artifact must carry the PNG itself, not a path"


def test_the_viewport_comes_from_session_state(monkeypatch):
    seen = {}

    async def ok(*a, **k):
        seen["viewport"] = k["viewport"]
        return RenderOutcome(status=STATUS_RENDERED, stage=STAGE_DONE, screenshot=Path("x.png"),
                             width=1024, height=768)

    monkeypatch.setattr(adk_agents, "render_page", ok)
    ctx = make_ctx({STATE_CODEGEN_FILES: {"src/App.jsx": "x"}, STATE_VALIDATION_STATUS: STATUS_PASSED,
                    STATE_RENDER_VIEWPORT: (1024, 768)})
    events(BrowserRenderAgent(), ctx)
    assert seen["viewport"] == (1024, 768)


def test_without_an_artifact_service_the_path_is_still_recorded(monkeypatch):
    async def ok(*a, **k):
        return RenderOutcome(status=STATUS_RENDERED, stage=STAGE_DONE, screenshot=Path("shot.png"),
                             width=8, height=6)

    monkeypatch.setattr(adk_agents, "render_page", ok)
    ctx = make_ctx({STATE_CODEGEN_FILES: {"src/App.jsx": "x"}, STATE_VALIDATION_STATUS: STATUS_PASSED})
    [event] = events(BrowserRenderAgent(), ctx)
    assert event.actions.state_delta[STATE_RENDER_ARTIFACT] is None
    assert event.actions.state_delta["render_screenshot"] == str(Path("shot.png"))


def test_the_viewport_falls_back_to_the_profile_image_and_says_so(monkeypatch, tmp_path):
    """Criterion 3 is "same resolution as the input image" — it is only true when the source says so."""
    pytest.importorskip("PIL")
    from PIL import Image

    profile = tmp_path / "profile.png"
    Image.new("RGB", (1024, 640)).save(profile)
    seen = {}

    async def ok(*a, **k):
        seen["viewport"] = k["viewport"]
        return RenderOutcome(status=STATUS_RENDERED, stage=STAGE_DONE, screenshot=Path("x.png"),
                             width=1024, height=640)

    monkeypatch.setattr(adk_agents, "render_page", ok)
    ctx = make_ctx({STATE_CODEGEN_FILES: {"src/App.jsx": "x"}, STATE_VALIDATION_STATUS: STATUS_PASSED})
    [event] = events(BrowserRenderAgent(input_image=str(profile)), ctx)
    assert seen["viewport"] == (1024, 640)
    assert event.actions.state_delta["render_viewport_source"] == "image"
    assert event.actions.state_delta["render_viewport"] == [1024, 640]


def test_a_defaulted_viewport_is_recorded_as_default(monkeypatch):
    """"It rendered at 1280x800" and "it rendered at the profile's size" are different claims."""
    async def ok(*a, **k):
        return RenderOutcome(status=STATUS_RENDERED, stage=STAGE_DONE, screenshot=Path("x.png"),
                             width=1280, height=800)

    monkeypatch.setattr(adk_agents, "render_page", ok)
    ctx = make_ctx({STATE_CODEGEN_FILES: {"src/App.jsx": "x"}, STATE_VALIDATION_STATUS: STATUS_PASSED})
    [event] = events(BrowserRenderAgent(), ctx)
    assert event.actions.state_delta["render_viewport_source"] == "default"


def test_an_unreadable_profile_is_an_error_not_a_silent_default(monkeypatch):
    async def ok(*a, **k):                                    # pragma: no cover - must not run
        raise AssertionError("a broken profile must not fall back to 1280x800")

    monkeypatch.setattr(adk_agents, "render_page", ok)
    ctx = make_ctx({STATE_CODEGEN_FILES: {"src/App.jsx": "x"}, STATE_VALIDATION_STATUS: STATUS_PASSED})
    [event] = events(BrowserRenderAgent(input_image="/nope/missing.png"), ctx)
    assert event.error_code == "RENDER_VIEWPORT_FAILED"


def test_a_bad_viewport_in_session_state_is_an_error_event_not_a_crash(monkeypatch):
    """`render_viewport: [0, 0]` used to reach `render_page` and raise from inside the agent."""
    async def must_not_run(*a, **k):                          # pragma: no cover - must not be called
        raise AssertionError("an impossible viewport must not reach the renderer")

    monkeypatch.setattr(adk_agents, "render_page", must_not_run)
    ctx = make_ctx({STATE_CODEGEN_FILES: {"src/App.jsx": "x"},
                    STATE_VALIDATION_STATUS: STATUS_PASSED,
                    STATE_RENDER_VIEWPORT: (0, 0)})
    [event] = events(BrowserRenderAgent(), ctx)
    assert event.error_code == "RENDER_VIEWPORT_FAILED"
    assert "positive" in event.error_message


def test_save_render_artifact_without_a_service_is_not_an_error(tmp_path):
    path = tmp_path / "render.png"
    path.write_bytes(PNG)
    ctx = SimpleNamespace(session=SimpleNamespace(app_name="a", user_id="u", id="s"),
                          artifact_service=None)
    assert run(save_render_artifact(ctx, path)) is None
