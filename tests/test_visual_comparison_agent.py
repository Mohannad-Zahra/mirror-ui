"""
Tests for the ADK shell of ISSUE-041 (GitHub #42): `VisualComparisonAgent`.

The scoring itself is tested without ADK in `test_visual_metrics.py` and `test_visual_comparison.py`.
What is pinned here is the agent's bookkeeping: a missing render stops the loop, a missing profile
does not, and the decision is written where ISSUE-042 will look for it.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("google.adk", reason="the ADK wrappers need google-adk (requirements-codegen.txt)")

from src.codegen.adk_agents import (STATE_CODEGEN_FILES, STATE_RENDER_VIEWPORT, STATE_UI_TREE,
                                    VisualComparisonAgent, STATE_INPUT_IMAGE)
from src.codegen.visual_comparison import STATE_VISUAL_ACCEPT, STATE_VISUAL_BRIEF

TREE = {
    "image_dimensions": {"width": 64, "height": 64},
    "root": {"id": "page", "type": "container", "bounds": {"x": 0, "y": 0, "w": 64, "h": 64},
             "children": [{"id": "header", "type": "header",
                           "bounds": {"x": 0, "y": 0, "w": 64, "h": 8}}]},
}


def run(coro):
    return asyncio.run(coro)


def make_ctx(state):
    return SimpleNamespace(session=SimpleNamespace(state=dict(state), app_name="app",
                                                   user_id="u1", id="s1"),
                           artifact_service=None)


def events(agent, ctx):
    async def collect():
        return [e async for e in agent._run_async_impl(ctx)]

    return run(collect())


def png(path: Path, colour=(90, 90, 90), size=(64, 64)) -> str:
    from PIL import Image

    Image.new("RGB", size, colour).save(path)
    return str(path)


def test_a_missing_render_stops_the_loop_instead_of_scoring_nothing(tmp_path):
    ctx = make_ctx({STATE_UI_TREE: TREE, "render_screenshot": str(tmp_path / "gone.png")})
    [event] = events(VisualComparisonAgent(), ctx)
    assert event.error_code == "NO_RENDER"
    assert event.actions.escalate


def test_a_matching_render_is_accepted_and_the_verdict_is_in_state(tmp_path):
    shot = png(tmp_path / "shot.png")
    ctx = make_ctx({STATE_UI_TREE: TREE, "render_screenshot": shot,
                    "render_boxes": {"page": {"x": 0, "y": 0, "w": 64, "h": 64},
                                     "header": {"x": 0, "y": 0, "w": 64, "h": 8}},
                    STATE_RENDER_VIEWPORT: (64, 64)})
    [event] = events(VisualComparisonAgent(), ctx)
    delta = event.actions.state_delta
    assert delta["visual_composite"] == pytest.approx(1.0)
    assert delta[STATE_VISUAL_ACCEPT] is True
    assert "score" in delta[STATE_VISUAL_BRIEF]


def test_a_render_that_lost_a_node_is_rejected_and_named(tmp_path):
    shot = png(tmp_path / "shot.png")
    ctx = make_ctx({STATE_UI_TREE: TREE, "render_screenshot": shot,
                    "render_boxes": {"page": {"x": 0, "y": 0, "w": 64, "h": 64}},
                    STATE_RENDER_VIEWPORT: (64, 64)})
    [event] = events(VisualComparisonAgent(), ctx)
    delta = event.actions.state_delta
    assert delta[STATE_VISUAL_ACCEPT] is False
    assert "header" in delta["visual_missing_nodes"]
    assert "header" in delta[STATE_VISUAL_BRIEF]


def test_with_a_profile_image_the_pixel_score_is_present(tmp_path):
    shot = png(tmp_path / "shot.png", colour=(90, 90, 90))
    profile = png(tmp_path / "profile.png", colour=(90, 90, 90))
    ctx = make_ctx({STATE_UI_TREE: TREE, "render_screenshot": shot, STATE_INPUT_IMAGE: profile,
                    "render_boxes": {"page": {"x": 0, "y": 0, "w": 64, "h": 64}},
                    STATE_RENDER_VIEWPORT: (64, 64)})
    [event] = events(VisualComparisonAgent(), ctx)
    assert event.actions.state_delta["visual_metrics"]["ssim"] == pytest.approx(1.0)


def test_without_a_profile_image_the_pixel_score_is_unavailable_not_perfect(tmp_path):
    shot = png(tmp_path / "shot.png")
    ctx = make_ctx({STATE_UI_TREE: TREE, "render_screenshot": shot,
                    "render_boxes": {"page": {"x": 0, "y": 0, "w": 64, "h": 64}},
                    STATE_RENDER_VIEWPORT: (64, 64)})
    [event] = events(VisualComparisonAgent(), ctx)
    assert event.actions.state_delta["visual_metrics"]["ssim"] is None
