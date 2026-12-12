"""
Tests for the ADK shell of ISSUE-042 (GitHub #43).

The planning and the rewriting themselves are tested without ADK in `test_correction.py`. What is
pinned here is the bookkeeping the loop runs on: the accept escalates (the loop is over), the best
candidate is recorded on the iteration that is accepted too, `max_iterations` stops the run without
writing a brief nobody will use, and only the named component is rewritten.
"""

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("google.adk", reason="the ADK wrappers need google-adk (requirements-codegen.txt)")

from src.codegen.adk_agents import (STATE_CODEGEN_FILES, CorrectionPlannerAgent,
                                    TargetedCorrectionAgent, build_correction_planner,
                                    build_targeted_correction)
from src.codegen.correction import (STATE_BEST_FILES, STATE_BEST_SCORE, STATE_CORRECTION_BRIEF,
                                    STATE_CORRECTION_BRIEF_SOURCE, STATE_CORRECTION_CHANGED,
                                    STATE_CORRECTION_DECISION, STATE_CORRECTION_ITERATIONS,
                                    STATE_CORRECTION_STOP, STATE_CORRECTION_TARGETS)

TREE = {"id": "root", "component_name": "App",
        "children": [{"id": "header", "component_name": "Header", "children": []}]}
NAMES = {"root": "App", "header": "Header"}
FILES = {
    "src/App.jsx": "export default function App() {\n  return <Header />;\n}\n",
    "src/components/Header.jsx": "export default function Header() {\n  return <h1>hi</h1>;\n}\n",
}
HEADER_FIXED = "export default function Header() {\n  return <h1 className=\"mt-6\">hi</h1>;\n}\n"


def run(coro):
    return asyncio.run(coro)


def make_ctx(state):
    return SimpleNamespace(session=SimpleNamespace(state=dict(state), app_name="app",
                                                   user_id="u1", id="s1"))


def events(agent, ctx):
    async def collect():
        return [e async for e in agent._run_async_impl(ctx)]

    return run(collect())


def base_state(score, **extra):
    state = {STATE_CODEGEN_FILES: dict(FILES), "ui_tree": TREE, "component_names": NAMES,
             "visual_composite": score,
             "visual_discrepancies": [{"node_id": "header", "magnitude": 0.4, "iou": 0.3,
                                       "dx": 0.0, "dy": 0.4, "dw": 0.0, "dh": 0.0}],
             "visual_missing_nodes": [], "visual_extra_nodes": []}
    state.update(extra)
    return state


def planner(chat=None):
    async def never(messages):
        raise AssertionError("the planner must not be asked")

    return build_correction_planner(lambda role: chat or never)


def test_an_accept_ends_the_loop_and_records_the_candidate_as_the_best():
    ctx = make_ctx(base_state(0.93))
    [event] = events(planner(), ctx)
    delta = event.actions.state_delta
    assert delta[STATE_CORRECTION_DECISION] == "accept"
    assert delta[STATE_CORRECTION_STOP] == "accepted"
    assert delta[STATE_BEST_SCORE] == 0.93
    assert delta[STATE_BEST_FILES] == FILES
    assert event.actions.escalate


def test_a_low_score_writes_targets_and_a_brief_that_names_the_node():
    async def chat(messages):
        return "Move header down by 40% of its height."

    ctx = make_ctx(base_state(0.42))
    [event] = events(planner(chat), ctx)
    delta = event.actions.state_delta
    assert delta[STATE_CORRECTION_DECISION] == "revise"
    assert delta[STATE_CORRECTION_TARGETS][0]["node_id"] == "header"
    assert "header" in delta[STATE_CORRECTION_BRIEF]
    assert delta[STATE_CORRECTION_BRIEF_SOURCE] == "model"
    assert not event.actions.escalate


def test_max_iterations_stops_without_writing_a_brief_nobody_will_run():
    ctx = make_ctx(base_state(0.40, **{STATE_CORRECTION_ITERATIONS: 2}))
    agent = build_correction_planner(lambda role: None)
    agent.max_iterations = 3
    [event] = events(agent, ctx)
    delta = event.actions.state_delta
    assert delta[STATE_CORRECTION_STOP] == "max_iterations"
    assert delta[STATE_CORRECTION_ITERATIONS] == 3
    assert STATE_CORRECTION_BRIEF not in delta
    assert event.actions.escalate


def test_only_the_named_component_is_rewritten():
    async def chat(messages):
        assert "Cta" not in messages[-1]["content"]
        return HEADER_FIXED

    ctx = make_ctx({STATE_CODEGEN_FILES: dict(FILES),
                    STATE_CORRECTION_BRIEF: "Move header down.",
                    STATE_CORRECTION_TARGETS: [{"node_id": "header",
                                                "path": "src/components/Header.jsx",
                                                "reason": "40% too low"}]})
    [event] = events(build_targeted_correction(lambda role: chat), ctx)
    delta = event.actions.state_delta
    assert delta[STATE_CODEGEN_FILES]["src/components/Header.jsx"] == HEADER_FIXED
    assert delta[STATE_CODEGEN_FILES]["src/App.jsx"] == FILES["src/App.jsx"]
    assert delta[STATE_CORRECTION_CHANGED] == ["src/components/Header.jsx"]


def test_no_targets_is_an_error_not_an_empty_correction():
    ctx = make_ctx({STATE_CODEGEN_FILES: dict(FILES), STATE_CORRECTION_TARGETS: []})
    [event] = events(build_targeted_correction(lambda role: None), ctx)
    assert event.error_code == "NO_TARGET" and event.actions.escalate


def test_a_correction_that_changed_nothing_stops_the_loop():
    async def chat(messages):
        return FILES["src/components/Header.jsx"]

    ctx = make_ctx({STATE_CODEGEN_FILES: dict(FILES), STATE_CORRECTION_BRIEF: "",
                    STATE_CORRECTION_TARGETS: [{"node_id": "header",
                                                "path": "src/components/Header.jsx",
                                                "reason": "40% too low"}]})
    [event] = events(build_targeted_correction(lambda role: chat), ctx)
    assert event.actions.state_delta[STATE_CORRECTION_STOP] == "no_change"
    assert event.actions.escalate


def test_a_regression_does_not_overwrite_the_best_candidate_in_state():
    ctx = make_ctx(base_state(0.55, **{STATE_BEST_SCORE: 0.80, "best_iteration": 2,
                                       STATE_BEST_FILES: {"old": "winner"}}))
    [event] = events(planner(), ctx)
    delta = event.actions.state_delta
    assert delta[STATE_BEST_SCORE] == 0.80
    assert delta[STATE_BEST_FILES] == {"old": "winner"}


def test_a_rewrite_that_raises_is_an_event_not_a_traceback():
    """The other agents escalate on failure; a crash here would take the run down with the files
    still in state and still renderable."""
    async def chat(messages):
        raise RuntimeError("the model server hung up")

    ctx = make_ctx({STATE_CODEGEN_FILES: dict(FILES), STATE_CORRECTION_BRIEF: "",
                    STATE_CORRECTION_TARGETS: [{"node_id": "header",
                                                "path": "src/components/Header.jsx",
                                                "reason": "40% too low"}]})
    [event] = events(build_targeted_correction(lambda role: chat), ctx)
    assert event.error_code == "CORRECTION_FAILED" and event.actions.escalate
    assert event.actions.state_delta[STATE_CORRECTION_STOP] == "correction_failed"
