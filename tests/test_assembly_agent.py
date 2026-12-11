"""
Tests for the ADK shell of ISSUE-043 (GitHub #44): `OutputAssemblyAgent`.

The selection and the writing are tested without ADK in `test_assembly.py`. What is pinned here is
that the shell writes where it was told, records the exit code where the CLI can read it, and
escalates in both directions — this is the last agent in the pipeline, so "keep going" is never an
option.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("google.adk", reason="the ADK wrappers need google-adk (requirements-codegen.txt)")

from src.codegen.adk_agents import STATE_CODEGEN_FILES, OutputAssemblyAgent
from src.codegen.assembly import REPORT_FILENAME, read_report

APP = 'import Hero from "./components/Hero";\nexport default function App() {\n  return <Hero />;\n}\n'
HERO_BEST = "export default function Hero() {\n  return <h1>best</h1>;\n}\n"
HERO_LAST = "export default function Hero() {\n  return <h1>last</h1>;\n}\n"


def run(coro):
    return asyncio.run(coro)


def make_ctx(state):
    return SimpleNamespace(session=SimpleNamespace(state=dict(state), app_name="app",
                                                   user_id="u1", id="s1"))


def events(agent, ctx):
    async def collect():
        return [e async for e in agent._run_async_impl(ctx)]

    return run(collect())


def compiled_state():
    return {"codegen_files": {"src/App.jsx": APP, "src/components/Hero.jsx": HERO_LAST},
            "best_files": {"src/App.jsx": APP, "src/components/Hero.jsx": HERO_BEST},
            "best_score": 0.91, "best_iteration": 2, "validation_status": "passed"}


def test_the_agent_writes_the_best_candidate_and_exits_zero(tmp_path):
    agent = OutputAssemblyAgent(output_dir=str(tmp_path))
    [event] = events(agent, make_ctx(compiled_state()))
    assert (tmp_path / "src/components/Hero.jsx").read_text() == HERO_BEST
    assert read_report(str(tmp_path))["best_score"] == 0.91
    assert event.actions.state_delta["assembly_exit_code"] == 0
    assert event.actions.escalate


def test_a_page_that_never_compiled_escalates_with_the_reason(tmp_path):
    state = compiled_state()
    state["validation_status"] = "syntax_failed"
    [event] = events(OutputAssemblyAgent(output_dir=str(tmp_path)), make_ctx(state))
    assert event.error_code == "ASSEMBLY_FAILED"
    assert event.actions.state_delta["assembly_exit_code"] == 1
    assert event.actions.escalate


def test_the_output_directory_is_where_the_agent_was_told(tmp_path):
    target = tmp_path / "dist" / "page"
    events(OutputAssemblyAgent(output_dir=str(target)), make_ctx(compiled_state()))
    assert (target / "src/App.jsx").is_file()
    assert (target / REPORT_FILENAME).is_file()


def test_the_report_path_is_recorded_in_state_so_the_cli_can_print_it(tmp_path):
    [event] = events(OutputAssemblyAgent(output_dir=str(tmp_path)), make_ctx(compiled_state()))
    delta = event.actions.state_delta
    assert Path(delta["assembly_report_path"]).is_file()
    assert delta["assembly_written"] == ["src/App.jsx", "src/components/Hero.jsx"]


def test_the_generated_files_in_state_are_not_touched_by_writing_them(tmp_path):
    """Writing to disk must not rewrite the session's snapshot: the next iteration still needs it."""
    state = compiled_state()
    ctx = make_ctx(state)
    before = dict(ctx.session.state[STATE_CODEGEN_FILES])
    events(OutputAssemblyAgent(output_dir=str(tmp_path)), ctx)
    assert ctx.session.state[STATE_CODEGEN_FILES] == before
