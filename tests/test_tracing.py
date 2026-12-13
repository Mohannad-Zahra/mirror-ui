"""
Tests for ISSUE-044 (GitHub #45): OpenTelemetry spans around the pipeline.

Two things are being pinned, and the second one is the point:

  * a trace exists, and says what the issue asks for — every stage, its latency, its status;
  * the trace does not change the run. The events an agent yields are identical with tracing on and
    off, a failing exporter cannot fail a run, and the overhead per span stays under the 50 ms the
    issue allows (measured, not asserted by inspection).

The agent-level tests drive the real ADK classes with an empty context: several of them escalate with
an error event, which is exactly right — the span records the status, and that is what a trace is for.
"""

import asyncio
import importlib.util
import json
import os
import time

import pytest

from src.observability.tracing import (REQUIRED_SPAN_NAMES, TRACE_ENV, JsonFileSpanExporter,
                                       configure, configure_from_env, enabled, exporter_spans, reset,
                                       span, summarise, traced_agent, traced_tool)


# The no-op tests must run everywhere (they are what proves the pipeline works without the SDK); the
# ones that assert recorded spans need the SDK that produces them.
needs_sdk = pytest.mark.skipif(importlib.util.find_spec("opentelemetry.sdk") is None,
                               reason="opentelemetry-sdk is not installed (requirements-dev.txt)")


@pytest.fixture(autouse=True)
def clean_tracing():
    reset()
    yield
    reset()


@pytest.fixture()
def trace_file(tmp_path):
    return str(tmp_path / "trace.json")


def crashes(*_a, **_k):
    raise AssertionError("this test asserts the no-op path; nothing may be recorded")


# --- the no-op path -----------------------------------------------------------

def test_without_configure_a_span_records_nothing_and_never_raises():
    assert enabled() is False
    with span("IngestionAgent", agent="IngestionAgent") as current:
        assert current is None
    assert exporter_spans() == []


@needs_sdk
def test_the_sdk_switch_turns_tracing_off(trace_file, monkeypatch):
    monkeypatch.setenv("OTEL_SDK_DISABLED", "1")
    assert configure(path=trace_file) is None
    assert enabled() is False


@needs_sdk
def test_configuring_with_nothing_to_export_to_is_off_not_a_crash():
    assert configure() is None
    assert enabled() is False


def test_the_env_var_configures_tracing_for_runners_that_have_no_flag(trace_file):
    configure_from_env({TRACE_ENV: trace_file})
    assert enabled() is True
    with span("stage"):
        pass
    assert [record["name"] for record in exporter_spans(path=trace_file)] == ["stage"]


@needs_sdk
# --- the artifact -------------------------------------------------------------

def test_the_trace_file_exists_from_the_moment_tracing_is_configured(trace_file):
    """A run that produced no spans must still leave a file that says so."""
    configure(path=trace_file)
    document = json.loads(open(trace_file, encoding="utf-8").read())
    assert document["spans"] == [] and document["service"] == "mirror-ui"


@needs_sdk
def test_every_span_carries_latency_status_and_its_attributes(trace_file):
    configure(path=trace_file)
    with span("VisualComparisonAgent", agent="VisualComparisonAgent", iteration=2):
        time.sleep(0.005)
    [record] = json.loads(open(trace_file, encoding="utf-8").read())["spans"]
    assert record["name"] == "VisualComparisonAgent"
    assert record["latency_ms"] >= 5 and record["status"] == "ok"
    assert record["attributes"]["iteration"] == 2


@needs_sdk
def test_a_span_that_raised_is_recorded_as_an_error_and_the_exception_still_travels(trace_file):
    configure(path=trace_file)
    with pytest.raises(ValueError):
        with span("CodeGenFanOutAgent"):
            raise ValueError("the model returned nothing")
    [record] = json.loads(open(trace_file, encoding="utf-8").read())["spans"]
    assert record["status"] == "error" and "ValueError" in (record["error"] or "")


def test_an_unwritable_trace_path_does_not_end_the_run(tmp_path):
    """A read-only or missing directory costs the trace, never the run."""
    exporter = JsonFileSpanExporter(str(tmp_path / "missing-dir" / "trace.json"))
    assert exporter.spans == []
    from opentelemetry.sdk.trace.export import SpanExportResult

    with span("ignored"):
        pass
    assert exporter.export([]) in (SpanExportResult.SUCCESS, SpanExportResult.FAILURE)


@needs_sdk
def test_configuring_twice_keeps_one_provider(tmp_path):
    first = configure(path=str(tmp_path / "a.json"))
    second = configure(path=str(tmp_path / "a.json"))
    assert first is second


# --- the agents ---------------------------------------------------------------

pytest.importorskip("google.adk", reason="the agent spans need google-adk (requirements-codegen.txt)")

from google.adk.agents import BaseAgent  # noqa: E402
from google.adk.events import Event, EventActions  # noqa: E402
from types import SimpleNamespace  # noqa: E402


@traced_agent
class TinyAgent(BaseAgent):
    name: str = "TinyAgent"
    description: str = "yields a state delta and an error event, for the trace tests"

    async def _run_async_impl(self, ctx):
        yield Event(author=self.name, actions=EventActions(state_delta={"a": 1, "b": 2}))
        yield Event(author=self.name, error_code="SOMETHING_BROKE")


def ctx(state=None):
    return SimpleNamespace(session=SimpleNamespace(state=dict(state or {}), app_name="app",
                                                   user_id="u1", id="s1"))


def drive(agent, state=None):
    async def collect():
        return [event async for event in agent._run_async_impl(ctx(state))]

    return asyncio.run(collect())


@needs_sdk
def test_tracing_does_not_change_what_the_agent_produces(trace_file):
    """The prohibition that matters: same events, same order, tracing on or off."""
    without = drive(TinyAgent())
    configure(path=trace_file)
    with_tracing = drive(TinyAgent())
    assert [e.error_code for e in without] == [e.error_code for e in with_tracing]
    assert [e.actions.state_delta if e.actions else None for e in without] == \
        [e.actions.state_delta if e.actions else None for e in with_tracing]


@needs_sdk
def test_the_agent_span_records_the_events_the_errors_and_the_output_size(trace_file):
    configure(path=trace_file)
    drive(TinyAgent())
    [record] = json.loads(open(trace_file, encoding="utf-8").read())["spans"]
    assert record["name"] == "TinyAgent"
    attributes = record["attributes"]
    assert attributes["events"] == 2
    assert attributes["output_state_keys"] == 2
    assert attributes["error_codes"] == ["SOMETHING_BROKE"]


@needs_sdk
def test_a_tool_call_is_a_span_with_the_tool_name():
    @traced_tool("FileAssemblyTool")
    def tool(value):
        return value * 2

    exporter = _memory_exporter()
    configure(exporter=exporter)
    assert tool(21) == 42
    [record] = _records(exporter)
    assert record["name"] == "FileAssemblyTool" and record["attributes"]["tool"] == "FileAssemblyTool"


@needs_sdk
def test_an_async_tool_is_wrapped_too():
    @traced_tool("rag_retrieval_tool")
    async def tool(query):
        return ["example"]

    exporter = _memory_exporter()
    configure(exporter=exporter)
    assert asyncio.run(tool("nav")) == ["example"]
    assert [record["name"] for record in _records(exporter)] == ["rag_retrieval_tool"]


# --- helpers for the memory exporter -----------------------------------------

def _memory_exporter():
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    return InMemorySpanExporter()


def _records(exporter):
    return [{"name": s.name, "status": "ok" if s.status.status_code.name != "ERROR" else "error",
             "attributes": dict(s.attributes or {}),
             "latency_ms": (s.end_time - s.start_time) / 1_000_000} for s in exporter.get_finished_spans()]


@needs_sdk
# --- the acceptance criteria --------------------------------------------------

def test_the_seven_named_stages_all_produce_a_span(trace_file, tmp_path):
    """AC: `trace.json` contains spans for the seven stages the issue names.

    Driven for real: the five ADK agents run with an empty context (several escalate, which is a
    recorded `error` status — that is a trace doing its job), and componentization + code generation
    run through `generate_tree` with a fake chat.
    """
    from src.codegen.adk_agents import (BrowserRenderAgent, IngestionAgent, JSXValidatorAgent,
                                        OutputAssemblyAgent, VisualComparisonAgent)
    from src.codegen.fanout import generate_tree

    configure(path=trace_file)
    # `OutputAssemblyAgent` writes to its output directory, so it is pointed at `tmp_path` — a test
    # that leaves `out/generated/codegen_report.json` in the repository is a test that pollutes it.
    for agent in (IngestionAgent(), JSXValidatorAgent(), BrowserRenderAgent(),
                  VisualComparisonAgent(), OutputAssemblyAgent(output_dir=str(tmp_path / "out"))):
        drive(agent)

    async def fake_chat(messages):
        return "export default function X() {\n  return <div />;\n}\n"

    tree = {"id": "page", "type": "container", "component_name": "App",
            "children": [{"id": "hero", "type": "text", "component_name": "Hero", "text": "hi",
                          "children": []}]}
    asyncio.run(generate_tree(tree, lambda role: fake_chat, max_concurrency=1))

    names = {record["name"] for record in json.loads(open(trace_file, encoding="utf-8").read())["spans"]}
    missing = [name for name in REQUIRED_SPAN_NAMES if name not in names]
    assert missing == [], f"missing spans: {missing}"


def test_the_summary_is_the_per_stage_picture():
    records = [{"name": "A", "latency_ms": 10.0, "status": "ok"},
               {"name": "A", "latency_ms": 30.0, "status": "error"},
               {"name": "B", "latency_ms": 5.0, "status": "ok"}]
    summary = summarise(records)
    assert summary["A"] == {"spans": 2, "total_ms": 40.0, "max_ms": 30.0, "errors": 1}
    assert summary["B"]["errors"] == 0


@needs_sdk
def test_a_span_costs_far_less_than_the_fifty_millisecond_budget(trace_file):
    """AC: no observability code adds more than 50 ms per span — measured, on this machine."""
    configure(path=trace_file)
    plain_start = time.perf_counter()
    for _ in range(500):
        pass
    baseline = time.perf_counter() - plain_start

    started = time.perf_counter()
    for index in range(500):
        with span("budget", index=index):
            pass
    per_span_ms = (time.perf_counter() - started - baseline) / 500 * 1000
    assert per_span_ms < 50, f"{per_span_ms:.3f} ms per span"


def test_the_cli_flag_produces_the_trace_file_it_names(tmp_path):
    """AC 1, on the real entry point: `--debug-trace PATH` writes PATH."""
    import subprocess
    import sys
    from pathlib import Path

    target = tmp_path / "trace.json"
    proc = subprocess.run([sys.executable, "run_pipeline.py", "--debug-trace", str(target)],
                          cwd=str(Path(__file__).parent.parent), capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 2  # no input path: usage, but the trace was already configured
    assert target.is_file()
    assert json.loads(target.read_text(encoding="utf-8"))["spans"] == []


@needs_sdk
def test_a_second_different_trace_target_is_reported_not_silently_ignored(tmp_path, caplog):
    """Silently writing to the first path is discovered an hour later, staring at a second file."""
    configure(path=str(tmp_path / "first.json"))
    with caplog.at_level("WARNING"):
        configure(path=str(tmp_path / "second.json"))
    with span("stage"):
        pass
    assert not (tmp_path / "second.json").exists()
    assert (tmp_path / "first.json").exists()
    assert "already configured" in caplog.text


@needs_sdk
def test_the_env_var_reaches_the_cli_not_just_the_library(tmp_path):
    """The docs promise `MIRROR_UI_TRACE`; an entry point that ignores it makes the docs a lie."""
    import subprocess
    import sys
    from pathlib import Path

    target = tmp_path / "env.json"
    env = dict(os.environ, **{TRACE_ENV: str(target)})
    env.pop("OTEL_SDK_DISABLED", None)
    subprocess.run([sys.executable, "run_pipeline.py"], cwd=str(Path(__file__).parent.parent),
                   env=env, capture_output=True, text=True, timeout=120)
    assert target.is_file()


def test_a_wrapped_tool_returns_exactly_what_the_unwrapped_one_did():
    """The second prohibition, for tools: same result, same exception, tracing on or off."""
    calls = []

    def tool(value):
        calls.append(value)
        return value * 3

    wrapped = traced_tool("FileAssemblyTool")(tool)
    exporter = _memory_exporter()
    configure(exporter=exporter)
    assert wrapped(7) == tool(7) == 21
    assert calls == [7, 7]
    assert len(exporter.get_finished_spans()) == 1


def test_a_tool_that_raises_still_raises_the_same_exception():
    def tool():
        raise KeyError("missing child")

    wrapped = traced_tool("subtree_hash_tool")(tool)
    with pytest.raises(KeyError, match="missing child"):
        wrapped()
