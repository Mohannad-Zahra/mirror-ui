"""
ISSUE-044 (GitHub #45): OpenTelemetry spans around the pipeline, and nothing around the pipeline.

Observability has exactly one hard requirement and one hard prohibition. It must answer "which stage
was slow, and which one failed" for a run that already happened; and it must not change the run. The
prohibition is the one that gets violated in practice, so it drives the design:

  * **Tracing is off unless it is asked for.** `configure()` is the only thing that installs a
    `TracerProvider`. Without it, every `span()` here is a no-op: no sampling, no dictionary of
    attributes, no exporter. A hot loop in a 3B-model pipeline cannot pay for telemetry it will not
    read.
  * **A failing exporter cannot fail a run.** `SimpleSpanProcessor` swallows exporter exceptions, and
    `configure()` returns `None` rather than raising when `opentelemetry` is not installed. Codegen
    must import and run on a machine that has never seen the SDK.
  * **A span never swallows or re-orders events.** `traced_agent` wraps the async generator and
    yields each event as it arrives; the trace is a side effect of iterating, and the last event is
    produced before the span is closed only because the generator is exhausted first.

What is recorded, per span: `name`, `start_ns`, `end_ns`, `latency_ms`, `status` (`ok` / `error`),
`error` (the exception or the ADK `error_code`), plus whatever attributes the caller set. Two of the
seven names in the issue's acceptance criteria — `ComponentizationAgent` and `CodeGenAgent` — do not
exist as classes in this codebase (componentization is a function, and the code generator is
`CodeGenFanOutAgent`), so the spans carry the stage name *and* the real symbol in `component=`;
`docs/guides/observability.md` says so in one line, because a trace that quietly renames things is worse than
one that explains them.
"""

import functools
import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

log = logging.getLogger(__name__)

SERVICE_NAME = "mirror-ui"
TRACE_ENV = "MIRROR_UI_TRACE"
DEFAULT_TRACE_FILE = "trace.json"

# The stage names the issue asks for. Kept in one place so a rename is one edit and the tests can
# assert the whole set rather than a hand-typed list.
REQUIRED_SPAN_NAMES = (
    "IngestionAgent",
    "ComponentizationAgent",
    "CodeGenAgent",
    "JSXValidatorAgent",
    "BrowserRenderAgent",
    "VisualComparisonAgent",
    "OutputAssemblyAgent",
)

_lock = threading.Lock()
_provider = None
_tracer = None
_exporters: List[Any] = []


# --- the exporter -------------------------------------------------------------

class JsonFileSpanExporter:
    """Write spans as JSON — the `--debug-trace trace.json` format.

    Deliberately not `ConsoleSpanExporter` piped into a file: that shape is OTel's internal span
    representation (ids, resource blocks, `{"value": ...}` wrappers around every attribute), which no
    one reads by hand and which breaks when the SDK changes. This writes the six fields the issue
    asks for and the attributes as they were set.

    One span, one append: a crash mid-run still leaves the spans recorded up to that point, which is
    exactly the run you need the trace for.
    """

    def __init__(self, path: str):
        self.path = Path(path)
        self.spans: List[Dict[str, Any]] = []
        # The artifact exists from the moment tracing is configured: a run that produced no spans
        # leaves a file saying exactly that, instead of leaving nothing to inspect. A directory that
        # cannot be written is logged and ignored — telemetry never decides whether a run happens.
        try:
            self._write()
        except OSError as e:
            log.warning("could not create trace file %s: %s", self.path, e)

    def export(self, spans) -> int:
        from opentelemetry.sdk.trace.export import SpanExportResult

        for span in spans:
            self.spans.append(_span_record(span))
        try:
            self._write()
        except OSError as e:  # a read-only working directory must not end the run
            log.warning("could not write trace to %s: %s", self.path, e)
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def _write(self) -> None:
        self.path.write_text(json.dumps({"service": SERVICE_NAME, "spans": self.spans},
                                        indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _span_record(span) -> Dict[str, Any]:
    context = span.get_span_context()
    start_ns, end_ns = span.start_time, span.end_time or span.start_time
    return {
        "name": span.name,
        "trace_id": format(context.trace_id, "032x"),
        "span_id": format(context.span_id, "016x"),
        "parent_span_id": (format(span.parent.span_id, "016x") if span.parent else None),
        "start_ns": start_ns,
        "end_ns": end_ns,
        "latency_ms": round((end_ns - start_ns) / 1_000_000, 3),
        "status": "error" if span.status.status_code.name == "ERROR" else "ok",
        "error": span.status.description,
        "attributes": dict(span.attributes or {}),
    }


# --- setup --------------------------------------------------------------------

def configure(path: Optional[str] = None, *, console: bool = False, exporter=None,
              service_name: str = SERVICE_NAME) -> Optional[Any]:
    """Install a `TracerProvider`. Returns it, or `None` when telemetry is unavailable or disabled.

    `None` is a normal answer: it means every `span()` in the process is a no-op from here on. The
    three ways to get it are "opentelemetry is not installed", "OTEL_SDK_DISABLED is set" and "the
    caller passed nothing to export to".

    Idempotent on purpose — a runner that configures twice (a `--debug-trace` flag and a library
    that configures itself) must not end up with two providers and doubled spans.
    """
    global _provider, _tracer
    with _lock:
        if _provider is not None:
            # Already configured — by the flag, by a library, or by a test fixture. A second
            # provider would double every span and interleave two trace files. A *different* target
            # is said out loud, because silently writing to the first path is the kind of thing you
            # discover after an hour of staring at an empty trace.json.
            if path and not any(getattr(e, "path", None) == Path(path) for e in _exporters):
                log.warning("tracing is already configured; the spans go to %s, not %s",
                            [str(getattr(e, "path", "?")) for e in _exporters] or "another exporter",
                            path)
            return _provider
        if os.environ.get("OTEL_SDK_DISABLED", "").lower() in ("1", "true", "yes"):
            log.debug("OTEL_SDK_DISABLED is set; tracing stays off")
            return None
        if exporter is None and not console and path is None:
            return None
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        except ImportError:  # no SDK on this machine: nothing to configure, and nothing to fail
            log.debug("opentelemetry-sdk is not installed; tracing stays off")
            return None

        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        if path:
            file_exporter = JsonFileSpanExporter(path)
            _exporters.append(file_exporter)
            provider.add_span_processor(SimpleSpanProcessor(file_exporter))
        if console:
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter

            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        if exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(exporter))
        _provider, _tracer = provider, provider.get_tracer(SERVICE_NAME)
        return provider


def configure_from_env(env: Optional[Dict[str, str]] = None, **kwargs) -> Optional[Any]:
    """`MIRROR_UI_TRACE=trace.json` configures tracing without a flag, for runners that have none."""
    env = os.environ if env is None else env
    path = env.get(TRACE_ENV)
    return configure(path=path, **kwargs) if path else None


def reset() -> None:
    """Drop the provider and every exporter. Tests call this; a process calls it never."""
    global _provider, _tracer
    with _lock:
        provider, _provider_backup = _provider, None
        if provider is not None:
            try:
                provider.shutdown()   # drops the processor thread; the exporters stop with it
            except Exception:  # a provider that cannot stop cannot be allowed to fail a shutdown
                pass
        for exporter in _exporters:
            try:
                exporter.shutdown()
            except Exception:
                pass
        _exporters.clear()
        _provider, _tracer = None, None


def exporter_spans(*, path: Optional[str] = None) -> List[Dict[str, Any]]:
    """The records written so far, for tests and for `--debug-trace` reporting."""
    if path is not None:
        for exporter in _exporters:
            if getattr(exporter, "path", None) == Path(path):
                return list(exporter.spans)
    return [record for exporter in _exporters for record in getattr(exporter, "spans", [])]


def enabled() -> bool:
    return _tracer is not None


# --- spans --------------------------------------------------------------------

@contextmanager
def span(name: str, **attributes):
    """One span, or nothing at all. Never raises because of telemetry.

    Attribute values are filtered to the types OTel accepts: a dict or a list of dicts passed by
    accident would be dropped with a log line rather than raising inside a pipeline stage.
    """
    tracer = _tracer
    if tracer is None:
        yield None
        return
    from opentelemetry.trace import Status, StatusCode

    with tracer.start_as_current_span(name) as current:
        for key, value in attributes.items():
            cleaned = _attribute(value)
            if cleaned is not None:
                current.set_attribute(key, cleaned)
        try:
            yield current
        except Exception as e:
            current.set_status(Status(StatusCode.ERROR, f"{type(e).__name__}: {e}"))
            current.record_exception(e)
            raise


def _attribute(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, (bool, int, float, str)) for v in value):
        return list(value)
    return None


def traced_agent(cls):
    """Class decorator: one span per agent run, named after the agent.

    Wraps `_run_async_impl` rather than adding an ADK callback, because these agents are `BaseAgent`
    subclasses whose whole behaviour is that generator — a callback registered on the class is not
    invoked by ADK for a custom agent, so it would produce an empty trace that looks configured.

    The generator is consumed inside the span, so `events`, `error_codes` and the size of the state
    delta are known when the span closes; the events themselves are handed on untouched.
    """
    if not hasattr(cls, "_run_async_impl"):  # not an agent class: leave it alone
        return cls
    original = cls._run_async_impl
    stage = cls.__name__

    @functools.wraps(original)
    async def traced(self, ctx):
        state = getattr(getattr(ctx, "session", None), "state", None) or {}
        started = time.perf_counter()
        events: List[Any] = []
        error_codes: List[str] = []
        with span(getattr(self, "name", stage), agent=getattr(self, "name", stage),
                  component=f"{cls.__module__}.{stage}", stage=stage,
                  input_state_keys=len(state),
                  iteration=state.get("correction_iterations") or state.get("iteration")) as current:
            try:
                async for event in original(self, ctx):
                    events.append(event)
                    code = getattr(event, "error_code", None)
                    if code:
                        error_codes.append(str(code))
                    yield event
            finally:
                if current is not None:
                    current.set_attribute("events", len(events))
                    current.set_attribute("retry_count",
                                          int(state.get("repair_attempts") or 0))
                    if error_codes:
                        current.set_attribute("error_codes", error_codes)
                    for event in events:
                        delta = getattr(getattr(event, "actions", None), "state_delta", None) or {}
                        if delta:
                            current.set_attribute("output_state_keys", len(delta))
                    current.set_attribute("duration_ms",
                                          round((time.perf_counter() - started) * 1000, 3))

    cls._run_async_impl = traced
    return cls


def traced_tool(name: Optional[str] = None):
    """Decorator for a tool function: one span per call, whether it is sync or async.

    Tool spans are siblings of the agent spans, not children of them, unless ADK runs the tool inside
    the agent's span — the parent is whatever span is current, which is the honest answer to "who
    called this".
    """
    def decorate(fn: Callable) -> Callable:
        label = name or getattr(fn, "__name__", "tool")

        if asyncio_iscoroutine(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args, **kwargs):
                with span(label, tool=label, args=len(args)):
                    return await fn(*args, **kwargs)

            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with span(label, tool=label, args=len(args)):
                return fn(*args, **kwargs)

        return wrapper

    return decorate


def asyncio_iscoroutine(fn: Callable) -> bool:
    import inspect

    return inspect.iscoroutinefunction(fn)


def stage_span(name: str, **attributes):
    """`span()` for a pipeline stage that is a function rather than an agent."""
    return span(name, **attributes)


def summarise(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """The per-stage picture a person actually wants: count, total and worst latency, failures."""
    summary: Dict[str, Any] = {}
    for record in records:
        entry = summary.setdefault(record["name"], {"spans": 0, "total_ms": 0.0, "max_ms": 0.0,
                                                    "errors": 0})
        entry["spans"] += 1
        entry["total_ms"] = round(entry["total_ms"] + float(record.get("latency_ms") or 0.0), 3)
        entry["max_ms"] = round(max(entry["max_ms"], float(record.get("latency_ms") or 0.0)), 3)
        if record.get("status") == "error":
            entry["errors"] += 1
    return summary
