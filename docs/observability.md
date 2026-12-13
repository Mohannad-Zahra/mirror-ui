# Observability (ISSUE-044)

Every stage of the pipeline can emit an OpenTelemetry span. It is **off unless asked for**, and that
default is the design: a run that is not being debugged should not pay for attribute dictionaries and
an exporter, and codegen has to import and run on a machine where `opentelemetry` was never installed.

## Turning it on

```powershell
python run_pipeline.py inputs/profile.png --debug-trace trace.json
```

or, for a runner that has no flag:

```powershell
$env:MIRROR_UI_TRACE = "trace.json"
```

`configure(path=...)` installs one `TracerProvider` per process (a second call returns the first, so
two libraries configuring themselves cannot double every span). The trace file is created **empty at
configure time**: a run that produced no spans leaves an artifact that says exactly that, rather than
leaving nothing to inspect.

Three ways to get no tracing, all normal: `opentelemetry` is not installed, `OTEL_SDK_DISABLED=1`, or
nothing was passed to export to.

## What a span contains

| field | meaning |
|---|---|
| `name` | the stage — the agent's own `name` (`VisualComparisonAgent`), or the tool name |
| `latency_ms` | end − start, in milliseconds |
| `status` | `ok` or `error` |
| `error` | the exception text, or the ADK `error_code` that ended the run |
| `attributes` | `agent`, `component`, `stage`, `events`, `error_codes`, `retry_count`, `output_state_keys`, `iteration` |

`component` is the real symbol (`src.codegen.fanout.generate_tree`). Two of the seven stage names in
the issue are not classes in this codebase: **`ComponentizationAgent`** is
`fanout.plan_components`, and **`CodeGenAgent`** is `CodeGenFanOutAgent`. The span carries the stage
name the issue asks for *and* the real symbol, because a trace that quietly renames things is worse
than one that explains them.

## How the pipeline is instrumented

* **Agents** — `@traced_agent` wraps `_run_async_impl` on every `BaseAgent` subclass. A callback
  registered on the class would never be invoked by ADK for a custom agent, which produces an
  apparently-configured tracer that records nothing; wrapping the generator cannot lie.
* **Tools** — `@traced_tool("FileAssemblyTool")` around `FileAssemblyTool.run`,
  `verify_repeated_patterns` and the RAG retrieval function.
* **Stages that are functions** — `stage_span("ComponentizationAgent", ...)` inside `generate_tree`.

## Why the trace cannot change the run

* `span()` is a context manager over the *current* span, so agents nest naturally: a render inside a
  validation loop shows up under it, without passing a context object through the pipeline.
* `traced_agent` yields each event as it arrives and only reads `error_code` / `state_delta` to
  describe it — the events that leave the generator are the same objects, in the same order. There is
  a test that asserts exactly this with tracing on and off.
* An exporter that cannot write (read-only tree, missing directory) is logged and dropped. Telemetry
  decides whether you can see a run, never whether the run happens.
* A span measures the **generator's life**, not just the model call: while the consumer is handling
  an event, the span is still open. That is the honest number for "how long this stage occupied the
  pipeline", and it is why the render span is not read as "Chromium took that long".
* The budget the issue sets — 50 ms per span — is asserted as a measurement: 500 spans are timed and
  the mean must stay under it. On the development machine it is a few microseconds.

## Reading a trace

`summarise()` turns the records into the per-stage picture: how many spans, total and worst latency,
and how many errored. `run_pipeline.py --debug-trace` prints it at the end of the run.
