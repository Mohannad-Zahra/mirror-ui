"""ISSUE-044: OpenTelemetry tracing for the pipeline (`docs/guides/observability.md`)."""

from src.observability.tracing import (DEFAULT_TRACE_FILE, REQUIRED_SPAN_NAMES, TRACE_ENV,
                                       JsonFileSpanExporter, configure, configure_from_env, enabled,
                                       exporter_spans, reset, span, stage_span, summarise,
                                       traced_agent, traced_tool)

__all__ = ["DEFAULT_TRACE_FILE", "REQUIRED_SPAN_NAMES", "TRACE_ENV", "JsonFileSpanExporter",
           "configure", "configure_from_env", "enabled", "exporter_spans", "reset", "span",
           "stage_span", "summarise", "traced_agent", "traced_tool"]
