#!/usr/bin/env python
"""
Unified CLI Entry Point for UI-to-Code Pipeline.
Ref: Backlog ISSUE-048 / Epic 21; ISSUE-044 for `--debug-trace`.
"""

import argparse
import os
import sys

from src.common.env import load_repo_dotenv
from src.observability.tracing import (TRACE_ENV, configure, configure_from_env, enabled,
                                       exporter_spans, summarise)
from src.vision.pipeline import run_pipeline


def main(argv=None) -> int:
    load_repo_dotenv()
    parser = argparse.ArgumentParser(description="Run the UI-to-code pipeline on an image or PDF.")
    parser.add_argument("input", nargs="?", help="path to an image or a PDF")
    parser.add_argument("--debug-trace", metavar="PATH", default=None,
                        help="write an OpenTelemetry span trace to PATH (e.g. trace.json)")
    args = parser.parse_args(argv)

    # Configured before any stage runs, so the first span is recorded rather than the run being
    # half-traced. `MIRROR_UI_TRACE` is the same switch for runners that cannot take a flag — the
    # documentation promised it, so the entry point has to honour it.
    if args.debug_trace:
        configure(path=args.debug_trace)
    else:
        configure_from_env()
    trace_path = args.debug_trace or os.environ.get(TRACE_ENV)

    if not args.input:
        parser.print_usage()
        return 2

    run_pipeline(args.input)

    if trace_path and enabled():
        summary = summarise(exporter_spans(path=trace_path))
        print(f"trace written to {trace_path} ({len(summary)} stage(s))")
        for name, entry in sorted(summary.items()):
            print(f"  {name:<28} {entry['spans']} span(s)  max {entry['max_ms']} ms"
                  f"{'  errors: ' + str(entry['errors']) if entry['errors'] else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
