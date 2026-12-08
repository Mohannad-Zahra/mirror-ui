"""
Google ADK wrappers for the Pipeline 2 components (requires `google-adk`, see requirements-codegen.txt).

IngestionAgent       ISSUE-028: custom agent (no LLM); stores the validated UIR in session state.
subtree_hash_tool    ISSUE-029: FunctionTool around verify_repeated_patterns.
rag_retrieval_tool   ISSUE-031: FunctionTool around the retrieval function.
CodeGenFanOutAgent   ISSUE-034: fans the UIR tree out to CodeGenAgent calls, wave by wave.
file_assembly_tool   ISSUE-034: FunctionTool around FileAssemblyTool.run (fan-in).
JSXValidatorAgent    ISSUE-035: syntax gate + auto-fix; escalates when the loop can stop.
RepairAgent          ISSUE-036: asks the model to fix the listed errors only.

The fan-out scheduling, assembly and state bookkeeping live in `src.codegen.fanout` as plain,
tested Python; the class below is only the ADK shell around it. That split matters here: ADK's
`ParallelAgent` is deprecated in favour of workflow graphs upstream, so the logic must not depend
on it. `requirements-codegen.txt` pins `google-adk<2` for the same reason.
"""

import json
from typing import Any, AsyncGenerator, Dict, Optional

from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.adk.tools import FunctionTool

from src.codegen.componentization import verify_repeated_patterns
from src.codegen.fanout import FileAssemblyTool, generate_tree
from src.codegen.ingestion import UIRValidationError, ingest_ui_tree
from src.codegen.rag.retrieval import rag_retrieval_tool as _rag_retrieval_function
from src.codegen.repair import make_repair
from src.codegen.syntax_gate import (STATUS_FIXED, STATUS_NEEDS_REPAIR, STATUS_PASSED,
                                    STATUS_SYNTAX_FAILED, advance_status, validate_files)

STATE_UI_TREE = "ui_tree"
STATE_UI_TREE_PATH = "ui_tree_path"
STATE_CODEGEN_FILES = "codegen_files"
STATE_VALIDATION_STATUS = "validation_status"
STATE_VALIDATION_ERRORS = "validation_errors"
STATE_REPAIR_ATTEMPTS = "repair_attempts"


class IngestionAgent(BaseAgent):
    """Reads ui_tree.json (constructor `ui_tree_path`, or session state 'ui_tree_path'), validates it,
    and stores it in session state under 'ui_tree'. On failure it emits an error Event
    (error_code + error_message, escalate=True) and stores nothing."""

    name: str = "IngestionAgent"
    description: str = "Validates ui_tree.json against the UIR v1.0.0 schema and loads it into session state."
    ui_tree_path: Optional[str] = None

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        path = self.ui_tree_path or ctx.session.state.get(STATE_UI_TREE_PATH)
        try:
            if not path:
                raise ValueError("no ui_tree_path given (constructor argument or session state)")
            doc = ingest_ui_tree(path)
        except UIRValidationError as e:
            yield Event(author=self.name, error_code="UIR_VALIDATION_FAILED",
                        error_message=json.dumps([v.to_dict() for v in e.violations]),
                        actions=EventActions(escalate=True))
            return
        except Exception as e:  # hard failures: missing file, unreadable path, ...
            yield Event(author=self.name, error_code="INGESTION_FAILED", error_message=str(e),
                        actions=EventActions(escalate=True))
            return
        yield Event(author=self.name, actions=EventActions(state_delta={STATE_UI_TREE: doc}))


class CodeGenFanOutAgent(BaseAgent):
    """Generates every component for the UIR in session state ('ui_tree'), one depth level at a
    time, siblings in parallel (see `src.codegen.fanout.generate_tree`).

    The model seam is injected because ADK agents are constructed by the runner, not by us:
    `build_codegen_fan_out(chat_for_role)` returns the class bound to one `role -> chat` factory.
    """

    name: str = "CodeGenFanOutAgent"
    description: str = "Fans a UIR tree out to parallel CodeGenAgent calls and assembles the files."
    max_concurrency: int = 3
    strict: bool = False

    # Set by `build_codegen_fan_out`; ADK builds agents from the class, so the seam cannot be a
    # pydantic field holding a callable.
    _chat_for_role = None

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        doc = ctx.session.state.get(STATE_UI_TREE)
        if not doc:
            yield Event(author=self.name, error_code="NO_UI_TREE",
                        error_message="session state has no 'ui_tree'; run IngestionAgent first",
                        actions=EventActions(escalate=True))
            return
        root = doc.get("root", doc) if isinstance(doc, dict) else doc
        try:
            result = await generate_tree(root, type(self)._chat_for_role,
                                         max_concurrency=max_concurrency_of(self),
                                         strict=self.strict)
        except Exception as e:  # strict mode, or a bug in the traversal: never swallow silently
            yield Event(author=self.name, error_code="CODEGEN_FAILED", error_message=str(e),
                        actions=EventActions(escalate=True))
            return
        delta = result.state()
        delta[STATE_CODEGEN_FILES] = dict(result.files)
        if result.failures:
            delta["codegen_failures"] = dict(result.failures)
        yield Event(author=self.name, actions=EventActions(state_delta=delta))


def max_concurrency_of(agent) -> int:
    return getattr(agent, "max_concurrency", 3)


def build_codegen_fan_out(chat_for_role, *, name: str = "CodeGenFanOutAgent",
                          max_concurrency: int = 3, strict: bool = False):
    """`chat_for_role` is `role -> async (messages) -> str`, e.g. `chat_for(router, role)`."""
    bound = type(name, (CodeGenFanOutAgent,), {
        "_chat_for_role": staticmethod(chat_for_role),
        "max_concurrency": max_concurrency,
        "strict": strict,
    })
    return bound


class JSXValidatorAgent(BaseAgent):
    """Runs the Babel gate over `codegen_files` from session state, applies the auto-fixes it can,
    and records `validation_status`.

    Loop semantics (ADK `LoopAgent` runs its sub-agents in order each iteration):
      * `passed` / `auto_fixed`  -> escalate, the loop is done with a valid page;
      * `syntax_failed`          -> escalate too: every repair attempt already failed, looping
        again only burns tokens;
      * `needs_repair`           -> no escalate, so the next sub-agent (RepairAgent, ISSUE-036)
        gets a turn and the validator runs again on its output.

    `repair_attempts` in session state is what makes `syntax_failed` reachable here: one
    `validate_files` call can only ever report `needs_repair`, so without a counter a file the
    model never fixes would keep the loop going until the `LoopAgent`'s own limit, and the last
    status anyone sees would still be `needs_repair` (see `advance_status`).
    """

    name: str = "JSXValidatorAgent"
    description: str = "Validates generated JSX with Babel, auto-fixes what a string edit can fix."

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        files = ctx.session.state.get(STATE_CODEGEN_FILES) or {}
        if not files:
            yield Event(author=self.name, error_code="NO_FILES_TO_VALIDATE",
                        error_message="session state has no 'codegen_files'; run CodeGenFanOutAgent first",
                        actions=EventActions(escalate=True))
            return
        try:
            outcome = await validate_files(files)
        except Exception as e:  # the gate itself failed: never report a clean page on a crash
            yield Event(author=self.name, error_code="VALIDATION_FAILED", error_message=str(e),
                        actions=EventActions(escalate=True))
            return

        attempts = int(ctx.session.state.get(STATE_REPAIR_ATTEMPTS) or 0)
        status, attempts = advance_status(outcome.status, attempts)

        delta = {STATE_CODEGEN_FILES: outcome.files, STATE_VALIDATION_STATUS: status,
                 STATE_REPAIR_ATTEMPTS: attempts}
        if status == STATUS_NEEDS_REPAIR:
            # Structured errors (line/col/code/message), not pre-formatted strings: the
            # RepairAgent needs the position to point at the line and to stay inside the window.
            delta[STATE_VALIDATION_ERRORS] = {p: r.errors for p, r in outcome.repairable().items()}
        terminal = status in (STATUS_PASSED, STATUS_FIXED, STATUS_SYNTAX_FAILED)
        yield Event(author=self.name, actions=EventActions(state_delta=delta, escalate=terminal))


class RepairAgent(BaseAgent):
    """Repairs the files `JSXValidatorAgent` classified as `needs_repair`.

    Reads `validation_errors` (the exact Babel errors, written by the validator) and
    `codegen_files`, asks the model to fix only those errors through the `repair` routing role
    (ISSUE-032: the 7B on benchmark, the 3B on laptop), and writes the accepted repairs back.
    Rejections are recorded rather than applied: a repair that rewrites the component is not used,
    and the validator decides on the next iteration whether the attempts are exhausted.

    Built with `build_repair_agent(chat_for_role)` — ADK constructs agents from the class, so the
    model seam cannot be a pydantic field holding a callable.
    """

    name: str = "RepairAgent"
    description: str = "Fixes the Babel errors the syntax gate reported, without rewriting the file."

    _chat_for_role = None

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        files = ctx.session.state.get(STATE_CODEGEN_FILES) or {}
        errors = ctx.session.state.get(STATE_VALIDATION_ERRORS) or {}
        if not errors:
            yield Event(author=self.name, actions=EventActions(escalate=True))
            return
        payload = {path: {"code": files.get(path, ""), "errors": errs}
                   for path, errs in errors.items() if path in files}
        repair = make_repair(type(self)._chat_for_role)
        try:
            fixed = await repair(payload)
        except Exception as e:
            yield Event(author=self.name, error_code="REPAIR_FAILED", error_message=str(e),
                        actions=EventActions(escalate=True))
            return
        delta: Dict[str, Any] = {"codegen_files": dict(files, **fixed)} if fixed else {}
        yield Event(author=self.name, actions=EventActions(state_delta=delta))


def build_repair_agent(chat_for_role, *, name: str = "RepairAgent"):
    """`chat_for_role` is `role -> async (messages) -> str`, e.g. `chat_for(router, role)`."""
    return type(name, (RepairAgent,), {"_chat_for_role": staticmethod(chat_for_role)})


file_assembly_tool = FunctionTool(func=FileAssemblyTool().run)
subtree_hash_tool = FunctionTool(func=verify_repeated_patterns)
rag_retrieval_function_tool = FunctionTool(func=_rag_retrieval_function)
