"""
Google ADK wrappers for the Pipeline 2 components (requires `google-adk`, see requirements-codegen.txt).

IngestionAgent       ISSUE-028: custom agent (no LLM); stores the validated UIR in session state.
subtree_hash_tool    ISSUE-029: FunctionTool around verify_repeated_patterns.
rag_retrieval_tool   ISSUE-031: FunctionTool around the retrieval function.
CodeGenFanOutAgent   ISSUE-034: fans the UIR tree out to CodeGenAgent calls, wave by wave.
file_assembly_tool   ISSUE-034: FunctionTool around FileAssemblyTool.run (fan-in).
JSXValidatorAgent    ISSUE-035: syntax gate + auto-fix; escalates when the loop can stop.
RepairAgent          ISSUE-036: asks the model to fix the listed errors only.
BrowserRenderAgent   ISSUE-040: stages the files, boots Vite, shoots the page, stops Vite, and
                     stores the PNG as an ADK Artifact.
VisualComparisonAgent ISSUE-041: scores the screenshot against the profile and maps the loudest
                     differences to UIR node ids.
CorrectionPlannerAgent ISSUE-042: the accept/revise decision and the targeted brief.
TargetedCorrectionAgent ISSUE-042: rewrites only the components the brief names.

The fan-out scheduling, assembly and state bookkeeping live in `src.codegen.fanout` as plain,
tested Python; the class below is only the ADK shell around it. That split matters here: ADK's
`ParallelAgent` is deprecated in favour of workflow graphs upstream, so the logic must not depend
on it. `requirements-codegen.txt` pins `google-adk<2` for the same reason.
"""

import json
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Optional

from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.adk.tools import FunctionTool

from src.codegen.assembly import DEFAULT_OUTPUT_DIR, assemble

from src.observability.tracing import traced_agent, traced_tool
from src.codegen.browser_render import (DEFAULT_TIMEOUT_MS, DEFAULT_VIEWPORT, RenderError,
                                       checked_viewport, may_render, render_page,
                                       render_work_dir, viewport_from_image)
from src.codegen.correction import (DEFAULT_MAX_ITERATIONS, DEFAULT_THRESHOLD,
                                    STATE_BEST_ACCEPTED, STATE_BEST_FILES, STATE_BEST_ITERATION,
                                    STATE_BEST_SCORE, STATE_CORRECTION_BRIEF,
                                    STATE_CORRECTION_CHANGED, STATE_CORRECTION_DECISION,
                                    STATE_CORRECTION_ITERATIONS, STATE_CORRECTION_REJECTED,
                                    STATE_CORRECTION_STOP, STATE_CORRECTION_STOP_ACCEPTED,
                                    STATE_CORRECTION_STOP_FAILED, STATE_CORRECTION_STOP_MAX_ITERATIONS,
                                    STATE_CORRECTION_STOP_NO_CHANGE, STATE_CORRECTION_TARGETS,
                                    STATE_CORRECTION_FAILURES, STATE_CORRECTION_WARNINGS, BestCandidate, Target, decide,
                                    make_correction, plan_correction)
from src.codegen.visual_comparison import (STATE_VISUAL_ACCEPT, STATE_VISUAL_BRIEF,
                                           compare_render)
from src.codegen.visual_metrics import VisualComparator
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
STATE_RENDER_STATUS = "render_status"
STATE_RENDER_VIEWPORT = "render_viewport"      # (width, height) of the profile being imitated
STATE_RENDER_ARTIFACT = "render_artifact"      # "render.png@<version>", None when not stored
STATE_RENDER_VIEWPORT_SOURCE = "render_viewport_source"   # "state" | "image" | "default"
STATE_INPUT_IMAGE = "input_image_path"


@traced_agent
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


@traced_agent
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


@traced_agent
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


@traced_agent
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


@traced_agent
class BrowserRenderAgent(BaseAgent):
    """Serves the validated page and photographs it (ISSUE-040).

    Reads `codegen_files` and `validation_status` from session state, writes `render_status`
    (`rendered` / `render_failed`), `render_screenshot`, `render_url`, `render_stderr` and
    `render_artifact`.

    It refuses to render anything the syntax gate has not cleared. Vite answers 200 for a page it
    cannot transform, so rendering a page with a broken import produces a blank screenshot and the
    correction loop then blames a component for a syntax error — ISSUE-035 exists to prevent
    exactly that.

    Why it does *not* escalate on `render_failed`: a failed iteration still belongs to the loop.
    The loop's own threshold/`max_iterations` decides whether to continue (ISSUE-042), and the
    screenshot of the previous candidate is still what the comparison stage should look at.
    """

    name: str = "BrowserRenderAgent"
    description: str = "Boots Vite for the generated page and photographs it at the profile's size."
    timeout_ms: int = DEFAULT_TIMEOUT_MS
    full_page: bool = False
    screenshot_dir: Optional[str] = None   # defaults to the process's single render directory
    input_image: Optional[str] = None      # the profile: its size *is* the render size

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        validation = state.get(STATE_VALIDATION_STATUS)
        if not may_render(validation):
            yield Event(author=self.name, error_code="RENDER_SKIPPED",
                        error_message=f"validation_status is {validation!r}; only a page that "
                                      f"passed its syntax gate is rendered",
                        actions=EventActions(escalate=True))
            return

        files = state.get(STATE_CODEGEN_FILES) or {}
        try:
            viewport, source = self._viewport(state)
        except RenderError as e:
            yield Event(author=self.name, error_code="RENDER_VIEWPORT_FAILED", error_message=str(e),
                        actions=EventActions(escalate=True))
            return
        target = Path(self.screenshot_dir or render_work_dir()) / "render.png"

        outcome = await render_page(files, viewport=viewport, screenshot_path=target,
                                    timeout_ms=self.timeout_ms, full_page=self.full_page)

        delta: Dict[str, Any] = outcome.to_state()
        delta[STATE_RENDER_VIEWPORT] = list(viewport)
        delta[STATE_RENDER_VIEWPORT_SOURCE] = source
        if not outcome.ok:
            delta[STATE_RENDER_ARTIFACT] = None
            yield Event(author=self.name, error_code="RENDER_FAILED", error_message=outcome.message(),
                        actions=EventActions(state_delta=delta))
            return

        version = await save_render_artifact(ctx, Path(outcome.screenshot or target))
        delta[STATE_RENDER_ARTIFACT] = f"render.png@{version}" if version is not None else None
        yield Event(author=self.name, actions=EventActions(state_delta=delta))


    def _viewport(self, state) -> tuple:
        """The size to render at, and where it came from.

        Order: what the caller put in session state (`render_viewport`), then the profile image
        itself, then 1280x800. The source goes into session state too, because "same resolution as
        the input image" is only true when the source is `state` or `image` — a report that cannot
        tell those apart is exactly how a default becomes a claim.
        """
        # Every branch is checked here, before anything is staged or booted: a `render_viewport` of
        # [0, 0] in session state used to reach `render_page` and raise from inside it, which turned
        # a bad value into a crash instead of a `RENDER_VIEWPORT_FAILED` event.
        explicit = state.get(STATE_RENDER_VIEWPORT)
        if explicit:
            return checked_viewport(tuple(explicit)), "state"
        image = self.input_image or state.get(STATE_INPUT_IMAGE)
        if image:
            return checked_viewport(viewport_from_image(Path(image))), "image"
        return checked_viewport(DEFAULT_VIEWPORT), "default"


@traced_agent
class VisualComparisonAgent(BaseAgent):
    """Scores the render against the profile and says which nodes are responsible (ISSUE-041).

    Reads `ui_tree`, `render_screenshot`, `render_boxes` and (when there is one) `input_image_path`;
    writes `visual_composite`, `visual_metrics`, `visual_discrepancies`, `visual_missing_nodes`,
    `visual_accept` and a `visual_brief` that names nodes instead of adjectives.

    It is the *decision* call, so DreamSim runs here and nowhere else — once per iteration, which is
    what keeps three transformer backbones out of the inner loop.

    A missing screenshot is a hard stop (escalate): there is nothing to compare, and scoring an
    absent render as "0% similar" would send a correction after a page that was never produced.
    A missing profile image is not: the geometry half still works, and the pixel half is recorded as
    unavailable rather than as a perfect score.
    """

    name: str = "VisualComparisonAgent"
    description: str = "Scores the rendered page against the profile and names the nodes that differ."
    threshold: float = 0.85

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        shot = state.get("render_screenshot")
        if not shot or not Path(shot).is_file():
            yield Event(author=self.name, error_code="NO_RENDER",
                        error_message=f"render_screenshot is {shot!r}; run BrowserRenderAgent first",
                        actions=EventActions(escalate=True))
            return
        ui_tree = state.get(STATE_UI_TREE) or {}
        profile = state.get(STATE_INPUT_IMAGE) or state.get("render_profile_path")
        # Only a complete pair is a size: `(None, None)` from a run that predates the render agent
        # must fall back to the screenshot's own dimensions, not divide by None.
        width, height = state.get("render_viewport_width"), state.get("render_viewport_height")
        render_size = (width, height) if width and height else None
        try:
            result = compare_render(ui_tree, shot, state.get("render_boxes") or {},
                                    input_image=profile, render_size=render_size,
                                    comparator=VisualComparator(threshold=self.threshold))
        except Exception as e:
            yield Event(author=self.name, error_code="COMPARISON_FAILED", error_message=str(e),
                        actions=EventActions(escalate=True))
            return

        delta = result.to_state()
        delta[STATE_VISUAL_ACCEPT] = result.accepted
        delta[STATE_VISUAL_BRIEF] = result.brief()
        yield Event(author=self.name, actions=EventActions(state_delta=delta))


@traced_agent
class CorrectionPlannerAgent(BaseAgent):
    """Decides `accept` or `revise` and writes the targeted brief (ISSUE-042).

    The decision is `decide()` — a comparison, not a vote. Asking a 7B model whether 0.86 clears
    0.85 spends a model call to get a worse answer, and makes the loop's exit depend on a sampler.

    Every iteration offers its snapshot to `BestCandidate` before anything else happens, because
    this is the only place that runs exactly once per iteration: the offer has to be made even on
    the iteration that is accepted, or the accepted files would never be recorded as the best.

    Reads `visual_composite`, `visual_discrepancies`, `visual_missing_nodes`, `component_names`,
    `ui_tree`, `codegen_files`; writes `correction_decision`, `correction_targets`,
    `correction_brief`, `correction_brief_source`, the four `best_*` keys, and — when the loop is
    over — `correction_stop_reason`. Escalates on an accept and on `max_iterations`, since both mean
    the loop has nothing left to do.
    """

    name: str = "CorrectionPlannerAgent"
    description: str = "Decides whether the render is good enough, and what to fix if it is not."
    threshold: float = DEFAULT_THRESHOLD
    max_iterations: int = DEFAULT_MAX_ITERATIONS

    _chat_for_role = None

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        score = state.get("visual_composite")
        iteration = int(state.get(STATE_CORRECTION_ITERATIONS) or 0) + 1
        decision = decide(score, self.threshold)

        best = best_candidate_from_state(state)
        best.offer(score, iteration, state.get(STATE_CODEGEN_FILES) or {},
                   accepted=(decision == "accept"))
        delta: Dict[str, Any] = {STATE_CORRECTION_ITERATIONS: iteration,
                                 STATE_CORRECTION_DECISION: decision}
        delta.update(best.to_state())

        if decision == "accept":
            delta[STATE_CORRECTION_STOP] = STATE_CORRECTION_STOP_ACCEPTED
            yield Event(author=self.name, actions=EventActions(state_delta=delta, escalate=True))
            return
        if iteration >= self.max_iterations:
            # No brief: nothing will run it, and a brief in state reads as "a correction is
            # coming" to whoever looks next.
            delta[STATE_CORRECTION_STOP] = STATE_CORRECTION_STOP_MAX_ITERATIONS
            yield Event(author=self.name, actions=EventActions(state_delta=delta, escalate=True))
            return

        plan = await plan_correction(_chat(type(self)._chat_for_role, state), state,
                                     threshold=self.threshold)
        delta.update(plan.to_state())
        yield Event(author=self.name, actions=EventActions(state_delta=delta))


@traced_agent
class TargetedCorrectionAgent(BaseAgent):
    """Rewrites only the components the brief names (ISSUE-042).

    Reads `correction_targets`, `correction_brief` and `codegen_files`; writes the rewritten files
    back to `codegen_files`. Files outside the target list are never sent to the model, so a
    component that scored well comes back byte-identical — that is the guarantee, not a hope about
    the reply.

    A correction that changed nothing ends the loop (`no_change`) rather than rendering the same
    page again: the next iteration would photograph identical bytes and score identically.
    """

    name: str = "TargetedCorrectionAgent"
    description: str = "Rewrites the components named in the correction brief and nothing else."

    _chat_for_role = None

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        files = state.get(STATE_CODEGEN_FILES) or {}
        targets = tuple(Target(**t) for t in (state.get(STATE_CORRECTION_TARGETS) or [])
                        if isinstance(t, dict) and t.get("node_id") and t.get("path"))
        if not targets:
            yield Event(author=self.name, error_code="NO_TARGET",
                        error_message="correction_targets is empty; there is nothing to rewrite",
                        actions=EventActions(escalate=True))
            return

        correct = make_correction(type(self)._chat_for_role)
        try:
            result = await correct(files, targets, state.get(STATE_CORRECTION_BRIEF) or "")
        except Exception as e:
            # The other agents turn a failure into an event rather than a traceback; a rewrite that
            # dies mid-flight must not take the whole run with it, because the iteration's files are
            # still in state and still renderable.
            yield Event(author=self.name, error_code="CORRECTION_FAILED", error_message=str(e),
                        actions=EventActions(escalate=True))
            return
        delta: Dict[str, Any] = {
            STATE_CODEGEN_FILES: result.files,
            STATE_CORRECTION_CHANGED: sorted(result.changed),
            STATE_CORRECTION_REJECTED: dict(result.rejected),
        }
        if result.failed:
            delta[STATE_CORRECTION_FAILURES] = dict(result.failed)
        if result.warnings:
            delta[STATE_CORRECTION_WARNINGS] = list(result.warnings)
        if result.unchanged and result.all_failed(targets):
            delta[STATE_CORRECTION_STOP] = STATE_CORRECTION_STOP_FAILED
            yield Event(author=self.name, error_code="CORRECTION_FAILED",
                        error_message="; ".join(result.failed.values()),
                        actions=EventActions(state_delta=delta, escalate=True))
            return
        if result.unchanged:
            delta[STATE_CORRECTION_STOP] = STATE_CORRECTION_STOP_NO_CHANGE
            yield Event(author=self.name, actions=EventActions(state_delta=delta, escalate=True))
            return
        yield Event(author=self.name, actions=EventActions(state_delta=delta))


def _chat(chat_for_role, state):
    """The planner's chat, or one that fails loudly — never a silently empty brief."""
    if chat_for_role is None:
        async def unavailable(messages):
            raise RuntimeError("no chat_for_role was wired; build this agent with its builder")
        return unavailable
    return chat_for_role("correction_planner")


def best_candidate_from_state(state) -> BestCandidate:
    """Rebuild the best-so-far from session state, so a re-run does not lose the earlier winner."""
    best = BestCandidate()
    score, iteration = state.get(STATE_BEST_SCORE), state.get(STATE_BEST_ITERATION)
    if score is not None and iteration:
        best.score, best.iteration = float(score), int(iteration)
        best.files = dict(state.get(STATE_BEST_FILES) or {})
        best.accepted = bool(state.get(STATE_BEST_ACCEPTED))
    return best


async def save_render_artifact(ctx, path: Path, filename: str = "render.png") -> Optional[int]:
    """Store the PNG as an ADK Artifact and return its version, or `None` without a service.

    `None` is not a failure: a `Runner` built without an artifact service has nowhere to put it,
    and the file's path is in session state either way, so the pipeline keeps working.
    """
    service = getattr(ctx, "artifact_service", None)
    if service is None:
        return None
    from google.genai import types as genai_types

    part = genai_types.Part.from_bytes(data=path.read_bytes(), mime_type="image/png")
    return await service.save_artifact(app_name=ctx.session.app_name, user_id=ctx.session.user_id,
                                       session_id=ctx.session.id, filename=filename, artifact=part)


def build_repair_agent(chat_for_role, *, name: str = "RepairAgent"):
    """`chat_for_role` is `role -> async (messages) -> str`, e.g. `chat_for(router, role)`."""
    return type(name, (RepairAgent,), {"_chat_for_role": staticmethod(chat_for_role)})


def build_correction_planner(chat_for_role, *, name: str = "CorrectionPlannerAgent", **kwargs):
    """`chat_for_role` is `role -> async (messages) -> str`, e.g. `chat_for(router, role)`."""
    return type(name, (CorrectionPlannerAgent,),
                {"_chat_for_role": staticmethod(chat_for_role)})(**kwargs)


def build_targeted_correction(chat_for_role, *, name: str = "TargetedCorrectionAgent"):
    return type(name, (TargetedCorrectionAgent,),
                {"_chat_for_role": staticmethod(chat_for_role)})()


file_assembly_tool = FunctionTool(func=traced_tool("FileAssemblyTool")(FileAssemblyTool().run))
subtree_hash_tool = FunctionTool(func=traced_tool("subtree_hash_tool")(verify_repeated_patterns))
rag_retrieval_function_tool = FunctionTool(
    func=traced_tool("rag_retrieval_tool")(_rag_retrieval_function))


@traced_agent
class OutputAssemblyAgent(BaseAgent):
    """Writes the best candidate and its report, and turns the result into an exit code (ISSUE-043).

    Terminal by design: both outcomes escalate, because the loop is over either way and ADK has no
    "the run ended but keep going" state. `exit_code` is about the pipeline — a run that never
    compiled writes what it has and exits 1, which is more useful to the caller than an empty
    directory.
    """

    name: str = "OutputAssemblyAgent"
    description: str = "Writes the best-scoring candidate and codegen_report.json to the output dir."
    output_dir: str = DEFAULT_OUTPUT_DIR

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        try:
            result = assemble(ctx.session.state, self.output_dir)
        except OSError as e:  # an unwritable output directory is a pipeline failure, not a crash
            yield Event(author=self.name, error_code="ASSEMBLY_FAILED", error_message=str(e),
                        actions=EventActions(escalate=True))
            return
        delta = result.to_state()
        if result.exit_code != 0:
            message = "; ".join(result.errors) or "the page never compiled"
            yield Event(author=self.name, error_code="ASSEMBLY_FAILED", error_message=message,
                        actions=EventActions(state_delta=delta, escalate=True))
            return
        yield Event(author=self.name, actions=EventActions(state_delta=delta, escalate=True))
