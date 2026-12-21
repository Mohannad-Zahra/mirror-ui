"""
ISSUE-042 (GitHub #43): the correction half of the loop — plan, then rewrite one component.

ISSUE-041 answers *how different, and where*. This answers *so what do we do about it*, and that is
the step where a self-correcting loop usually fails in one of two directions:

  * **too vague** — "make the header more like the profile" makes a coder model rewrite the page, so
    the parts that were already right come back different and the next score is lower;
  * **too eager** — a brief that names twenty nodes is a rewrite with extra steps and a bigger bill.

Both are addressed structurally rather than by asking the model nicely. The brief has to name at
least one node id from the diff that was just measured, and — more importantly — the prose cannot
*aim* anything: `rewrite_targets` iterates over `Target`s computed in Python from
`visual_discrepancies` / `visual_missing_nodes`, and a file that is not in that tuple is never sent
to the model. "A passing component file is unchanged" is therefore a property of the code path, not
a hope about the reply.

The accept decision is not the model's either. `decide()` is the Python `exit_condition`: a score at
or above the threshold ends the loop before any model is asked anything, because a vote on a number
that was already measured is a way to lose an iteration.

The loop has two independent guarantees, and both are tested: it stops after `max_iterations`
whatever the model says, and `BestCandidate` keeps the highest-scoring snapshot even when a later
iteration regresses. Regression is the normal case for this kind of loop — a correction aimed at one
node moves the page, and the next score is often worse — so the candidate that is written to disk
must not be "whatever the last iteration produced".
"""

import inspect
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.codegen.codegen_agent import clean_model_output
from src.codegen.fanout import APP_FILE, path_for, walk

PLANNER_ROLE = "correction_planner"
CORRECTION_ROLE = "targeted_correction"

DEFAULT_THRESHOLD = 0.85
# Three is a budget, not a taste: every iteration costs a Vite boot, a Chromium launch and a PNG.
DEFAULT_MAX_ITERATIONS = 3
# A brief that names more than four nodes is a rewrite in disguise; the ranking is by magnitude, so
# the four loudest are also the four worth spending a rewrite on.
MAX_TARGETS = 4
# Below this the difference is a rounding artefact of the profile faithfully reproduced at a
# different size — correcting it moves a component that is already right.
DISCREPANCY_FLOOR = 0.02

STATE_CORRECTION_DECISION = "correction_decision"        # "accept" | "revise" | "stop"
STATE_CORRECTION_CHANGED = "correction_changed"          # paths rewritten in this iteration
STATE_CORRECTION_REJECTED = "correction_rejected"        # path -> why the reply was dropped
STATE_CORRECTION_TARGETS = "correction_targets"          # [{"node_id", "path", "reason"}]
STATE_CORRECTION_BRIEF = "correction_brief"
STATE_CORRECTION_BRIEF_SOURCE = "correction_brief_source"      # "model" | "template"
STATE_CORRECTION_ITERATIONS = "correction_iterations"    # how many iterations actually ran
STATE_CORRECTION_STOP = "correction_stop_reason"         # accepted | max_iterations | ...
STATE_CORRECTION_HISTORY = "correction_history"
STATE_CORRECTION_WARNINGS = "correction_warnings"
STATE_CORRECTION_FAILURES = "correction_failed"         # path -> why the model call failed
STATE_BEST_SCORE = "best_score"
STATE_BEST_FILES = "best_files"
STATE_BEST_ITERATION = "best_iteration"
STATE_BEST_ACCEPTED = "best_accepted"

# Why the loop stopped. `no_change` and `nothing_to_fix` are not failures: they are the loop
# declining to spend a browser boot re-photographing a page it knows it cannot improve.
STATE_CORRECTION_STOP_ACCEPTED = "accepted"
STATE_CORRECTION_STOP_NO_CHANGE = "no_change"
STATE_CORRECTION_STOP_NOTHING_TO_FIX = "nothing_to_fix"
STATE_CORRECTION_STOP_MAX_ITERATIONS = "max_iterations"
# "Nothing changed" and "the model never answered" are not the same stop: the first means the loop
# has converged as far as it can, the second means the run was interrupted and says nothing at all
# about the page.
STATE_CORRECTION_STOP_FAILED = "correction_failed"

PLANNER_SYSTEM_PROMPT = (
    "You write correction briefs for a React code generator. You are given a visual similarity "
    "score and the nodes whose layout, spacing, styling, or text in the render differs from the profile image.\n"
    "Rules:\n"
    "- Name the node ids you are fixing exactly as they appear in the list. Never invent an id.\n"
    "- Say what is wrong with each named node in concrete terms: position, width/spacing, "
    "horizontal stretch, colors/backgrounds, or missing OCR text.\n"
    "- Keep changes scoped to the listed nodes and do not modify unrelated components.\n"
    "- Plain text, at most five short lines: no markdown fences, no preamble, no summary."
)

REWRITE_SYSTEM_PROMPT = (
    "You fix ONE React component. You are given its current file and a named problem with it.\n"
    "Rules:\n"
    "- Fix the reported issue, including width/spacing, horizontal stretch, colors/backgrounds, "
    "and missing OCR text as needed. Everything unrelated in the file stays as it is.\n"
    "- Keep the component's existing name, imports, `data-uir-id` attributes, and `export default`.\n"
    "- Return the complete corrected file as plain text: no markdown fences, no comments about the "
    "change, no explanation before or after the code."
)

# What a node id looks like when the UIR uses readable ids; used only to decide whether a brief is
# specific enough to send. The ids themselves always come from the UIR, never from this pattern.
_ID_LIKE = re.compile(r"[A-Za-z_][\w.-]*")

_HAS_EXPORT = re.compile(r"^\s*export\s", re.M)
# `from "x"` and side-effect `import "x"` both, and multi-line import lists are irrelevant: only the
# specifier matters, and it is always the quoted string after `from` (or after a bare `import`).
_IMPORT_SPEC = re.compile(r"""(?:from|import)\s*["']([^"']+)["']""")


# --- the decision -------------------------------------------------------------

def decide(score: Optional[float], threshold: float = DEFAULT_THRESHOLD) -> str:
    """`accept` or `revise` — the Python `exit_condition`, not a model's opinion.

    A missing score is not a high score: a run with no comparable render cannot be accepted, so it
    is a `revise` at best (and the loop's own `nothing_to_fix` / `no_change` stops end it).
    """
    if score is None:
        return "revise"
    return "accept" if float(score) >= threshold else "revise"


def exit_condition(state: Mapping[str, Any]) -> bool:
    """True when the loop should stop: an accept, or a stop reason that is not "keep going"."""
    return state.get(STATE_CORRECTION_DECISION) == "accept" or \
        state.get(STATE_CORRECTION_STOP) == "accepted"


# --- what to fix --------------------------------------------------------------

@dataclass(frozen=True)
class Target:
    """One node to correct, and the file that owns it.

    `reason` is written for the model, from the measured numbers: "6% too low, 3% too wide" can be
    acted on, "looks off" cannot.
    """

    node_id: str
    path: str
    reason: str

    def to_dict(self) -> Dict[str, str]:
        return {"node_id": self.node_id, "path": self.path, "reason": self.reason}


def node_paths(ui_tree: Mapping[str, Any],
               component_names: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """UIR node id -> the generated file that owns it, using fan-out's own `path_for`.

    Inlined leaf nodes (when `split_leaves=False`) walk up `parent_id` in `ui_tree` to resolve
    to their nearest split ancestor file, falling back to `"src/App.jsx"`.
    """
    names = dict(component_names or {})
    if not ui_tree:
        return {}
    root = ui_tree.get("root") if isinstance(ui_tree.get("root"), Mapping) else ui_tree
    nodes = [(parent, node) for parent, node in walk(root)] if root else []
    if not nodes:
        return {}
    root_id = (nodes[0][1] or {}).get("id")
    paths: Dict[str, str] = {}
    parent_map: Dict[str, Optional[str]] = {}
    all_ids: List[str] = []

    for walk_parent, node in nodes:
        if not isinstance(node, Mapping):
            continue
        uid = node.get("id")
        if not uid:
            continue
        uid_str = str(uid)
        all_ids.append(uid_str)
        explicit_parent = node.get("parent_id")
        parent_map[uid_str] = str(explicit_parent) if explicit_parent else (str(walk_parent) if walk_parent else None)
        name = names.get(uid_str) or node.get("component_name")
        if name:
            paths[uid_str] = path_for(uid_str, name, root_id)

    for uid_str in all_ids:
        if uid_str in paths:
            continue
        cur = parent_map.get(uid_str)
        seen = {uid_str}
        resolved: Optional[str] = None
        while cur and cur not in seen:
            seen.add(cur)
            if cur in paths:
                resolved = paths[cur]
                break
            cur = parent_map.get(cur)
        paths[uid_str] = resolved or APP_FILE
    return paths


def describe_delta(delta: Mapping[str, Any]) -> str:
    """The measured difference in words a component can act on, from `NodeDiscrepancy.to_dict()`."""
    parts: List[str] = []
    axes = (("dy", "low", "high"), ("dx", "right", "left"),
            ("dw", "wide", "narrow"), ("dh", "tall", "short"))
    for key, positive, negative in axes:
        value = float(delta.get(key) or 0.0)
        if abs(value) >= DISCREPANCY_FLOOR:
            parts.append(f"{abs(value):.0%} too {positive if value > 0 else negative}")
    return ", ".join(parts) or "the box overlaps poorly"


def targets_from_state(state: Mapping[str, Any], *,
                       component_names: Optional[Mapping[str, str]] = None,
                       ui_tree: Optional[Mapping[str, Any]] = None,
                       limit: int = MAX_TARGETS) -> Tuple[Target, ...]:
    """The nodes to correct, ranked, each with the file that owns it.

    Only nodes the UIR knows can be corrected: an `extra` element has no UIR node id, so there is no
    component to aim at and no file to rewrite. It is reported to the planner (it is real — the page
    has something the profile does not) but it is never a `Target`.

    `matching` already dropped a node that vanished into "no box in the render"; those are ranked
    above the moved ones, because a component that is not on the page at all is not a placement
    problem.
    """
    names = component_names if component_names is not None else state.get("component_names") or {}
    tree = ui_tree if ui_tree is not None else state.get("ui_tree") or {}
    paths = node_paths(tree, names)

    ranked: List[Tuple[float, Target]] = []
    for node in state.get("visual_missing_nodes") or []:
        path = paths.get(str(node))
        if not path:
            continue
        ranked.append((2.0, Target(str(node), path,
                                    "the render has no box for this node: it is absent from the page")))

    for delta in state.get("visual_discrepancies") or []:
        node = str((delta or {}).get("node_id") or "")
        path = paths.get(node)
        if not node or not path:
            continue
        magnitude = float((delta or {}).get("magnitude") or 0.0)
        if magnitude < DISCREPANCY_FLOOR:
            # Reported as matched with a sloppy box: correcting it would move a component that is
            # already in the right place.
            continue
        ranked.append((magnitude, Target(node, path, describe_delta(delta))))

    for violation in state.get("stretch_violations") or []:
        if not isinstance(violation, Mapping):
            continue
        node = str(violation.get("node_id") or "")
        path = paths.get(node)
        if not node or not path:
            continue
        w_ref = violation.get("w_ref")
        w_cand = violation.get("w_cand")
        reason = (f"LAYOUT_HORIZONTAL_STRETCH: rendered width {w_cand}px exceeds "
                  f"reference width {w_ref}px")
        ranked.append((1.5, Target(node, path, reason)))

    for disc in state.get("visual_style_discrepancies") or []:
        if not isinstance(disc, Mapping):
            continue
        node = str(disc.get("node_id") or "")
        path = paths.get(node)
        if not node or not path:
            continue
        reason = str(disc.get("reason") or "style color/background mismatch")
        ranked.append((1.2, Target(node, path, reason)))

    for disc in state.get("visual_text_discrepancies") or []:
        if isinstance(disc, Mapping):
            node = str(disc.get("node_id") or "")
            path = paths.get(node)
            if not node or not path:
                continue
            reason = str(disc.get("reason") or f"missing OCR text: {disc.get('text', '')}")
            ranked.append((1.1, Target(node, path, reason)))

    ranked.sort(key=lambda pair: (-pair[0], pair[1].node_id))
    chosen, seen = [], set()
    for _, target in ranked:
        if target.node_id in seen:
            continue
        seen.add(target.node_id)
        chosen.append(target)
        if len(chosen) >= limit:
            break
    return tuple(chosen)


# --- the brief ----------------------------------------------------------------

def deterministic_brief(targets: Sequence[Target], score: Optional[float],
                        threshold: float = DEFAULT_THRESHOLD,
                        extras: Sequence[str] = ()) -> str:
    """The brief used when the model is unavailable or too vague — built from the measurement.

    This is what makes the loop work on a machine with no model: the correction is still aimed at
    named nodes, just described without prose.
    """
    headline = (f"Visual score {score:.2f} is below the {threshold:.2f} threshold."
                if isinstance(score, (int, float)) else
                f"No comparable visual score; the {threshold:.2f} threshold was not met.")
    lines = [headline, "Fix only these nodes, and leave every other component byte-identical:"]
    for target in targets:
        lines.append(f"- {target.node_id} ({target.path}): {target.reason}")
    if extras:
        lines.append("Also on the page with no UIR node: " + ", ".join(extras[:3]) +
                     " — do not add components for them.")
    return "\n".join(lines)


def brief_names_a_target(brief: str, targets: Sequence[Target]) -> bool:
    """Does the brief name at least one node from the diff?

    One is enough. Requiring all of them would reject a correct brief that fixes the two loudest
    nodes and mentions them only; requiring none would accept "make it nicer", which is the failure
    this check exists for.
    """
    if not brief or not brief.strip():
        return False
    return any(target.node_id in brief for target in targets)


def _clean_brief(text: Optional[str]) -> str:
    raw = (text or "").strip()
    fence = re.search(r"```[a-zA-Z]*\n(.*?)```", raw, re.S)
    if fence:
        raw = fence.group(1).strip()
    return raw


def build_planner_prompt(score: Optional[float], targets: Sequence[Target],
                         threshold: float = DEFAULT_THRESHOLD,
                         extras: Sequence[str] = ()) -> List[Dict[str, str]]:
    score_line = (f"Visual similarity score: {score:.2f} (threshold {threshold:.2f})"
                  if isinstance(score, (int, float)) else
                  f"No comparable visual score (threshold {threshold:.2f})")
    rows = [f"- {t.node_id} | {t.path} | {t.reason}" for t in targets]
    extra_line = ([f"Elements with no UIR node: {', '.join(extras[:3])}"] if extras else [])
    user = "\n".join([score_line, "Nodes that differ (id | file | what is wrong):", *rows, *extra_line])
    return [{"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": user}]


@dataclass(frozen=True)
class CorrectionPlan:
    """What to tell the correction agent. `source` says whether the prose is the model's or ours."""

    brief: str
    targets: Tuple[Target, ...] = ()
    source: str = "template"
    warnings: Tuple[str, ...] = ()

    def to_state(self) -> Dict[str, Any]:
        return {
            STATE_CORRECTION_BRIEF: self.brief,
            STATE_CORRECTION_BRIEF_SOURCE: self.source,
            STATE_CORRECTION_TARGETS: [t.to_dict() for t in self.targets],
            STATE_CORRECTION_WARNINGS: list(self.warnings),
        }


async def plan_correction(chat: Callable[[List[Dict[str, str]]], Any],
                          state: Mapping[str, Any], *,
                          threshold: float = DEFAULT_THRESHOLD,
                          component_names: Optional[Mapping[str, str]] = None,
                          ui_tree: Optional[Mapping[str, Any]] = None) -> CorrectionPlan:
    """Ask the planner for a brief, and keep it only if it names a node from the diff.

    A brief with no node id in it is replaced by the computed one rather than sent: a coder model
    handed "the page is 38% off" rewrites the page, and everything that was right comes back
    different. The targets are computed either way, so the fallback costs nothing but prose.
    """
    score = _score(state)
    targets = targets_from_state(state, component_names=component_names, ui_tree=ui_tree)
    extras = tuple(str(n) for n in (state.get("visual_extra_nodes") or ()))
    if not targets:
        return CorrectionPlan(brief=deterministic_brief((), score, threshold, extras),
                              targets=(), source="template",
                              warnings=("no node in the diff maps to a component file",))
    try:
        reply = await chat(build_planner_prompt(score, targets, threshold, extras))
    except Exception as e:  # a planner that is down must not stop the loop
        return CorrectionPlan(brief=deterministic_brief(targets, score, threshold, extras),
                              targets=targets, source="template",
                              warnings=(f"the planner failed ({e}); using the computed brief",))
    brief = _clean_brief(reply)
    if not brief_names_a_target(brief, targets):
        return CorrectionPlan(brief=deterministic_brief(targets, score, threshold, extras),
                              targets=targets, source="template",
                              warnings=("the planner named no target node id; "
                                        "using the computed brief",))
    return CorrectionPlan(brief=brief, targets=targets, source="model")


def _score(state: Mapping[str, Any]) -> Optional[float]:
    for key in ("mirror_score", "visual_composite"):
        value = state.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


_HEX_COLOR_RE = re.compile(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})$")
_BG_CONFLICT_RE = re.compile(r"(?<!\S)bg-(?:\[#[0-9A-Fa-f]{3,6}\]|white|transparent)(?!\S)")
_TEXT_HEX_RE = re.compile(r"(?<!\S)text-\[#[0-9A-Fa-f]{3,6}\](?!\S)")
_WFULL_RE = re.compile(r"\bw-full\b")


def _clean_hex_color(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    s = value.strip()
    return s.lower() if _HEX_COLOR_RE.match(s) else None


def _index_uir_nodes(ui_tree: Optional[Mapping[str, Any]]) -> Tuple[Dict[str, Mapping[str, Any]], float]:
    if not ui_tree:
        return {}, 0.0
    root = ui_tree.get("root") if isinstance(ui_tree.get("root"), Mapping) else ui_tree
    dims = ui_tree.get("image_dimensions") or {}
    if not dims and isinstance(root.get("image_dimensions"), Mapping):
        dims = root["image_dimensions"]
    canvas_w = 0.0
    try:
        canvas_w = float(dims.get("width") or dims.get("w") or ((root.get("bounds") or {}).get("w")) or 0.0)
    except (TypeError, ValueError):
        canvas_w = 0.0
    index: Dict[str, Mapping[str, Any]] = {}
    for _, node in walk(root):
        if isinstance(node, Mapping) and node.get("id"):
            index[str(node["id"])] = node
    return index, canvas_w


def apply_deterministic_patches(
    files: Mapping[str, str],
    targets: Sequence[Any],
    visual_context: Optional[Mapping[str, Any]] = None,
    ui_tree: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, str], int]:
    """Tier 1 deterministic patcher for targeted JSX `className` repairs.

    Patches only elements matching `data-uir-id="<id>"`, preserving JSX syntax and the
    `data-uir-id` attribute itself. Returns `(updated_files, patch_count)`.
    """
    updated = dict(files)
    patch_count = 0
    nodes_by_id, canvas_w = _index_uir_nodes(ui_tree)
    visual_nodes = (visual_context or {}).get("nodes") or {}
    paths = node_paths(ui_tree) if ui_tree else {}

    for raw_target in targets or ():
        if isinstance(raw_target, Target):
            node_id = raw_target.node_id
            path = raw_target.path
            reason = raw_target.reason
            target_meta: Mapping[str, Any] = {}
        elif isinstance(raw_target, Mapping):
            node_id = str(raw_target.get("node_id") or "")
            path = str(raw_target.get("path") or paths.get(node_id) or "")
            reason = str(raw_target.get("reason") or raw_target.get("type") or "")
            target_meta = raw_target
        else:
            node_id = str(raw_target)
            path = paths.get(node_id, "")
            reason = ""
            target_meta = {}

        if not node_id or not path or path not in updated:
            continue

        source = updated[path]
        tag_re = re.compile(
            rf"""(<[A-Za-z][A-Za-z0-9_.-]*\b[^>]*\bdata-uir-id=["']{re.escape(node_id)}["'][^>]*>)"""
        )
        match = tag_re.search(source)
        if not match:
            continue
        opening_tag = match.group(1)

        cls_re = re.compile(r"""className=(["'])([^"']*)\1""")
        cls_match = cls_re.search(opening_tag)
        if not cls_match:
            continue
        quote = cls_match.group(1)
        class_str = cls_match.group(2)
        new_class_str = class_str

        node_info = nodes_by_id.get(node_id) or {}
        vnode = visual_nodes.get(node_id) if isinstance(visual_nodes, Mapping) else None
        vnode = vnode if isinstance(vnode, Mapping) else {}
        bounds = node_info.get("bounds") or {}
        w_ref: Optional[float] = None
        raw_w = target_meta.get("w_ref", bounds.get("w"))
        if raw_w is not None:
            try:
                w_ref = float(raw_w)
            except (TypeError, ValueError):
                w_ref = None
        node_canvas_w = canvas_w
        if target_meta.get("canvas_width") is not None:
            try:
                node_canvas_w = float(target_meta["canvas_width"])
            except (TypeError, ValueError):
                pass

        # 1. Horizontal stretch / width mismatch -> replace w-full with w-[{int(w_ref)}px]
        is_stretch = "LAYOUT_HORIZONTAL_STRETCH" in reason or "stretch" in reason.lower()
        narrow_ref = (w_ref is not None and w_ref > 0 and (node_canvas_w <= 0 or w_ref < 0.75 * node_canvas_w))
        if w_ref is not None and w_ref > 0 and (is_stretch or narrow_ref) and _WFULL_RE.search(new_class_str):
            new_class_str = _WFULL_RE.sub(f"w-[{int(w_ref)}px]", new_class_str, count=1)

        # 2. Hex background mismatch
        style_hints = node_info.get("style_hints") if isinstance(node_info.get("style_hints"), Mapping) else {}
        expected_bg = _clean_hex_color(
            target_meta.get("expected_bg")
            or style_hints.get("background")
            or vnode.get("background")
        )
        if expected_bg:
            bg_token = f"bg-[{expected_bg}]"
            if bg_token not in new_class_str.split():
                if _BG_CONFLICT_RE.search(new_class_str):
                    new_class_str = _BG_CONFLICT_RE.sub(bg_token, new_class_str, count=1)
                else:
                    new_class_str = f"{new_class_str} {bg_token}".strip()

        # 3. Hex text-color mismatch
        expected_color = _clean_hex_color(
            target_meta.get("expected_color") or vnode.get("text_color")
        )
        if expected_color:
            text_token = f"text-[{expected_color}]"
            if text_token not in new_class_str.split():
                if _TEXT_HEX_RE.search(new_class_str):
                    new_class_str = _TEXT_HEX_RE.sub(text_token, new_class_str, count=1)
                else:
                    new_class_str = f"{new_class_str} {text_token}".strip()

        if new_class_str != class_str:
            new_tag = (
                opening_tag[: cls_match.start()]
                + f"className={quote}{new_class_str}{quote}"
                + opening_tag[cls_match.end() :]
            )
            if f'data-uir-id="{node_id}"' in opening_tag and f'data-uir-id="{node_id}"' not in new_tag:
                continue
            updated[path] = source[: match.start()] + new_tag + source[match.end() :]
            patch_count += 1

    return updated, patch_count


# --- the rewrite --------------------------------------------------------------

def build_rewrite_prompt(target: Target, source: str,
                         brief: str = "") -> List[Dict[str, str]]:
    parts = [f"Component: {target.node_id} (file {target.path})",
             f"Problem: {target.reason}"]
    if brief:
        parts.append("Correction brief:\n" + brief.strip())
    parts.append("Current file:\n" + source.strip())
    return [{"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)}]


@dataclass
class CorrectionResult:
    """The files after a correction pass, and what refused to be corrected."""

    files: Dict[str, str] = field(default_factory=dict)
    changed: Dict[str, str] = field(default_factory=dict)     # path -> new source
    rejected: Dict[str, str] = field(default_factory=dict)    # path -> why the reply was dropped
    failed: Dict[str, str] = field(default_factory=dict)      # path -> why the model call failed
    warnings: List[str] = field(default_factory=list)

    @property
    def unchanged(self) -> bool:
        return not self.changed

    def all_failed(self, targets: Sequence["Target"]) -> bool:
        """True when nothing changed *because the model never answered*.

        The distinction matters at the stop: `no_change` claims the loop converged, and a run whose
        model was down did not converge — it was interrupted, and the page is exactly where it was.
        """
        return not self.changed and bool(targets) and \
            all(target.path in self.failed for target in targets)


async def rewrite_targets(files: Mapping[str, str], targets: Sequence[Target],
                          chat: Callable[[List[Dict[str, str]]], Any],
                          brief: str = "") -> CorrectionResult:
    """Rewrite exactly the files the targets name, and only those.

    The guard list is short by design, and each entry is a failure that shows up in practice:

      * an empty reply, and a reply identical to the file — a model that changed nothing did not
        make a correction, and pretending otherwise spends an iteration to re-render the same page;
      * a reply that lost the file's `export` — the page stops compiling, and the loop pays a whole
        browser boot to find out what one regex could have said here;
      * a reply that lost an **import** — the same failure one step quieter: the page still compiles,
        the missing component simply is not on it any more, so the next iteration reports that node
        as `missing` and the next brief aims a correction at a component that was never wrong;
      * a file that is not in `files` — reported, not written.

    There is deliberately no "changed too much" limit: the whole point is that the component itself
    is what is wrong, so the whole component may change. What must not change is *other* files, and
    that is enforced by never sending them.
    """
    out = dict(files)
    changed: Dict[str, str] = {}
    rejected: Dict[str, str] = {}
    failed: Dict[str, str] = {}
    warnings: List[str] = []
    for target in targets:
        source = out.get(target.path)
        if source is None:
            warnings.append(f"{target.node_id}: no file {target.path} to rewrite")
            continue
        try:
            reply = await chat(build_rewrite_prompt(target, source, brief))
        except Exception as e:  # one failed component must not lose the others
            failed[target.path] = f"the model failed: {e}"
            continue
        try:
            code = clean_model_output(reply)
        except ValueError as e:
            rejected[target.path] = str(e)
            continue
        if _normalised(code) == _normalised(source):
            rejected[target.path] = "unchanged: the model returned the file as it was"
            continue
        if source.endswith("\n") and not code.endswith("\n"):
            # `clean_model_output` strips; a file that loses its final newline shows up as a diff
            # in every later snapshot for no reason at all.
            code += "\n"
        if _HAS_EXPORT.search(source) and not _HAS_EXPORT.search(code):
            rejected[target.path] = "lost its export: the page would not compile"
            continue
        lost = _lost_imports(source, code)
        if lost:
            rejected[target.path] = (f"dropped import {lost[0]!r}: the page would lose a component "
                                     "that is not being corrected")
            continue
        out[target.path] = code
        changed[target.path] = code
    return CorrectionResult(files=out, changed=changed, rejected=rejected, failed=failed,
                            warnings=warnings)


def _lost_imports(source: str, code: str) -> List[str]:
    """Import specifiers the source had and the reply does not, in source order.

    Removing an import is how a rewrite deletes a component it was not asked to touch: the page
    still compiles, so nothing complains, and the next iteration blames the geometry of a component
    that is simply absent.
    """
    before = _IMPORT_SPEC.findall(source or "")
    after = set(_IMPORT_SPEC.findall(code or ""))
    seen, lost = set(), []
    for spec in before:
        if spec not in after and spec not in seen:
            seen.add(spec)
            lost.append(spec)
    return lost


def _normalised(code: str) -> str:
    """Whitespace-insensitive comparison: a re-indent is not a correction."""
    return "\n".join(line.rstrip() for line in (code or "").strip().splitlines()).strip()


# --- best candidate -----------------------------------------------------------

@dataclass
class BestCandidate:
    """The highest-scoring snapshot so far, kept across iterations.

    Ties keep the **earlier** candidate: the same score reached in fewer iterations is a better
    answer, and it is also the one a human already saw.
    """

    score: float = -1.0
    iteration: int = 0
    files: Dict[str, str] = field(default_factory=dict)
    accepted: bool = False

    def offer(self, score: Optional[float], iteration: int, files: Mapping[str, str], *,
              accepted: bool = False) -> bool:
        """Record a candidate. Returns True when it became the best one."""
        if score is None:
            return False
        value = float(score)
        if self.iteration and value <= self.score:
            return False
        self.score, self.iteration, self.accepted = value, iteration, accepted
        self.files = dict(files)
        return True

    @property
    def found(self) -> bool:
        return self.iteration > 0

    def to_state(self) -> Dict[str, Any]:
        return {
            STATE_BEST_SCORE: round(self.score, 4) if self.found else None,
            STATE_BEST_FILES: dict(self.files),
            STATE_BEST_ITERATION: self.iteration or None,
            STATE_BEST_ACCEPTED: self.accepted,
        }


# --- the loop -----------------------------------------------------------------

@dataclass(frozen=True)
class Iteration:
    index: int
    score: Optional[float]
    decision: str
    targets: Tuple[str, ...] = ()
    corrected: Tuple[str, ...] = ()
    rejected: Tuple[str, ...] = ()
    mirror_score: Optional[float] = None
    metrics: Dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


@dataclass
class LoopResult:
    """`files` is the candidate that should be written, which is not always the last render."""

    best: BestCandidate
    history: Tuple[Iteration, ...] = ()
    files: Dict[str, str] = field(default_factory=dict)
    stop_reason: str = ""
    warnings: List[str] = field(default_factory=list)

    @property
    def iterations(self) -> int:
        return len(self.history)

    @property
    def accepted(self) -> bool:
        return self.stop_reason == STATE_CORRECTION_STOP_ACCEPTED

    def to_state(self) -> Dict[str, Any]:
        state = self.best.to_state()
        state.update({
            STATE_CORRECTION_DECISION: "accept" if self.accepted else "stop",
            STATE_CORRECTION_STOP: self.stop_reason,
            STATE_CORRECTION_ITERATIONS: self.iterations,
            STATE_CORRECTION_HISTORY: [
                {"iteration": i.index, "score": None if i.score is None else round(i.score, 4),
                 "decision": i.decision, "targets": list(i.targets),
                 "corrected": list(i.corrected), "rejected": list(i.rejected)}
                for i in self.history
            ],
            STATE_CORRECTION_WARNINGS: list(self.warnings),
        })
        return state


def _validation_passed(val_result: Any) -> bool:
    if val_result is None:
        return True
    if isinstance(val_result, bool):
        return val_result
    status = getattr(val_result, "status", None)
    if status is not None:
        return status in ("passed", "auto_fixed", "fixed", "syntax_ok")
    if isinstance(val_result, Mapping):
        if "ok" in val_result:
            return bool(val_result["ok"])
        if "status" in val_result:
            return val_result["status"] in ("passed", "auto_fixed", "fixed", "syntax_ok")
    return True


async def run_correction_loop_async(
    files: Mapping[str, str],
    *,
    evaluate: Callable[[Mapping[str, str]], Any],
    correct: Optional[Callable[..., Any]] = None,
    validator: Optional[Callable[[Mapping[str, str]], Any]] = None,
    threshold: float = DEFAULT_THRESHOLD,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    component_names: Optional[Mapping[str, str]] = None,
    ui_tree: Optional[Mapping[str, Any]] = None,
    visual_context: Optional[Mapping[str, Any]] = None,
) -> LoopResult:
    """Async tiered correction loop with Tier 1 deterministic patching and monotonic rollback.

    Consumes `visual_missing_nodes`, `visual_discrepancies`, `stretch_violations`,
    `visual_style_discrepancies`, `visual_text_discrepancies`, `render_console_errors`,
    and `render_is_blank_page`.
    """
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1: a loop that never runs cannot accept")
    best = BestCandidate()
    history: List[Iteration] = []
    warnings: List[str] = []
    current = dict(files)
    stop = STATE_CORRECTION_STOP_MAX_ITERATIONS

    for index in range(1, max_iterations + 1):
        if validator is not None:
            try:
                val_out = validator(current)
                if inspect.isawaitable(val_out):
                    val_out = await val_out
                if not _validation_passed(val_out):
                    warnings.append(f"iteration {index}: candidate failed syntax validation; rolling back")
                    history.append(Iteration(index=index, score=None, decision="revise"))
                    stop = STATE_CORRECTION_STOP_NO_CHANGE
                    break
            except Exception as exc:
                warnings.append(f"iteration {index}: validator raised {type(exc).__name__}: {exc}")

        try:
            eval_out = evaluate(current)
            if inspect.isawaitable(eval_out):
                eval_out = await eval_out
            state = dict(eval_out or {})
        except Exception as exc:
            warnings.append(f"iteration {index}: render evaluation failed ({type(exc).__name__}: {exc})")
            history.append(Iteration(index=index, score=None, decision="revise"))
            if index == max_iterations:
                stop = STATE_CORRECTION_STOP_MAX_ITERATIONS
                break
            continue

        is_blank = bool(state.get("render_is_blank_page", False))
        console_errors = list(state.get("render_console_errors") or ())
        score = _score(state)
        mirror_score = state.get("mirror_score")
        raw_metrics = dict(state.get("visual_metrics") or {})
        verdict = "revise" if is_blank else decide(score, threshold)

        if not is_blank:
            best.offer(score, index, current, accepted=(verdict == "accept"))

        targets = targets_from_state(state, component_names=component_names, ui_tree=ui_tree)
        record = Iteration(
            index=index,
            score=score,
            decision=verdict,
            targets=tuple(t.node_id for t in targets),
            mirror_score=float(mirror_score) if isinstance(mirror_score, (int, float)) else None,
            metrics=raw_metrics,
        )
        history.append(record)

        if verdict == "accept" and not is_blank:
            stop = STATE_CORRECTION_STOP_ACCEPTED
            break
        if not targets and not console_errors and not is_blank:
            stop = STATE_CORRECTION_STOP_NOTHING_TO_FIX
            break
        if index == max_iterations:
            stop = STATE_CORRECTION_STOP_MAX_ITERATIONS
            break

        # Tier 1: Deterministic className patches before Tier 2 LLM rewrites
        patched_files, patch_count = apply_deterministic_patches(
            current,
            targets,
            visual_context=visual_context,
            ui_tree=ui_tree,
        )
        changed_paths: List[str] = []
        rejected_paths: List[str] = []
        if patch_count > 0:
            changed_paths = [p for p in patched_files if patched_files.get(p) != current.get(p)]
            if validator is not None:
                try:
                    t1_val = validator(patched_files)
                    if inspect.isawaitable(t1_val):
                        t1_val = await t1_val
                    if not _validation_passed(t1_val):
                        warnings.append(f"iteration {index}: Tier 1 patch failed validation; discarding")
                        patched_files = dict(current)
                        patch_count = 0
                        rejected_paths.extend(changed_paths)
                        changed_paths = []
                except Exception as exc:
                    warnings.append(f"iteration {index}: Tier 1 validator raised {type(exc).__name__}: {exc}")

        if patch_count > 0:
            history[-1] = replace(record, corrected=tuple(changed_paths), rejected=tuple(rejected_paths))
            current = dict(patched_files)
            continue

        # Tier 2: LLM targeted correction
        if correct is None or not targets:
            stop = STATE_CORRECTION_STOP_NO_CHANGE
            break

        corr_out = correct(current, targets)
        if inspect.isawaitable(corr_out):
            corr_out = await corr_out
        result = corr_out
        history[-1] = replace(
            record,
            corrected=tuple(result.changed),
            rejected=tuple(list(rejected_paths) + list(result.rejected)),
        )
        warnings.extend(result.warnings)
        if result.unchanged:
            stop = (
                STATE_CORRECTION_STOP_FAILED
                if result.all_failed(targets)
                else STATE_CORRECTION_STOP_NO_CHANGE
            )
            break

        next_files = dict(result.files)
        if validator is not None:
            try:
                t2_val = validator(next_files)
                if inspect.isawaitable(t2_val):
                    t2_val = await t2_val
                if not _validation_passed(t2_val):
                    warnings.append(f"iteration {index}: Tier 2 rewrite failed validation; rolling back")
                    stop = STATE_CORRECTION_STOP_NO_CHANGE
                    break
            except Exception as exc:
                warnings.append(f"iteration {index}: Tier 2 validator raised {type(exc).__name__}: {exc}")
        current = next_files

    if best.found and not best.files:
        best.files = dict(current)
    return LoopResult(
        best=best,
        history=tuple(history),
        files=dict(best.files or current),
        stop_reason=stop,
        warnings=warnings,
    )


def run_correction_loop(files: Mapping[str, str], *,
                        evaluate: Callable[[Mapping[str, str]], Mapping[str, Any]],
                        correct: Callable[[Mapping[str, str], Sequence[Target]], CorrectionResult],
                        threshold: float = DEFAULT_THRESHOLD,
                        max_iterations: int = DEFAULT_MAX_ITERATIONS,
                        component_names: Optional[Mapping[str, str]] = None,
                        ui_tree: Optional[Mapping[str, Any]] = None) -> LoopResult:
    """Render → score → decide → correct, at most `max_iterations` times.

    `evaluate` and `correct` are injected, so the loop's four guarantees are testable without a
    browser or a model: it stops on an accept, it stops at `max_iterations` even if nothing is ever
    accepted, it stops when a correction changed nothing (another render would photograph the same
    page), and the candidate it returns is the best one seen, not the last one.

    A score is a number or it is not a run: `None` is never treated as zero, because "this iteration
    produced no comparable render" and "this iteration scored zero" lead to different decisions
    downstream (the second is a real regression, the first is an infrastructure failure).
    """
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1: a loop that never runs cannot accept")
    best = BestCandidate()
    history: List[Iteration] = []
    warnings: List[str] = []
    current = dict(files)
    stop = STATE_CORRECTION_STOP_MAX_ITERATIONS

    for index in range(1, max_iterations + 1):
        state = evaluate(current) or {}
        score = _score(state)
        verdict = decide(score, threshold)
        best.offer(score, index, current, accepted=(verdict == "accept"))
        targets = targets_from_state(state, component_names=component_names, ui_tree=ui_tree)
        record = Iteration(index=index, score=score, decision=verdict,
                           targets=tuple(t.node_id for t in targets))
        history.append(record)

        if verdict == "accept":
            stop = STATE_CORRECTION_STOP_ACCEPTED
            break
        if not targets:
            # Nothing named means nothing to aim at; a generic "make it better" is how a loop
            # regresses a page it had already got right.
            stop = STATE_CORRECTION_STOP_NOTHING_TO_FIX
            break
        if index == max_iterations:
            stop = STATE_CORRECTION_STOP_MAX_ITERATIONS
            break

        result = correct(current, targets)
        history[-1] = replace(record, corrected=tuple(result.changed), rejected=tuple(result.rejected))
        warnings.extend(result.warnings)
        if result.unchanged:
            stop = (STATE_CORRECTION_STOP_FAILED if result.all_failed(targets)
                    else STATE_CORRECTION_STOP_NO_CHANGE)
            break
        current = dict(result.files)

    if best.found and not best.files:
        best.files = dict(current)
    return LoopResult(best=best, history=tuple(history), files=dict(best.files or current),
                      stop_reason=stop, warnings=warnings)


def make_correction(chat_for_role: Callable[[str], Callable[[List[Dict[str, str]]], Any]]):
    """Wire `rewrite_targets` to the router as an ADK-friendly callable.

    `chat_for_role(role)` returns the async chat for that role — the same seam ISSUE-032 and
    ISSUE-036 use, so the correction agent is testable with a fake and real with a serving profile.
    """
    chat = chat_for_role(CORRECTION_ROLE)

    async def correct(files: Mapping[str, str], targets: Sequence[Target],
                      brief: str = "") -> CorrectionResult:
        return await rewrite_targets(files, targets, chat, brief)

    return correct
