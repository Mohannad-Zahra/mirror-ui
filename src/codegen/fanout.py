"""
ISSUE-034 (GitHub #35): fan-out / fan-in parallel code generation over the UIR tree.

Top-down traversal: the page shell is generated first, then every node whose parent is already
generated is dispatched in the same wave. Siblings in a wave run concurrently (``asyncio.gather``),
and each call receives its parent's generated JSX as context, so a child knows what it is being
rendered inside. ``FileAssemblyTool`` fans the results back in: it adds the child imports to the
parent file and stores the assembled parent, one level at a time, until the root is complete.

Deliberately plain Python (no ADK import): the scheduling, the assembly and the bookkeeping are
unit-testable without a model server or a Google account. The ADK wrapper lives in `adk_agents.py`
(`CodeGenFanOutAgent`), next to `IngestionAgent`, following the same split as ISSUE-033.

Which nodes become their own file (`plan_components`):

    * any node that has children  — sections, cards, forms: the structural containers
    * any node named by componentization (ISSUE-029) or flagged `repeated_pattern`
    * optionally every leaf, with `split_leaves=True`

Leaves are otherwise written **inline by their parent**: an icon, divider or label is two lines of
JSX, and giving each its own model call and its own `Button2.jsx` costs 20 s and produces worse
code on a 3B model. On the login form example that is 23 calls -> 8.

Session state, keyed by node id — the three maps ISSUE-034 asks for:

    node_code        {node_id: jsx}                 every generated component, by UIR id
    component_names  {node_id: "ProductCard"}       id -> React component name
    parent_of        {node_id: node_id | None}      what each component is rendered inside

Why a semaphore: `--profile laptop` serves one 3B model from one Ollama process. Unbounded
fan-out does not make it faster, it makes every request slower and risks an OOM on 4 GB of VRAM,
so concurrency is capped per wave and configurable (`max_concurrency`, env
`MIRROR_UI_CODEGEN_CONCURRENCY`).

Failure policy: one failing sibling must not sink the page shell. A node that fails (or returns
empty code) is recorded in `GenerationResult.failures` and its parent gets a placeholder comment
instead of a broken import; `strict=True` turns the first failure into an exception instead.
"""

import asyncio
import copy
import hashlib
import logging
import os
import posixpath
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.observability.tracing import stage_span

from src.codegen.codegen_agent import generate_jsx_async, role_for
from src.codegen.import_gate import parse_imports
from src.codegen.layout_compiler import compile_single_node_jsx, compute_node_geometry
from src.codegen.uir_tagging import log_missing_ids, tag_coverage, tag_root_elements

log = logging.getLogger(__name__)

STATE_NODE_CODE = "node_code"
STATE_COMPONENT_NAMES = "component_names"
STATE_PARENT_OF = "parent_of"

DEFAULT_MAX_CONCURRENCY = 3
CONCURRENCY_ENV = "MIRROR_UI_CODEGEN_CONCURRENCY"

# Project layout, decided once here so imports, paths and ISSUE-039's Vite step cannot disagree:
# the page shell is `src/App.jsx` and every other component is `src/components/<Name>.jsx`
# (the standard Vite layout — nothing sits at the repository root).
APP_FILE = "src/App.jsx"
# `src/App.jsx` must contain a component called `App`: a file named App exporting `Container` is
# legal but confusing, and every Vite/React project expects the other way round. The page shell is
# therefore always named `App`, unless componentization explicitly named the root itself.
ROOT_COMPONENT_NAME = "App"
COMPONENTS_DIR = "src/components"

# Handles default, named, multi-line, and relative (`./` or `../`) imports.
_IMPORT_LINE = re.compile(
    r"^[ \t]*import\s+(?:(?P<clause>[^'\";]+?)\s+from\s+)?[\"'](?P<spec>[^\"'\n]+)[\"'][ \t]*;?[ \t]*$",
    re.M,
)
_EXPORT_DEFAULT = re.compile(r"^\s*export\s+default\s+", re.M)
# A *bare* default export (`export default App;`) refers to an identifier that must exist in the
# file. `export default function App() {}` is a declaration and is never touched.
_EXPORT_DEFAULT_BARE = re.compile(r"^\s*export\s+default\s+([A-Za-z_$][\w$]*)\s*;?\s*$", re.M)
_DECLARATION_KEYWORDS = ("function", "class", "async")
# A component declaration the file may use instead of the name we asked for: PascalCase for
# `function TopNav(...)` and `const SiteHeader = (...)`, per React convention.
# `export const TopNav = ...` / `export function TopNav() {}` are named *exports*: the declaration
# still exists, so the default export may point at it. The `export` prefix is optional because the
# model writes both forms.
_COMPONENT_DECL = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?"
    r"(?:function\s+([A-Z]\w*)|(?:const|let|var)\s+([A-Z]\w*)\s*=|class\s+([A-Z]\w*))", re.M)
_ANY_DECL = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?"
    r"(?:function\s+([A-Za-z_$][\w$]*)|class\s+([A-Za-z_$][\w$]*))", re.M)
_PASCAL_SPLIT = re.compile(r"[^A-Za-z0-9]+")

ChatForRole = Callable[[str], Callable[[List[Dict[str, str]]], Awaitable[str]]]


# --- tree helpers -------------------------------------------------------------

def children_of(node: Dict[str, Any]) -> List[Dict[str, Any]]:
    kids = node.get("children") or []
    return [k for k in kids if isinstance(k, dict)]


def node_id(node: Dict[str, Any]) -> str:
    """Stable id for a UIR node. Nodes without an `id` get one derived from their content."""
    raw = node.get("id")
    if raw:
        return str(raw)
    digest = hashlib.sha1(repr((node.get("type"), node.get("text"), node.get("component"))).encode()).hexdigest()
    return f"{node.get('type') or 'node'}-{digest[:8]}"


def _pascal(text: str) -> str:
    parts = [p for p in _PASCAL_SPLIT.split(str(text)) if p]
    name = "".join(p[:1].upper() + p[1:] for p in parts)
    return name or "Component"


def component_name(node: Dict[str, Any], taken: Optional[set] = None) -> str:
    """React component name for a node: its `component` name when componentization named one,
    else `<Type>` disambiguated with a counter so two cards on the same page cannot collide."""
    base = node.get("component") or _pascal(node.get("type") or "Component")
    base = _pascal(base)
    if not base[:1].isalpha():
        base = "C" + base
    if taken is None:
        return base
    name, i = base, 2
    while name in taken:
        name = f"{base}{i}"
        i += 1
    taken.add(name)
    return name


def walk(root: Dict[str, Any]) -> Iterable[Tuple[Optional[str], Dict[str, Any]]]:
    """(parent_id or None, node) in document order."""
    stack: List[Tuple[Optional[str], Dict[str, Any]]] = [(None, root)]
    while stack:
        parent, node = stack.pop()
        yield parent, node
        for child in reversed(children_of(node)):
            stack.append((node_id(node), child))


def path_for(uid: str, name: str, root_uid: str) -> str:
    """Where a generated component is written. One place, so imports and paths cannot drift."""
    return APP_FILE if uid == root_uid else f"{COMPONENTS_DIR}/{name}.jsx"


def import_path(from_file: str, to_name: str) -> str:
    """Relative import specifier from one generated file to a component under `src/components/`."""
    target = f"{COMPONENTS_DIR}/{to_name}.jsx"
    rel = posixpath.relpath(target, posixpath.dirname(from_file) or ".")
    if not rel.startswith("."):
        rel = "./" + rel
    return rel[: -len(".jsx")] if rel.endswith(".jsx") else rel


# --- what gets its own component ---------------------------------------------

@dataclass
class PlannedNode:
    node: Dict[str, Any]
    parent: Optional[str]
    level: int
    depth: int


def should_split(node: Dict[str, Any], uid: str, *, split_leaves: bool,
                 max_depth: Optional[int], depth: int, component_ids: Iterable[str]) -> bool:
    """A node gets its own component when it is structural, named, or explicitly requested."""
    if max_depth is not None and depth > max_depth:
        return False
    if children_of(node):
        return True
    if uid in component_ids or node.get("repeated_pattern"):
        return True
    return split_leaves


def plan_components(root: Dict[str, Any], *, split_leaves: bool = False,
                    max_depth: Optional[int] = None,
                    component_ids: Iterable[str] = ()) -> Tuple[Dict[str, PlannedNode], List[List[str]]]:
    """Decide which nodes are generated separately, and group them into waves.

    A node that is *not* split is written inline by its nearest split ancestor, so the plan and
    the prompt always agree about who implements what.
    """
    component_ids = set(component_ids)
    planned: Dict[str, PlannedNode] = {}
    waves: Dict[int, List[str]] = {}
    queue: List[Tuple[Dict[str, Any], Optional[str], int, int]] = [(root, None, 0, 0)]
    while queue:
        node, parent, level, depth = queue.pop(0)
        uid = node_id(node)
        if should_split(node, uid, split_leaves=split_leaves, max_depth=max_depth,
                        depth=depth, component_ids=component_ids):
            planned[uid] = PlannedNode(node=node, parent=parent, level=level, depth=depth)
            waves.setdefault(level, []).append(uid)
            child_parent, child_level = uid, level + 1
        else:
            child_parent, child_level = parent, level
        for child in children_of(node):
            queue.append((child, child_parent, child_level, depth + 1))
    return planned, [waves[l] for l in sorted(waves)]


def prompt_node(node: Dict[str, Any], planned: Dict[str, PlannedNode]) -> Dict[str, Any]:
    """The subtree to put in the prompt: children generated separately are reduced to the little
    the shell needs to reference them, and children written inline keep their full subtree.

    Without this the prompt contradicts itself — it says "do not implement your children" while
    still showing their markup, which a 3B model resolves by implementing them anyway.
    """
    out = {k: v for k, v in node.items() if k != "children"}
    kids: List[Dict[str, Any]] = []
    for child in children_of(node):
        uid = node_id(child)
        if uid in planned:
            shallow = {"id": uid, "type": child.get("type")}
            if planned[uid].node.get("component_name"):
                shallow["component_name"] = planned[uid].node["component_name"]
            if child.get("component"):
                shallow["component"] = child["component"]
            if child.get("text"):
                shallow["text"] = child["text"]
            if child.get("bounds"):
                shallow["bounds"] = child["bounds"]
            if child.get("style_hints"):
                shallow["style_hints"] = child["style_hints"]
            kids.append(shallow)
        else:
            kids.append(child)  # inlined: the shell writes it
    if kids:
        out["children"] = kids
    return out


# --- assembly -----------------------------------------------------------------

def _import_block_end(lines: Sequence[str]) -> int:
    """Index of the last line of the last import statement, or -1.

    Scans to the end of multi-line imports:  import {\\n  useState,\\n} from "react";
    Inserting after the first line of that block would break the file.
    """
    last = -1
    i = 0
    while i < len(lines):
        stripped = lines[i].lstrip()
        if stripped.startswith("import "):
            j = i
            while j < len(lines) - 1:
                line = lines[j].rstrip()
                done = (line.endswith(";") and "from" in "".join(lines[i:j + 1])) or (
                    _IMPORT_LINE.match(lines[j]) is not None)
                if done:
                    break
                j += 1
            last = j
            i = j + 1
        else:
            i += 1
    return last


def _is_declared(code: str, name: str) -> bool:
    pattern = (r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|const|let|var)\s+"
               + re.escape(name) + r"\b")
    return re.search(pattern, code, re.M) is not None


def export_target(code: str, name: str) -> str:
    """The identifier `export default` should point at.

    The model does not have to call its component what we asked for: `const SiteHeader = () => ...`
    and `function TopNav() {}` both appear in practice. Prefer the requested name when the file
    declares it, otherwise the first component the file declares, otherwise the requested name
    (which then produces a visible, greppable mistake rather than a silent crash).
    """
    if _is_declared(code, name):
        return name
    m = _COMPONENT_DECL.search(code)
    if m:
        return next(g for g in m.groups() if g)
    m = _ANY_DECL.search(code)
    if m:
        return next(g for g in m.groups() if g)
    return name


def ensure_default_export(code: str, name: str) -> Tuple[str, Optional[str]]:
    """Guarantee that a generated file default-exports **its own** component.

    Covers the three shapes a 3B model actually produces:
      1. no `export default` at all            -> append `export default <name>;`
      2. `export default App;` (bare, undefined) -> repoint to `<name>`
      3. `export default function Foo() {}`     -> a declaration: leave it alone

    Returns the code and a warning when it had to repair something.
    """
    if not _EXPORT_DEFAULT.search(code):
        target = export_target(code, name)
        note = "" if target == name else f" (the file declares `{target}`, not `{name}`)"
        return (code.rstrip() + f"\n\nexport default {target};\n",
                f"no `export default`; appended `export default {target};`{note}")

    bare = _EXPORT_DEFAULT_BARE.search(code)
    if bare:
        ident = bare.group(1)
        if ident not in _DECLARATION_KEYWORDS and not _is_declared(code, ident):
            target = export_target(code, name)
            fixed = code[:bare.start()] + f"export default {target};" + code[bare.end():]
            return (fixed,
                    f"default export pointed at undefined `{ident}`; repointed to `{target}`")
    return code, None


def strip_local_declaration(code: str, name: str) -> Tuple[str, bool]:
    """Remove top-level `const|let|var|function <name>` declarations, balanced over () {} [].

    Only column-0 declarations are touched (imports never match), so nested helpers that happen to
    share the name are left alone.
    """
    pattern = re.compile(rf"^(?:const|let|var|function)\s+{re.escape(name)}\b", re.MULTILINE)
    removed = False
    while True:
        m = pattern.search(code)
        if not m:
            return code, removed
        depth, i, quote, seen_open = 0, m.end(), None, False
        end = len(code)
        while i < len(code):
            ch = code[i]
            if quote:
                if ch == "\\":
                    i += 1
                elif ch == quote:
                    quote = None
            elif ch in "\"'`" and depth == 0:
                quote = ch
            elif ch in "([{":
                depth += 1
                seen_open = True
            elif ch in ")]}":
                depth -= 1
            elif depth <= 0 and seen_open and ch == ";":
                end = i + 1
                break
            elif depth <= 0 and seen_open and ch == "\n":
                # no semicolon: a complete statement ends at the first newline back at depth 0
                end = i
                break
            i += 1
        code = code[:m.start()] + code[end:].lstrip("\r\n")
        removed = True


class FileAssemblyTool:
    """Fan-in: merge the children's generated code into the parent's file.

    `run()` is the ADK-ready surface (plain sync function over JSON-friendly values). It does
    four things and nothing else, so it stays predictable on a 3B model's imperfect output:
      1. add one import per **successfully generated** child, after the last complete import
         statement (multi-line imports included), skipping duplicates;
      2. record children the shell never rendered (`unreferenced`) — an import is not usage;
      3. ensure the file exports **its own** component (`export default CardsSection;`, never a
         guess like `App`), because a wrong default export crashes the page at render;
      4. never import a component whose generation failed.
    """

    name = "FileAssemblyTool"

    def run(self, parent: Dict[str, Any], parent_code: str, children: Sequence[Dict[str, Any]],
            child_code: Optional[Dict[str, str]] = None,
            child_paths: Optional[Dict[str, str]] = None,
            export_name: Optional[str] = None) -> Dict[str, Any]:
        child_code = child_code or {}
        child_paths = child_paths or {}
        assembled = parent_code if parent_code is not None else ""
        warnings: List[str] = []

        expected_specs: Dict[str, str] = {}
        failed_names: set[str] = set()
        missing: List[str] = []
        for child in children:
            cid = node_id(child)
            name = child.get("component_name") or component_name(child)
            if cid not in child_code:
                failed_names.add(name)
                continue  # failed child: nothing to import
            if not self._references(assembled, name):
                missing.append(name)
            target = child_paths.get(cid)
            spec = (target if target.startswith(".") else "./" + target) if target else f"./{name}"
            expected_specs[name] = spec

        def _rewrite_import(match: re.Match[str]) -> str:
            clause = (match.group("clause") or "").strip()
            spec = match.group("spec").strip()
            if not spec.startswith("."):
                return match.group(0)
            # Extract default identifier when present (for single-component imports).
            default_name = clause.split(",", 1)[0].strip() if clause and not clause.startswith(("{", "*")) else ""
            if default_name in expected_specs:
                target_spec = expected_specs[default_name]
                if spec != target_spec:
                    warnings.append(f"rewrote import `{default_name}` from `{spec}` to `{target_spec}`")
                return f'import {default_name} from "{target_spec}";'
            if default_name in failed_names:
                warnings.append(f"replaced failed child import `{default_name}` with no-op stub")
                return f"const {default_name} = () => null; // fallback for failed child"
            return match.group(0)

        assembled = _IMPORT_LINE.sub(_rewrite_import, assembled)

        # The shell sometimes re-declares a child inline (`const Header = ...`) instead of using the
        # generated file. Once the child is imported, that second declaration is a Babel error
        # (`Identifier 'Header' has already been declared`), so the imported file wins.
        for name in expected_specs:
            assembled, removed = strip_local_declaration(assembled, name)
            if removed:
                warnings.append(f"removed inline duplicate declaration of imported component `{name}`")

        present: set[str] = set()
        for ref in parse_imports(assembled):
            present.update(ref.locals)

        # Inject a safe no-op stub for any failed child that the parent JSX actually references
        # (and didn't already get stubbed by `_rewrite_import`), preventing ReferenceError at runtime.
        fallback_stubs = [
            f"const {name} = () => null; // fallback for failed child"
            for name in sorted(failed_names)
            if name not in present and self._references(assembled, name)
            and not _is_declared(assembled, name)
        ]
        if fallback_stubs:
            assembled = self._insert_imports(assembled, fallback_stubs)
            warnings.append(f"injected fallback stub(s) for failed child(ren): {sorted(failed_names)}")

        imports = [
            f'import {name} from "{spec}";'
            for name, spec in expected_specs.items()
            if name not in present
        ]

        if imports:
            assembled = self._insert_imports(assembled, imports)

        own = export_name or parent.get("component_name") or component_name(parent)
        assembled, warning = ensure_default_export(assembled, own)
        if warning:
            warnings.append(warning)

        return {"code": assembled, "imports": imports, "unreferenced": missing, "warnings": warnings}

    @staticmethod
    def _references(code: str, name: str) -> bool:
        """Word-boundary check: `Card` must not count as present because `CardList` appears."""
        return re.search(rf"\b{re.escape(name)}\b", code) is not None

    @staticmethod
    def _insert_imports(code: str, imports: Sequence[str]) -> str:
        """Imports go after the last complete import statement, else at the top."""
        lines = code.splitlines()
        last = _import_block_end(lines)
        block = list(imports)
        if last >= 0:
            return "\n".join(lines[:last + 1] + block + lines[last + 1:]) + "\n"
        insert_at = 0
        while insert_at < len(lines) and lines[insert_at].lstrip().startswith(("//", "/*", "*")):
            insert_at += 1
        return "\n".join(lines[:insert_at] + block + [""] + lines[insert_at:]).rstrip() + "\n"


# --- result -------------------------------------------------------------------

@dataclass
class GenerationResult:
    """Everything the pipeline needs from one page: files to write, state, and what went wrong."""

    files: Dict[str, str] = field(default_factory=dict)
    node_code: Dict[str, str] = field(default_factory=dict)
    component_names: Dict[str, str] = field(default_factory=dict)
    parent_of: Dict[str, Optional[str]] = field(default_factory=dict)
    failures: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    waves: List[List[str]] = field(default_factory=list)

    def state(self, state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """The three session-state maps, optionally merged into an existing ADK session state."""
        out = state if state is not None else {}
        out[STATE_NODE_CODE] = dict(self.node_code)
        out[STATE_COMPONENT_NAMES] = dict(self.component_names)
        out[STATE_PARENT_OF] = dict(self.parent_of)
        return out

    @property
    def root_file(self) -> str:
        return self.files.get(APP_FILE, "")


# --- the pipeline -------------------------------------------------------------

def default_max_concurrency(env: Optional[Dict[str, str]] = None) -> int:
    env = os.environ if env is None else env
    raw = env.get(CONCURRENCY_ENV)
    if not raw:
        return DEFAULT_MAX_CONCURRENCY
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{CONCURRENCY_ENV} must be an integer, got {raw!r}") from None
    if value < 1:
        raise ValueError(f"{CONCURRENCY_ENV} must be >= 1, got {value}")
    return value


async def _maybe_thread(fn: Callable[[Dict[str, Any]], Iterable[Any]], node: Dict[str, Any]) -> List[Any]:
    """RAG retrieval embeds a query synchronously; run it off the loop so it does not stall the
    other calls in the same wave."""
    return list(await asyncio.to_thread(fn, node))


async def generate_tree(root: Dict[str, Any], chat_for_role: ChatForRole, *,
                        rag_examples: Optional[Callable[[Dict[str, Any]], Iterable[Any]]] = None,
                        component_entries: Optional[Dict[str, Dict[str, Any]]] = None,
                        max_concurrency: Optional[int] = None,
                        split_leaves: bool = False,
                        max_depth: Optional[int] = None,
                        strict: bool = False,
                        state: Optional[Dict[str, Any]] = None,
                        visual_context: Optional[Dict[str, Any]] = None,
                        image_dimensions: Optional[Dict[str, Any]] = None,
                        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None) -> GenerationResult:
    """Generate a whole page from its UIR root, one wave at a time, siblings in parallel.

    chat_for_role: `role -> async (messages) -> str`, e.g. `chat_for(router, role)` (ISSUE-032).
    rag_examples:  `node -> examples`, usually `lambda n: rag_retrieval_tool(query_for(n))`.
    component_entries: `{node_id: componentize_entry}` to generate a reusable component with its
                   props instead of a one-off section (ISSUE-029 output).
    max_concurrency: per-wave cap; defaults to `MIRROR_UI_CODEGEN_CONCURRENCY` or 3.
    split_leaves:  give every leaf its own component too. Off by default: 23 calls for a login
                   page instead of 8, for markup the parent could write in three lines.
    max_depth:     stop splitting below this UIR depth; deeper nodes are inlined by their parent.
    strict:        raise on the first failing node instead of recording a placeholder.
    visual_context: optional output from `extract_visual_attributes`.
    image_dimensions: optional `{"width": w, "height": h}` for geometry projection.
    on_event:      called as `on_event("node_start"|"node_done"|"node_failed"|"wave_done", payload)`.
    """
    # ISSUE-044: `CodeGenAgent` in the issue's vocabulary is `CodeGenFanOutAgent` here; the span is
    # the generation itself, so a trace shows model time separately from the render.
    with stage_span("CodeGenAgent", component="src.codegen.fanout.generate_tree",
                    max_concurrency=max_concurrency):
        return await _generate_tree(
            root, chat_for_role, rag_examples=rag_examples, component_entries=component_entries,
            max_concurrency=max_concurrency, split_leaves=split_leaves, max_depth=max_depth,
            strict=strict, state=state, visual_context=visual_context,
            image_dimensions=image_dimensions, on_event=on_event)


async def _generate_tree(root: Dict[str, Any], chat_for_role: ChatForRole, *,
                         rag_examples, component_entries, max_concurrency, split_leaves,
                         max_depth, strict, state, visual_context, image_dimensions,
                         on_event) -> GenerationResult:
    limit = max_concurrency if max_concurrency is not None else default_max_concurrency()
    if limit < 1:
        raise ValueError("max_concurrency must be >= 1")
    semaphore = asyncio.Semaphore(limit)

    root = copy.deepcopy(root)  # never write into the caller's UIR (names are stored on nodes)
    geom_input = {"root": root, "image_dimensions": image_dimensions} if image_dimensions else root
    geometry = compute_node_geometry(geom_input)
    result = GenerationResult()
    entries = component_entries or {}
    root_uid = node_id(root)

    # ISSUE-044: the issue's acceptance criteria name this step `ComponentizationAgent`; the work is
    # a function, so the span carries the stage name and the real symbol in `component=`.
    with stage_span("ComponentizationAgent",
                    component="src.codegen.fanout.plan_components",
                    nodes=len(list(walk(root)))):
        planned, waves = plan_components(
            root, split_leaves=split_leaves, max_depth=max_depth,
            component_ids=set(entries) | {uid for uid, _ in walk(root) if _.get("repeated_pattern")})

    # Names are assigned before any model call: the parent prompt lists its children by name, so
    # the shell can reference a component that does not exist yet.
    taken: set = set()
    for uid in [uid for wave in waves for uid in wave]:
        node = planned[uid].node
        # A componentization entry (ISSUE-029) already named this component: that name wins, so
        # the file, the import and the RAG example all use `ProductCard`, not `Card2`.
        requested = (entries.get(uid) or {}).get("name")
        if uid == root_uid and not requested:
            requested = ROOT_COMPONENT_NAME
        name = component_name({"component": requested} if requested else node, taken)
        planned[uid].node["component_name"] = name
        result.component_names[uid] = name

    def emit(event: str, payload: Dict[str, Any]) -> None:
        if on_event:
            on_event(event, payload)

    async def generate_one(uid: str) -> None:
        item = planned[uid]
        node = item.node
        role = role_for(node, is_root=item.parent is None)
        parent_code = result.node_code.get(item.parent) if item.parent else None
        async with semaphore:
            emit("node_start", {"node_id": uid, "role": role, "parent_id": item.parent})
            try:
                examples = await _maybe_thread(rag_examples, node) if rag_examples else []
                kids = [{"id": node_id(c), "type": c.get("type"), "text": c.get("text"),
                         "component_name": result.component_names[node_id(c)]}
                        for c in children_of_split(node, planned)]
                code = await generate_jsx_async(
                    prompt_node(node, planned), chat_for_role(role), parent_code=parent_code,
                    rag_examples=examples, component=entries.get(uid), children=kids,
                    name=result.component_names[uid],
                    geometry=geometry, visual_context=visual_context)
            except Exception as exc:  # one bad child must not sink the page
                result.failures[uid] = f"{type(exc).__name__}: {exc}"
                emit("node_failed", {"node_id": uid, "error": result.failures[uid]})
                if strict:
                    raise
                return
        code, warning = ensure_default_export(code, result.component_names[uid])
        if warning:
            result.warnings.append(f"{uid}: {warning}")
        result.node_code[uid] = code
        result.parent_of[uid] = item.parent
        emit("node_done", {"node_id": uid, "chars": len(code)})

    for index, wave in enumerate(waves):
        await asyncio.gather(*(generate_one(uid) for uid in wave))
        result.waves.append(list(wave))

        # Fan in: assemble each parent whose children were just generated. The parent's own file is
        # rewritten here, so the *next* wave reads a parent that already imports its children.
        for parent_uid in {planned[uid].parent for uid in wave if planned[uid].parent}:
            if parent_uid not in result.node_code:
                continue  # the parent failed: there is no file to fan the children into
            parent = planned[parent_uid].node
            kids = children_of_split(parent, planned)
            child_code = {cid: result.node_code[cid] for cid in
                          (node_id(k) for k in kids) if cid in result.node_code}
            parent_path = path_for(parent_uid, result.component_names[parent_uid], root_uid)
            specs = {cid: import_path(parent_path, result.component_names[cid])
                     for cid in child_code}
            out = FileAssemblyTool().run(parent, result.node_code.get(parent_uid, ""), kids,
                                         child_code, child_paths=specs,
                                         export_name=result.component_names[parent_uid])
            result.node_code[parent_uid] = out["code"]
            result.warnings.extend(f"{parent_uid}: {w}" for w in out["warnings"])
            if out["unreferenced"]:
                result.warnings.append(
                    f"{parent_uid}: generated shell never references {sorted(out['unreferenced'])}")
        emit("wave_done", {"level": index, "nodes": result.waves[-1]})

    _collect_files(root, planned, result)
    result.state(state)
    return result


def children_of_split(node: Dict[str, Any], planned: Dict[str, PlannedNode]) -> List[Dict[str, Any]]:
    """The node's direct children that get their own component (inline leaves excluded)."""
    return [c for c in children_of(node) if node_id(c) in planned]


def _collect_files(root: Dict[str, Any], planned: Dict[str, PlannedNode],
                   result: GenerationResult) -> None:
    """Map every generated component to a path, then make sure App.jsx reaches all of them."""
    root_uid = node_id(root)
    path_to_uid: Dict[str, str] = {}
    for uid, code in result.node_code.items():
        name = result.component_names.get(uid)
        if not name:
            continue
        path = path_for(uid, name, root_uid)
        result.files[path] = code
        path_to_uid[path] = uid

    app = result.files.get(APP_FILE)
    if app is None:
        return

    # AC: "the final assembled App.jsx imports all generated components". Level-by-level assembly
    # already wires parent -> child, so a component normally reaches App.jsx through its parent.
    # What must never happen is an orphan: a shell that ignored a section, or a component whose
    # parent failed. Those get a direct import on App.jsx (and a warning), so the file is honest
    # about what the page really uses instead of quietly shipping an unreachable component.
    reachable = reachable_files(APP_FILE, result.files)
    for path in sorted(result.files):
        if path == APP_FILE or path in reachable:
            continue
        name = posixpath.basename(path)[: -len(".jsx")]
        app = FileAssemblyTool._insert_imports(app, [f'import {name} from "{import_path(APP_FILE, name)}";'])
        result.warnings.append(f"App.jsx could not reach {path}; added a direct import for {name}")
        reachable = reachable_files(APP_FILE, {**result.files, APP_FILE: app})

    for path, code in result.files.items():
        if path != APP_FILE and not _EXPORT_DEFAULT.search(code or ""):
            result.warnings.append(f"{path} has no `export default`")

    result.files[APP_FILE] = app

    # The correction loop can only point at a node it can find in the DOM, and the model does not
    # tag reliably. The fan-out knows which UIR node produced each file, so the root element is
    # tagged here; deeper elements stay the model's job, and the coverage number says how well it
    # did. Without this the comparison stage (ISSUE-041) can only say "the page looks different".
    tagged, report = tag_root_elements(result.files, path_to_uid)
    result.files = tagged
    report.coverage = tag_coverage(root, result.files)
    log_missing_ids(report.coverage)
    result.warnings.append(f"data-uir-id: {report.summary()}")


# --- reachability -------------------------------------------------------------

def _imports_of(code: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for ref in parse_imports(code or ""):
        name = ref.default or (ref.named[0][1] if ref.named else "")
        out.append((name, ref.spec))
    return out


def _resolve_spec(from_file: str, spec: str) -> str:
    """`./CardA` imported from `src/components/Section.jsx` -> `src/components/CardA.jsx`."""
    base = posixpath.dirname(from_file)
    return posixpath.normpath(posixpath.join(base, spec)) + ".jsx"


def reachable_files(app_file: str, files: Dict[str, str]) -> set:
    """Everything `app_file` reaches through imports, transitively. Orphans are a bug: a
    component nobody imports never renders, and the page silently loses a section."""
    seen: set = set()
    stack = [app_file]
    while stack:
        current = stack.pop()
        if current in seen or current not in files:
            continue
        seen.add(current)
        for _, spec in _imports_of(files[current]):
            if spec.startswith("."):
                stack.append(_resolve_spec(current, spec))
    return seen
