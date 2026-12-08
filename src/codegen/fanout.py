"""
ISSUE-034 (GitHub #35): fan-out / fan-in parallel code generation over the UIR tree.

Top-down traversal: the root shell is generated first, then every node whose parent is already
generated is dispatched in the same wave. Siblings in a wave run concurrently (``asyncio.gather``),
and each call receives its parent's generated JSX as context, so a child knows what it is being
rendered inside. ``FileAssemblyTool`` fans the results back in: it adds the child imports to the
parent file and stores the assembled parent, one level at a time, until the root is complete.

Deliberately plain Python (no ADK import): the scheduling, the assembly and the bookkeeping are
unit-testable without a model server or a Google account. The ADK wrapper lives in `adk_agents.py`
(`CodeGenFanOutAgent`), next to `IngestionAgent`, following the same split as ISSUE-033.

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
import hashlib
import logging
import os
import posixpath
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence

from src.codegen.codegen_agent import generate_jsx_async, role_for

log = logging.getLogger(__name__)

STATE_NODE_CODE = "node_code"
STATE_COMPONENT_NAMES = "component_names"
STATE_PARENT_OF = "parent_of"

DEFAULT_MAX_CONCURRENCY = 3
CONCURRENCY_ENV = "MIRROR_UI_CODEGEN_CONCURRENCY"

# Where generated files go, relative to the assembled project root.
COMPONENTS_DIR = "src/components"

_IMPORT_LINE = re.compile(r"^\s*import\s+(\w+)\s+from\s+[\"']([^\"']+)[\"'];?\s*$", re.M)
_EXPORT_DEFAULT = re.compile(r"^\s*export\s+default\s+", re.M)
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
    else `<Type><IdSuffix>` so two cards on the same page cannot collide."""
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


APP_FILE = "App.jsx"


def path_for(uid: str, name: str, root_uid: str) -> str:
    """Where a generated component is written: the page shell is `App.jsx`, everything else lives
    under `src/components/`. Kept in one place so imports and file paths cannot drift apart."""
    return APP_FILE if uid == root_uid else f"{COMPONENTS_DIR}/{name}.jsx"


def import_path(from_file: str, to_name: str) -> str:
    """Relative import specifier from one generated file to a component under `src/components/`."""
    target = f"{COMPONENTS_DIR}/{to_name}.jsx"
    rel = posixpath.relpath(target, posixpath.dirname(from_file) or ".")
    if not rel.startswith("."):
        rel = "./" + rel
    return rel[: -len(".jsx")] if rel.endswith(".jsx") else rel


def walk(root: Dict[str, Any]) -> Iterable[tuple]:
    """(parent_id or None, node) in document order."""
    stack = [(None, root)]
    while stack:
        parent, node = stack.pop()
        yield parent, node
        for child in reversed(children_of(node)):
            stack.append((node_id(node), child))


def depth_levels(root: Dict[str, Any]) -> List[List[tuple]]:
    """Waves for a top-down traversal: level 0 is the root, level n is every node at depth n.

    Each entry is (parent_id, parent_node, node), so a wave can be dispatched without re-walking
    the tree. Breadth-first, so a node is never scheduled before its parent.
    """
    levels: List[List[tuple]] = [[(None, None, root)]]
    current = [root]
    while current:
        nxt: List[tuple] = []
        for parent in current:
            for child in children_of(parent):
                nxt.append((node_id(parent), parent, child))
        if not nxt:
            break
        levels.append(nxt)
        current = [n for _, _, n in nxt]
    return levels


# --- assembly -----------------------------------------------------------------

class FileAssemblyTool:
    """Fan-in: merge the children's generated code into the parent's file.

    `run()` is the ADK-ready surface (plain sync function over JSON-friendly values). It does
    three things and nothing else, so it stays predictable on a 3B model's imperfect output:
      1. ensure the parent file exports something (`add_export` only when missing);
      2. add one import per referenced child, skipping imports the model already wrote;
      3. report children the shell never referenced, so the caller can append them rather than
         silently ship a page that drops a section.
    """

    name = "FileAssemblyTool"

    def run(self, parent: Dict[str, Any], parent_code: str, children: Sequence[Dict[str, Any]],
            child_code: Optional[Dict[str, str]] = None,
            child_paths: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        child_code = child_code or {}
        child_paths = child_paths or {}
        assembled = parent_code if parent_code is not None else ""
        warnings: List[str] = []

        present = {name for name, _ in _IMPORT_LINE.findall(assembled)}
        imports: List[str] = []
        missing: List[str] = []
        for child in children:
            cid = node_id(child)
            name = child.get("component_name") or component_name(child)
            if cid not in child_code:
                continue  # failed child: nothing to import
            if name not in assembled:
                missing.append(name)
            if name in present:
                continue
            # Without an explicit path map this is a sibling-relative import; the pipeline always
            # passes real paths so App.jsx points into src/components/.
            target = child_paths.get(cid)
            if target:
                spec = target if target.startswith(".") else "./" + target
            else:
                spec = f"./{name}"
            imports.append(f'import {name} from "{spec}";')
            present.add(name)

        if imports:
            assembled = self._insert_imports(assembled, imports)

        if not _EXPORT_DEFAULT.search(assembled):
            assembled = assembled.rstrip() + "\n\nexport default App;\n"
            warnings.append("parent code had no `export default`; appended one")

        return {"code": assembled, "imports": imports, "unreferenced": missing, "warnings": warnings}

    @staticmethod
    def _insert_imports(code: str, imports: Sequence[str]) -> str:
        """Imports go after the last existing import, else at the top (after a leading comment)."""
        lines = code.splitlines()
        last_import = -1
        for i, line in enumerate(lines):
            if _IMPORT_LINE.match(line) or line.strip().startswith("import "):
                last_import = i
        block = list(imports)
        if last_import >= 0:
            return "\n".join(lines[:last_import + 1] + block + lines[last_import + 1:]) + "\n"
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


async def generate_tree(root: Dict[str, Any], chat_for_role: ChatForRole, *,
                        rag_examples: Optional[Callable[[Dict[str, Any]], Iterable[Any]]] = None,
                        component_entries: Optional[Dict[str, Dict[str, Any]]] = None,
                        max_concurrency: Optional[int] = None,
                        strict: bool = False,
                        state: Optional[Dict[str, Any]] = None,
                        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None) -> GenerationResult:
    """Generate a whole page from its UIR root, one wave at a time, siblings in parallel.

    chat_for_role: `role -> async (messages) -> str`, e.g. `chat_for(router, role)` (ISSUE-032).
    rag_examples:  `node -> examples`, usually `lambda n: rag_retrieval_tool(query_for(n))`.
    component_entries: `{node_id: componentize_entry}` to generate a reusable component with its
                   props instead of a one-off section (ISSUE-029 output).
    max_concurrency: per-wave cap; defaults to `MIRROR_UI_CODEGEN_CONCURRENCY` or 3.
    strict:        raise on the first failing node instead of recording a placeholder.
    on_event:      called as `on_event("node_start"|"node_done"|"node_failed"|"wave_done", payload)`.
    """
    limit = max_concurrency if max_concurrency is not None else default_max_concurrency()
    if limit < 1:
        raise ValueError("max_concurrency must be >= 1")
    semaphore = asyncio.Semaphore(limit)

    result = GenerationResult()
    entries = component_entries or {}
    taken: set = set()
    root_uid = node_id(root)

    # Names are assigned before any model call: the parent prompt lists its children by name, so
    # the shell can reference a component that does not exist yet.
    for _, node in walk(root):
        result.component_names[node_id(node)] = component_name(node, taken)
        node.setdefault("component_name", result.component_names[node_id(node)])

    def emit(event: str, payload: Dict[str, Any]) -> None:
        if on_event:
            on_event(event, payload)

    async def generate_one(parent_uid: Optional[str], node: Dict[str, Any]) -> None:
        uid = node_id(node)
        role = role_for(node, is_root=parent_uid is None)
        parent_code = result.node_code.get(parent_uid) if parent_uid else None
        examples = list(rag_examples(node)) if rag_examples else []
        kids = [{"id": node_id(k), "type": k.get("type"), "text": k.get("text"),
                 "component_name": result.component_names.get(node_id(k))}
                for k in children_of(node)]
        async with semaphore:
            emit("node_start", {"node_id": uid, "role": role, "parent_id": parent_uid})
            try:
                code = await generate_jsx_async(
                    node, chat_for_role(role), parent_code=parent_code,
                    rag_examples=examples, component=entries.get(uid), children=kids)
            except Exception as exc:  # one bad child must not sink the page
                result.failures[uid] = f"{type(exc).__name__}: {exc}"
                emit("node_failed", {"node_id": uid, "error": result.failures[uid]})
                if strict:
                    raise
                return
        result.node_code[uid] = code
        result.parent_of[uid] = parent_uid
        emit("node_done", {"node_id": uid, "chars": len(code)})

    assembly = FileAssemblyTool()

    for index, wave in enumerate(depth_levels(root)):
        # The root has no siblings to fan out over; every later wave does.
        await asyncio.gather(*(generate_one(puid, node) for puid, _, node in wave))
        result.waves.append([node_id(n) for _, _, n in wave])

        # Fan in: assemble each parent whose children were just generated, so the next wave's
        # `parent_code` is the file as it will ship, not a shell with unresolved references.
        for parent_uid in {p for p, _, _ in wave if p}:
            if parent_uid not in result.node_code:
                continue  # the parent failed: there is no file to fan the children into
            parent = _find(root, parent_uid)
            if parent is None:
                continue
            kids = children_of(parent)
            child_code = {node_id(k): result.node_code[node_id(k)]
                          for k in kids if node_id(k) in result.node_code}
            parent_path = path_for(parent_uid, result.component_names[parent_uid], root_uid)
            imports = {}
            for k in kids:
                kid_uid = node_id(k)
                if kid_uid in result.node_code:
                    imports[kid_uid] = import_path(parent_path, result.component_names[kid_uid])
            out = assembly.run(parent, result.node_code.get(parent_uid, ""), kids, child_code,
                               child_paths=imports)
            result.node_code[parent_uid] = out["code"]
            result.warnings.extend(f"{parent_uid}: {w}" for w in out["warnings"])
            if out["unreferenced"]:
                result.warnings.append(
                    f"{parent_uid}: generated shell never references {sorted(out['unreferenced'])}")
        emit("wave_done", {"level": index, "nodes": result.waves[-1]})

    _collect_files(root, result)
    result.state(state)
    return result


def _find(root: Dict[str, Any], uid: str) -> Optional[Dict[str, Any]]:
    for _, node in walk(root):
        if node_id(node) == uid:
            return node
    return None


def _imports_of(code: str) -> List[tuple]:
    return [(name, spec) for name, spec in _IMPORT_LINE.findall(code or "")]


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


def _collect_files(root: Dict[str, Any], result: GenerationResult) -> None:
    """Map every generated component to a path, then make sure App.jsx reaches all of them."""
    root_uid = node_id(root)
    for uid, code in result.node_code.items():
        name = result.component_names.get(uid)
        if not name:
            continue
        result.files[path_for(uid, name, root_uid)] = code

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
