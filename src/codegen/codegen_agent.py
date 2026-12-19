"""
ISSUE-033 (GitHub #34): CodeGenAgent core — prompt assembly with UIR + parent code + RAG examples.

No ADK import here (same split as componentization.py / adk_agents.py): this module is plain Python
so it can be unit-tested without a model server.

    messages = build_codegen_prompt(subtree, parent_code=..., rag_examples=..., component=...)
    jsx      = generate_jsx(subtree, ..., chat=openai_chat(base_url, model))

Pipeline path: ``generate_jsx_async(subtree, chat=...)`` takes any ``async (messages) -> str``, so
ISSUE-032's profile-routed router plugs in as ``chat_for(router, role)`` from
``src.codegen.llm_client`` (it unwraps the LLMResponse to plain text — passing ``router.complete``
itself would hand an object to `clean_model_output`), and ISSUE-034's fan-out can await it. ``openai_chat`` stays as a standalone sync adapter for one-off
scripts and the live-model test.

The prompt has the five sections from the spec, in order:
    (1) role + task            -> system message
    (2) UIR subtree as JSON    -> user message
    (3) parent code context    -> user message (omitted when None)
    (4) RAG few-shot examples  -> user message (omitted when empty)
    (5) output instructions    -> user message, last, so it is the freshest thing the model reads

The coder model must answer with plain text (no `tools` in the request): Qwen2.5-Coder's tool-call
output does not match vLLM's `hermes` parser (unified spec, section on CodeGenAgent).
"""

import json
import os
import re
import urllib.request
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, Optional, Union

from src.codegen.import_gate import allowed_packages
from src.codegen.rag.retrieval import format_few_shot

ChatFn = Callable[[List[Dict[str, str]]], str]
# Async seam used by the ADK fan-out (ISSUE-034): `await chat(messages) -> str`.
ChatAsyncFn = Callable[[List[Dict[str, str]]], Awaitable[str]]

# Fields that help the model write JSX. Everything else (bounds, parent_id, repeated_pattern, ...)
# is dropped: it costs tokens, which matters on the 3B laptop profile, and the model cannot use it.
# This allowlist mirrors docs/schemas/ui_tree.schema.json (UIRNodeBase.properties).
_KEEP_FIELDS = ("id", "type", "text", "child_text_nodes", "style_hints",
                "direction", "gap", "align", "justify", "component", "items")

# Fields kept on a child when a deep subtree is degraded: enough to render a list expression.
_SHALLOW_FIELDS = ("id", "type", "text", "component", "items")

# Context budget. Dropping fields shrinks a typical subtree ~10x, but Design2Code pages have deep
# trees, and the fan-out step (ISSUE-034) re-sends parent code with every child.
MAX_SUBTREE_CHARS = 6000
MAX_PARENT_CODE_CHARS = 2500
MAX_RAG_EXAMPLES = 3
MAX_RAG_EXAMPLE_CHARS = 2500
MAX_TOTAL_RAG_CHARS = 3000
MAX_PROMPT_CHARS = 9000


def max_prompt_chars(env: Optional[Mapping[str, str]] = None) -> int:
    """Total character budget for one CodeGen prompt (override via MIRROR_UI_MAX_PROMPT_CHARS)."""
    source = os.environ if env is None else env
    raw = (source.get("MIRROR_UI_MAX_PROMPT_CHARS") or "").strip()
    if not raw:
        return MAX_PROMPT_CHARS
    value = int(raw)
    if value <= 0:
        raise ValueError(f"MIRROR_UI_MAX_PROMPT_CHARS must be positive, got {raw!r}")
    return value

# Semantic UIR labels -> Tailwind. Given to the model as a table so every call maps labels the same way.
TAILWIND_MAP = {
    "direction": {"row": "flex flex-row", "column": "flex flex-col", "grid": "grid", "none": "(no layout class)"},
    "gap": {"none": "gap-0", "small": "gap-2", "medium": "gap-4", "large": "gap-8"},
    "align": {"start": "items-start", "center": "items-center", "end": "items-end", "stretch": "items-stretch"},
    "justify": {"start": "justify-start", "center": "justify-center", "end": "justify-end",
                "between": "justify-between"},
    "rounded": {"none": "rounded-none", "sm": "rounded-sm", "md": "rounded-md", "lg": "rounded-lg",
                "full": "rounded-full"},
    "shadow": {"none": "shadow-none", "sm": "shadow-sm", "md": "shadow-md", "lg": "shadow-lg"},
}

SYSTEM_PROMPT = (
    "You are an expert React + Tailwind CSS developer. You convert a UI description (a JSON tree "
    "called UIR) into one React functional component.\n"
    "Rules:\n"
    "- Use Tailwind utility classes only: no inline styles, no CSS files, no CSS modules.\n"
    "- Use semantic HTML (button, nav, header, form, input, img, h1-h6, p, ul/li) where it fits.\n"
    f"- Import only from these installed packages: {', '.join(allowed_packages())}. Any other package "
    "(Chakra, MUI, Bootstrap, shadcn, react-router...) is NOT installed and breaks the page: build "
    "those pieces from plain HTML + Tailwind. Icons: `lucide-react`; conditional classes: `clsx`.\n"
    "- Copy every `text` value exactly, character for character. Never fix, translate or reword it.\n"
    "- Hex colors in style_hints become arbitrary values, e.g. background \"#2563eb\" -> bg-[#2563eb].\n"
    "- A node of type `component_list` renders its `component` once per entry in `items`, using "
    "items.map(...) with each item's `props`.\n"
    "- Tag every element that comes from a UIR node with that node's `id`, copied exactly: "
    '<button data-uir-id="btn_signup" className="...">. Never invent an id, never change one, and '
    "never put one on an element that has no UIR node (a divider or wrapper you add yourself).\n"
    "- An element rendered once per `items` entry belongs to that entry's node, not to the list "
    "node: the component takes the id as a prop named `uirId` and puts it on its root element — "
    '`function ProductCard({ uirId, title })` with `<div data-uir-id={uirId}>` — and the list '
    "passes it with `uirId={item.node_id}`.\n"
    "Label -> Tailwind mapping:\n"
    + "\n".join(f"- {field}: " + ", ".join(f"{k} -> {v}" for k, v in m.items()) for field, m in TAILWIND_MAP.items())
)

OUTPUT_INSTRUCTIONS = (
    "Return ONLY the JSX source of one component file: imports (only from the installed packages "
    "above, or relative paths to files that exist), the function, "
    "and `export default`. No markdown code fences, no explanation before or after the code."
)

# Page-shell types go to the heavy model in --profile benchmark (ISSUE-032 routing roles).
SHELL_TYPES = ("container", "section", "header", "footer", "navbar", "sidebar")

# Any language tag: Qwen emits ```javascript and ```html as often as ```jsx. Only the
# opening line is consumed, so `\r\n` files and empty fence info strings both work.
_FENCE = re.compile(r"```[\w+-]*[ \t]*\r?\n(.*?)```", re.S)
_CODE_START = re.compile(r"^(?:import|export|const|let|function|/\*\*|//)", re.M)
_EMPTY = (None, "", [], {})


# --- UIR slimming ------------------------------------------------------------

def slim_uir(node: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of a UIR (sub)tree with only the fields the model needs and no null / empty values."""
    out: Dict[str, Any] = {}
    for key in _KEEP_FIELDS:
        value = node.get(key)
        if key == "style_hints" and isinstance(value, dict):
            value = {k: v for k, v in value.items() if v not in (None, "", "none")}
        if value in _EMPTY:
            continue
        out[key] = value
    kids = [slim_uir(c) for c in node.get("children") or []]
    if kids:
        out["children"] = kids
    return out


def _uir_json(subtree: Dict[str, Any], max_chars: int = MAX_SUBTREE_CHARS) -> str:
    """`slim_uir` serialized, degraded if it still blows the context budget.

    Degradation drops whole children from the end (never slices the string, which would hand the
    model invalid JSON) and keeps `component`/`items` on the surviving shallow children, because
    without them the model cannot write the `items.map(...)` expression for a component list.
    """
    text = json.dumps(slim_uir(subtree), indent=2, ensure_ascii=False)
    if len(text) <= max_chars:
        return text

    shallow = {k: v for k, v in slim_uir(subtree).items() if k != "children"}
    kids = [{k: v for k, v in slim_uir(child).items() if k in _SHALLOW_FIELDS}
            for child in (subtree.get("children") or [])]

    had_grandchildren = any(child.get("children") for child in (subtree.get("children") or []))
    dropped = 0
    while kids:
        candidate = dict(shallow, children=kids)
        if dropped:
            candidate["_note"] = f"{dropped} more children omitted to fit the context window"
        elif had_grandchildren:
            candidate["_note"] = ("children are shown without their grandchildren to fit the "
                                  "context window")
        text = json.dumps(candidate, indent=2, ensure_ascii=False)
        if len(text) <= max_chars:
            return text
        kids.pop()
        dropped += 1

    note = (f"all {dropped} children omitted to fit the context window" if dropped
            else "no children to render")
    return json.dumps(dict(shallow, _note=note), indent=2, ensure_ascii=False)


def _truncate_parent_code(parent_code: str, max_chars: int = MAX_PARENT_CODE_CHARS) -> str:
    """Truncate parent JSX at a line boundary (with char-slice fallback for long single lines)."""
    text = parent_code.strip()
    if len(text) <= max_chars:
        return text
    marker = "// ... parent code truncated"
    if max_chars <= len(marker) + 1:
        return text[:max(0, max_chars)]
    budget = max_chars - len(marker) - 1
    kept: List[str] = []
    used = 0
    for line in text.splitlines():
        extra = len(line) + (1 if kept else 0)
        if used + extra > budget:
            break
        kept.append(line)
        used += extra
    if not kept:
        return text[:budget] + "\n" + marker
    return "\n".join(kept) + "\n" + marker


# --- prompt assembly ---------------------------------------------------------

def _example_text(example: Union[str, Dict[str, Any]]) -> str:
    """RAG hits come as dicts from RAGRetrievalTool (with a ready `few_shot` string); strings pass through."""
    if isinstance(example, str):
        return example
    if example.get("few_shot"):
        return str(example["few_shot"])
    return format_few_shot(example)


def role_for(node: Dict[str, Any], *, is_root: bool = False) -> str:
    """Route the page shell to `codegen_shell` and leaves to `codegen_leaf` (ISSUE-032)."""
    if is_root or node.get("type") in SHELL_TYPES:
        return "codegen_shell"
    return "codegen_leaf"


def build_codegen_prompt(subtree: Dict[str, Any], parent_code: Optional[str] = None,
                         rag_examples: Iterable[Union[str, Dict[str, Any]]] = (),
                         component: Optional[Dict[str, Any]] = None,
                         children: Optional[Iterable[Dict[str, Any]]] = None,
                         name: Optional[str] = None) -> List[Dict[str, str]]:
    """Chat messages for one CodeGenAgent call.

    subtree:      the UIR node to implement (a page shell, a section, or a component template).
    parent_code:  JSX already generated for the parent, so the child fits inside it (None for the root).
    rag_examples: RAGRetrievalTool hits (dicts) or ready few-shot strings.
    component:    an entry of componentize(...)['components'] when generating a reusable component;
                  its name and props become part of the task.
    children:     the node's children, each with a `component_name` when they are generated
                  separately (ISSUE-034 fan-out). The shell is told to render them as elements and
                  not to implement them, which is what makes the fan-in assembly link the files.
    name:         the component name this reply must use (ISSUE-034 passes the planned name).
                  Small models otherwise invent `TopNav`/`SiteHeader`, and the file then exports a
                  name its own contents do not declare.
    """
    if component:
        props = ", ".join(p["name"] if isinstance(p, dict) else str(p) for p in component.get("props", []))
        task = (f"Write the reusable component `{component['name']}`"
                + (f" with props {{{props}}}" if props else "") + ". Use the props instead of hard-coded values.")
    else:
        named = f"`{name}` " if name else ""
        task = (f"Write the component {named}for the UIR node `{subtree.get('id', 'root')}` "
                f"(type: {subtree.get('type')}).")
        if name:
            task += (f" Name the function `{name}` and end the file with `export default {name};`.")

    task_section = f"## Task\n{task}"
    output_section = "## Output format\n" + OUTPUT_INSTRUCTIONS

    kids = [c for c in (children or []) if c.get("component_name")]
    children_section: Optional[str] = None
    if kids:
        lines = [f"- `{c['component_name']}` for node `{c.get('id')}`"
                 + (f" (type: {c['type']})" if c.get("type") else "")
                 + (f", text: {str(c['text'])!r}" if c.get("text") else "")
                 for c in kids]
        children_section = (
            "## Children (generated separately)\n"
            "Each child below is written by its own call. Render every one of them as "
            "`<ComponentName />` inside your JSX, in this order. Do not re-implement a child, do "
            "not inline its markup, and do not import it — the imports are added afterwards.\n"
            + "\n".join(lines)
        )

    raw_examples = [str(_example_text(e))[:MAX_RAG_EXAMPLE_CHARS]
                    for e in list(rag_examples)[:MAX_RAG_EXAMPLES]]
    examples: List[str] = []
    rag_total = 0
    for ex in raw_examples:
        if not ex.strip():
            continue
        if rag_total + len(ex) > MAX_TOTAL_RAG_CHARS:
            break
        examples.append(ex)
        rag_total += len(ex)

    parent_text = _truncate_parent_code(parent_code) if parent_code else ""

    def _parent_section(code: str) -> str:
        return ("## Parent component (already generated; your component is rendered inside it)\n"
                "```jsx\n" + code + "\n```")

    def _rag_section(exs: List[str]) -> str:
        return "## Reference examples\n" + "\n\n".join(exs)

    uir_wrapper_len = len("## UIR\n```json\n\n```")

    def _fixed_chars(p_text: str, exs: List[str]) -> int:
        parts = [SYSTEM_PROMPT, task_section, output_section]
        if children_section:
            parts.append(children_section)
        if p_text:
            parts.append(_parent_section(p_text))
        if exs:
            parts.append(_rag_section(exs))
        return sum(len(p) for p in parts) + uir_wrapper_len + 2 * len(parts)

    prompt_budget = max_prompt_chars()
    if prompt_budget - _fixed_chars(parent_text, examples) < 500 and examples:
        examples = []
    if prompt_budget - _fixed_chars(parent_text, examples) < 500 and parent_text:
        base_without_parent = _fixed_chars("", examples)
        parent_budget = prompt_budget - base_without_parent - 500 - len(_parent_section("")) - 2
        parent_text = (_truncate_parent_code(parent_code, max_chars=parent_budget)
                       if parent_code and parent_budget > 0 else "")

    fixed_chars = _fixed_chars(parent_text, examples)
    remaining_uir = max(500, min(MAX_SUBTREE_CHARS, prompt_budget - fixed_chars))

    sections = [task_section,
                "## UIR\n```json\n" + _uir_json(subtree, max_chars=remaining_uir) + "\n```"]
    if parent_text:
        sections.append(_parent_section(parent_text))
    if children_section:
        sections.append(children_section)
    if examples:
        sections.append(_rag_section(examples))
    sections.append(output_section)

    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(sections)}]


def prompt_text(messages: List[Dict[str, str]]) -> str:
    """The whole prompt as one string (for tests and debug logs)."""
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)


# --- output cleaning ---------------------------------------------------------

def clean_model_output(text: str) -> str:
    """Turn the raw model reply into plain JSX source.

    Handles the three shapes small models actually produce:
    1. already-clean code (returned unchanged, minus surrounding whitespace);
    2. code wrapped in a ```jsx / ``` fence (fence removed, first block wins);
    3. prose before and/or after the code, fenced or not (prose removed).

    Raises ValueError on an empty reply, which the caller treats as a generation failure rather
    than handing `undefined` to the Babel gate.
    """
    if text is None:
        raise ValueError("model returned no text")
    raw = str(text).strip()
    if not raw:
        raise ValueError("model returned empty text")

    fence = _FENCE.search(raw)
    if fence:
        return fence.group(1).strip()

    start = _CODE_START.search(raw)
    if start is None:
        return raw  # no recognisable code boundary: hand it over as-is; the syntax gate will judge.
    return raw[start.start():].strip()


# --- transports --------------------------------------------------------------

def openai_chat(base_url: str, model: str, temperature: float = 0.2, max_tokens: int = 2048,
                timeout: float = 120.0) -> ChatFn:
    """chat(messages) -> reply text, for any OpenAI-compatible server (vLLM, Ollama's /v1).
    No `tools` field is sent, so the model answers in plain text.

    Standalone adapter: it hard-codes one endpoint, so it bypasses profile routing. In the pipeline
    use ``generate_jsx_async`` with the profile router instead.
    """
    url = base_url.rstrip("/") + "/chat/completions"

    def chat(messages: List[Dict[str, str]]) -> str:
        body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"] or ""

    return chat


async def generate_jsx_async(subtree: Dict[str, Any], chat: "ChatAsyncFn",
                             parent_code: Optional[str] = None,
                             rag_examples: Iterable[Union[str, Dict[str, Any]]] = (),
                             component: Optional[Dict[str, Any]] = None,
                             children: Optional[Iterable[Dict[str, Any]]] = None,
                             name: Optional[str] = None) -> str:
    """Async twin of `generate_jsx` for the ADK fan-out path (ISSUE-034).

    `chat` is any ``async (messages) -> str`` — in the pipeline that is
    ``chat_for(router, role)`` from ``src.codegen.llm_client``, which unwraps the LLMResponse to
    text. Passing ``router.complete`` itself would hand an object to `clean_model_output` and
    produce garbage JSX. Kept async on purpose: a sync bridge would call `asyncio.run` per node and
    break a router holding one open HTTP client.
    """
    messages = build_codegen_prompt(subtree, parent_code, rag_examples, component, children, name)
    return clean_model_output(await chat(messages))


# --- entry point -------------------------------------------------------------

def generate_jsx(subtree: Dict[str, Any], chat: ChatFn, parent_code: Optional[str] = None,
                 rag_examples: Iterable[Union[str, Dict[str, Any]]] = (),
                 component: Optional[Dict[str, Any]] = None,
                 children: Optional[Iterable[Dict[str, Any]]] = None,
                 name: Optional[str] = None) -> str:
    """One CodeGenAgent call: build the prompt, ask the model, return clean JSX."""
    messages = build_codegen_prompt(subtree, parent_code, rag_examples, component, children, name)
    return clean_model_output(chat(messages))
