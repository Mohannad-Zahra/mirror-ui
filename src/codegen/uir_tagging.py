"""
ISSUE-054 (new): tie generated elements back to the UIR node they came from.

The correction loop needs to answer one question: *which node is off, and by how much?* Comparing
two images cannot answer it — an image diff says "these pixels changed", not "the header is 40px too
tall". So every element generated from a UIR node carries that node's id:

    UIR node {id: "btn_signup", ...}
        │  slim_uir() keeps "id", so the model sees it
        ▼
    <button data-uir-id="btn_signup" className="...">Sign Up</button>
        │  Playwright reads getBoundingClientRect() for every [data-uir-id]
        ▼
    "btn_signup is 12px too wide and 40px too tall"

That is exact node -> box mapping with no image matching at all.

Three pieces, and this module is the third one:

1. the prompt rule (`codegen_agent.SYSTEM_PROMPT`) — the model tags what it writes;
2. repeated components — a card written once but rendered six times is six different UIR nodes, so
   the component takes the instance id as `uirId` and puts it on its root element;
3. **do not trust the model** — this module. It measures how many UIR ids actually appear in the
   generated files, and puts the tag on a file's root element itself when it can do so safely.

Coverage is reported, not assumed: the model will miss ids, and the number that matters later is
"how many nodes can the correction loop actually point at".
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

TAG = "data-uir-id"

# `data-uir-id="btn_signup"` — the literal form a model writes from the prompt.
_TAGGED_LITERAL = re.compile(r"""data-uir-id\s*=\s*["']([^"']+)["']""")
# `data-uir-id={uirId}` — a component template applying an instance id it was given.
DYNAMIC_TAG = re.compile(r"""data-uir-id\s*=\s*\{""")

# The first element in a file's JSX: `<div`, `<section` — but not `</div>` and not a fragment.
_ROOT_ELEMENT = re.compile(r"<(?![/!>])([A-Za-z][\w.]*)")

_DEFAULT_EXPORT = re.compile(r"\bexport\s+default\b")
_RETURN = re.compile(r"\breturn\b")
_ARROW = re.compile(r"=>")
_WHITESPACE = " \t\r\n"

# `{ node_id: "card_1" }` in a file that renders with the `uirId` prop: the instance is tagged, it
# is just not a string attribute. Reading only literal tags reported a fully tagged page as 33%.
_INSTANCE_ID = re.compile(r"""(?:node_id|uirId)\s*[:=]\s*["']([^"']+)["']""")


@dataclass
class TagReport:
    """What the tagging pass did, and what it could not do."""

    applied: Dict[str, str] = field(default_factory=dict)      # path -> uid that was added
    skipped: Dict[str, str] = field(default_factory=dict)      # path -> why it was left alone
    coverage: Optional["TagCoverage"] = None                   # measured on the final files

    def summary(self) -> str:
        if not self.coverage:
            return "no coverage measured"
        return (f"{len(self.coverage.tagged)}/{self.coverage.total} UIR nodes tagged "
                f"({self.coverage.percent:.0f}%), {len(self.applied)} added here, "
                f"{len(self.skipped)} left alone")


@dataclass(frozen=True)
class TagCoverage:
    total: int
    tagged: Tuple[str, ...]
    missing: Tuple[str, ...]

    @property
    def percent(self) -> float:
        return 100.0 * len(self.tagged) / self.total if self.total else 100.0


def uir_ids(root: Dict) -> List[str]:
    """Every real UIR node id under `root`, in document order.

    Synthetic `component_list` nodes are skipped: componentization (ISSUE-029) invents them
    (`"cart.ProductCard"`) and they do not exist in the UIR. Their `items[].node_id` are the real
    nodes — those are what a rendered instance must be tagged with.
    """
    out: List[str] = []
    seen: set = set()

    def add(value) -> None:
        if isinstance(value, str) and value and value not in seen:
            seen.add(value)
            out.append(value)

    def walk(node: Dict) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") != "component_list":
            add(node.get("id"))
        for item in node.get("items") or []:
            if isinstance(item, dict):
                add(item.get("node_id"))
        for child in node.get("children") or []:
            walk(child)

    walk(root)
    return out


def tagged_ids(files: Dict[str, str]) -> set:
    """Ids the generated source actually ties to an element.

    Two forms count, because the pipeline writes both:

      * `data-uir-id="card_1"` — a literal tag on a plain element;
      * a file that renders with the `uirId` prop (`data-uir-id={uirId}`) *and* carries the
        instance id as data (`{ node_id: "card_1" }`). The tag is real; it is only not a string
        attribute. Counting literals alone reported a fully tagged page as one third tagged.

    An id found this way is only credited when it names a node of the tree being measured —
    `tag_coverage()` intersects with `uir_ids(root)` afterwards.

    This is an **upper bound**, not a measurement: an id written as data in a file the page never
    renders still counts. The real number is a DOM question — ISSUE-041 asks the page itself
    (`document.querySelectorAll("[data-uir-id]")`), and that is the figure to report.
    """
    found: set = set()
    sources = list(files.values())
    for source in sources:
        found.update(_TAGGED_LITERAL.findall(source or ""))
    if any(DYNAMIC_TAG.search(source or "") for source in sources):
        # The instance data and the component that renders it are usually two different files:
        # the list is written from `items` and the ids arrive as `node_id`. Looking only inside the
        # dynamic file itself reported a fully tagged page as one third tagged.
        for source in sources:
            found.update(_INSTANCE_ID.findall(source or ""))
    return found


def tag_coverage(root: Dict, files: Dict[str, str]) -> TagCoverage:
    """How many UIR nodes the correction loop can actually point at."""
    ids = uir_ids(root)
    found = tagged_ids(files)
    tagged = tuple(i for i in ids if i in found)
    missing = tuple(i for i in ids if i not in found)
    return TagCoverage(total=len(ids), tagged=tagged, missing=missing)


def _mask_comments(source: str) -> str:
    """`source` with comment bodies blanked out, same length and same offsets.

    A comment can contain `<div>`, and inserting an attribute there produces a file that fails the
    syntax gate — a whole iteration lost to a comment. Masking keeps the scan honest while every
    insertion still happens on the original text.
    """
    out = list(source)
    index, size = 0, len(source)
    while index < size:
        two = source[index:index + 2]
        if two == "/*":
            end = source.find("*/", index + 2)
            end = size if end == -1 else end + 2
            for i in range(index, end):
                if out[i] != "\n":
                    out[i] = " "
            index = end
        elif two == "//" and (index == 0 or source[index - 1] != ":"):
            end = source.find("\n", index)
            end = size if end == -1 else end
            for i in range(index, end):
                out[i] = " "
            index = end
        elif source[index] in ('"', "'", "`"):
            quote = source[index]
            end = index + 1
            while end < size and source[end] != quote:
                end += 2 if source[end] == "\\" else 1
            for i in range(index + 1, min(end, size)):
                if out[i] != "\n":
                    out[i] = " "
            index = end + 1
        else:
            index += 1
    return "".join(out)


def _element_start(text: str, position: int) -> int:
    """Index of the `<` opening the expression at `position` (skipping whitespace and one `(`)."""
    index, size = position, len(text)
    while index < size and text[index] in _WHITESPACE:
        index += 1
    if index < size and text[index] == "(":
        index += 1
        while index < size and text[index] in _WHITESPACE:
            index += 1
    return index if index < size and text[index] == "<" else -1


def _root_element_start(masked: str) -> int:
    """Where this file's own root element starts, or -1.

    Two wrong answers this avoids, both of which produce a *worse* file than no tag at all:

      * "the first `<` in the file" — `for (let i = 0; i<items.length; i++)` contains a `<`
        followed by a letter, exactly like the start of a tag. An attribute inserted there is a
        syntax error, and the file that was working is now broken;
      * "the first element in the file" — a helper component written above the default export
        (`function Icon() { return <svg … /> }`) would take the id, and ISSUE-041 would then measure
        an icon as if it were the header.

    So: only after `export default`, and only a `return` or an arrow body — never a bare scan.
    """
    export = _DEFAULT_EXPORT.search(masked)
    if not export:
        return -1

    returns = list(_RETURN.finditer(masked, export.end()))
    for match in returns:
        start = _element_start(masked, match.end())
        if start != -1:
            return start
    if returns:
        # The component has a `return`, and that `return` is not an element — `return links.map(l
        # => <a …/>)` is the common case. Falling through to the arrow search here would tag the
        # *first item* with the parent's id, so every link would claim to be the whole nav. Same
        # rule as everywhere else in this module: refuse rather than map the wrong element.
        return -1

    # No `return` at all: an arrow default export (`export default () => <div/>`) is the root.
    for match in _ARROW.finditer(masked, export.end()):
        start = _element_start(masked, match.end())
        if start != -1:
            return start
    return -1


def add_root_tag(jsx: str, uid: str) -> Optional[str]:
    """Put `data-uir-id` on the file's root element. `None` when that cannot be done safely.

    Deliberately narrow: it refuses rather than guesses. A corrupted component fails the syntax gate
    and costs a whole iteration, while a missing tag only costs the precision of one correction.
    """
    if not jsx or not uid:
        return None

    masked = _mask_comments(jsx)
    if _TAGGED_LITERAL.search(masked) or DYNAMIC_TAG.search(masked):
        return None                                   # the model tagged something already

    start = _root_element_start(masked)
    if start == -1:
        return None                                   # no `export default … return <element>`
    match = _ROOT_ELEMENT.match(masked, start)
    if not match:
        # `return <>…</>`: a fragment has no element to carry the attribute, and tagging its first
        # child would claim that child *is* this node — a wrong mapping, worse than a missing one.
        return None
    name = match.group(1)
    if not name[:1].islower():
        # `<Section>` is a generated component: an attribute here lands in `props`, not in the DOM.
        return None
    position = match.end()
    return f'{jsx[:position]} {TAG}="{uid}"{jsx[position:]}'


def tag_root_elements(files: Dict[str, str],
                      path_to_uid: Dict[str, str]) -> Tuple[Dict[str, str], TagReport]:
    """Add the root tag wherever the model left it off. Returns new files and what happened.

    `path_to_uid` comes from the fan-out: it knows which UIR node produced each file
    (`component_names` + `path_for`), which is exactly what the model does not reliably do.
    """
    report = TagReport()
    out = dict(files)
    for path in sorted(files):
        uid = path_to_uid.get(path)
        if not uid:
            report.skipped[path] = "no UIR node recorded for this file"
            continue
        source = files[path] or ""
        if _TAGGED_LITERAL.search(source) or DYNAMIC_TAG.search(source):
            report.skipped[path] = "already tagged by the model"
            continue
        updated = add_root_tag(source, uid)
        if updated is None:
            report.skipped[path] = "root element is not a plain DOM element"
            continue
        out[path] = updated
        report.applied[path] = uid
    return out, report


def log_missing_ids(coverage: TagCoverage, limit: int = 20) -> None:
    """One line the pipeline can put in its warnings — silence is how a metric quietly dies."""
    if not coverage.missing:
        log.info("data-uir-id: all %d UIR nodes are tagged", coverage.total)
        return
    shown = ", ".join(coverage.missing[:limit])
    more = "" if len(coverage.missing) <= limit else f" (+{len(coverage.missing) - limit} more)"
    log.warning("data-uir-id: %d of %d UIR nodes are not tagged: %s%s",
                len(coverage.missing), coverage.total, shown, more)
