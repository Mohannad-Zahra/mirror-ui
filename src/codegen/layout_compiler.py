"""
Deterministic UIR-to-React/Tailwind layout compiler.

Compiles a UIR tree (and optional ``visual_context`` + validated ``patches``) directly
into clean, Babel-valid React JSX with strict anti-stretch geometry projection.

Key invariants:
- Pure geometry projection: ``compute_node_geometry(ui_tree)`` computes pixel and
  percentage boxes, ``content_max_w``, gaps, and padding on the fly from ``bounds`` and
  ``image_dimensions`` without duplicating geometry in ``visual_context``.
- Full-width bands (``w_pct >= 0.92``) emit ``w-full min-h-[{h}px]`` with a centered
  inner wrapper ``max-w-[{content_w}px] mx-auto``.
- Non-full-width boxes (``button``, ``card``, ``image``, side-by-side panels) emit
  explicit proportional/pixel widths and never default to unbounded ``w-full``.
- Every rendered node carries ``data-uir-id="{node.id}"``.
- Safe JSX text escaping for ``<``, ``>``, ``&``, ``{``, and ``}``.
- TRIZ Inversion support via validated per-node ``patches`` (``extra_classes``, ``tag``,
  ``aria_label``, ``icon_name`` validated against ``import_gate._lucide_exports()``),
  while this compiler retains sole ownership of imports, exports, and ``data-uir-id``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from src.codegen.import_gate import TEMPLATE_DIR, _lucide_exports

FULL_WIDTH_THRESHOLD = 0.92
DEFAULT_CANVAS_W = 1440
DEFAULT_CANVAS_H = 900

ALL_UIR_NODE_TYPES = (
    "container",
    "card",
    "button",
    "input",
    "image",
    "icon",
    "navbar",
    "sidebar",
    "modal",
    "tab",
    "checkbox",
    "radio",
    "switch",
    "avatar",
    "divider",
    "badge",
    "link",
    "text_block",
    "section",
    "header",
    "footer",
    "form",
    "list",
    "table",
    "select",
    "textarea",
)

_SAFE_TAGS = frozenset({
    "div", "section", "header", "footer", "nav", "main", "aside", "article",
    "button", "a", "p", "h1", "h2", "h3", "h4", "h5", "h6", "span",
    "ul", "ol", "li", "form", "label", "table", "thead", "tbody", "tr", "th", "td",
    "figure", "dialog", "hr",
})

_VOID_TAGS = frozenset({"input", "img", "hr"})
_SAFE_CLASS_TOKEN = re.compile(r"^[A-Za-z0-9_:\-./\[\]#%()!]+$")
_HEX_COLOR = re.compile(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})$")

_ROUNDED_MAP = {
    "none": "rounded-none",
    "sm": "rounded-sm",
    "md": "rounded-md",
    "lg": "rounded-lg",
    "full": "rounded-full",
}
_SHADOW_MAP = {
    "none": "",
    "sm": "shadow-sm",
    "md": "shadow-md",
    "lg": "shadow-lg",
}
_DIRECTION_MAP = {
    "row": "flex flex-row",
    "column": "flex flex-col",
    "grid": "grid",
    "none": "flex flex-col",
}
_GAP_MAP = {
    "none": "gap-0",
    "small": "gap-2",
    "medium": "gap-4",
    "large": "gap-8",
}
_ALIGN_MAP = {
    "start": "items-start",
    "center": "items-center",
    "end": "items-end",
    "stretch": "items-stretch",
}
_JUSTIFY_MAP = {
    "start": "justify-start",
    "center": "justify-center",
    "end": "justify-end",
    "between": "justify-between",
}
_FONT_WEIGHT_MAP = {
    "normal": "font-normal",
    "medium": "font-medium",
    "semibold": "font-semibold",
    "bold": "font-bold",
}
_TEXT_ALIGN_MAP = {
    "left": "text-left",
    "center": "text-center",
    "right": "text-right",
}


# ---------------------------------------------------------------------------
# Tree & escaping helpers
# ---------------------------------------------------------------------------

def _unwrap_root(ui_tree: Mapping[str, Any]) -> Tuple[Mapping[str, Any], int, int]:
    """Return ``(root_node, canvas_w, canvas_h)`` from either a UIR envelope or a bare root node."""
    dims = ui_tree.get("image_dimensions") or {}
    root = ui_tree.get("root") if isinstance(ui_tree.get("root"), Mapping) else ui_tree
    if not dims and isinstance(root.get("image_dimensions"), Mapping):
        dims = root["image_dimensions"]

    root_bounds = root.get("bounds") or {}
    canvas_w = _num(dims.get("width") or dims.get("w") or root_bounds.get("w") or DEFAULT_CANVAS_W)
    canvas_h = _num(dims.get("height") or dims.get("h") or root_bounds.get("h") or DEFAULT_CANVAS_H)
    return root, max(1, int(round(canvas_w))), max(1, int(round(canvas_h)))


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _escape_jsx_text(text: Any) -> str:
    """Escape characters that are special in JSX text content."""
    s = str(text if text is not None else "")
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("{", "&#123;")
        .replace("}", "&#125;")
    )


def _escape_attr(text: Any) -> str:
    """Escape characters for double-quoted JSX attribute strings."""
    s = str(text if text is not None else "")
    return (
        s.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def _infer_input_type(text: str) -> str:
    """Infer HTML input type from placeholder or label text."""
    low = (text or "").strip().lower()
    if any(k in low for k in ("password", "passcode", "secret")):
        return "password"
    if any(k in low for k in ("email", "e-mail", "@")):
        return "email"
    if any(k in low for k in ("search", "find", "filter", "query")):
        return "search"
    if any(k in low for k in ("phone", "tel", "mobile")):
        return "tel"
    if any(k in low for k in ("url", "website", "https://", "http://")):
        return "url"
    if any(k in low for k in ("number", "amount", "price", "qty", "quantity", "age", "zip", "code")):
        return "number"
    return "text"


def _clean_hex(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    s = value.strip()
    if _HEX_COLOR.match(s):
        return s.lower()
    return None


def _parse_border_color(border: Any) -> Optional[str]:
    if not isinstance(border, str):
        return None
    m = re.search(r"#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})\b", border)
    return m.group(0).lower() if m else None


def _validate_extra_classes(raw: Any) -> List[str]:
    if not isinstance(raw, str):
        return []
    tokens: List[str] = []
    for tok in raw.split():
        if _SAFE_CLASS_TOKEN.match(tok):
            tokens.append(tok)
    return tokens


def _validate_icon_name(raw: Any) -> str:
    """Validate an icon name against installed ``lucide-react`` exports, falling back to ``Circle``."""
    if not isinstance(raw, str) or not raw.strip():
        return "Circle"
    candidate = raw.strip()
    exports = _lucide_exports(str(TEMPLATE_DIR))
    if exports is None:
        return candidate if re.fullmatch(r"[A-Z][A-Za-z0-9]*", candidate) else "Circle"
    if candidate in exports:
        return candidate
    if candidate.endswith("Icon") and candidate[:-4] in exports:
        return candidate[:-4]
    low = candidate.lower()
    for name in exports:
        if name.lower() == low:
            return name
    return "Circle"


def _sanitize_ident(name: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", str(name or "")) if p]
    out = "".join(p[:1].upper() + p[1:] for p in parts) or "Component"
    return ("C" + out) if not out[:1].isalpha() else out


# ---------------------------------------------------------------------------
# Pure geometry projection
# ---------------------------------------------------------------------------

def _children_of(node: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    raw = node.get("children") or []
    return [c for c in raw if isinstance(c, Mapping)]


def _estimate_child_gaps(node: Mapping[str, Any], children: Sequence[Mapping[str, Any]]) -> Tuple[int, int]:
    if len(children) < 2:
        return 0, 0
    direction = str(node.get("direction") or "none").lower()
    xs: List[int] = []
    ys: List[int] = []

    if direction == "row":
        ordered = sorted(children, key=lambda c: _num((c.get("bounds") or {}).get("x")))
        for a, b in zip(ordered, ordered[1:]):
            ab = a.get("bounds") or {}
            bb = b.get("bounds") or {}
            gap = _num(bb.get("x")) - (_num(ab.get("x")) + _num(ab.get("w")))
            if gap >= 0:
                xs.append(int(round(gap)))
    elif direction == "grid":
        ordered_x = sorted(children, key=lambda c: (_num((c.get("bounds") or {}).get("y")),
                                                    _num((c.get("bounds") or {}).get("x"))))
        for a, b in zip(ordered_x, ordered_x[1:]):
            ab = a.get("bounds") or {}
            bb = b.get("bounds") or {}
            if abs(_num(ab.get("y")) - _num(bb.get("y"))) <= max(12.0, 0.5 * min(_num(ab.get("h"), 1), _num(bb.get("h"), 1))):
                gap = _num(bb.get("x")) - (_num(ab.get("x")) + _num(ab.get("w")))
                if gap >= 0:
                    xs.append(int(round(gap)))
            else:
                gap = _num(bb.get("y")) - (_num(ab.get("y")) + _num(ab.get("h")))
                if gap >= 0:
                    ys.append(int(round(gap)))
    else:
        ordered = sorted(children, key=lambda c: _num((c.get("bounds") or {}).get("y")))
        for a, b in zip(ordered, ordered[1:]):
            ab = a.get("bounds") or {}
            bb = b.get("bounds") or {}
            gap = _num(bb.get("y")) - (_num(ab.get("y")) + _num(ab.get("h")))
            if gap >= 0:
                ys.append(int(round(gap)))

    gap_x = int(round(sorted(xs)[len(xs) // 2])) if xs else 0
    gap_y = int(round(sorted(ys)[len(ys) // 2])) if ys else 0
    return max(0, gap_x), max(0, gap_y)


def _estimate_padding(bounds: Mapping[str, Any], children: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    if not children:
        return {"top": 0, "right": 0, "bottom": 0, "left": 0}
    bx = _num(bounds.get("x"))
    by = _num(bounds.get("y"))
    bw = _num(bounds.get("w"))
    bh = _num(bounds.get("h"))

    min_x = min(_num((c.get("bounds") or {}).get("x"), bx) for c in children)
    min_y = min(_num((c.get("bounds") or {}).get("y"), by) for c in children)
    max_x = max(_num((c.get("bounds") or {}).get("x"), bx) + _num((c.get("bounds") or {}).get("w")) for c in children)
    max_y = max(_num((c.get("bounds") or {}).get("y"), by) + _num((c.get("bounds") or {}).get("h")) for c in children)

    return {
        "top": max(0, int(round(min_y - by))),
        "right": max(0, int(round((bx + bw) - max_x))),
        "bottom": max(0, int(round((by + bh) - max_y))),
        "left": max(0, int(round(min_x - bx))),
    }


def compute_node_geometry(ui_tree: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute canvas metrics and per-node geometry purely from ``ui_tree``.

    Returns:
        ``{"canvas": {"w", "h", "content_max_w"}, "nodes": {node_id: {...}}}``
    """
    root, canvas_w, canvas_h = _unwrap_root(ui_tree)
    nodes_geo: Dict[str, Dict[str, Any]] = {}
    non_full_widths: List[int] = []

    stack: List[Mapping[str, Any]] = [root]
    while stack:
        node = stack.pop()
        nid = str(node.get("id") or "root")
        bounds = node.get("bounds") or {}
        x = max(0, int(round(_num(bounds.get("x")))))
        y = max(0, int(round(_num(bounds.get("y")))))
        w = max(0, int(round(_num(bounds.get("w")))))
        h = max(0, int(round(_num(bounds.get("h")))))

        x_pct = round(x / canvas_w, 4) if canvas_w else 0.0
        y_pct = round(y / canvas_h, 4) if canvas_h else 0.0
        w_pct = round(min(1.0, w / canvas_w), 4) if canvas_w else 0.0
        h_pct = round(min(1.0, h / canvas_h), 4) if canvas_h else 0.0
        is_full_width = w_pct >= FULL_WIDTH_THRESHOLD

        if not is_full_width and w > 0:
            non_full_widths.append(w)

        children = _children_of(node)
        gap_x_px, gap_y_px = _estimate_child_gaps(node, children)
        padding_px = _estimate_padding(bounds, children)

        nodes_geo[nid] = {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "x_pct": x_pct,
            "y_pct": y_pct,
            "w_pct": w_pct,
            "h_pct": h_pct,
            "is_full_width": is_full_width,
            "gap_x_px": gap_x_px,
            "gap_y_px": gap_y_px,
            "padding_px": padding_px,
        }

        for child in reversed(children):
            stack.append(child)

    max_non_full = max(non_full_widths) if non_full_widths else 0
    content_max_w = max_non_full if max_non_full >= 0.50 * canvas_w else canvas_w
    return {
        "canvas": {
            "w": canvas_w,
            "h": canvas_h,
            "content_max_w": content_max_w,
        },
        "nodes": nodes_geo,
    }


# ---------------------------------------------------------------------------
# Style & class helpers
# ---------------------------------------------------------------------------

def _node_visual(node_id: str, visual_context: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not visual_context:
        return {}
    nodes = visual_context.get("nodes") or {}
    val = nodes.get(node_id)
    return val if isinstance(val, Mapping) else {}


def _style_classes(node: Mapping[str, Any], vnode: Mapping[str, Any]) -> List[str]:
    classes: List[str] = []
    hints = node.get("style_hints") or {}
    bg = _clean_hex(hints.get("background"))
    if bg:
        classes.append(f"bg-[{bg}]")

    border_color = _parse_border_color(hints.get("border"))
    if border_color:
        classes.append("border")
        classes.append(f"border-[{border_color}]")

    rounded = str(hints.get("rounded") or "").lower()
    if rounded in _ROUNDED_MAP and rounded != "none":
        classes.append(_ROUNDED_MAP[rounded])

    shadow = str(hints.get("shadow") or "").lower()
    if shadow in _SHADOW_MAP and _SHADOW_MAP[shadow]:
        classes.append(_SHADOW_MAP[shadow])

    text_color = _clean_hex(vnode.get("text_color"))
    if text_color:
        classes.append(f"text-[{text_color}]")

    font_size = vnode.get("font_size_px")
    if isinstance(font_size, (int, float)) and font_size >= 8:
        classes.append(f"text-[{int(round(font_size))}px]")

    font_weight = str(vnode.get("font_weight") or "").lower()
    if font_weight in _FONT_WEIGHT_MAP:
        classes.append(_FONT_WEIGHT_MAP[font_weight])

    text_align = str(vnode.get("text_align") or "").lower()
    if text_align in _TEXT_ALIGN_MAP:
        classes.append(_TEXT_ALIGN_MAP[text_align])

    return classes


def _layout_classes(node: Mapping[str, Any], geo: Mapping[str, Any], vnode: Mapping[str, Any],
                    child_count: int) -> List[str]:
    classes: List[str] = []
    direction = str(node.get("direction") or "none").lower()
    align = str(node.get("align") or "").lower()
    justify = str(node.get("justify") or "").lower()

    if child_count == 1 and align in ("center", "end"):
        classes.append("flex flex-col")
        classes.append(_ALIGN_MAP[align])
    elif direction == "grid":
        cols = vnode.get("grid_columns")
        if not isinstance(cols, int) or cols < 2:
            cols = min(4, max(2, child_count))
        classes.append("grid")
        classes.append(f"grid-cols-{cols}")
    else:
        classes.append(_DIRECTION_MAP.get(direction, "flex flex-col"))
        if align in _ALIGN_MAP:
            classes.append(_ALIGN_MAP[align])
        if justify in _JUSTIFY_MAP:
            classes.append(_JUSTIFY_MAP[justify])

    gap_x = int(geo.get("gap_x_px") or 0)
    gap_y = int(geo.get("gap_y_px") or 0)
    if direction == "row" and gap_x > 0:
        if not (justify == "between" and gap_x > 120):
            classes.append(f"gap-[{min(gap_x, 120)}px]")
    elif direction == "grid":
        if gap_x > 0 and gap_y > 0 and gap_x != gap_y:
            classes.append(f"gap-x-[{min(gap_x, 120)}px] gap-y-[{min(gap_y, 120)}px]")
        elif max(gap_x, gap_y) > 0:
            classes.append(f"gap-[{min(max(gap_x, gap_y), 120)}px]")
    elif gap_y > 0:
        classes.append(f"gap-[{min(gap_y, 120)}px]")
    else:
        gap_tok = _GAP_MAP.get(str(node.get("gap") or "").lower(), "")
        if gap_tok and gap_tok != "gap-0":
            classes.append(gap_tok)

    return classes


def _padding_classes(geo: Mapping[str, Any]) -> List[str]:
    pad = geo.get("padding_px") or {}
    t = int(pad.get("top") or 0)
    r = int(pad.get("right") or 0)
    b = int(pad.get("bottom") or 0)
    l = int(pad.get("left") or 0)
    out: List[str] = []
    if t > 0 and t == b:
        out.append(f"py-[{t}px]")
    else:
        if t > 0:
            out.append(f"pt-[{t}px]")
        if b > 0:
            out.append(f"pb-[{b}px]")
    if l > 0 and l == r:
        out.append(f"px-[{l}px]")
    else:
        if l > 0:
            out.append(f"pl-[{l}px]")
        if r > 0:
            out.append(f"pr-[{r}px]")
    return out


def _width_classes(geo: Mapping[str, Any], *, is_full_width_band: bool) -> List[str]:
    w = int(geo.get("w") or 0)
    h = int(geo.get("h") or 0)
    w_pct = float(geo.get("w_pct") or 0.0)
    classes: List[str] = []
    if is_full_width_band:
        classes.append("w-full")
        if h > 0:
            classes.append(f"min-h-[{h}px]")
    else:
        if w > 0:
            classes.append(f"w-[{w}px]")
            classes.append("max-w-full")
        elif w_pct > 0:
            classes.append(f"basis-[{round(w_pct * 100, 2)}%]")
        if h > 0:
            classes.append(f"min-h-[{h}px]")
    return classes


def _dedupe_classes(items: Sequence[str]) -> str:
    seen: Set[str] = set()
    out: List[str] = []
    for raw in items:
        for tok in str(raw).split():
            if tok and tok not in seen:
                seen.add(tok)
                out.append(tok)
    return " ".join(out)


def _strip_gap_classes(classes: Sequence[str]) -> List[str]:
    """Remove uniform ``gap-*`` utility tokens when using exact pairwise margins."""
    out: List[str] = []
    for raw in classes:
        for tok in str(raw).split():
            if not tok.startswith("gap-"):
                out.append(tok)
    return out


def _inject_class_tokens(jsx: str, tokens: Sequence[str]) -> str:
    """Inject extra class tokens into the first ``className="..."`` attribute."""
    if not tokens:
        return jsx
    m = re.search(r'className="([^"]*)"', jsx)
    if not m:
        return jsx
    merged = _dedupe_classes([m.group(1), " ".join(tokens)])
    return jsx[:m.start(1)] + merged + jsx[m.end(1):]


def _child_y_span(node: Mapping[str, Any], nodes_geo: Mapping[str, Mapping[str, Any]]) -> Tuple[float, float]:
    cid = str(node.get("id") or "")
    cgeo = nodes_geo.get(cid)
    if cgeo:
        y = _num(cgeo.get("y"))
        h = _num(cgeo.get("h"))
        return y, y + h
    bounds = node.get("bounds") or {}
    y = _num(bounds.get("y"))
    h = _num(bounds.get("h"))
    return y, y + h


def _pairwise_mt_px(y: float, prev_bottom: Optional[float]) -> int:
    if prev_bottom is None:
        return 0
    return max(0, min(120, int(round(y - prev_bottom))))


def _render_stacked_child_text_nodes(node: Mapping[str, Any], indent: int) -> Optional[str]:
    """Render multi-line ``child_text_nodes`` as stacked ``<p>`` elements sorted by ``bounds.y``."""
    raw_ctns = node.get("child_text_nodes") or []
    valid: List[Tuple[float, float, str]] = []
    for ctn in raw_ctns:
        if not isinstance(ctn, Mapping):
            continue
        txt = str(ctn.get("text") or "").strip()
        if not txt:
            continue
        b = ctn.get("bounds") or {}
        valid.append((_num(b.get("y")), _num(b.get("x")), txt))
    if len(valid) < 2:
        return None
    valid.sort(key=lambda item: (item[0], item[1]))
    pad = " " * indent
    lines = [f'{pad}  <p>{_escape_jsx_text(txt)}</p>' for _, _, txt in valid]
    return f'{pad}<div className="flex flex-col gap-1">\n' + "\n".join(lines) + f'\n{pad}</div>'


def _node_text_content(node: Mapping[str, Any]) -> str:
    text = node.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    ctns = node.get("child_text_nodes") or []
    parts = [str(c.get("text")).strip() for c in ctns if isinstance(c, Mapping) and str(c.get("text") or "").strip()]
    return " ".join(parts)


def _descendants_contain_text(children: Sequence[Mapping[str, Any]], target_text: str) -> bool:
    """Return True if ``target_text`` already appears in any descendant's text or child_text_nodes."""
    needle = " ".join((target_text or "").split()).lower()
    if not needle:
        return True
    stack = list(children)
    while stack:
        cur = stack.pop()
        cur_text = " ".join(_node_text_content(cur).split()).lower()
        if needle in cur_text:
            return True
        stack.extend(_children_of(cur))
    return False


# ---------------------------------------------------------------------------
# Node renderer
# ---------------------------------------------------------------------------

def _render_node(
    node: Mapping[str, Any],
    nodes_geo: Mapping[str, Mapping[str, Any]],
    content_max_w: int,
    visual_context: Optional[Mapping[str, Any]],
    patches: Optional[Mapping[str, Mapping[str, Any]]],
    used_icons: Set[str],
    indent: int = 2,
    canvas_w: int = DEFAULT_CANVAS_W,
) -> str:
    pad = " " * indent
    nid = str(node.get("id") or "node")
    ntype = str(node.get("type") or "container").lower()
    geo = nodes_geo.get(nid) or {
        "x": 0, "y": 0, "w": 0, "h": 0,
        "x_pct": 0.0, "y_pct": 0.0, "w_pct": 0.0, "h_pct": 0.0,
        "is_full_width": False, "gap_x_px": 0, "gap_y_px": 0,
        "padding_px": {"top": 0, "right": 0, "bottom": 0, "left": 0},
    }
    vnode = _node_visual(nid, visual_context)
    patch = (patches or {}).get(nid) or {}
    if not isinstance(patch, Mapping):
        patch = {}

    extra_classes = _validate_extra_classes(patch.get("extra_classes"))
    aria_attr = ""
    if isinstance(patch.get("aria_label"), str) and patch["aria_label"].strip():
        aria_attr = f' aria-label="{_escape_attr(patch["aria_label"].strip())}"'

    patch_tag = str(patch.get("tag") or "").strip().lower()
    safe_patch_tag = patch_tag if patch_tag in _SAFE_TAGS else ""

    children = _children_of(node)
    text_raw = _node_text_content(node)
    text_esc = _escape_jsx_text(text_raw)
    is_band = bool(geo.get("is_full_width")) and ntype in (
        "container", "section", "header", "footer", "navbar", "form", "list", "modal"
    )

    style_cls = _style_classes(node, vnode)
    pad_cls = _padding_classes(geo)
    base_width_cls = _width_classes(geo, is_full_width_band=is_band)
    layout_cls = _layout_classes(node, geo, vnode, len(children)) if children else []

    id_attr = f'data-uir-id="{_escape_attr(nid)}"'

    # --- Leaf / specialized types -----------------------------------------
    if ntype == "divider":
        tag = safe_patch_tag or "hr"
        cls = _dedupe_classes(base_width_cls + ["border-t border-gray-200"] + style_cls + extra_classes)
        return f'{pad}<{tag} {id_attr}{aria_attr} className="{cls}" />'

    if ntype == "input":
        itype = _infer_input_type(text_raw)
        placeholder = f' placeholder="{_escape_attr(text_raw)}"' if text_raw else ""
        cls = _dedupe_classes(base_width_cls + ["px-3 py-2 border rounded-md text-sm"] + style_cls + extra_classes)
        return f'{pad}<input {id_attr}{aria_attr} type="{itype}"{placeholder} className="{cls}" />'

    if ntype == "textarea":
        placeholder = f' placeholder="{_escape_attr(text_raw)}"' if text_raw else ""
        cls = _dedupe_classes(base_width_cls + ["px-3 py-2 border rounded-md text-sm"] + style_cls + extra_classes)
        return f'{pad}<textarea {id_attr}{aria_attr}{placeholder} className="{cls}" />'

    if ntype == "select":
        label = text_esc or "Select option"
        cls = _dedupe_classes(base_width_cls + ["px-3 py-2 border rounded-md text-sm bg-white"] + style_cls + extra_classes)
        return (
            f'{pad}<select {id_attr}{aria_attr} className="{cls}" defaultValue="">\n'
            f'{pad}  <option value="" disabled>{label}</option>\n'
            f'{pad}</select>'
        )

    if ntype == "checkbox":
        cls = _dedupe_classes(["inline-flex items-center gap-2 text-sm"] + base_width_cls + style_cls + extra_classes)
        return (
            f'{pad}<label {id_attr}{aria_attr} className="{cls}">\n'
            f'{pad}  <input type="checkbox" className="h-4 w-4 rounded border-gray-300" />\n'
            f'{pad}  <span>{text_esc}</span>\n'
            f'{pad}</label>'
        )

    if ntype == "radio":
        cls = _dedupe_classes(["inline-flex items-center gap-2 text-sm"] + base_width_cls + style_cls + extra_classes)
        return (
            f'{pad}<label {id_attr}{aria_attr} className="{cls}">\n'
            f'{pad}  <input type="radio" className="h-4 w-4 border-gray-300" />\n'
            f'{pad}  <span>{text_esc}</span>\n'
            f'{pad}</label>'
        )

    if ntype == "switch":
        cls = _dedupe_classes(["inline-flex items-center gap-2 cursor-pointer"] + base_width_cls + style_cls + extra_classes)
        return (
            f'{pad}<button {id_attr}{aria_attr} type="button" role="switch" aria-checked="false" className="{cls}">\n'
            f'{pad}  <span className="inline-block h-5 w-9 rounded-full bg-gray-300 relative">\n'
            f'{pad}    <span className="block h-4 w-4 rounded-full bg-white translate-x-0.5 translate-y-0.5" />\n'
            f'{pad}  </span>\n'
            + (f'{pad}  <span className="text-sm">{text_esc}</span>\n' if text_raw else "")
            + f'{pad}</button>'
        )

    if ntype == "image":
        w = int(geo.get("w") or 0)
        h = int(geo.get("h") or 0)
        hints = node.get("style_hints") or {}
        bg = _clean_hex(hints.get("background")) or "#e5e7eb"
        if w < 120 and h < 48 and text_raw:
            tag = safe_patch_tag or "div"
            cls = _dedupe_classes(
                base_width_cls
                + ["inline-flex items-center justify-center font-medium"]
                + style_cls
                + extra_classes
            )
            return f'{pad}<{tag} {id_attr}{aria_attr} className="{cls}">{text_esc}</{tag}>'
        img_cls = list(base_width_cls)
        if w > 0 and h > 0:
            img_cls.append(f"aspect-[{w}/{h}]")
        img_cls.extend(["overflow-hidden object-cover", f"bg-[{bg}]"])
        img_cls.extend(c for c in style_cls if not c.startswith("bg-["))
        img_cls.extend(extra_classes)
        cls = _dedupe_classes(img_cls)
        alt = _escape_attr(text_raw or nid)
        tag = safe_patch_tag or "div"
        return f'{pad}<{tag} {id_attr}{aria_attr} role="img" aria-label="{alt}" className="{cls}" />'

    if ntype == "avatar":
        w = int(geo.get("w") or 40)
        h = int(geo.get("h") or w)
        hints = node.get("style_hints") or {}
        bg = _clean_hex(hints.get("background")) or "#d1d5db"
        initials = _escape_jsx_text((text_raw[:2] if text_raw else "").upper())
        cls = _dedupe_classes(
            [f"w-[{w}px]", f"h-[{h}px]", "rounded-full inline-flex items-center justify-center shrink-0 overflow-hidden", f"bg-[{bg}]"]
            + [c for c in style_cls if not c.startswith("bg-[")]
            + extra_classes
        )
        return f'{pad}<div {id_attr}{aria_attr} className="{cls}">{initials}</div>'

    if ntype == "icon":
        icon_name = _validate_icon_name(patch.get("icon_name") or node.get("icon_name"))
        used_icons.add(icon_name)
        size = max(12, min(64, int(min(geo.get("w") or 20, geo.get("h") or 20) or 20)))
        cls = _dedupe_classes(["inline-flex items-center justify-center shrink-0"] + style_cls + extra_classes)
        return (
            f'{pad}<span {id_attr}{aria_attr} className="{cls}">\n'
            f'{pad}  <{icon_name} size={{{size}}} aria-hidden="true" />\n'
            f'{pad}</span>'
        )

    if ntype == "button":
        tag = safe_patch_tag or "button"
        btn_type = ' type="button"' if tag == "button" else ""
        cls = _dedupe_classes(
            base_width_cls
            + ["inline-flex items-center justify-center px-4 py-2 font-medium"]
            + style_cls
            + extra_classes
        )
        if children:
            inner = "\n".join(
                _render_node(c, nodes_geo, content_max_w, visual_context, patches, used_icons, indent + 2, canvas_w=canvas_w)
                for c in children
            )
            return f'{pad}<{tag} {id_attr}{aria_attr}{btn_type} className="{cls}">\n{inner}\n{pad}</{tag}>'
        return f'{pad}<{tag} {id_attr}{aria_attr}{btn_type} className="{cls}">{text_esc}</{tag}>'

    if ntype == "link":
        tag = safe_patch_tag or "a"
        href = ' href="#"' if tag == "a" else ""
        cls = _dedupe_classes(["inline-flex items-center hover:underline"] + style_cls + extra_classes)
        if children:
            inner = "\n".join(
                _render_node(c, nodes_geo, content_max_w, visual_context, patches, used_icons, indent + 2, canvas_w=canvas_w)
                for c in children
            )
            return f'{pad}<{tag} {id_attr}{aria_attr}{href} className="{cls}">\n{inner}\n{pad}</{tag}>'
        return f'{pad}<{tag} {id_attr}{aria_attr}{href} className="{cls}">{text_esc}</{tag}>'

    if ntype == "badge":
        tag = safe_patch_tag or "span"
        cls = _dedupe_classes(["inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium"] + style_cls + extra_classes)
        return f'{pad}<{tag} {id_attr}{aria_attr} className="{cls}">{text_esc}</{tag}>'

    if ntype == "tab":
        tag = safe_patch_tag or "button"
        btn_type = ' type="button"' if tag == "button" else ""
        cls = _dedupe_classes(base_width_cls + ["inline-flex items-center px-3 py-2 text-sm font-medium"] + style_cls + extra_classes)
        return f'{pad}<{tag} {id_attr}{aria_attr}{btn_type} role="tab" className="{cls}">{text_esc}</{tag}>'

    if ntype == "text_block":
        font_size = _num(vnode.get("font_size_px"), 0.0)
        default_tag = "h1" if font_size >= 28 else ("h2" if font_size >= 20 else "p")
        tag = safe_patch_tag or default_tag
        cls = _dedupe_classes(base_width_cls + style_cls + extra_classes)
        return f'{pad}<{tag} {id_attr}{aria_attr} className="{cls}">{text_esc}</{tag}>'

    # --- Structural / container types -------------------------------------
    tag_by_type = {
        "container": "div",
        "section": "section",
        "header": "header",
        "footer": "footer",
        "navbar": "nav",
        "sidebar": "aside",
        "modal": "div",
        "card": "article",
        "form": "form",
        "list": "ul",
        "table": "table",
    }
    tag = safe_patch_tag or tag_by_type.get(ntype, "div")
    role_attr = ' role="dialog" aria-modal="true"' if ntype == "modal" and tag == "div" else ""

    direction = str(node.get("direction") or "none").lower()
    use_pairwise_y = len(children) >= 2 and direction in ("column", "none")

    def _render_column_children(items: Sequence[Mapping[str, Any]], child_indent: int,
                                initial_prev_bottom: Optional[float] = None) -> Tuple[List[str], Optional[float]]:
        rendered_items: List[str] = []
        prev_bottom = initial_prev_bottom
        for child in items:
            cy, cbottom = _child_y_span(child, nodes_geo)
            mt_px = _pairwise_mt_px(cy, prev_bottom) if use_pairwise_y else 0
            r = _render_node(
                child, nodes_geo, content_max_w, visual_context, patches, used_icons,
                child_indent, canvas_w=canvas_w,
            )
            if mt_px > 0:
                r = _inject_class_tokens(r, [f"mt-[{mt_px}px]"])
            rendered_items.append(r)
            prev_bottom = cbottom if prev_bottom is None else max(prev_bottom, cbottom)
        return rendered_items, prev_bottom

    if is_band:
        has_full_width_child = bool(children) and any(
            bool((nodes_geo.get(str(c.get("id") or "")) or {}).get("is_full_width"))
            for c in children
        )
        if has_full_width_child:
            outer_layout = _strip_gap_classes(layout_cls) if use_pairwise_y else layout_cls
            outer_cls = _dedupe_classes(base_width_cls + outer_layout + style_cls + extra_classes)
            parts: List[str] = []
            if text_raw and not _descendants_contain_text(children, text_raw):
                parts.append(f'{pad}  <span className="max-w-[{content_max_w}px] mx-auto w-full">{text_esc}</span>')
            run: List[Mapping[str, Any]] = []
            prev_bottom: Optional[float] = None

            def _flush_run(items: List[Mapping[str, Any]]) -> None:
                nonlocal prev_bottom
                if not items:
                    return
                first_y, _ = _child_y_span(items[0], nodes_geo)
                group_mt = _pairwise_mt_px(first_y, prev_bottom) if use_pairwise_y else 0
                group_cls = ["max-w-[" + str(content_max_w) + "px]", "mx-auto", "w-full", "flex", "flex-col"]
                if group_mt > 0:
                    group_cls.append(f"mt-[{group_mt}px]")
                rendered_items, run_bottom = _render_column_children(items, indent + 4)
                rendered_group = "\n".join(rendered_items)
                parts.append(
                    f'{pad}  <div className="{" ".join(group_cls)}">\n'
                    f'{rendered_group}\n'
                    f'{pad}  </div>'
                )
                if run_bottom is not None:
                    prev_bottom = run_bottom if prev_bottom is None else max(prev_bottom, run_bottom)

            for c in children:
                cid = str(c.get("id") or "")
                c_is_full = bool((nodes_geo.get(cid) or {}).get("is_full_width"))
                if c_is_full:
                    _flush_run(run)
                    run = []
                    cy, cbottom = _child_y_span(c, nodes_geo)
                    mt_px = _pairwise_mt_px(cy, prev_bottom) if use_pairwise_y else 0
                    rendered_c = _render_node(
                        c, nodes_geo, content_max_w, visual_context, patches, used_icons,
                        indent + 2, canvas_w=canvas_w,
                    )
                    if mt_px > 0:
                        rendered_c = _inject_class_tokens(rendered_c, [f"mt-[{mt_px}px]"])
                    parts.append(rendered_c)
                    prev_bottom = cbottom if prev_bottom is None else max(prev_bottom, cbottom)
                else:
                    run.append(c)
            _flush_run(run)
            inner_block = "\n".join(parts)
            return (
                f'{pad}<{tag} {id_attr}{aria_attr}{role_attr} className="{outer_cls}">\n'
                f'{inner_block}\n'
                f'{pad}</{tag}>'
            )

        outer_cls = _dedupe_classes(base_width_cls + style_cls + extra_classes)
        has_h_pad = any(c.startswith(("px-[", "pl-[", "pr-[")) for c in pad_cls)
        inner_max_w = canvas_w if has_h_pad else content_max_w
        inner_layout = _strip_gap_classes(layout_cls) if use_pairwise_y else layout_cls
        inner_cls = _dedupe_classes([f"max-w-[{inner_max_w}px]", "mx-auto", "w-full"] + inner_layout + pad_cls)
        if children:
            extra_text_line = ""
            if text_raw and not _descendants_contain_text(children, text_raw):
                extra_text_line = f'{pad}    <span>{text_esc}</span>\n'
            rendered_items, _ = _render_column_children(children, indent + 4)
            rendered_children = "\n".join(rendered_items)
            return (
                f'{pad}<{tag} {id_attr}{aria_attr}{role_attr} className="{outer_cls}">\n'
                f'{pad}  <div className="{inner_cls}">\n'
                f'{extra_text_line}{rendered_children}\n'
                f'{pad}  </div>\n'
                f'{pad}</{tag}>'
            )
        stacked = _render_stacked_child_text_nodes(node, indent + 4)
        if stacked is not None:
            return (
                f'{pad}<{tag} {id_attr}{aria_attr}{role_attr} className="{outer_cls}">\n'
                f'{pad}  <div className="{inner_cls}">\n'
                f'{stacked}\n'
                f'{pad}  </div>\n'
                f'{pad}</{tag}>'
            )
        content_line = f'{pad}  <div className="{inner_cls}">{text_esc}</div>\n' if text_raw else ""
        return f'{pad}<{tag} {id_attr}{aria_attr}{role_attr} className="{outer_cls}">\n{content_line}{pad}</{tag}>'

    eff_layout = _strip_gap_classes(layout_cls) if use_pairwise_y else layout_cls
    cls = _dedupe_classes(base_width_cls + eff_layout + pad_cls + style_cls + extra_classes)
    if children:
        extra_text_line = ""
        if text_raw and not _descendants_contain_text(children, text_raw):
            extra_text_line = f'{pad}  <span>{text_esc}</span>\n'
        rendered_items, _ = _render_column_children(children, indent + 2)
        rendered_children = "\n".join(rendered_items)
        return f'{pad}<{tag} {id_attr}{aria_attr}{role_attr} className="{cls}">\n{extra_text_line}{rendered_children}\n{pad}</{tag}>'

    if ntype == "table":
        return f'{pad}<table {id_attr}{aria_attr} className="{cls}"><tbody><tr><td>{text_esc}</td></tr></tbody></table>'

    stacked = _render_stacked_child_text_nodes(node, indent + 2)
    if stacked is not None:
        return f'{pad}<{tag} {id_attr}{aria_attr}{role_attr} className="{cls}">\n{stacked}\n{pad}</{tag}>'

    return f'{pad}<{tag} {id_attr}{aria_attr}{role_attr} className="{cls}">{text_esc}</{tag}>'


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def compile_uir_to_jsx(
    ui_tree: Mapping[str, Any],
    visual_context: Optional[Mapping[str, Any]] = None,
    patches: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, str]:
    """Compile a UIR tree into ``{"src/App.jsx": jsx_code}``."""
    root, canvas_w, _canvas_h = _unwrap_root(ui_tree)
    geom = compute_node_geometry(ui_tree)
    nodes_geo = geom["nodes"]
    content_max_w = int(geom["canvas"]["content_max_w"])
    canvas_bg = _clean_hex(((visual_context or {}).get("canvas") or {}).get("background_hex"))

    used_icons: Set[str] = set()
    body = _render_node(root, nodes_geo, content_max_w, visual_context, patches, used_icons, indent=6, canvas_w=canvas_w)

    imports = ['import React from "react";']
    if used_icons:
        icon_list = ", ".join(sorted(used_icons))
        imports.append(f'import {{ {icon_list} }} from "lucide-react";')

    root_wrapper_cls = ["min-h-screen", "w-full", "overflow-x-hidden"]
    if canvas_bg:
        root_wrapper_cls.append(f"bg-[{canvas_bg}]")
    else:
        root_wrapper_cls.append("bg-white")

    jsx = (
        "\n".join(imports)
        + "\n\n"
        + "export default function App() {\n"
        + "  return (\n"
        + f'    <div className="{" ".join(root_wrapper_cls)}" data-canvas-width="{canvas_w}">\n'
        + f"{body}\n"
        + "    </div>\n"
        + "  );\n"
        + "}\n"
    )
    return {"src/App.jsx": jsx}


def compile_single_node_jsx(
    node: Mapping[str, Any],
    geometry: Optional[Mapping[str, Any]] = None,
    visual_context: Optional[Mapping[str, Any]] = None,
    *,
    component_name: Optional[str] = None,
) -> str:
    """Compile one UIR node into a standalone default-exported React component stub.

    Useful for deterministic fallback stubs when a fan-out child generation fails.
    """
    name = _sanitize_ident(component_name or node.get("component_name") or node.get("type") or "Component")
    if geometry and isinstance(geometry.get("nodes"), Mapping):
        nodes_geo = geometry["nodes"]
        canvas_w = int((geometry.get("canvas") or {}).get("w") or DEFAULT_CANVAS_W)
        content_max_w = int((geometry.get("canvas") or {}).get("content_max_w") or DEFAULT_CANVAS_W)
    else:
        geom = compute_node_geometry(node)
        nodes_geo = geom["nodes"]
        canvas_w = int(geom["canvas"]["w"])
        content_max_w = int(geom["canvas"]["content_max_w"])

    used_icons: Set[str] = set()
    body = _render_node(node, nodes_geo, content_max_w, visual_context, None, used_icons, indent=4, canvas_w=canvas_w)

    imports = ['import React from "react";']
    if used_icons:
        imports.append(f'import {{ {", ".join(sorted(used_icons))} }} from "lucide-react";')

    return (
        "\n".join(imports)
        + "\n\n"
        + f"export default function {name}() {{\n"
        + "  return (\n"
        + f"{body}\n"
        + "  );\n"
        + "}\n"
    )
