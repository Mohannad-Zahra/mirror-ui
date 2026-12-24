"""
Import gate: the check Babel cannot do.

Babel only parses. `import { Button } from "@chakra-ui/react"` is perfectly valid syntax, so the
syntax gate passed it, and the page only broke later in Vite ("Failed to resolve import") — or, in
the exported zip, on the user's machine, because `package.json` never declared the package.

This module closes that hole deterministically, before any render:

  * a **bare import** must be a package the render template installs (`tools/react_template/
    package.json`). The model is free to use any of them (icons, class helpers, animation) — that is
    the allow-list, and it is read from the template so the prompt, the gate, the render workspace
    and the exported `package.json` can never disagree;
  * a **relative import** must point at a file that is part of the generated set;
  * anything else is reported as `UnresolvedImport` / `UnresolvedLocalImport`.

When the unknown package only supplies capitalised components (`Button`, `Card`, ...) the gate can
also *fix* it without the model: `shim_unresolved_imports` swaps the import for inline fallbacks
(`Button` -> a plain `<button>`), so a hallucinated UI library degrades to working Tailwind HTML
instead of a blank page. Anything it cannot shim is left to the repair loop.
"""

import json
import posixpath
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "tools" / "react_template"

REASON_UNRESOLVED_IMPORT = "UnresolvedImport"
REASON_UNRESOLVED_LOCAL = "UnresolvedLocalImport"
REASON_UNRESOLVED_EXPORT = "UnresolvedExport"
IMPORT_CODES = frozenset({REASON_UNRESOLVED_IMPORT, REASON_UNRESOLVED_LOCAL, REASON_UNRESOLVED_EXPORT})

# Resolved by Vite/React itself, never listed in a project's own dependencies beyond react-dom.
_ALWAYS_OK = frozenset({"react", "react-dom"})
# Build-time packages that must never be imported from generated browser JSX.
RUNTIME_IMPORT_DENYLIST = frozenset({"vite", "tailwindcss", "@tailwindcss/vite", "@vitejs/plugin-react"})
_CODE_EXTENSIONS = (".jsx", ".js", ".tsx", ".ts")
_RESOLVE_SUFFIXES = ("", ".jsx", ".js", ".tsx", ".ts", ".json", "/index.jsx", "/index.js", "/index.tsx")

_IMPORT = re.compile(
    r"""^[ \t]*import\s*
        (?:(?P<clause>[^'";]*?)\s*from\s*)?
        (?P<q>['"])(?P<spec>[^'"\n]+)(?P=q)[ \t]*;?""",
    re.M | re.X,
)

# Tag a shimmed component becomes. Unknown names fall back to a `div`.
_SHIM_TAGS = {
    "button": "button", "iconbutton": "button", "input": "input", "textarea": "textarea",
    "select": "select", "image": "img", "img": "img", "link": "a", "heading": "h2", "title": "h2",
    "text": "p", "paragraph": "p", "list": "ul", "unorderedlist": "ul", "orderedlist": "ol",
    "listitem": "li", "divider": "hr", "badge": "span", "tag": "span", "icon": "span",
    "avatar": "span", "formlabel": "label", "label": "label", "form": "form", "table": "table",
    "thead": "thead", "tbody": "tbody", "tr": "tr", "th": "th", "td": "td", "nav": "nav",
    "header": "header", "footer": "footer",
}
_VOID_TAGS = frozenset({"input", "img", "hr"})


@dataclass
class ImportRef:
    start: int
    end: int
    line: int
    spec: str
    default: Optional[str] = None
    namespace: Optional[str] = None
    named: List[Tuple[str, str]] = field(default_factory=list)  # (imported, local)

    @property
    def locals(self) -> List[str]:
        names = [local for _imported, local in self.named]
        return ([self.default] if self.default else []) + names

    @property
    def is_relative(self) -> bool:
        return self.spec.startswith(".")

    @property
    def package(self) -> str:
        parts = self.spec.split("/")
        return "/".join(parts[:2]) if self.spec.startswith("@") and len(parts) > 1 else parts[0]


# --- what is installed --------------------------------------------------------

@lru_cache(maxsize=4)
def _declared(template_dir: str) -> Dict[str, str]:
    path = Path(template_dir) / "package.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    raw_deps = dict(data.get("dependencies") or {})
    return {pkg: ver for pkg, ver in raw_deps.items() if pkg not in RUNTIME_IMPORT_DENYLIST}


def declared_packages(template_dir: Optional[Path] = None) -> Dict[str, str]:
    """`{package: version range}` the render workspace installs (and the zip declares)."""
    return dict(_declared(str(template_dir or TEMPLATE_DIR)))


def allowed_packages(template_dir: Optional[Path] = None) -> List[str]:
    """Packages generated code may import, sorted (react and react-dom always included)."""
    return sorted(set(declared_packages(template_dir)) | _ALWAYS_OK)


@lru_cache(maxsize=4)
def _lucide_exports(template_dir: str) -> Optional[FrozenSet[str]]:
    """Exported icon names from installed `lucide-react` ESM bundle, or None if unavailable."""
    esm_path = Path(template_dir).parent / "node_modules" / "lucide-react" / "dist" / "esm" / "lucide-react.js"
    try:
        text = esm_path.read_text(encoding="utf-8")
    except OSError:
        return None
    names = frozenset(re.findall(r"\bas\s+([A-Za-z_$][\w$]*)", text))
    return names if names else None


# --- parsing ------------------------------------------------------------------

def _parse_clause(clause: str) -> Tuple[Optional[str], Optional[str], List[Tuple[str, str]]]:
    default = namespace = None
    named: List[Tuple[str, str]] = []
    clause = re.sub(r"^type\s+", "", clause.strip())
    brace = re.search(r"\{(.*?)\}", clause, re.S)
    if brace:
        for item in brace.group(1).split(","):
            item = re.sub(r"^type\s+", "", item.strip())
            if not item:
                continue
            imported, _, local = item.partition(" as ")
            named.append((imported.strip(), (local or imported).strip()))
        clause = clause[:brace.start()] + clause[brace.end():]
    star = re.search(r"\*\s*as\s+([\w$]+)", clause)
    if star:
        namespace = star.group(1)
        clause = clause[:star.start()] + clause[star.end():]
    clause = clause.strip(" ,\t\r\n")
    if re.fullmatch(r"[\w$]+", clause or ""):
        default = clause
    return default, namespace, named


def parse_imports(source: str) -> List[ImportRef]:
    refs: List[ImportRef] = []
    for m in _IMPORT.finditer(source):
        default, namespace, named = _parse_clause(m.group("clause") or "")
        refs.append(ImportRef(
            start=m.start(), end=m.end(), line=source.count("\n", 0, m.start()) + 1,
            spec=m.group("spec").strip(), default=default, namespace=namespace, named=named))
    return refs


# --- checking -----------------------------------------------------------------

def _resolves_locally(importer: str, spec: str, files: Iterable[str]) -> bool:
    known = {f.replace("\\", "/") for f in files}
    base = posixpath.normpath(posixpath.join(posixpath.dirname(importer.replace("\\", "/")), spec))
    return any(f"{base}{suffix}" in known for suffix in _RESOLVE_SUFFIXES)


def _shimmable(ref: ImportRef) -> bool:
    if ref.namespace or not ref.locals:
        return False
    if ref.spec.startswith(("@/", "~/", "src/", "/")):   # a project alias, not a UI library
        return False
    return all(name[:1].isupper() for name in ref.locals)


def check_imports(path: str, source: str, files: Optional[Iterable[str]] = None, *,
                  template_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Error entries (same shape as the Babel tool's) for every import that will not resolve.

    `files` is the generated set, used to resolve relative imports; None skips that check.
    """
    allowed = set(allowed_packages(template_dir))
    known = list(files) if files is not None else None
    errors: List[Dict[str, Any]] = []
    for ref in parse_imports(source):
        if ref.is_relative:
            if known is None:
                continue
            ext = posixpath.splitext(ref.spec)[1]
            if ext and ext not in _CODE_EXTENSIONS:
                continue                                  # .css / .svg / .png: an asset, not ours to judge
            if not _resolves_locally(path, ref.spec, known):
                errors.append({"line": ref.line, "col": 1, "code": REASON_UNRESOLVED_LOCAL,
                               "message": f'Cannot resolve "{ref.spec}": no such file among the generated '
                                          f"files. Create it or import an existing component."})
            continue
        if ref.package in allowed or ref.spec.startswith("node:"):
            if ref.package == "lucide-react" and ref.named:
                exports = _lucide_exports(str(template_dir or TEMPLATE_DIR))
                if exports is not None:
                    for imported, _local in ref.named:
                        if imported not in exports:
                            errors.append({
                                "line": ref.line, "col": 1, "code": REASON_UNRESOLVED_EXPORT,
                                "message": f'"{imported}" is not exported by "lucide-react". '
                                           "Use a real lucide-react icon name or replace it with plain HTML/SVG.",
                            })
            continue
        errors.append({
            "line": ref.line, "col": 1, "code": REASON_UNRESOLVED_IMPORT, "shim": _shimmable(ref),
            "message": f'Package "{ref.package}" is not installed. Use plain Tailwind HTML elements or '
                       f"one of: {', '.join(allowed_packages(template_dir))}."})
    return errors


# --- the deterministic fix ------------------------------------------------------

def _shim(name: str, local: Optional[str] = None) -> str:
    local = local or name
    tag = _SHIM_TAGS.get(name.lower(), "div")
    if tag in _VOID_TAGS:
        return f"const {local} = (props) => <{tag} {{...props}} />;"
    return f"const {local} = ({{ children, ...props }}) => <{tag} {{...props}}>{{children}}</{tag}>;"


def shim_unresolved_imports(source: str, *, template_dir: Optional[Path] = None) -> Tuple[str, List[str]]:
    """Replace shimmable unknown-package imports with inline fallback components.

    Returns `(source, [package, ...])`. Imports that cannot be shimmed are left untouched so the
    repair loop (or the final report) still sees them.
    """
    allowed = set(allowed_packages(template_dir))
    out: List[str] = []
    cursor = 0
    replaced: List[str] = []
    for ref in parse_imports(source):
        if ref.is_relative or ref.package in allowed or ref.spec.startswith("node:") or not _shimmable(ref):
            continue
        # `import { Button as Btn }`: the shim must be declared under the *local* name.
        pairs = ([(ref.default, ref.default)] if ref.default else []) + ref.named
        shims = "\n".join(_shim(imported if imported != "default" else local, local) for imported, local in pairs)
        banner = f'// mirror-ui: "{ref.package}" is not installed; inline fallbacks keep this file renderable.'
        out.append(source[cursor:ref.start])
        out.append(f"{banner}\n{shims}")
        cursor = ref.end
        replaced.append(ref.package)
    if not replaced:
        return source, []
    out.append(source[cursor:])
    return "".join(out), replaced


def unresolved_summary(errors: Sequence[Dict[str, Any]]) -> List[str]:
    return [e["message"] for e in errors if e.get("code") in IMPORT_CODES]
