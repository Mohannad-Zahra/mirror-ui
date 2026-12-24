"""
Offline pattern thumbnail renderer and CLIP embedding builder (#52).

Wraps each JSX pattern in ``src/codegen/rag/corpus/`` into a standalone
``src/App.jsx``, renders it with Playwright inside ``tools/.render/thumb_<id>``,
and stores L2-normalized CLIP image embeddings in ``embeddings.npz`` alongside
a SHA-256 ``manifest.json``.
"""

import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from configs.config import RAG_THUMBNAILS_DIR
from src.codegen.browser_render import DEFAULT_VIEWPORT, render_page
from src.codegen.rag.store import CORPUS_DIR, REPO_ROOT, load_corpus
from src.codegen.render_project import TOOLS_DIR

CLIP_MODEL_SPEC = "ViT-B-32/laion2b_s34b_b79k"

_EXPORT_DEFAULT_FN_RE = re.compile(
    r"\bexport\s+default\s+function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_EXPORT_NAMED_FN_RE = re.compile(
    r"\bexport\s+function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_FN_DECL_RE = re.compile(r"\bfunction\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_EXPORT_DEFAULT_CONST_RE = re.compile(
    r"\bexport\s+default\s+([A-Za-z_][A-Za-z0-9_]*)\s*;?"
)
_HAS_REACT_IMPORT_RE = re.compile(r"^\s*import\s+React\b", re.M)

_PLACEHOLDER_PROPS = """{
  label: "Action",
  title: "Sample Title",
  subtitle: "Sample Subtitle",
  description: "Sample description text for preview rendering.",
  name: "Alex Morgan",
  role: "Product Designer",
  email: "alex@example.com",
  placeholder: "Enter value...",
  value: "Sample value",
  text: "Sample text",
  badge: "New",
  status: "Active",
  count: 12,
  price: "$49",
  href: "#preview",
  src: "https://placehold.co/320x180",
  imageSrc: "https://placehold.co/320x180",
  avatarSrc: "https://placehold.co/64x64",
  alt: "Preview image",
  checked: true,
  active: true,
  disabled: false,
  options: ["Option A", "Option B", "Option C"],
  links: ["Home", "Features", "Pricing", "About"],
  buttonText: "Learn More",
  onClose: () => {},
  items: [
    { id: "1", label: "Overview", title: "First Item", description: "Item one details", value: "42" },
    { id: "2", label: "Details", title: "Second Item", description: "Item two details", value: "18" },
  ],
  rows: [
    { id: "1", name: "Item Alpha", status: "Active", role: "Admin" },
    { id: "2", name: "Item Beta", status: "Pending", role: "Member" },
  ],
  columns: ["Name", "Status", "Role"],
  onClick: () => {},
  onChange: () => {},
  onSubmit: (e) => e && e.preventDefault && e.preventDefault(),
}"""

_PLACEHOLDER_LOCALS = """const label = "Action";
const title = "Sample Title";
const subtitle = "Sample Subtitle";
const description = "Sample description text for preview rendering.";
const name = "Alex Morgan";
const email = "alex@example.com";
const placeholder = "Enter value...";
const value = "Sample value";
const text = "Sample text";
const badge = "New";
const status = "Active";
const count = 12;
const href = "#preview";
const src = "https://placehold.co/320x180";
const imageSrc = "https://placehold.co/320x180";
const avatarSrc = "https://placehold.co/64x64";
const alt = "Preview image";
const checked = true;
const active = true;
const disabled = false;
const group = "preview-group";
const on = true;
const tabs = ["Overview", "Details", "Settings"];
const options = ["Option A", "Option B", "Option C"];
const items = [
  { id: "1", label: "Overview", title: "First Item", description: "Item one details", value: "42" },
  { id: "2", label: "Details", title: "Second Item", description: "Item two details", value: "18" },
];
const rows = [
  { id: "1", name: "Item Alpha", status: "Active", role: "Admin" },
  { id: "2", name: "Item Beta", status: "Pending", role: "Member" },
];
const columns = ["Name", "Status", "Role"];
const onClick = () => {};
const onChange = () => {};
const onSubmit = (e) => e && e.preventDefault && e.preventDefault();
const children = <span className="text-sm text-slate-600">Preview content</span>;"""

_PATTERN_PROP_OVERRIDES: Dict[str, str] = {
    "section-footer": (
        'columns: ['
        '{ title: "Product", links: ["Features", "Pricing", "Changelog"] }, '
        '{ title: "Company", links: ["About", "Blog", "Careers"] }'
        ']'
    ),
    "section-list": 'items: ["First item", "Second item", "Third item"]',
    "section-table": (
        'columns: ["Name", "Status", "Role"], '
        'rows: [["Alex Morgan", "Active", "Admin"], ["Sam Lee", "Pending", "Member"]]'
    ),
}

_FALLBACK_CARD_COMPONENT = """function Card({ title = "Card", description = "Preview" }) {
  return (
    <div className="rounded-xl border bg-white p-4 shadow-sm">
      <h3 className="font-semibold text-gray-900">{title}</h3>
      <p className="mt-1 text-sm text-gray-600">{description}</p>
    </div>
  );
}"""

_SHELL_PLACEHOLDER_COMMENTS = (
    ("{/* Form */}", '<div className="text-sm text-gray-500">Form preview</div>'),
    ("{/* Sidebar */}", '<div className="text-sm font-medium text-gray-500">Sidebar</div>'),
    ("{/* Content */}", '<div className="text-sm text-gray-500">Main content</div>'),
    ("{/* Header */}", '<div className="text-sm font-semibold text-gray-700">Header</div>'),
    ("{/* Footer */}", '<div className="text-xs text-gray-500">Footer</div>'),
)


def _apply_shell_placeholders(code: str) -> str:
    for comment, jsx in _SHELL_PLACEHOLDER_COMMENTS:
        code = code.replace(comment, jsx)
    return code


def _build_preview_props_decl(pattern_id: str) -> str:
    override = _PATTERN_PROP_OVERRIDES.get(pattern_id)
    if override:
        return f"const _previewProps = {{ ...{_PLACEHOLDER_PROPS}, {override} }};"
    return f"const _previewProps = {_PLACEHOLDER_PROPS};"


def _maybe_inject_card_fallback(comp_name: str, code: str) -> str:
    if comp_name != "Card" and "<Card" in code:
        return f"{_FALLBACK_CARD_COMPONENT}\n\n"
    return ""


def wrap_pattern_for_render(pattern_code: str, pattern_id: str) -> Dict[str, str]:
    """Wrap a corpus JSX pattern into a standalone ``src/App.jsx`` file map."""
    code = _apply_shell_placeholders(pattern_code.strip())
    header = "" if _HAS_REACT_IMPORT_RE.search(code) else 'import React from "react";\n\n'
    props_decl = _build_preview_props_decl(pattern_id)

    m_default = _EXPORT_DEFAULT_FN_RE.search(code)
    if m_default:
        comp_name = m_default.group(1)
        render_name = "_PreviewApp" if comp_name == "App" else comp_name
        cleaned = _EXPORT_DEFAULT_FN_RE.sub(f"function {render_name}(", code, count=1)
        fallback_card = _maybe_inject_card_fallback(comp_name, cleaned)
        app_jsx = (
            f"{header}{fallback_card}{cleaned}\n\n"
            f"{props_decl}\n\n"
            f"export default function App() {{\n"
            f"  return (\n"
            f'    <div className="min-h-screen bg-slate-50 p-6">\n'
            f"      <{render_name} {{..._previewProps}} />\n"
            f"    </div>\n"
            f"  );\n"
            f"}}\n"
        )
        return {"src/App.jsx": app_jsx}

    m_named = _EXPORT_NAMED_FN_RE.search(code) or _FN_DECL_RE.search(code)
    if m_named:
        comp_name = m_named.group(1)
        render_name = "_PreviewApp" if comp_name == "App" else comp_name
        cleaned = _EXPORT_NAMED_FN_RE.sub(f"function {render_name}(", code, count=1)
        if render_name != comp_name:
            cleaned = _FN_DECL_RE.sub(f"function {render_name}(", cleaned, count=1)
        cleaned = _EXPORT_DEFAULT_CONST_RE.sub("", cleaned)
        fallback_card = _maybe_inject_card_fallback(comp_name, cleaned)
        app_jsx = (
            f"{header}{fallback_card}{cleaned}\n\n"
            f"{props_decl}\n\n"
            f"export default function App() {{\n"
            f"  return (\n"
            f'    <div className="min-h-screen bg-slate-50 p-6">\n'
            f"      <{render_name} {{..._previewProps}} />\n"
            f"    </div>\n"
            f"  );\n"
            f"}}\n"
        )
        return {"src/App.jsx": app_jsx}

    indented = "\n".join(f"      {line}" for line in code.splitlines())
    app_jsx = (
        f"{header}{_PLACEHOLDER_LOCALS}\n\n"
        f"export default function App() {{\n"
        f"  return (\n"
        f'    <div data-pattern-id="{pattern_id}" className="min-h-screen bg-slate-50 p-6">\n'
        f"{indented}\n"
        f"    </div>\n"
        f"  );\n"
        f"}}\n"
    )
    return {"src/App.jsx": app_jsx}


def _pattern_sha256(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _extract_render_result(outcome: Any) -> tuple[bool, Optional[np.ndarray], Optional[str]]:
    if isinstance(outcome, dict):
        return (
            bool(outcome.get("ok")),
            outcome.get("screenshot"),
            outcome.get("error"),
        )
    return (
        bool(getattr(outcome, "ok", False)),
        getattr(outcome, "screenshot", None),
        getattr(outcome, "error", None),
    )


def _default_renderer(files: Dict[str, str], screenshot_path: Path, pattern_id: str) -> Any:
    return asyncio.run(
        render_page(
            files,
            viewport=DEFAULT_VIEWPORT,
            screenshot_path=screenshot_path,
            project_dir=TOOLS_DIR / ".render" / f"thumb_{pattern_id}",
        )
    )


def load_thumbnail_embeddings(
    thumbnails_dir: Path = REPO_ROOT / RAG_THUMBNAILS_DIR,
) -> Dict[str, np.ndarray]:
    """Load precomputed L2-normalized CLIP thumbnail embeddings if present."""
    npz_path = Path(thumbnails_dir) / "embeddings.npz"
    if not npz_path.exists():
        return {}
    with np.load(npz_path, allow_pickle=False) as data:
        return {key: np.asarray(data[key], dtype=np.float32) for key in data.files}


def build_pattern_thumbnails(
    corpus_dir: Path = CORPUS_DIR,
    out_dir: Path = REPO_ROOT / RAG_THUMBNAILS_DIR,
    *,
    renderer: Optional[Callable[[Dict[str, str], Path, str], Any]] = None,
    clip_encoder: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    overwrite: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Render corpus patterns to PNG thumbnails and save CLIP embeddings + manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "manifest.json"
    embeddings_path = out_path / "embeddings.npz"

    existing_manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}
    existing_entries: Dict[str, Any] = existing_manifest.get("patterns", {})
    existing_embeddings = load_thumbnail_embeddings(out_path)

    patterns = load_corpus(corpus_dir)
    render_fn = renderer or _default_renderer
    encoder_fn = clip_encoder

    manifest_entries: Dict[str, Dict[str, Any]] = {}
    embeddings_out: Dict[str, np.ndarray] = {}
    skipped = 0
    rendered_ok = 0
    rendered_failed = 0

    for pattern in patterns:
        pid = pattern["id"]
        sha = _pattern_sha256(pattern["code"])
        thumb_path = out_path / f"{pid}.png"
        prev = existing_entries.get(pid)

        if (
            not overwrite
            and isinstance(prev, dict)
            and prev.get("sha256") == sha
            and (not prev.get("render_ok") or pid in existing_embeddings)
        ):
            manifest_entries[pid] = prev
            if prev.get("render_ok") and pid in existing_embeddings:
                embeddings_out[pid] = existing_embeddings[pid]
                rendered_ok += 1
            else:
                rendered_failed += 1
            skipped += 1
            continue

        files = wrap_pattern_for_render(pattern["code"], pid)
        outcome = render_fn(files, thumb_path, pid)
        if asyncio.iscoroutine(outcome):
            outcome = asyncio.run(outcome)
        ok, screenshot, err = _extract_render_result(outcome)

        if ok and screenshot is not None:
            if encoder_fn is None:
                from src.codegen.visual_metrics import TorchDeepMetrics

                encoder_fn = TorchDeepMetrics(device=device).encode_clip_image
            vec = np.asarray(encoder_fn(screenshot), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec = (vec / norm).astype(np.float32)
            embeddings_out[pid] = vec
            rendered_ok += 1
            entry = {
                "pattern_id": pid,
                "sha256": sha,
                "thumbnail_path": thumb_path.name,
                "render_ok": True,
                "clip_model": CLIP_MODEL_SPEC,
            }
        else:
            rendered_failed += 1
            entry = {
                "pattern_id": pid,
                "sha256": sha,
                "thumbnail_path": thumb_path.name,
                "render_ok": False,
                "clip_model": CLIP_MODEL_SPEC,
                "error": err or "render_failed",
            }
        manifest_entries[pid] = entry

    np.savez_compressed(embeddings_path, **embeddings_out)
    manifest = {
        "clip_model": CLIP_MODEL_SPEC,
        "total_patterns": len(patterns),
        "rendered_ok": rendered_ok,
        "rendered_failed": rendered_failed,
        "skipped": skipped,
        "patterns": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build RAG pattern thumbnails and CLIP embeddings (#52)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / RAG_THUMBNAILS_DIR,
        help="Output directory for thumbnails, embeddings.npz, and manifest.json.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-render even when SHA-256 matches.")
    parser.add_argument("--device", type=str, default=None, help="Device for CLIP encoder (cpu or cuda).")
    args = parser.parse_args()

    manifest = build_pattern_thumbnails(
        out_dir=args.out_dir,
        overwrite=args.overwrite,
        device=args.device,
    )
    summary = {k: v for k, v in manifest.items() if k != "patterns"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
