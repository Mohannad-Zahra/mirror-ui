"""
Minimalist 2-page warm-editorial Interactive Portfolio Demo for Mirror-UI.

Matches the Mirror-UI presentation design system (warm ivory canvas, charcoal ink,
terracotta accent, hairline dividers, Montserrat + Roboto) with:
  - Page 1 (Live Studio): slim control strip, 6-stage visual execution ribbon
    highlighting Deterministic vs. SLM/RAG/Agent steps, AI Harness boundary, and
    bounded self-correction loop; interactive diamond-axis Mirror Comparison slider;
    inline SVG Score Progression chart; and quiet sub-tabs for Code, UIR Tree,
    Overlay, Side-by-Side Images, Activity Log, and Upload & Preview Output.
  - Page 2 (How It Works): open-canvas architecture diagram and live X-Ray across
    Deterministic Vision Flow, UIR v1.0.0, Meta-Harness, Agent Orchestration,
    Hierarchical RAG, Frozen SLM, and Self-Correction Loop.

CLI:
    python -m src.demo.app [--share] [--port 7860] [--profile benchmark] [--mock-llm] [--no-render]
"""

import argparse
import asyncio
import json
import logging
import os
import queue
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import gradio as gr

from configs.profiles import available_profiles, get_profile
from src.common.env import load_repo_dotenv
from src.codegen.browser_render import DEFAULT_VIEWPORT, render_page, viewport_from_image
from src.codegen.import_gate import (
    REASON_UNRESOLVED_EXPORT,
    REASON_UNRESOLVED_IMPORT,
    REASON_UNRESOLVED_LOCAL,
    check_imports,
    shim_unresolved_imports,
)
from src.codegen.render_project import SHELL_FILES, TEMPLATE_DIR, TOOLS_DIR
from src.codegen.visual_comparison import compare_render
from src.demo.visuals import (
    EDITORIAL_CSS,
    default_stage_meta,
    render_activity_timeline_html,
    render_architecture_xray_html,
    render_header_html,
    render_mirror_compare_html,
    render_pipeline_ribbon,
    render_score_chart_html,
    render_uir_tree_html,
)
from src.evaluation._pipeline2_helper import evaluate_one_uir_async
from src.vision.pipeline import run_pipeline

log = logging.getLogger(__name__)

_RAG_TOOL_LOCK = threading.Lock()
_RAG_TOOL_SINGLETON: Optional[Any] = None
_RAG_TOOL_INITIALIZED = False


def _get_rag_tool() -> Optional[Any]:
    """Cached singleton loader for RAGRetrievalTool from RAG_PERSIST_DIR."""
    global _RAG_TOOL_SINGLETON, _RAG_TOOL_INITIALIZED
    if _RAG_TOOL_INITIALIZED:
        return _RAG_TOOL_SINGLETON
    with _RAG_TOOL_LOCK:
        if _RAG_TOOL_INITIALIZED:
            return _RAG_TOOL_SINGLETON
        try:
            from src.codegen.rag.embeddings import get_embedder
            from src.codegen.rag.retrieval import RAGRetrievalTool
            from src.codegen.rag.store import PatternStore

            persist_dir = Path(os.environ.get("RAG_PERSIST_DIR", str(REPO_ROOT / "data" / "rag_store")))
            store = PatternStore(persist_dir=persist_dir, embedder=get_embedder(None))
            if not persist_dir.exists() or not any(persist_dir.iterdir()):
                store.build(reset=True)
            _RAG_TOOL_SINGLETON = RAGRetrievalTool(store)
        except Exception as exc:
            log.warning("RAGRetrievalTool unavailable, disabling RAG: %s", exc)
            _RAG_TOOL_SINGLETON = None
        finally:
            _RAG_TOOL_INITIALIZED = True
    return _RAG_TOOL_SINGLETON

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_FIXTURES: Tuple[str, ...] = (
    "tests/fixtures/landing_page.png",
    "tests/fixtures/cards_page.png",
    "tests/fixtures/sketch_dashboard.png",
)

DEMO_CSS = EDITORIAL_CSS


def _count_uir_nodes(node: Any) -> int:
    if not isinstance(node, dict):
        return 0
    total = 1
    for child in node.get("children") or []:
        total += _count_uir_nodes(child)
    return total


class _MockVLMEngine:
    """Deterministic lightweight VLM stub for --mock-llm and CPU-only previews."""

    def load_model(self) -> None:
        return None

    def generate_response(self, _image: Any, _prompt: str) -> str:
        return json.dumps(
            [
                {
                    "id": "hdr_nav",
                    "type": "navbar",
                    "bounds": {"x": 24, "y": 16, "w": 680, "h": 52},
                    "text": "Mirror UI",
                },
                {
                    "id": "card_primary",
                    "type": "card",
                    "bounds": {"x": 24, "y": 92, "w": 320, "h": 220},
                    "text": "Overview",
                },
                {
                    "id": "btn_action",
                    "type": "button",
                    "bounds": {"x": 40, "y": 240, "w": 140, "h": 40},
                    "text": "Get Started",
                },
            ]
        )


def _has_playwright() -> bool:
    return (TOOLS_DIR / "node_modules" / "playwright").exists()


def _list_sample_choices() -> List[str]:
    choices: List[str] = []
    for rel in SAMPLE_FIXTURES:
        if (REPO_ROOT / rel).exists():
            choices.append(rel)
    return choices


def _format_score(value: Optional[float]) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "-"


def _build_bundle_zip(
    bundle_path: Path,
    uir_path: Path,
    codegen_dir: Path,
    *,
    template_dir: Path = TEMPLATE_DIR,
) -> Path:
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for shell_name in SHELL_FILES:
            shell_path = Path(template_dir) / shell_name
            if not shell_path.is_file():
                continue
            if shell_name == "package.json":
                pkg_data = json.loads(shell_path.read_text(encoding="utf-8"))
                scripts = dict(pkg_data.get("scripts") or {})
                scripts.setdefault("dev", "vite")
                scripts.setdefault("build", "vite build")
                scripts.setdefault("preview", "vite preview")
                pkg_data["scripts"] = scripts
                zf.writestr(shell_name, json.dumps(pkg_data, indent=2) + "\n")
            else:
                zf.write(shell_path, arcname=shell_name)
            written.add(shell_name)

        if uir_path.exists():
            zf.write(uir_path, arcname="ui_tree.json")
            written.add("ui_tree.json")
        if codegen_dir.exists():
            code_files = {
                p.relative_to(codegen_dir).as_posix(): p
                for p in sorted(codegen_dir.rglob("*"))
                if p.is_file() and p.name != "render.png"
            }
            for rel, file_path in code_files.items():
                if rel in written:
                    continue
                if rel.endswith((".jsx", ".js", ".tsx")):
                    # Last line of defence: the zip must run after a plain `npm install`, so any
                    # import the shell's package.json does not declare is inlined, never shipped.
                    text = file_path.read_text(encoding="utf-8", errors="replace")
                    import_errors = check_imports(rel, text, code_files)
                    fatal_errors = [
                        e for e in import_errors
                        if e["code"] in (REASON_UNRESOLVED_LOCAL, REASON_UNRESOLVED_EXPORT)
                    ]
                    if fatal_errors:
                        raise RuntimeError(
                            f"Refusing to bundle broken project: {rel} has unresolved import/export error(s): "
                            + "; ".join(e["message"] for e in fatal_errors)
                        )
                    if any(e["code"] == REASON_UNRESOLVED_IMPORT for e in import_errors):
                        text, shimmed = shim_unresolved_imports(text)
                        if shimmed:
                            log.warning("%s: inlined fallbacks for uninstalled package(s) %s", rel, shimmed)
                    zf.writestr(rel, text)
                else:
                    zf.write(file_path, arcname=rel)
                written.add(rel)
    return bundle_path


def _extract_uploaded_bundle(upload_path: Path) -> Tuple[Dict[str, str], Optional[Dict[str, Any]]]:
    """Extract generated React files (and optional ui_tree.json) from a .zip or standalone JSX file."""
    path = Path(upload_path)
    if not path.exists():
        raise FileNotFoundError(f"Uploaded file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in (".jsx", ".js", ".tsx"):
        source = path.read_text(encoding="utf-8", errors="replace")
        return {"src/App.jsx": source}, None

    if suffix != ".zip":
        raise ValueError(f"Unsupported upload format: {suffix} (expected .zip or .jsx)")

    shell_lower = {s.lower() for s in SHELL_FILES}
    raw_entries: Dict[str, bytes] = {}
    with zipfile.ZipFile(path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            norm = info.filename.replace("\\", "/").lstrip("./")
            if not norm or "__MACOSX/" in norm or norm.startswith("node_modules/"):
                continue
            raw_entries[norm] = zf.read(info)

    # Strip a single shared top-level folder (e.g. "my-app/src/App.jsx" -> "src/App.jsx")
    if raw_entries and "src/App.jsx" not in raw_entries:
        first_parts = {name.split("/", 1)[0] for name in raw_entries if "/" in name}
        if len(first_parts) == 1:
            prefix = f"{next(iter(first_parts))}/"
            if any(name.startswith(prefix) and name[len(prefix):] == "src/App.jsx" for name in raw_entries):
                raw_entries = {
                    (name[len(prefix):] if name.startswith(prefix) else name): data
                    for name, data in raw_entries.items()
                }

    files: Dict[str, str] = {}
    ui_tree: Optional[Dict[str, Any]] = None
    for norm, data in sorted(raw_entries.items()):
        if norm == "ui_tree.json":
            try:
                ui_tree = json.loads(data.decode("utf-8"))
            except Exception:
                ui_tree = None
        elif norm.startswith("src/") and norm.lower() not in shell_lower:
            files[norm] = data.decode("utf-8", errors="replace")

    if "src/App.jsx" not in files:
        raise ValueError("Uploaded archive does not contain src/App.jsx.")
    return files, ui_tree


def render_uploaded_output(
    upload_path: Path,
    ref_image_path: Optional[Path] = None,
    *,
    work_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stage and render an uploaded .zip bundle or standalone App.jsx, optionally scoring vs. a reference image."""
    files, ui_tree = _extract_uploaded_bundle(upload_path)
    if not _has_playwright():
        return {
            "ok": False,
            "status": "Playwright is not installed under tools/node_modules/playwright; cannot render uploaded output.",
            "screenshot_path": None,
            "metric_rows": [],
            "files_count": len(files),
        }

    run_id = f"upload_{uuid.uuid4().hex[:8]}"
    out_dir = (work_root or Path(tempfile.mkdtemp(prefix="mirror_demo_upload_"))) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    screenshot_path = out_dir / "render.png"
    project_dir = TOOLS_DIR / ".render" / run_id

    ref_path = Path(ref_image_path) if ref_image_path else None
    viewport = viewport_from_image(ref_path) if (ref_path and ref_path.exists()) else DEFAULT_VIEWPORT

    try:
        outcome = asyncio.run(
            render_page(
                files,
                viewport=viewport,
                screenshot_path=screenshot_path,
                project_dir=project_dir,
            )
        )
    finally:
        if project_dir.exists():
            shutil.rmtree(project_dir, ignore_errors=True)

    if not outcome.ok or not outcome.screenshot:
        detail = f" ({outcome.detail})" if outcome.detail else ""
        return {
            "ok": False,
            "status": f"Render failed at `{outcome.stage}`: {outcome.error}{detail}",
            "screenshot_path": None,
            "metric_rows": [],
            "files_count": len(files),
        }

    metric_rows: List[List[Any]] = []
    status = f"Rendered {len(files)} file(s) at {outcome.width}x{outcome.height} in {outcome.elapsed_ms} ms."
    if ref_path and ref_path.exists():
        cmp_res = compare_render(
            ui_tree or {},
            outcome.screenshot,
            outcome.boxes,
            input_image=ref_path,
            decide=False,
        )
        m = cmp_res.metrics
        metric_rows = [
            [
                m.get("ssim"),
                m.get("cw_ssim"),
                m.get("clip"),
                cmp_res.composite,
            ]
        ]
        status += (
            f" | SSIM={_format_score(m.get('ssim'))}"
            f" | CW-SSIM={_format_score(m.get('cw_ssim'))}"
            f" | CLIP={_format_score(m.get('clip'))}"
            f" | Composite={_format_score(cmp_res.composite)}"
        )

    return {
        "ok": True,
        "status": status,
        "screenshot_path": str(outcome.screenshot),
        "metric_rows": metric_rows,
        "files_count": len(files),
    }


def _collect_generated_files(codegen_dir: Path) -> Dict[str, str]:
    collected: Dict[str, str] = {}
    if not codegen_dir.exists():
        return collected
    for file_path in sorted(codegen_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(codegen_dir).as_posix()
        if rel.startswith("src/") or rel == "codegen_report.json":
            collected[rel] = file_path.read_text(encoding="utf-8", errors="replace")
    return collected


def _maybe_build_deep_metrics(mock_llm: bool, device: Optional[str] = None) -> Optional[Any]:
    """Build RemoteDeepMetrics when MIRROR_UI_REMOTE_URL is set, else TorchDeepMetrics."""
    if mock_llm:
        return None
    remote_url = os.environ.get("MIRROR_UI_REMOTE_URL", "").strip()
    force_local = os.environ.get("MIRROR_UI_FORCE_LOCAL_METRICS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if remote_url and not force_local:
        from src.codegen.visual_metrics import RemoteDeepMetrics
        from src.vision.remote_vlm import resolve_remote_api_key

        return RemoteDeepMetrics(base_url=remote_url, api_key=resolve_remote_api_key())
    try:
        import open_clip  # noqa: F401
        from src.codegen.visual_metrics import TorchDeepMetrics

        return TorchDeepMetrics(device=device or "cpu")
    except Exception:
        return None


def iter_pipeline_events(
    input_path: Path,
    *,
    profile_name: str = "laptop",
    modality_override: str = "auto",
    arm: int = 2,
    mock_llm: bool = False,
    render: bool = True,
    cv_refine: bool = True,
    vlm_engine: Optional[Any] = None,
    deep_metrics: Optional[Any] = None,
    work_root: Optional[Path] = None,
) -> Iterator[Dict[str, Any]]:
    """
    Execute Pipeline 1 + Pipeline 2 in background threads and yield live stage updates.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    run_id = uuid.uuid4().hex[:10]
    run_dir = (work_root or Path(tempfile.mkdtemp(prefix="mirror_demo_"))) / run_id
    p1_dir = run_dir / "pipeline1"
    p2_dir = run_dir / "pipeline2"
    p1_dir.mkdir(parents=True, exist_ok=True)
    p2_dir.mkdir(parents=True, exist_ok=True)
    project_dir = TOOLS_DIR / ".render" / run_id

    started = time.perf_counter()
    feed_lines: List[str] = [
        f"[{0.00:6.2f}s] Starting run {run_id} | input={input_path.name} | profile={profile_name} | modality={modality_override}"
    ]

    stage_meta = default_stage_meta()
    stage_meta.update(
        {
            "active_stage": "s1",
            "modality": modality_override,
            "input_name": input_path.name,
            "profile_name": profile_name,
        }
    )

    state: Dict[str, Any] = {
        "feed": "\n".join(feed_lines),
        "input_image_path": str(input_path) if input_path.suffix.lower() != ".pdf" else None,
        "overlay_path": None,
        "raw_overlay_path": None,
        "uir_path": None,
        "uir_tree": None,
        "score_rows": [],
        "syntax_summary": "Pending...",
        "render_status": "Pending...",
        "render_path": None,
        "files": {},
        "zip_path": None,
        "download_files": [],
        "stage_meta": dict(stage_meta),
        "done": False,
        "error": None,
    }
    yield dict(state)

    event_q: "queue.Queue[Tuple[str, Dict[str, Any]]]" = queue.Queue()

    def _on_stage(stage_name: str, payload: Dict[str, Any]) -> None:
        event_q.put((stage_name, payload))

    effective_vlm = vlm_engine
    if effective_vlm is None and mock_llm:
        effective_vlm = _MockVLMEngine()

    do_render = bool(render and _has_playwright())
    if render and not do_render:
        state["render_status"] = "Playwright is not installed under tools/node_modules/playwright; rendered preview skipped."

    def _worker() -> None:
        try:
            p1_res = run_pipeline(
                str(input_path),
                output_dir=str(p1_dir),
                vlm_engine=effective_vlm,
                save_debug_image=True,
                run_ocr=not mock_llm,
                on_stage=_on_stage,
                modality_override=modality_override,
                cv_refine=cv_refine,
            )
            uir_path = Path(p1_res["uir_path"])
            resolved_profile = None if mock_llm else get_profile(profile_name)
            norm_img = Path(p1_res["stage1_preprocessing"]["normalized_image_path"])
            resolved_deep = deep_metrics if deep_metrics is not None else _maybe_build_deep_metrics(mock_llm)

            eval_res = asyncio.run(
                evaluate_one_uir_async(
                    uir_path,
                    profile=resolved_profile,
                    mock_llm=mock_llm,
                    use_rag=not mock_llm,
                    use_loops=True,
                    render=do_render,
                    input_image=norm_img,
                    retrieval_tool=_get_rag_tool() if not mock_llm else None,
                    deep_metrics=resolved_deep,
                    work_dir=p2_dir,
                    on_stage=_on_stage,
                    project_dir=project_dir,
                    arm=arm,
                )
            )
            codegen_out_dir = p2_dir / uir_path.stem
            if not (codegen_out_dir / "src" / "App.jsx").is_file():
                errors = (eval_res or {}).get("generation_errors") or {}
                detail = "; ".join(f"{k}: {v}" for k, v in list(errors.items())[:3]) or "no generation error was reported"
                raise RuntimeError(
                    "Code generation produced no src/App.jsx (validation_status="
                    f"{(eval_res or {}).get('validation_status')}), so there is no runnable project to "
                    f"bundle. Likely an LLM/provider failure for profile '{profile_name}'. Details: {detail}"
                )
            bundle_path = _build_bundle_zip(run_dir / f"mirror_ui_{run_id}.zip", uir_path, codegen_out_dir)
            generated_files = _collect_generated_files(codegen_out_dir)
            event_q.put(
                (
                    "bundle_ready",
                    {
                        "zip_path": str(bundle_path),
                        "files": generated_files,
                    },
                )
            )
        except Exception as exc:
            event_q.put(("error", {"message": f"{type(exc).__name__}: {exc}"}))
        finally:
            if project_dir.exists():
                shutil.rmtree(project_dir, ignore_errors=True)
            event_q.put(("__done__", {}))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    while True:
        stage_name, payload = event_q.get()
        elapsed = time.perf_counter() - started
        if stage_name == "__done__":
            break
        if stage_name == "error":
            msg = payload.get("message", "Unknown error")
            feed_lines.append(f"[{elapsed:6.2f}s] ERROR: {msg}")
            state["feed"] = "\n".join(feed_lines)
            state["error"] = msg
            state["done"] = True
            stage_meta["error"] = msg
            stage_meta["done"] = True
            stage_meta["elapsed_s"] = elapsed
            state["stage_meta"] = dict(stage_meta)
            yield dict(state)
            continue

        completed = list(stage_meta.get("completed") or ())

        if stage_name == "stage1":
            norm_path = payload.get("normalized_image_path")
            if norm_path and Path(norm_path).exists():
                state["input_image_path"] = norm_path
            sz = payload.get("normalized_size")
            if isinstance(sz, (list, tuple)) and len(sz) == 2:
                stage_meta["size"] = f"{sz[0]}x{sz[1]}"
            stage_meta["modality"] = str(payload.get("modality") or modality_override)
            if "s1" not in completed:
                completed.append("s1")
            stage_meta["completed"] = completed
            stage_meta["active_stage"] = "s2"
            feed_lines.append(
                f"[{elapsed:6.2f}s] Stage 1 Preprocessing | modality={payload.get('modality')} | size={payload.get('normalized_size')}"
            )
        elif stage_name == "stage2":
            overlay = payload.get("debug_overlay_path")
            if overlay and Path(overlay).exists():
                state["overlay_path"] = overlay
            raw_overlay = payload.get("raw_overlay_path")
            if raw_overlay and Path(raw_overlay).exists():
                state["raw_overlay_path"] = raw_overlay
            cv_info = payload.get("cv_refine") or {}
            cv_note = ""
            if cv_info:
                stage_meta["cv_added"] = cv_info.get("added", 0)
                stage_meta["cv_relabeled"] = cv_info.get("relabeled", 0)
                stage_meta["cv_snapped"] = cv_info.get("snapped", 0)
                cv_note = (
                    f" | cv_refine=+{cv_info.get('added', 0)} added, "
                    f"{cv_info.get('relabeled', 0)} relabeled, {cv_info.get('snapped', 0)} snapped"
                )
            stage_meta["vlm_elements"] = payload.get("elements_count")
            stage_meta["ocr_regions"] = payload.get("ocr_region_count")
            if "s2" not in completed:
                completed.append("s2")
            stage_meta["completed"] = completed
            stage_meta["active_stage"] = "s3"
            feed_lines.append(
                f"[{elapsed:6.2f}s] Stage 2A/2B VLM + OCR | vlm={payload.get('vlm_status')} "
                f"({payload.get('elements_count')} elements) | ocr={payload.get('ocr_status')} "
                f"({payload.get('ocr_region_count')} regions){cv_note}"
            )
        elif stage_name == "stages3_7":
            uir_path_str = payload.get("uir_path")
            if uir_path_str and Path(uir_path_str).exists():
                state["uir_path"] = uir_path_str
                state["uir_tree"] = json.loads(Path(uir_path_str).read_text(encoding="utf-8"))
                stage_meta["uir_nodes"] = _count_uir_nodes(state["uir_tree"].get("root"))
            stage_meta["schema_valid"] = bool(payload.get("schema_valid"))
            if "s3" not in completed:
                completed.append("s3")
            stage_meta["completed"] = completed
            stage_meta["active_stage"] = "s4"
            feed_lines.append(
                f"[{elapsed:6.2f}s] Stages 3-7 UIR Assembly | schema_valid={payload.get('schema_valid')} | top_elements={payload.get('elements_count')}"
            )
        elif stage_name == "ingestion_componentization":
            stage_meta["components_count"] = payload.get("components_count")
            stage_meta["use_rag"] = bool(payload.get("use_rag"))
            stage_meta["active_stage"] = "s4"
            feed_lines.append(
                f"[{elapsed:6.2f}s] RAG & Componentization | arm={payload.get('arm')} | components={payload.get('components_count')} | rag={payload.get('use_rag')}"
            )
        elif stage_name == "codegen_syntax":
            repairs = payload.get("syntax_repairs", 0)
            status = payload.get("validation_status")
            files_count = payload.get("files_generated", 0)
            stage_meta["validation_status"] = status
            stage_meta["files_generated"] = files_count
            stage_meta["syntax_repairs"] = repairs
            if "s4" not in completed:
                completed.append("s4")
            if "s5" not in completed:
                completed.append("s5")
            stage_meta["completed"] = completed
            stage_meta["active_stage"] = "s6"
            state["syntax_summary"] = (
                f"Validation status: `{status}` | Compiled: `{payload.get('compiled')}` | "
                f"Files generated: `{files_count}` | Syntax repair attempts: `{repairs}`"
            )
            feed_lines.append(
                f"[{elapsed:6.2f}s] CodeGen & JSX Validation | status={status} | files={files_count} | repairs={repairs}"
            )
        elif stage_name == "render_comparison":
            history = payload.get("history") or []
            rows = [
                [
                    int(h.get("iteration", idx)),
                    h.get("ssim"),
                    h.get("cw_ssim"),
                    h.get("clip"),
                    h.get("composite"),
                ]
                for idx, h in enumerate(history, start=1)
            ]
            if not rows and payload.get("render_ok"):
                rows = [
                    [
                        1,
                        payload.get("ssim"),
                        payload.get("cw_ssim"),
                        payload.get("clip"),
                        payload.get("composite"),
                    ]
                ]
            state["score_rows"] = rows
            stage_meta["render_ok"] = bool(payload.get("render_ok"))
            stage_meta["iterations"] = payload.get("iterations") or (len(rows) if rows else None)
            stage_meta["ssim"] = payload.get("ssim")
            stage_meta["cw_ssim"] = payload.get("cw_ssim")
            stage_meta["clip"] = payload.get("clip")
            stage_meta["composite"] = payload.get("composite")
            if "s6" not in completed:
                completed.append("s6")
            stage_meta["completed"] = completed
            if payload.get("screenshot_path"):
                state["render_path"] = payload["screenshot_path"]
                state["render_status"] = "Playwright render succeeded."
            elif payload.get("render_error"):
                state["render_status"] = f"Render failed: {payload['render_error']}"
            elif not do_render:
                state["render_status"] = "Rendered preview skipped (Playwright unavailable or --no-render)."
            feed_lines.append(
                f"[{elapsed:6.2f}s] Render & Visual Comparison | ssim={_format_score(payload.get('ssim'))} | cw_ssim={_format_score(payload.get('cw_ssim'))} | clip={_format_score(payload.get('clip'))} | composite={_format_score(payload.get('composite'))}"
            )
        elif stage_name == "assembly":
            feed_lines.append(
                f"[{elapsed:6.2f}s] Assembly | files={len(payload.get('files', []))}"
            )
        elif stage_name == "bundle_ready":
            state["zip_path"] = payload.get("zip_path")
            state["files"] = payload.get("files") or {}
            dl: List[str] = []
            for p in (
                state.get("zip_path"),
                state.get("uir_path"),
                state.get("overlay_path"),
                state.get("raw_overlay_path"),
                state.get("render_path"),
            ):
                if p and Path(p).exists() and p not in dl:
                    dl.append(p)
            state["download_files"] = dl
            feed_lines.append(f"[{elapsed:6.2f}s] Bundle Ready | {Path(state['zip_path']).name} ({len(dl)} downloadable file(s))")
            state["done"] = True
            stage_meta["done"] = True
            stage_meta["active_stage"] = None
            for sid in ("s1", "s2", "s3", "s4", "s5", "s6"):
                if sid not in completed:
                    completed.append(sid)
            stage_meta["completed"] = completed

        stage_meta["elapsed_s"] = elapsed
        state["stage_meta"] = dict(stage_meta)
        state["feed"] = "\n".join(feed_lines)
        yield dict(state)

    thread.join(timeout=5)


def build_demo(
    *,
    default_profile: str = "laptop",
    mock_llm: bool = False,
    render: bool = True,
    vlm_engine: Optional[Any] = None,
) -> gr.Blocks:
    """Build the 2-page warm-editorial Mirror-UI Gradio Blocks app."""
    load_repo_dotenv()
    theme = gr.themes.Base(
        primary_hue="orange",
        secondary_hue="stone",
        neutral_hue="stone",
    ).set(
        body_background_fill="#FAF7F4",
        body_text_color="#262522",
        background_fill_primary="#FFFFFF",
        background_fill_secondary="#F3EEE7",
        border_color_primary="#E4DED4",
        button_primary_background_fill="#C85A31",
        button_primary_background_fill_hover="#AD4925",
        button_primary_text_color="#FFFFFF",
    )
    sample_choices = _list_sample_choices()
    initial_sample = sample_choices[0] if sample_choices else "None"
    initial_sample_path = str(REPO_ROOT / initial_sample) if initial_sample != "None" else None

    with gr.Blocks(title="Mirror-UI", theme=theme, css=EDITORIAL_CSS) as demo:
        files_state = gr.State({})

        gr.HTML(render_header_html(mock_llm=mock_llm))

        with gr.Tabs(elem_classes=["mui-top-tabs"]):
            # ------------------------------------------------------------------
            # PAGE 1: LIVE STUDIO (Calm, airy execution & real-time mirror output)
            # ------------------------------------------------------------------
            with gr.Tab("Live Studio"):
                with gr.Row(elem_classes=["mui-control-strip"]):
                    upload_input = gr.File(
                        label="Upload Image or PDF",
                        file_types=[".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".pdf"],
                        type="filepath",
                        height=70,
                        scale=3,
                    )
                    sample_input = gr.Dropdown(
                        label="Sample Fixture",
                        choices=["None", *sample_choices],
                        value=initial_sample,
                        scale=2,
                    )
                    modality_input = gr.Dropdown(
                        label="Modality",
                        choices=["auto", "screenshot", "wireframe", "sketch"],
                        value="auto",
                        scale=1,
                    )
                    profile_choices = list(available_profiles())
                    profile_input = gr.Dropdown(
                        label="Profile",
                        choices=profile_choices,
                        value=default_profile if default_profile in profile_choices else "laptop",
                        scale=1,
                    )
                    cv_refine_input = gr.Checkbox(
                        label="CV Refine Boxes",
                        value=True,
                        scale=1,
                        elem_classes=["mui-cb-wrap"],
                    )
                    run_btn = gr.Button("Run Pipeline", variant="primary", scale=1)

                pipeline_ribbon_html = gr.HTML(render_pipeline_ribbon())

                with gr.Row(elem_classes=["mui-stage-split"]):
                    with gr.Column(scale=6):
                        mirror_compare_html = gr.HTML(
                            render_mirror_compare_html(
                                input_image_path=initial_sample_path,
                                render_image_path=None,
                                meta={"input_name": Path(initial_sample_path).name if initial_sample_path else ""},
                            )
                        )
                    with gr.Column(scale=4):
                        score_chart_html = gr.HTML(render_score_chart_html([]))

                with gr.Tabs(elem_classes=["mui-sub-tabs"]):
                    with gr.Tab("Code"):
                        with gr.Row():
                            file_selector = gr.Dropdown(label="Generated File", choices=[], interactive=True, scale=3)
                            zip_download = gr.File(label="Download Bundle (.zip)", interactive=False, height=58, scale=2)
                        code_viewer = gr.Code(
                            label="Generated React + Tailwind Source",
                            language="javascript",
                            interactive=False,
                            lines=16,
                            elem_classes=["mui-code-viewer"],
                        )

                    with gr.Tab("UIR Tree"):
                        uir_tree_html = gr.HTML(render_uir_tree_html(None))
                        with gr.Accordion("Inspect raw ui_tree.json", open=False):
                            uir_json = gr.JSON(label="ui_tree.json")

                    with gr.Tab("Overlay"):
                        with gr.Row():
                            raw_overlay_img = gr.Image(
                                label="Raw VLM Detection Overlay",
                                type="filepath",
                                interactive=False,
                            )
                            overlay_img = gr.Image(
                                label="CV-Refined Bounding-Box Overlay",
                                type="filepath",
                                interactive=False,
                            )

                    with gr.Tab("Side-by-Side Images"):
                        render_status_md = gr.Markdown("Run the pipeline to render the generated React + Tailwind app.")
                        with gr.Row():
                            input_preview_img = gr.Image(
                                label="Uploaded Input Image",
                                type="filepath",
                                interactive=False,
                            )
                            render_img = gr.Image(
                                label="Playwright Rendered React+Tailwind Output",
                                type="filepath",
                                interactive=False,
                            )

                    with gr.Tab("Upload & Preview Output"):
                        gr.Markdown(
                            "Upload a previously generated `.zip` bundle or standalone `App.jsx` "
                            "(plus an optional reference UI image) to render with Playwright and inspect visual metrics."
                        )
                        with gr.Row(elem_classes=["mui-control-strip"]):
                            output_upload = gr.File(
                                label="Upload Generated .zip or App.jsx",
                                file_types=[".zip", ".jsx", ".js", ".tsx"],
                                type="filepath",
                                scale=3,
                            )
                            ref_upload = gr.Image(
                                label="Optional Reference UI Image",
                                type="filepath",
                                scale=2,
                            )
                            preview_upload_btn = gr.Button("Render & Compare Output", variant="primary", scale=1)
                        upload_status_md = gr.Markdown("Upload a bundle or `App.jsx` to preview.")
                        with gr.Row():
                            upload_ref_preview = gr.Image(
                                label="Reference UI Image",
                                type="filepath",
                                interactive=False,
                            )
                            upload_render_img = gr.Image(
                                label="Rendered Output Preview",
                                type="filepath",
                                interactive=False,
                            )
                        upload_metrics_df = gr.Dataframe(
                            label="Visual Comparison Metrics",
                            headers=["SSIM", "CW-SSIM", "CLIP", "Composite"],
                            datatype=["number", "number", "number", "number"],
                            interactive=False,
                        )

                    with gr.Tab("Activity Log"):
                        syntax_md = gr.Markdown("Run the pipeline to inspect syntax validation and visual scores.")
                        timeline_html = gr.HTML(render_activity_timeline_html(""))
                        with gr.Accordion("Per-Iteration Metrics Table", open=False):
                            score_df = gr.Dataframe(
                                label="Per-Iteration Visual Metrics",
                                headers=["Iteration", "SSIM", "CW-SSIM", "CLIP", "Composite"],
                                datatype=["number", "number", "number", "number", "number"],
                                interactive=False,
                            )

                quick_downloads = gr.File(
                    label="Download Produced Files (.zip project, ui_tree.json, overlays, render)",
                    file_count="multiple",
                    interactive=False,
                    height=78,
                    elem_classes=["mui-downloads"],
                )

            # ------------------------------------------------------------------
            # PAGE 2: HOW IT WORKS (Open-canvas architecture & live X-Ray)
            # ------------------------------------------------------------------
            with gr.Tab("How It Works"):
                arch_xray_html = gr.HTML(render_architecture_xray_html())
                gr.HTML(
                    '<div style="border-top:1px solid #E4DED4;margin:1.75rem 0 1rem 0;padding-top:1rem;">'
                    '<p class="mui-eyebrow mui-eyebrow--ink">LIVE RUN SNAPSHOTS</p>'
                    "</div>"
                )
                with gr.Row(elem_classes=["mui-stage-split"]):
                    with gr.Column(scale=1):
                        xray_overlay_img = gr.Image(
                            label="Vision + CV Refine Overlay",
                            type="filepath",
                            interactive=False,
                        )
                    with gr.Column(scale=1):
                        xray_uir_html = gr.HTML(render_uir_tree_html(None))
                    with gr.Column(scale=1):
                        xray_score_html = gr.HTML(render_score_chart_html([]))

        def _on_select_file(selected: Optional[str], files_map: Dict[str, str]) -> str:
            if not selected or not isinstance(files_map, dict):
                return ""
            return files_map.get(selected, "")

        def _on_sample_change(sample: str):
            if sample and sample != "None":
                p = REPO_ROOT / sample
                if p.exists():
                    return render_mirror_compare_html(
                        input_image_path=str(p),
                        render_image_path=None,
                        meta={"input_name": p.name},
                    )
            return render_mirror_compare_html(None, None)

        def _on_preview_upload(bundle_file: Optional[str], ref_file: Optional[str]):
            if not bundle_file:
                raise gr.Error("Please upload a generated .zip bundle or standalone App.jsx.")
            try:
                res = render_uploaded_output(
                    Path(bundle_file),
                    Path(ref_file) if ref_file else None,
                )
            except Exception as exc:
                raise gr.Error(f"Could not render uploaded output: {exc}") from exc
            return (
                res["status"],
                ref_file if ref_file else None,
                res["screenshot_path"],
                res["metric_rows"],
            )

        def _on_run(uploaded: Optional[str], sample: str, modality: str, profile: str, cv_refine: bool):
            target: Optional[Path] = None
            if uploaded:
                target = Path(uploaded)
            elif sample and sample != "None":
                target = REPO_ROOT / sample

            if target is None or not target.exists():
                raise gr.Error("Please upload an image/PDF or choose a valid sample fixture.")

            for state in iter_pipeline_events(
                target,
                profile_name=profile,
                modality_override=modality,
                mock_llm=mock_llm,
                render=render,
                cv_refine=bool(cv_refine),
                vlm_engine=vlm_engine,
            ):
                files_map = state.get("files") or {}
                file_keys = sorted(files_map.keys())
                default_file = "src/App.jsx" if "src/App.jsx" in files_map else (file_keys[0] if file_keys else None)
                meta = state.get("stage_meta") or {}
                score_rows = state.get("score_rows") or []
                uir_tree = state.get("uir_tree")
                in_path = state.get("input_image_path")
                ren_path = state.get("render_path")
                ov_path = state.get("overlay_path")
                raw_ov_path = state.get("raw_overlay_path")

                uir_html_str = render_uir_tree_html(uir_tree)
                score_html_str = render_score_chart_html(score_rows, meta=meta)

                yield (
                    render_pipeline_ribbon(meta),
                    render_mirror_compare_html(in_path, ren_path, meta=meta),
                    score_html_str,
                    render_activity_timeline_html(state.get("feed", "")),
                    state.get("download_files") or None,
                    raw_ov_path,
                    ov_path,
                    uir_html_str,
                    uir_tree,
                    state.get("syntax_summary", ""),
                    score_rows,
                    state.get("render_status", ""),
                    in_path,
                    ren_path,
                    files_map,
                    gr.update(choices=file_keys, value=default_file),
                    files_map.get(default_file, "") if default_file else "",
                    state.get("zip_path"),
                    render_architecture_xray_html(meta),
                    ov_path,
                    uir_html_str,
                    score_html_str,
                )

        sample_input.change(
            fn=_on_sample_change,
            inputs=[sample_input],
            outputs=[mirror_compare_html],
        )
        run_btn.click(
            fn=_on_run,
            inputs=[upload_input, sample_input, modality_input, profile_input, cv_refine_input],
            outputs=[
                pipeline_ribbon_html,
                mirror_compare_html,
                score_chart_html,
                timeline_html,
                quick_downloads,
                raw_overlay_img,
                overlay_img,
                uir_tree_html,
                uir_json,
                syntax_md,
                score_df,
                render_status_md,
                input_preview_img,
                render_img,
                files_state,
                file_selector,
                code_viewer,
                zip_download,
                arch_xray_html,
                xray_overlay_img,
                xray_uir_html,
                xray_score_html,
            ],
        )
        file_selector.change(
            fn=_on_select_file,
            inputs=[file_selector, files_state],
            outputs=[code_viewer],
        )
        preview_upload_btn.click(
            fn=_on_preview_upload,
            inputs=[output_upload, ref_upload],
            outputs=[
                upload_status_md,
                upload_ref_preview,
                upload_render_img,
                upload_metrics_df,
            ],
        )

    demo.queue()
    return demo


def main(argv: Optional[Sequence[str]] = None) -> int:
    load_repo_dotenv()
    parser = argparse.ArgumentParser(description="Launch the Mirror-UI minimalist Gradio demo.")
    parser.add_argument("--share", action="store_true", help="Create a public *.gradio.live share URL.")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    parser.add_argument(
        "--profile",
        choices=list(available_profiles()),
        default="laptop",
        help="Default serving profile.",
    )
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic mock VLM and mock codegen.")
    parser.add_argument("--no-render", action="store_true", help="Skip Playwright browser rendering.")
    parser.add_argument("--vlm-device", choices=["auto", "cpu", "cuda"], default="auto", help="Device for ScreenVLM.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    vlm_engine = None
    if not args.mock_llm and args.vlm_device != "auto":
        from src.vision.stage2a_vlm import ScreenVLMInference

        vlm_engine = ScreenVLMInference(device=args.vlm_device)

    demo = build_demo(
        default_profile=args.profile,
        mock_llm=args.mock_llm,
        render=not args.no_render,
        vlm_engine=vlm_engine,
    )
    demo.launch(
        server_name="0.0.0.0" if os.environ.get("COLAB_RELEASE_TAG") else "127.0.0.1",
        server_port=args.port,
        share=args.share,
        debug=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
