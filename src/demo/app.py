"""
ISSUE-052 (#53): Minimalist Interactive Portfolio Demo for Mirror-UI.

Single-module Gradio web UI with:
  - 2-cold + 1-warm Slate/Amber palette
  - Compact input bar (image/PDF upload, sample picker, modality override, profile)
  - Monospace live streaming stage feed via on_stage callbacks
  - 4 output tabs: Overlay & UIR, Score Progression, Rendered Preview, Code & Download

CLI:
    python -m src.demo.app [--share] [--port 7860] [--profile benchmark] [--mock-llm] [--no-render]
"""

import argparse
import asyncio
import json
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

from configs.profiles import get_profile
from src.codegen.render_project import TOOLS_DIR
from src.evaluation._pipeline2_helper import evaluate_one_uir_async
from src.vision.pipeline import run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_FIXTURES: Tuple[str, ...] = ("tests/fixtures/cards_page.png",)

DEMO_CSS = """
:root, .gradio-container {
    --mirror-cold-dark: #1E293B;
    --mirror-cold-muted: #64748B;
    --mirror-canvas: #F4F7FA;
    --mirror-surface: #FFFFFF;
    --mirror-border: #E2E8F0;
    --mirror-warm: #C27832;
    --mirror-warm-hover: #A86424;
    --mirror-warm-soft: #FEF3E6;
    background-color: var(--mirror-canvas) !important;
    color: var(--mirror-cold-dark) !important;
}
.mirror-header {
    border-bottom: 1px solid var(--mirror-border);
    padding-bottom: 0.75rem;
    margin-bottom: 0.75rem;
}
.mirror-header h1 {
    color: var(--mirror-cold-dark);
    font-size: 1.5rem;
    font-weight: 700;
    margin: 0;
}
.mirror-header p {
    color: var(--mirror-cold-muted);
    font-size: 0.9rem;
    margin: 0.25rem 0 0 0;
}
.mirror-card {
    background: var(--mirror-surface);
    border: 1px solid var(--mirror-border);
    border-radius: 8px;
    padding: 0.75rem;
}
.mirror-feed textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    font-size: 0.82rem !important;
    background-color: #1E293B !important;
    color: #F4F7FA !important;
    border: 1px solid #1E293B !important;
}
button.primary {
    background-color: var(--mirror-warm) !important;
    border-color: var(--mirror-warm) !important;
    color: #FFFFFF !important;
}
button.primary:hover {
    background-color: var(--mirror-warm-hover) !important;
    border-color: var(--mirror-warm-hover) !important;
}
"""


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
) -> Path:
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if uir_path.exists():
            zf.write(uir_path, arcname="ui_tree.json")
        if codegen_dir.exists():
            for file_path in sorted(codegen_dir.rglob("*")):
                if file_path.is_file() and file_path.name != "render.png":
                    rel = file_path.relative_to(codegen_dir).as_posix()
                    zf.write(file_path, arcname=rel)
    return bundle_path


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


def iter_pipeline_events(
    input_path: Path,
    *,
    profile_name: str = "laptop",
    modality_override: str = "auto",
    mock_llm: bool = False,
    render: bool = True,
    vlm_engine: Optional[Any] = None,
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

    state: Dict[str, Any] = {
        "feed": "\n".join(feed_lines),
        "overlay_path": None,
        "uir_tree": None,
        "score_rows": [],
        "syntax_summary": "Pending...",
        "render_status": "Pending...",
        "render_path": None,
        "files": {},
        "zip_path": None,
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
            )
            uir_path = Path(p1_res["uir_path"])
            resolved_profile = None if mock_llm else get_profile(profile_name)
            norm_img = Path(p1_res["stage1_preprocessing"]["normalized_image_path"])

            asyncio.run(
                evaluate_one_uir_async(
                    uir_path,
                    profile=resolved_profile,
                    mock_llm=mock_llm,
                    use_rag=not mock_llm,
                    use_loops=True,
                    render=do_render,
                    input_image=norm_img,
                    work_dir=p2_dir,
                    on_stage=_on_stage,
                    project_dir=project_dir,
                )
            )
            codegen_out_dir = p2_dir / uir_path.stem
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
            yield dict(state)
            continue

        if stage_name == "stage1":
            feed_lines.append(
                f"[{elapsed:6.2f}s] Stage 1 Preprocessing | modality={payload.get('modality')} | size={payload.get('normalized_size')}"
            )
        elif stage_name == "stage2":
            overlay = payload.get("debug_overlay_path")
            if overlay and Path(overlay).exists():
                state["overlay_path"] = overlay
            feed_lines.append(
                f"[{elapsed:6.2f}s] Stage 2A/2B VLM + OCR | vlm={payload.get('vlm_status')} ({payload.get('elements_count')} elements) | ocr={payload.get('ocr_status')} ({payload.get('ocr_region_count')} regions)"
            )
        elif stage_name == "stages3_7":
            uir_path_str = payload.get("uir_path")
            if uir_path_str and Path(uir_path_str).exists():
                state["uir_tree"] = json.loads(Path(uir_path_str).read_text(encoding="utf-8"))
            feed_lines.append(
                f"[{elapsed:6.2f}s] Stages 3-7 UIR Assembly | schema_valid={payload.get('schema_valid')} | top_elements={payload.get('elements_count')}"
            )
        elif stage_name == "ingestion_componentization":
            feed_lines.append(
                f"[{elapsed:6.2f}s] RAG & Componentization | components={payload.get('components_count')} | rag={payload.get('use_rag')}"
            )
        elif stage_name == "codegen_syntax":
            repairs = payload.get("syntax_repairs", 0)
            status = payload.get("validation_status")
            files_count = payload.get("files_generated", 0)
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
            feed_lines.append(f"[{elapsed:6.2f}s] Bundle Ready | {Path(state['zip_path']).name}")
            state["done"] = True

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
    """Build and configure the minimalist Gradio Blocks app with queue enabled."""
    theme = gr.themes.Soft(
        primary_hue="amber",
        secondary_hue="slate",
        neutral_hue="slate",
    )
    sample_choices = _list_sample_choices()

    with gr.Blocks(title="Mirror-UI", theme=theme, css=DEMO_CSS) as demo:
        files_state = gr.State({})

        gr.HTML(
            '<div class="mirror-header">'
            "<h1>Mirror-UI</h1>"
            "<p>UI Screenshot, Wireframe, or Sketch to React + Tailwind</p>"
            "</div>"
        )

        with gr.Row(elem_classes=["mirror-card"]):
            upload_input = gr.File(
                label="Upload Image or PDF",
                file_types=[".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".pdf"],
                type="filepath",
                scale=3,
            )
            sample_input = gr.Dropdown(
                label="Sample Fixture",
                choices=["None", *sample_choices],
                value=sample_choices[0] if sample_choices else "None",
                scale=2,
            )
            modality_input = gr.Dropdown(
                label="Modality",
                choices=["auto", "screenshot", "wireframe", "sketch"],
                value="auto",
                scale=1,
            )
            profile_input = gr.Dropdown(
                label="Profile",
                choices=["laptop", "benchmark"],
                value=default_profile if default_profile in ("laptop", "benchmark") else "laptop",
                scale=1,
            )
            run_btn = gr.Button("Run Pipeline", variant="primary", scale=1)

        feed_box = gr.Textbox(
            label="Live Stage Feed",
            lines=8,
            max_lines=14,
            interactive=False,
            elem_classes=["mirror-feed"],
        )

        with gr.Tabs():
            with gr.Tab("Overlay & UIR"):
                with gr.Row():
                    overlay_img = gr.Image(label="Debug Bounding-Box Overlay", type="filepath", interactive=False)
                    uir_json = gr.JSON(label="ui_tree.json")

            with gr.Tab("Score Progression"):
                syntax_md = gr.Markdown("Run the pipeline to inspect syntax validation and visual scores.")
                score_df = gr.Dataframe(
                    label="Per-Iteration Visual Metrics",
                    headers=["Iteration", "SSIM", "CW-SSIM", "CLIP", "Composite"],
                    datatype=["number", "number", "number", "number", "number"],
                    interactive=False,
                )

            with gr.Tab("Rendered Preview"):
                render_status_md = gr.Markdown("Run the pipeline to render the generated React + Tailwind app.")
                render_img = gr.Image(label="Playwright Rendered Screenshot", type="filepath", interactive=False)

            with gr.Tab("Code & Download"):
                with gr.Row():
                    file_selector = gr.Dropdown(label="Generated File", choices=[], interactive=True, scale=3)
                    zip_download = gr.File(label="Download Bundle (.zip)", interactive=False, scale=2)
                code_viewer = gr.Code(label="Source Code", language="javascript", interactive=False)

        def _on_select_file(selected: Optional[str], files_map: Dict[str, str]) -> str:
            if not selected or not isinstance(files_map, dict):
                return ""
            return files_map.get(selected, "")

        def _on_run(uploaded: Optional[str], sample: str, modality: str, profile: str):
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
                vlm_engine=vlm_engine,
            ):
                files_map = state.get("files") or {}
                file_keys = sorted(files_map.keys())
                default_file = "src/App.jsx" if "src/App.jsx" in files_map else (file_keys[0] if file_keys else None)
                yield (
                    state.get("feed", ""),
                    state.get("overlay_path"),
                    state.get("uir_tree"),
                    state.get("syntax_summary", ""),
                    state.get("score_rows", []),
                    state.get("render_status", ""),
                    state.get("render_path"),
                    files_map,
                    gr.update(choices=file_keys, value=default_file),
                    files_map.get(default_file, "") if default_file else "",
                    state.get("zip_path"),
                )

        run_btn.click(
            fn=_on_run,
            inputs=[upload_input, sample_input, modality_input, profile_input],
            outputs=[
                feed_box,
                overlay_img,
                uir_json,
                syntax_md,
                score_df,
                render_status_md,
                render_img,
                files_state,
                file_selector,
                code_viewer,
                zip_download,
            ],
        )
        file_selector.change(
            fn=_on_select_file,
            inputs=[file_selector, files_state],
            outputs=[code_viewer],
        )

    demo.queue()
    return demo


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the Mirror-UI minimalist Gradio demo.")
    parser.add_argument("--share", action="store_true", help="Create a public *.gradio.live share URL.")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    parser.add_argument("--profile", choices=["laptop", "benchmark"], default="laptop", help="Default serving profile.")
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
