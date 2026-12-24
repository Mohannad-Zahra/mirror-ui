"""
ISSUE-048 (#49): Top-level Pipeline 2 CLI entry point (ui_tree.json -> React + Tailwind).

Runs the full CodeGen pipeline:
    ingest_ui_tree -> componentize -> generate_tree -> run_syntax_loop (+ make_repair)
    -> optional render_page + compare_render -> assemble

Usage:
    python run_codegen_pipeline.py --input ui_tree.json --output ./dist
    python run_codegen_pipeline.py --input tests/fixtures/uir_samples/01_login_form.json --mock-llm --no-render
"""

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from configs.profiles import available_profiles, get_profile
from src.common.env import load_repo_dotenv
from src.codegen.assembly import COMPILING_STATUSES, assemble
from src.codegen.browser_render import DEFAULT_VIEWPORT, render_page, viewport_from_image
from src.codegen.componentization import componentize
from src.codegen.correction import make_correction, run_correction_loop_async
from src.codegen.fanout import generate_tree
from src.codegen.ingestion import UIRValidationError, ingest_ui_tree
from src.codegen.layout_compiler import compile_uir_to_jsx
from src.codegen.llm_client import LLMRouter, chat_for
from src.codegen.rag.embeddings import get_embedder
from src.codegen.rag.retrieval import RAGRetrievalTool
from src.codegen.rag.store import PatternStore
from src.codegen.repair import make_repair
from src.codegen.syntax_gate import STATUS_SYNTAX_FAILED, run_syntax_loop, validate_files
from src.codegen.visual_comparison import compare_render
from src.codegen.visual_metrics import VisualComparator
from src.evaluation._pipeline2_helper import build_mock_chat_for_role, has_babel_parser
from src.observability.tracing import (
    configure as configure_tracing,
    configure_from_env,
    stage_span,
)

_TOOLS_DIR = Path(__file__).resolve().parent / "tools"


def _has_playwright() -> bool:
    return (_TOOLS_DIR / "node_modules" / "playwright").exists()


def _make_rag_lookup(retrieval_tool: Optional[RAGRetrievalTool]):
    if retrieval_tool is None:
        return None

    def _lookup(node: Dict[str, Any]):
        ui_type = node.get("type") or "container"
        direction = node.get("direction")
        query = f"{ui_type} {node.get('text') or ''}".strip()
        return retrieval_tool.retrieve(
            query=query,
            top_k=2,
            ui_type=ui_type if ui_type != "container" else None,
            layout_direction=direction if direction in ("row", "column", "grid", "none") else None,
        ).get("results", [])

    return _lookup


async def run_codegen_async(
    input_path: Path,
    *,
    output_dir: Path = Path("./dist"),
    debug_trace: Optional[Path] = None,
    profile_name: Optional[str] = None,
    input_image: Optional[Path] = None,
    render: bool = False,
    use_rag: bool = True,
    use_loops: bool = True,
    mock_llm: bool = False,
    validator: Optional[Any] = None,
    arm: int = 1,
    no_correction: bool = False,
) -> int:
    """Execute Pipeline 2 end-to-end and return process exit code (0 or 1)."""
    if debug_trace is not None:
        debug_trace = Path(debug_trace)
        debug_trace.parent.mkdir(parents=True, exist_ok=True)
        configure_tracing(path=str(debug_trace))
    else:
        configure_from_env()

    input_path = Path(input_path)
    if not input_path.exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    if render and not _has_playwright():
        print(
            "Error: --render requested, but Playwright is not installed under tools/node_modules/playwright. "
            "Run 'cd tools && npm ci && npx playwright install chromium' or pass --no-render.",
            file=sys.stderr,
        )
        return 1

    try:
        with stage_span("IngestionAgent", input_path=str(input_path)):
            doc = ingest_ui_tree(str(input_path))
    except UIRValidationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    visual_context: Optional[Dict[str, Any]] = None
    sibling_vc = input_path.parent / "visual_context.json"
    if sibling_vc.is_file():
        try:
            loaded_vc = json.loads(sibling_vc.read_text(encoding="utf-8"))
            if isinstance(loaded_vc, dict):
                visual_context = loaded_vc
        except Exception:
            visual_context = None

    if mock_llm:
        chat_factory = build_mock_chat_for_role()
    elif arm == 3:
        chat_factory = None
    else:
        resolved_profile = get_profile(profile_name)
        router = LLMRouter(resolved_profile)
        chat_factory = lambda role: chat_for(router, role)

    with stage_span("ComponentizationAgent", component="src.codegen.componentization.componentize"):
        comp_out = componentize(doc, namer=None)
        component_entries = {
            c["template"]["id"]: c
            for c in comp_out.get("components", [])
            if isinstance(c.get("template"), dict) and c["template"].get("id")
        }

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        retrieval_tool: Optional[RAGRetrievalTool] = None
        if use_rag and arm != 3:
            embedder = get_embedder("hash" if mock_llm else None)
            store = PatternStore(persist_dir=tmp_path / "rag_store", embedder=embedder)
            store.build(reset=True)
            retrieval_tool = RAGRetrievalTool(store)

        rag_fn = _make_rag_lookup(retrieval_tool)
        comp_names: Dict[str, str] = {}
        with stage_span("CodeGenAgent", component="src.codegen.fanout.generate_tree", use_rag=use_rag, arm=arm):
            if arm in (2, 3):
                files = compile_uir_to_jsx(doc, visual_context=visual_context)
            elif arm == 0:
                gen_res = await generate_tree(
                    doc["root"],
                    chat_factory,
                    rag_examples=rag_fn,
                    component_entries=component_entries or None,
                )
                files = dict(gen_res.files)
                comp_names = dict(gen_res.component_names)
            else:
                gen_res = await generate_tree(
                    doc["root"],
                    chat_factory,
                    rag_examples=rag_fn,
                    component_entries=component_entries or None,
                    visual_context=visual_context,
                    image_dimensions=doc.get("image_dimensions"),
                )
                files = dict(gen_res.files)
                comp_names = dict(gen_res.component_names)

        validation_status = STATUS_SYNTAX_FAILED
        syntax_repairs = 0

        with stage_span("JSXValidatorAgent", file_count=len(files), use_loops=use_loops):
            if not files or "src/App.jsx" not in files:
                validation_status = STATUS_SYNTAX_FAILED
            elif validator is None and not has_babel_parser():
                print(
                    "Error: Babel parser not found in tools/node_modules/@babel/parser. "
                    "Run 'cd tools && npm ci' first.",
                    file=sys.stderr,
                )
                return 1
            else:
                repair_fn = (
                    make_repair(chat_factory)
                    if (use_loops and not mock_llm and arm in (1, 2) and chat_factory is not None)
                    else None
                )
                val_kwargs = {"validator": validator} if validator is not None else {}
                if use_loops and arm != 3:
                    syntax_out = await run_syntax_loop(files, repair=repair_fn, **val_kwargs)
                else:
                    syntax_out = await validate_files(files, **val_kwargs)
                validation_status = syntax_out.status
                syntax_repairs = int(getattr(syntax_out, "repair_rounds", 0))
                files = dict(syntax_out.files)

        compiled = validation_status in COMPILING_STATUSES
        visual_composite: Optional[float] = None
        correction_iterations = 0

        if render and compiled:
            viewport = viewport_from_image(str(input_image)) if input_image else DEFAULT_VIEWPORT
            screenshot_path = tmp_path / "render.png"
            comparator = VisualComparator(deep=None)

            async def _eval_render(cand_files: Dict[str, str]) -> Dict[str, Any]:
                with stage_span("BrowserRenderAgent", viewport=f"{viewport[0]}x{viewport[1]}"):
                    rr = await render_page(
                        cand_files,
                        viewport=viewport,
                        screenshot_path=screenshot_path,
                        project_dir=None,
                        collect_boxes=True,
                    )
                if not rr.ok or rr.screenshot is None:
                    raise RuntimeError(
                        f"Playwright render failed at stage={rr.stage}: {rr.error or rr.detail or rr.stderr}"
                    )
                with stage_span("VisualComparisonAgent", input_image=str(input_image) if input_image else ""):
                    cmp = compare_render(
                        doc,
                        rr.screenshot,
                        rr.boxes,
                        input_image=str(input_image) if input_image else None,
                        render_size=rr.viewport or viewport,
                        comparator=comparator,
                        decide=True,
                        rendered_texts=rr.rendered_texts or None,
                        dom_styles=rr.dom_styles or None,
                        visual_context=visual_context,
                    )
                state = dict(cmp.to_state())
                state.update({
                    "visual_matching": cmp.matching,
                    "visual_style_discrepancies": [],
                    "visual_text_discrepancies": [
                        {"text": t, "reason": f"missing OCR text: {t}"}
                        for t in (cmp.missing_texts or ())
                    ],
                    "render_console_errors": list(rr.console_errors or ()),
                    "render_is_blank_page": bool(getattr(rr, "is_blank_page", False)),
                })
                return state

            try:
                if not no_correction and arm in (1, 2):
                    corr_fn = (
                        make_correction(chat_factory)
                        if (not mock_llm and chat_factory is not None)
                        else None
                    )
                    loop_res = await run_correction_loop_async(
                        files,
                        evaluate=_eval_render,
                        correct=corr_fn,
                        component_names=comp_names,
                        ui_tree=doc,
                        visual_context=visual_context,
                    )
                    files = dict(loop_res.files)
                    correction_iterations = len(loop_res.history)
                    visual_composite = (
                        loop_res.best.score if loop_res.best.found else None
                    )
                else:
                    final_state = await _eval_render(files)
                    visual_composite = final_state.get("visual_composite")
                    correction_iterations = 1
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1

            if screenshot_path.is_file():
                out_dir_path = Path(output_dir)
                out_dir_path.mkdir(parents=True, exist_ok=True)
                shutil.copy2(screenshot_path, out_dir_path / "render.png")

        with stage_span("OutputAssemblyAgent", output_dir=str(output_dir)):
            assembly = assemble(
                {
                    "codegen_files": files,
                    "validation_status": validation_status,
                    "visual_composite": visual_composite,
                    "correction_iterations": correction_iterations,
                    "syntax_repairs": syntax_repairs,
                },
                output_dir=str(output_dir),
            )

    summary = {
        "output_dir": assembly.output_dir,
        "report_path": assembly.report_path,
        "validation_status": validation_status,
        "syntax_repairs": syntax_repairs,
        "visual_composite": visual_composite,
        "exit_code": assembly.exit_code,
    }
    print(json.dumps(summary, indent=2))
    return 0 if assembly.exit_code == 0 and validation_status != STATUS_SYNTAX_FAILED else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Mirror-UI Pipeline 2 (ui_tree.json -> React + Tailwind JSX)."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to ui_tree.json")
    parser.add_argument("--output", type=Path, default=Path("./dist"), help="Output directory (default: ./dist)")
    parser.add_argument("--debug-trace", type=Path, default=None, help="Write OpenTelemetry trace JSON to PATH")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=list(available_profiles()),
        help="Serving profile name (laptop, benchmark, or gemini)",
    )
    parser.add_argument("--input-image", type=Path, default=None, help="Optional reference UI image for visual comparison")
    parser.add_argument("--render", dest="render", action="store_true", help="Render generated JSX via Playwright")
    parser.add_argument("--no-render", dest="render", action="store_false", help="Skip Playwright rendering (default)")
    parser.set_defaults(render=False)
    parser.add_argument(
        "--arm",
        type=int,
        default=1,
        choices=[0, 1, 2, 3],
        help="Evaluation arm (0=baseline, 1=visual+correction, 2=compiler+patches, 3=compiler only)",
    )
    parser.add_argument(
        "--no-correction",
        action="store_true",
        help="Disable closed-loop visual correction when --render is enabled",
    )
    parser.add_argument("--no-rag", action="store_true", help="Disable RAG pattern retrieval")
    parser.add_argument("--no-loops", action="store_true", help="Disable syntax repair loop")
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic mock LLM responses")
    return parser


def main(argv: Optional[Sequence[str]] = None, *, validator: Optional[Any] = None) -> int:
    load_repo_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(
        run_codegen_async(
            args.input,
            output_dir=args.output,
            debug_trace=args.debug_trace,
            profile_name=args.profile,
            input_image=args.input_image,
            render=args.render,
            use_rag=not args.no_rag,
            use_loops=not args.no_loops,
            mock_llm=args.mock_llm,
            validator=validator,
            arm=args.arm,
            no_correction=args.no_correction,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
