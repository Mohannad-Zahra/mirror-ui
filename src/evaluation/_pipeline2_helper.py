"""
Shared minimal Pipeline 2 evaluation helper (used by ISSUE-045 and ISSUE-050).

Composes the existing plain-Python Pipeline 2 stages:
    ingest_ui_tree -> componentize -> generate_tree -> run_syntax_loop
    -> (optional) render_page + compare_render + run_correction_loop -> assemble
"""

import asyncio
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from configs.profiles import ServingProfile, get_profile
from src.codegen.assembly import COMPILING_STATUSES, assemble
from src.codegen.browser_render import DEFAULT_VIEWPORT, render_page, viewport_from_image
from src.codegen.componentization import componentize
from src.codegen.correction import make_correction, run_correction_loop_async
from src.codegen.fanout import generate_tree
from src.codegen.ingestion import ingest_ui_tree
from src.codegen.layout_compiler import compile_uir_to_jsx
from src.codegen.llm_client import LLMRouter, chat_for
from src.codegen.rag.retrieval import RAGRetrievalTool, crop_node_region
from src.codegen.rag.store import PatternStore
from src.codegen.repair import make_repair
from src.codegen.syntax_gate import run_syntax_loop, validate_files
from src.codegen.visual_comparison import compare_render, load_image
from src.codegen.visual_metrics import VisualComparator

_COMPONENT_NAME_RE = re.compile(r"component\s+named\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", re.I)
_CHILD_IMPORT_RE = re.compile(r"import\s+([A-Za-z_][A-Za-z0-9_]*)\s+from\s+[\"'](\./[^\"']+)[\"']")
_ID_RE = re.compile(r'"id"\s*:\s*"([^"]+)"')


_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"


def has_babel_parser() -> bool:
    """Return True when tools/node_modules/@babel/parser is installed."""
    return (_TOOLS_DIR / "node_modules" / "@babel" / "parser").exists()


def build_mock_chat_for_role() -> Callable[[str], Callable[[Sequence[Mapping[str, str]]], Any]]:
    """
    Return a deterministic role -> async chat(messages) -> JSX/JSON factory
    that emits valid Babel-compiling React components and component_naming JSON.
    """
    def _chat_for_role(role: str):
        async def _chat(messages: Sequence[Mapping[str, str]]) -> str:
            user_msg = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
            if role == "component_naming":
                return json.dumps({"name": "CardBlock", "variable_props": ["title"]})
            if role == "repair":
                # Keep valid passthrough JSX for any repair prompt
                return "export default function RepairedComponent() { return <div className=\"p-2\" />; }\n"
            if role == "correction_planner":
                return json.dumps({"decision": "accept", "targets": []})

            name_m = _COMPONENT_NAME_RE.search(user_msg)
            comp_name = name_m.group(1) if name_m else "SectionBlock"
            uid_m = _ID_RE.search(user_msg)
            root_uid = uid_m.group(1) if uid_m else "root"

            children_imports = _CHILD_IMPORT_RE.findall(user_msg)
            import_lines = [f'import {cname} from "{cpath}";' for cname, cpath in children_imports]
            child_tags = "\n".join(f"      <{cname} />" for cname, _ in children_imports)
            body = child_tags if child_tags else f'      <span className="text-sm text-slate-700">{comp_name}</span>'

            lines = [
                'import React from "react";',
                *import_lines,
                "",
                f"export default function {comp_name}() {{",
                "  return (",
                f'    <div data-uir-id="{root_uid}" className="flex flex-col gap-2 p-4">',
                body,
                "    </div>",
                "  );",
                "}",
                "",
            ]
            return "\n".join(lines)

        return _chat

    return _chat_for_role


def _make_rag_lookup(
    retrieval_tool: Optional[RAGRetrievalTool],
    *,
    modality: Optional[str] = None,
    input_image_array: Optional[Any] = None,
    visual_rerank: Optional[bool] = None,
):
    if retrieval_tool is None:
        return None

    def _lookup(node: Dict[str, Any]) -> List[Dict[str, Any]]:
        ui_type = node.get("type") or "container"
        direction = node.get("direction")
        query = f"{ui_type} {node.get('text') or ''}".strip()
        effective_modality = None if visual_rerank is False else modality
        image_crop = (
            crop_node_region(input_image_array, node.get("bounds"))
            if effective_modality == "screenshot" and input_image_array is not None
            else None
        )
        return retrieval_tool.retrieve(
            query=query,
            top_k=2,
            ui_type=ui_type if ui_type != "container" else None,
            layout_direction=direction if direction in ("row", "column", "grid", "none") else None,
            modality=effective_modality,
            image_crop=image_crop,
        ).get("results", [])

    return _lookup


async def _request_arm2_patches(
    doc: Mapping[str, Any],
    chat_factory: Callable[[str], Callable[[Sequence[Mapping[str, str]]], Any]],
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Ask the SLM for optional structured JSON refinement patches for arm=2."""
    prompt = [
        {
            "role": "system",
            "content": (
                "Return ONLY a JSON object mapping UIR node_id to optional refinement fields "
                '{"extra_classes": "...", "tag": "...", "aria_label": "...", "icon_name": "..."}. '
                "Return {} if no refinement is needed."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(doc.get("root", doc))[:6000],
        },
    ]
    try:
        chat = chat_factory("targeted_correction")
        raw = await chat(prompt)
        text = str(raw or "").strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
        if fence:
            text = fence.group(1).strip()
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            return None
        return {str(k): v for k, v in parsed.items() if isinstance(v, dict)}
    except Exception:
        return None


async def evaluate_one_uir_async(
    uir_path: Path,
    *,
    profile: Optional[ServingProfile] = None,
    mock_llm: bool = False,
    use_rag: bool = True,
    use_loops: bool = True,
    render: bool = False,
    input_image: Optional[Path] = None,
    retrieval_tool: Optional[RAGRetrievalTool] = None,
    visual_rerank: Optional[bool] = None,
    deep_metrics: Optional[Any] = None,
    validator: Optional[Any] = None,
    work_dir: Optional[Path] = None,
    on_stage: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    project_dir: Optional[Path] = None,
    arm: int = 1,
    visual_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run Pipeline 2 stages on one UIR JSON and return structured metrics."""
    started = time.perf_counter()
    doc = ingest_ui_tree(str(uir_path))

    if mock_llm:
        chat_factory = build_mock_chat_for_role()
        namer = None
    elif arm == 3:
        chat_factory = None
        namer = None
    else:
        resolved_profile = profile or get_profile()
        router = LLMRouter(resolved_profile)
        chat_factory = lambda role: chat_for(router, role)
        namer = None

    comp_out = componentize(doc, namer=namer)
    component_entries = {
        c["template"]["id"]: c
        for c in comp_out.get("components", [])
        if isinstance(c.get("template"), dict) and c["template"].get("id")
    }
    if on_stage is not None:
        on_stage(
            "ingestion_componentization",
            {
                "sample": uir_path.name,
                "components_count": len(component_entries),
                "use_rag": use_rag,
                "arm": arm,
            },
        )

    modality = doc.get("modality")
    loaded_image = None
    if (
        arm in (0, 1)
        and use_rag
        and visual_rerank is not False
        and modality == "screenshot"
        and input_image is not None
        and Path(input_image).exists()
    ):
        loaded_image = load_image(input_image)

    rag_fn = (
        _make_rag_lookup(
            retrieval_tool,
            modality=modality,
            input_image_array=loaded_image,
            visual_rerank=visual_rerank,
        )
        if use_rag and arm in (0, 1)
        else None
    )

    gen_failures: Dict[str, Any] = {}
    comp_names: Dict[str, str] = {}
    if arm == 3:
        raw_files = compile_uir_to_jsx(doc, visual_context=visual_context)
    elif arm == 2:
        skeleton_files = compile_uir_to_jsx(doc, visual_context=visual_context)
        raw_files = skeleton_files
        if chat_factory is not None:
            patches = await _request_arm2_patches(doc, chat_factory)
            if patches:
                try:
                    raw_files = compile_uir_to_jsx(
                        doc, visual_context=visual_context, patches=patches
                    )
                except Exception:
                    raw_files = skeleton_files
    elif arm == 0:
        gen_res = await generate_tree(
            doc["root"],
            chat_factory,
            rag_examples=rag_fn,
            component_entries=component_entries or None,
        )
        raw_files = dict(gen_res.files)
        gen_failures = dict(gen_res.failures)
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
        raw_files = dict(gen_res.files)
        gen_failures = dict(gen_res.failures)
        comp_names = dict(gen_res.component_names)

    syntax_repairs = 0
    if not raw_files or "src/App.jsx" not in raw_files:
        compiled: Optional[bool] = False
        validation_status = "missing_entrypoint"
        files = dict(raw_files)
    elif validator is None and not has_babel_parser():
        compiled: Optional[bool] = None
        validation_status = "validator_unavailable"
        files = dict(raw_files)
    else:
        repair_fn = (
            make_repair(chat_factory)
            if (use_loops and not mock_llm and arm in (1, 2) and chat_factory is not None)
            else None
        )
        val_kwargs = {"validator": validator} if validator is not None else {}
        if use_loops and arm != 3:
            syntax_out = await run_syntax_loop(dict(raw_files), repair=repair_fn, **val_kwargs)
        else:
            syntax_out = await validate_files(dict(raw_files), **val_kwargs)
        compiled = syntax_out.status in COMPILING_STATUSES
        validation_status = syntax_out.status
        files = dict(syntax_out.files)
        syntax_repairs = int(getattr(syntax_out, "repair_rounds", 0) or 0)

    if on_stage is not None:
        on_stage(
            "codegen_syntax",
            {
                "compiled": compiled,
                "validation_status": validation_status,
                "files_generated": len(files),
                "generation_failures": len(gen_failures),
                "syntax_repairs": syntax_repairs,
            },
        )

    ssim_score: Optional[float] = None
    cw_ssim_score: Optional[float] = None
    element_match_score: Optional[float] = None
    lpips_score: Optional[float] = None
    clip_score: Optional[float] = None
    dreamsim_score: Optional[float] = None
    composite_score: Optional[float] = None
    mirror_score: Optional[float] = None
    iterations = 0
    render_error: Optional[str] = None
    screenshot_path: Optional[Path] = None
    render_history: List[Dict[str, Any]] = []

    if render and compiled:
        comparator = VisualComparator(deep=deep_metrics)
        viewport = viewport_from_image(str(input_image)) if input_image else DEFAULT_VIEWPORT
        render_root = (
            Path(work_dir) / uir_path.stem
            if work_dir is not None
            else Path(tempfile.mkdtemp(prefix="mirror_eval_render_"))
        )
        render_root.mkdir(parents=True, exist_ok=True)
        screenshot_path = render_root / "render.png"

        async def _eval_candidate_async(cand_files: Mapping[str, str]) -> Dict[str, Any]:
            rr = await render_page(
                dict(cand_files),
                viewport=viewport,
                screenshot_path=screenshot_path,
                project_dir=project_dir,
                collect_boxes=True,
            )
            if not rr.ok or rr.screenshot is None:
                raise RuntimeError(
                    rr.error or f"render failed at stage={rr.stage}: {rr.detail or rr.stderr}"
                )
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
            if use_loops and not mock_llm and arm in (1, 2):
                corr_fn = make_correction(chat_factory) if chat_factory is not None else None
                loop_res = await run_correction_loop_async(
                    files,
                    evaluate=_eval_candidate_async,
                    correct=corr_fn,
                    component_names=comp_names,
                    ui_tree=doc,
                    visual_context=visual_context,
                )
                files = dict(loop_res.files)
                iterations = len(loop_res.history)
                for entry in loop_res.history:
                    m = dict(getattr(entry, "metrics", None) or {})
                    render_history.append({
                        "iteration": entry.index,
                        "ssim": m.get("ssim"),
                        "cw_ssim": m.get("cw_ssim"),
                        "clip": m.get("clip"),
                        "composite": entry.score,
                        "mirror_score": entry.mirror_score,
                    })
                final_state = await _eval_candidate_async(files)
            else:
                final_state = await _eval_candidate_async(files)
                iterations = 1

            metrics = final_state.get("visual_metrics") or {}
            ssim_score = metrics.get("ssim")
            cw_ssim_score = metrics.get("cw_ssim")
            element_match_score = metrics.get("elements")
            lpips_score = metrics.get("lpips")
            clip_score = metrics.get("clip")
            dreamsim_score = metrics.get("dreamsim")
            composite_score = final_state.get("visual_composite")
            mirror_score = final_state.get("mirror_score")
            if not render_history:
                render_history.append({
                    "iteration": 1,
                    "ssim": ssim_score,
                    "cw_ssim": cw_ssim_score,
                    "clip": clip_score,
                    "composite": composite_score,
                    "mirror_score": mirror_score,
                })
        except Exception as exc:
            render_error = f"{type(exc).__name__}: {exc}"

    if on_stage is not None:
        on_stage(
            "render_comparison",
            {
                "render_ok": bool(render and compiled and render_error is None),
                "render_error": render_error,
                "screenshot_path": str(screenshot_path) if screenshot_path and screenshot_path.exists() else None,
                "iterations": iterations,
                "ssim": ssim_score,
                "cw_ssim": cw_ssim_score,
                "clip": clip_score,
                "composite": composite_score,
                "mirror_score": mirror_score,
                "history": render_history,
            },
        )

    if work_dir is not None:
        assemble(
            {
                "codegen_files": files,
                "validation_status": validation_status,
                "visual_composite": composite_score,
                "correction_iterations": iterations,
                "syntax_repairs": syntax_repairs,
            },
            output_dir=str(work_dir / uir_path.stem),
        )

    if on_stage is not None:
        on_stage(
            "assembly",
            {
                "output_dir": str(work_dir / uir_path.stem) if work_dir is not None else None,
                "files": sorted(files.keys()),
            },
        )

    elapsed_s = round(time.perf_counter() - started, 4)
    return {
        "sample": uir_path.name,
        "arm": arm,
        "compiled": compiled,
        "validation_status": validation_status,
        "syntax_repairs": syntax_repairs,
        "files_generated": len(files),
        "generation_failures": len(gen_failures),
        "generation_errors": dict(gen_failures),
        "ssim": ssim_score,
        "cw_ssim": cw_ssim_score,
        "element_match": element_match_score,
        "lpips": lpips_score,
        "clip": clip_score,
        "dreamsim": dreamsim_score,
        "composite": composite_score,
        "mirror_score": mirror_score,
        "iterations": iterations,
        "render_history": render_history,
        "latency_s": elapsed_s,
        "render_error": render_error,
    }


def evaluate_one_uir(*args, **kwargs) -> Dict[str, Any]:
    """Synchronous wrapper around ``evaluate_one_uir_async``."""
    return asyncio.run(evaluate_one_uir_async(*args, **kwargs))
