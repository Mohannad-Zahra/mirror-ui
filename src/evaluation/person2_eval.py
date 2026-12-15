"""
ISSUE-045: Person 2 evaluation harness (Compilation Pass Rate & visual scores).

Runs the Pipeline 2 evaluation helper across `tests/fixtures/uir_samples/`
and writes `eval_results/person2_eval.json`.

Usage:
    python -m src.evaluation.person2_eval --mock-llm --out eval_results/person2_eval.json
    python -m src.evaluation.person2_eval --profile laptop --render --out eval_results/person2_eval.json
"""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from configs.config import RAG_VISUAL_RERANK_ENABLED
from configs.profiles import get_profile
from src.codegen.rag.embeddings import get_embedder
from src.codegen.rag.retrieval import RAGRetrievalTool
from src.codegen.rag.store import PatternStore
from src.codegen.visual_metrics import build_deep_metrics
from src.evaluation._pipeline2_helper import evaluate_one_uir_async


def _mean_non_null(values: List[Optional[float]]) -> Optional[float]:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def _find_paired_image(uir_path: Path, images_dir: Optional[Path]) -> Optional[Path]:
    if images_dir is None:
        return None
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        cand = images_dir / f"{uir_path.stem}{ext}"
        if cand.exists():
            return cand
    return None


def _load_eval_pairs(
    uir_dir: Path,
    images_dir: Optional[Path],
    manifest_path: Optional[Path],
    limit: Optional[int],
) -> List[Tuple[Path, Optional[Path]]]:
    pairs: List[Tuple[Path, Optional[Path]]] = []
    if manifest_path is not None:
        entries = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for entry in entries:
            uir_val = entry.get("uir") or entry.get("path") or entry.get("annotation")
            if not uir_val:
                continue
            img_val = entry.get("image")
            pairs.append((Path(uir_val), Path(img_val) if img_val else None))
    else:
        for uir_path in sorted(Path(uir_dir).glob("*.json")):
            pairs.append((uir_path, _find_paired_image(uir_path, images_dir)))

    if limit is not None:
        pairs = pairs[:limit]
    if not pairs:
        source = manifest_path if manifest_path is not None else uir_dir
        raise ValueError(f"No UIR JSON files found in {source}")
    return pairs


async def run_person2_eval_async(
    uir_dir: Path = Path("tests/fixtures/uir_samples"),
    *,
    profile_name: Optional[str] = None,
    mock_llm: bool = False,
    use_rag: bool = True,
    use_loops: bool = True,
    render: bool = False,
    images_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    deep_metrics: Optional[Any] = None,
    enable_deep_metrics: bool = False,
    device: Optional[str] = None,
    validator: Optional[Any] = None,
    limit: Optional[int] = None,
    visual_rerank: Optional[bool] = None,
) -> Dict[str, Any]:
    eval_pairs = _load_eval_pairs(uir_dir, images_dir, manifest_path, limit)

    profile = None if mock_llm else get_profile(profile_name)
    resolved_deep = deep_metrics
    if resolved_deep is None and enable_deep_metrics:
        resolved_deep = build_deep_metrics(device=device)
    retrieval_tool: Optional[RAGRetrievalTool] = None
    rerank_enabled = RAG_VISUAL_RERANK_ENABLED if visual_rerank is None else bool(visual_rerank)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        if use_rag:
            embedder = get_embedder("hash" if mock_llm else None)
            store = PatternStore(persist_dir=tmp_path / "rag_store", embedder=embedder)
            store.build(reset=True)
            clip_encoder = getattr(resolved_deep, "encode_clip_image", None)
            retrieval_tool = RAGRetrievalTool(
                store,
                visual_rerank=rerank_enabled,
                clip_encoder=clip_encoder,
            )

        sample_results: List[Dict[str, Any]] = []
        for uir_path, paired_img in eval_pairs:
            res = await evaluate_one_uir_async(
                uir_path,
                profile=profile,
                mock_llm=mock_llm,
                use_rag=use_rag,
                use_loops=use_loops,
                render=render,
                input_image=paired_img,
                retrieval_tool=retrieval_tool,
                visual_rerank=rerank_enabled,
                deep_metrics=resolved_deep,
                validator=validator,
                work_dir=tmp_path / "work",
            )
            sample_results.append(res)

    n = len(sample_results)
    validated = [r for r in sample_results if r["compiled"] is not None]
    cpr = round(sum(1 for r in validated if r["compiled"]) / len(validated), 4) if validated else None
    mean_ssim = _mean_non_null([r.get("ssim") for r in sample_results])
    mean_cwssim = _mean_non_null([r.get("cw_ssim") for r in sample_results])
    mean_clip = _mean_non_null([r.get("clip") for r in sample_results])
    mean_lpips = _mean_non_null([r.get("lpips") for r in sample_results])
    mean_dreamsim = _mean_non_null([r.get("dreamsim") for r in sample_results])
    mean_element_match = _mean_non_null([r.get("element_match") for r in sample_results])

    return {
        "sample_count": n,
        "compilation_pass_rate": cpr,
        "mean_ssim": mean_ssim,
        "mean_cwssim": mean_cwssim,
        "mean_clip_score": mean_clip,
        "mean_lpips": mean_lpips,
        "mean_dreamsim": mean_dreamsim,
        "mean_element_match": mean_element_match,
        "mean_latency_s": round(sum(r["latency_s"] for r in sample_results) / n, 4),
        "sample_results": sample_results,
    }


def run_person2_eval(*args, **kwargs) -> Dict[str, Any]:
    return asyncio.run(run_person2_eval_async(*args, **kwargs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Pipeline 2 CodeGen quality (ISSUE-045).")
    parser.add_argument("--uir-dir", type=Path, default=Path("tests/fixtures/uir_samples"))
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--no-rag", action="store_true")
    parser.add_argument("--no-loops", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--enable-deep-metrics", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("eval_results/person2_eval.json"))
    args = parser.parse_args()

    report = run_person2_eval(
        args.uir_dir,
        profile_name=args.profile,
        mock_llm=args.mock_llm,
        use_rag=not args.no_rag,
        use_loops=not args.no_loops,
        render=args.render,
        images_dir=args.images_dir,
        manifest_path=args.manifest,
        enable_deep_metrics=args.enable_deep_metrics,
        device=args.device,
        limit=args.limit,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "sample_results"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
