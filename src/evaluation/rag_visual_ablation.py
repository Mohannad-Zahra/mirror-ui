"""
Before/after ablation harness for the conditional RAG visual re-ranker (#52).

Runs ``run_person2_eval_async`` twice on the same manifest/dataset:
  1. Baseline: ``visual_rerank=False`` (text-only RAG)
  2. Treatment: ``visual_rerank=True`` (CLIP visual re-ranking on screenshot modality)

Writes structured JSON results and a Markdown comparison table.
"""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.evaluation.person2_eval import run_person2_eval_async


def _fmt(val: Optional[float]) -> str:
    return f"{val:.4f}" if isinstance(val, (int, float)) else "N/A"


def _delta(before: Optional[float], after: Optional[float]) -> str:
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        return f"{after - before:+.4f}"
    return "N/A"


def format_ablation_markdown(report: Dict[str, Any]) -> str:
    """Format before/after comparison metrics as a Markdown report."""
    base = report["baseline"]
    rerank = report["visual_rerank"]
    rows = [
        ("Sample Count", str(base["sample_count"]), str(rerank["sample_count"]), "0"),
        (
            "Compilation Pass Rate (CPR)",
            _fmt(base.get("compilation_pass_rate")),
            _fmt(rerank.get("compilation_pass_rate")),
            _delta(base.get("compilation_pass_rate"), rerank.get("compilation_pass_rate")),
        ),
        (
            "Mean SSIM",
            _fmt(base.get("mean_ssim")),
            _fmt(rerank.get("mean_ssim")),
            _delta(base.get("mean_ssim"), rerank.get("mean_ssim")),
        ),
        (
            "Mean CW-SSIM",
            _fmt(base.get("mean_cwssim")),
            _fmt(rerank.get("mean_cwssim")),
            _delta(base.get("mean_cwssim"), rerank.get("mean_cwssim")),
        ),
        (
            "Mean CLIP Score",
            _fmt(base.get("mean_clip_score")),
            _fmt(rerank.get("mean_clip_score")),
            _delta(base.get("mean_clip_score"), rerank.get("mean_clip_score")),
        ),
        (
            "Mean Latency (s)",
            _fmt(base.get("mean_latency_s")),
            _fmt(rerank.get("mean_latency_s")),
            _delta(base.get("mean_latency_s"), rerank.get("mean_latency_s")),
        ),
    ]
    lines = [
        "# RAG Conditional Visual Re-Ranker Ablation (#52)",
        "",
        f"- Mode: `{'mock-llm' if report.get('mock_llm') else report.get('profile') or 'default'}`",
        f"- Render enabled: `{report.get('render')}`",
        f"- Deep metrics enabled: `{report.get('enable_deep_metrics')}`",
        "",
        "| Metric | Text-Only (`visual_rerank=False`) | Hybrid Visual (`visual_rerank=True`) | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, b_val, r_val, d_val in rows:
        lines.append(f"| {label} | {b_val} | {r_val} | {d_val} |")
    lines.append("")
    return "\n".join(lines)


async def run_visual_ablation_async(
    *,
    uir_dir: Path = Path("tests/fixtures/uir_samples"),
    images_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    profile_name: Optional[str] = None,
    mock_llm: bool = False,
    render: bool = False,
    enable_deep_metrics: bool = False,
    device: Optional[str] = None,
    limit: Optional[int] = None,
    validator: Optional[Any] = None,
    deep_metrics: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run before/after RAG visual re-ranker ablation and return summary dict."""
    common_kwargs: Dict[str, Any] = {
        "uir_dir": uir_dir,
        "images_dir": images_dir,
        "manifest_path": manifest_path,
        "profile_name": profile_name,
        "mock_llm": mock_llm,
        "use_rag": True,
        "render": render,
        "enable_deep_metrics": enable_deep_metrics,
        "device": device,
        "limit": limit,
        "validator": validator,
        "deep_metrics": deep_metrics,
    }
    baseline = await run_person2_eval_async(**common_kwargs, visual_rerank=False)
    reranked = await run_person2_eval_async(**common_kwargs, visual_rerank=True)
    return {
        "profile": profile_name,
        "mock_llm": mock_llm,
        "render": render,
        "enable_deep_metrics": enable_deep_metrics,
        "baseline": {k: v for k, v in baseline.items() if k != "sample_results"},
        "visual_rerank": {k: v for k, v in reranked.items() if k != "sample_results"},
        "baseline_samples": baseline["sample_results"],
        "visual_rerank_samples": reranked["sample_results"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run before/after RAG visual re-ranker ablation (#52)."
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--uir-dir", type=Path, default=Path("tests/fixtures/uir_samples"))
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--enable-deep-metrics", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval_results/rag_visual_ablation.json"),
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("docs/benchmarks/rag_visual_reranker.md"),
    )
    args = parser.parse_args()

    report = asyncio.run(
        run_visual_ablation_async(
            uir_dir=args.uir_dir,
            images_dir=args.images_dir,
            manifest_path=args.manifest,
            profile_name=args.profile,
            mock_llm=args.mock_llm,
            render=args.render,
            enable_deep_metrics=args.enable_deep_metrics,
            device=args.device,
            limit=args.limit,
        )
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_text = format_ablation_markdown(report)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md_text, encoding="utf-8")
    print(json.dumps({"baseline": report["baseline"], "visual_rerank": report["visual_rerank"]}, indent=2))


if __name__ == "__main__":
    main()
