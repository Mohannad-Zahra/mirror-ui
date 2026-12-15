"""
ISSUE-050: Benchmark Gate 2 — Model Tiering & Routing Ablation (3B vs 7B vs Hybrid).

Evaluates four configurations over the same UIR test split:
  (A) 3B one-shot            (`laptop` profile, no RAG, no validation/visual loops)
  (B) 3B + RAG + Loops       (`laptop` profile)
  (C) 7B + RAG + Loops       (`benchmark` profile with light roles overridden to 7B)
  (D) Hybrid 3B/7B + RAG     (`benchmark` profile as-is: 3B naming/leaf + 7B rest)

Usage:
    python -m src.evaluation.gate2_model_routing --mock-llm --out eval_results/gate2_smoke.json --md-out docs/benchmarks/gate2_model_routing.md
"""

import argparse
import asyncio
import json
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Optional, Sequence

from configs.profiles import (
    BENCHMARK_MODEL_HEAVY,
    ServingProfile,
    get_profile,
)
from src.codegen.rag.embeddings import get_embedder
from src.codegen.rag.retrieval import RAGRetrievalTool
from src.codegen.rag.store import PatternStore
from src.codegen.visual_metrics import build_deep_metrics
from src.evaluation._pipeline2_helper import evaluate_one_uir_async
from src.evaluation.person2_eval import _load_eval_pairs, _mean_non_null


def _query_gpu_vram_mb() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
        return max(vals) if vals else None
    except Exception:
        return None


def build_gate2_arm_config(arm_id: str) -> Dict[str, Any]:
    """
    Build the exact ServingProfile and RAG/loop toggles for Gate 2 arms A-D.
    Note: `get_profile('benchmark')` already defines Hybrid (D).
    """
    arm = arm_id.upper()
    if arm == "A":
        return {
            "arm": "A",
            "label": "3B one-shot (no RAG, no loops)",
            "profile": get_profile("laptop"),
            "use_rag": False,
            "use_loops": False,
        }
    if arm == "B":
        return {
            "arm": "B",
            "label": "3B + RAG + Loops (--profile laptop)",
            "profile": get_profile("laptop"),
            "use_rag": True,
            "use_loops": True,
        }
    if arm == "C":
        base = get_profile("benchmark")
        all_heavy = MappingProxyType({
            role: replace(route, model=BENCHMARK_MODEL_HEAVY)
            for role, route in base.routes.items()
        })
        all_7b = replace(base, name="benchmark-all-7b", routes=all_heavy)
        return {
            "arm": "C",
            "label": "7B + RAG + Loops (all-7B override)",
            "profile": all_7b,
            "use_rag": True,
            "use_loops": True,
        }
    if arm == "D":
        return {
            "arm": "D",
            "label": "Hybrid 3B naming/leaf + 7B rest (--profile benchmark)",
            "profile": get_profile("benchmark"),
            "use_rag": True,
            "use_loops": True,
        }
    raise ValueError(f"Unknown Gate 2 arm {arm_id!r}; expected A, B, C, or D")


async def run_gate2_ablation_async(
    uir_dir: Path = Path("tests/fixtures/uir_samples"),
    *,
    arms: Sequence[str] = ("A", "B", "C", "D"),
    mock_llm: bool = False,
    render: bool = False,
    images_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    deep_metrics: Optional[Any] = None,
    enable_deep_metrics: bool = False,
    device: Optional[str] = None,
    validator: Optional[Any] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    eval_pairs = _load_eval_pairs(uir_dir, images_dir, manifest_path, limit)
    resolved_deep = deep_metrics
    if resolved_deep is None and enable_deep_metrics:
        resolved_deep = build_deep_metrics(device=device)

    arm_reports: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        embedder = get_embedder("hash" if mock_llm else None)
        store = PatternStore(persist_dir=tmp_path / "rag_store", embedder=embedder)
        store.build(reset=True)
        retrieval_tool = RAGRetrievalTool(store)

        for arm_id in arms:
            cfg = build_gate2_arm_config(arm_id)
            sample_rows: List[Dict[str, Any]] = []
            for uir_path, paired_img in eval_pairs:
                row = await evaluate_one_uir_async(
                    uir_path,
                    profile=cfg["profile"],
                    mock_llm=mock_llm,
                    use_rag=cfg["use_rag"],
                    use_loops=cfg["use_loops"],
                    render=render,
                    input_image=paired_img,
                    retrieval_tool=retrieval_tool if cfg["use_rag"] else None,
                    deep_metrics=resolved_deep,
                    validator=validator,
                    work_dir=tmp_path / f"work_{cfg['arm']}",
                )
                sample_rows.append(row)

            n = len(sample_rows)
            validated = [r for r in sample_rows if r["compiled"] is not None]
            cpr = round(sum(1 for r in validated if r["compiled"]) / len(validated), 4) if validated else None
            arm_reports.append({
                "arm": cfg["arm"],
                "label": cfg["label"],
                "mode": "mock-llm" if mock_llm else "live",
                "sample_count": n,
                "compilation_pass_rate": cpr,
                "mean_ssim": _mean_non_null([r.get("ssim") for r in sample_rows]),
                "mean_cwssim": _mean_non_null([r.get("cw_ssim") for r in sample_rows]),
                "mean_element_match": _mean_non_null([r.get("element_match") for r in sample_rows]),
                "mean_clip": _mean_non_null([r.get("clip") for r in sample_rows]),
                "mean_dreamsim": _mean_non_null([r.get("dreamsim") for r in sample_rows]),
                "mean_latency_s": round(sum(r["latency_s"] for r in sample_rows) / n, 4),
                "peak_vram_mb": None if mock_llm else _query_gpu_vram_mb(),
            })

    return {
        "uir_dir": str(manifest_path or uir_dir).replace("\\", "/"),
        "sample_count": len(eval_pairs),
        "mode": "mock-llm" if mock_llm else "live",
        "arms": arm_reports,
    }


def run_gate2_ablation(*args, **kwargs) -> Dict[str, Any]:
    return asyncio.run(run_gate2_ablation_async(*args, **kwargs))


def render_gate2_markdown(report: Dict[str, Any]) -> str:
    mode = report.get("mode", "mock-llm")
    lines = [
        "# Benchmark Gate 2: Model Tiering & Routing Ablation (`ISSUE-050`)",
        "",
        f"- **Dataset:** `{report.get('uir_dir')}` ({report.get('sample_count', 0)} UIR samples)",
        f"- **Execution Mode:** `{mode}`",
        "- **Profile Mapping (`configs/profiles.py`):**",
        "  - `(A)` `laptop` profile with RAG + repair/correction loops disabled (`3B one-shot`)",
        "  - `(B)` `laptop` profile with RAG + loops enabled (`3B + RAG + Loops`)",
        "  - `(C)` `benchmark` profile with `component_naming` and `codegen_leaf` overridden to `BENCHMARK_MODEL_HEAVY` (`all-7B`)",
        "  - `(D)` `benchmark` profile as-is (`Hybrid`: `3B` naming/leaf + `7B` shell/planner/repair/correction)",
        "",
        "## Recorded Run Summary",
        "",
        "| Arm | Configuration | Mode | CPR | Mean SSIM | Mean CW-SSIM | Element Match | CLIP | DreamSim | Mean Latency (s) | Peak VRAM (MB) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in report.get("arms", []):
        fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "N/A"
        lines.append(
            f"| `{arm['arm']}` | {arm['label']} | `{arm['mode']}` | {fmt(arm['compilation_pass_rate'])} | "
            f"{fmt(arm['mean_ssim'])} | {fmt(arm.get('mean_cwssim'))} | {fmt(arm['mean_element_match'])} | "
            f"{fmt(arm['mean_clip'])} | {fmt(arm['mean_dreamsim'])} | {arm['mean_latency_s']:.4f} | {fmt(arm['peak_vram_mb'])} |"
        )
    lines.extend([
        "",
        "## Gate 2 Status",
        "",
        "- Live `(B)` requires a running `--profile laptop` Ollama endpoint (`qwen2.5-coder:3b`), and live `(C)`/`(D)` require a `>= 16 GB VRAM` vLLM server serving `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` + `Qwen/Qwen2.5-Coder-3B-Instruct`.",
        "- Live Ollama 3B + vLLM 7B-AWQ (`>= 16 GB VRAM`) + paired Design2Code runs are still required before locking `configs/profiles.py` defaults.",
        "",
        "## Reproducible Commands",
        "",
        "```bash",
        "# Harness smoke check (mock LLM)",
        "python -m src.evaluation.gate2_model_routing --mock-llm --out eval_results/gate2_smoke.json --md-out docs/benchmarks/gate2_model_routing.md",
        "# Live GPU run against Design2Code / paired PNGs",
        "python -m src.evaluation.gate2_model_routing --uir-dir tests/fixtures/uir_samples --images-dir <ref_pngs> --render --out eval_results/gate2_live.json --md-out docs/benchmarks/gate2_model_routing.md",
        "```",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Gate 2 model routing ablation (ISSUE-050).")
    parser.add_argument("--uir-dir", type=Path, default=Path("tests/fixtures/uir_samples"))
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--arms", nargs="+", default=["A", "B", "C", "D"])
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--enable-deep-metrics", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("eval_results/gate2.json"))
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args()

    report = run_gate2_ablation(
        args.uir_dir,
        arms=args.arms,
        mock_llm=args.mock_llm,
        render=args.render,
        images_dir=args.images_dir,
        manifest_path=args.manifest,
        enable_deep_metrics=args.enable_deep_metrics,
        device=args.device,
        limit=args.limit,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_gate2_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
