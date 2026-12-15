"""
ISSUE-049: Benchmark Gate 1 — RAG Embedding Model Evaluation (0.6B vs 4B / 8B).

Evaluates embedders over `tests/fixtures/rag_benchmark_queries.json` against
the Hierarchical UI Pattern Corpus using isolated temporary ChromaDB stores.

Usage:
    python -m src.evaluation.gate1_embeddings --embedders hash --out eval_results/gate1.json --md-out docs/benchmarks/gate1_embeddings.md
    python -m src.evaluation.gate1_embeddings --embedders qwen3-0.6b --device cpu --out eval_results/gate1_0.6b.json
    python -m src.evaluation.gate1_embeddings --embedders qwen3-4b qwen3-8b --device cuda --out eval_results/gate1_gpu.json
"""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.codegen.rag.embeddings import get_embedder
from src.codegen.rag.retrieval import RAGRetrievalTool
from src.codegen.rag.store import PatternStore


def _peak_rss_mb() -> Optional[float]:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def compute_retrieval_metrics(
    queries: Sequence[Dict[str, Any]],
    retrieved_ids_per_query: Sequence[Sequence[str]],
) -> Dict[str, float]:
    """Compute Recall@3 and Mean Reciprocal Rank (MRR) over benchmark queries."""
    if not queries:
        return {"recall_at_3": 0.0, "mrr": 0.0}

    hits_at_3 = 0
    rr_sum = 0.0
    for q, got in zip(queries, retrieved_ids_per_query):
        expected = set(q.get("expected_ids") or [])
        top3 = list(got)[:3]
        if expected & set(top3):
            hits_at_3 += 1
        for rank, pid in enumerate(top3, start=1):
            if pid in expected:
                rr_sum += 1.0 / rank
                break

    n = len(queries)
    return {
        "recall_at_3": round(hits_at_3 / n, 4),
        "mrr": round(rr_sum / n, 4),
    }


def apply_gate1_decision(arms: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Gate 1 decision rule:
    Retain `qwen3-0.6b` (CPU) as universal default if Recall@3 is within <= 0.03
    of `qwen3-8b`; otherwise recommend `qwen3-4b` for `--profile benchmark`.
    """
    by_spec = {a["embedder"]: a for a in arms}
    r_06 = by_spec.get("qwen3-0.6b")
    r_8b = by_spec.get("qwen3-8b")
    if r_06 is None or r_8b is None:
        return {
            "status": "pending_remote_gpu_arms",
            "selected_default": "qwen3-0.6b",
            "reason": "Full Gate 1 decision requires both qwen3-0.6b and qwen3-8b measurements (>= 24 GB VRAM for 8B FP16).",
        }

    delta = round(r_8b["recall_at_3"] - r_06["recall_at_3"], 4)
    if delta <= 0.03:
        return {
            "status": "decided",
            "selected_default": "qwen3-0.6b",
            "recall_gap_vs_8b": delta,
            "reason": f"qwen3-0.6b Recall@3 is within {delta:.4f} (<= 0.03) of qwen3-8b; retaining CPU 0.6B default.",
        }
    return {
        "status": "decided",
        "selected_default": "qwen3-4b (benchmark) / qwen3-0.6b (laptop)",
        "recall_gap_vs_8b": delta,
        "reason": f"qwen3-0.6b trails qwen3-8b by {delta:.4f} (> 0.03); promote qwen3-4b for --profile benchmark.",
    }


def benchmark_embedder(
    spec: str,
    queries: Sequence[Dict[str, Any]],
    *,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an isolated ChromaDB PatternStore for `spec` and run all queries."""
    resolved_device = device or os.environ.get("MIRROR_UI_EMBEDDER_DEVICE") or "cpu"
    cuda_active = False
    if resolved_device.startswith("cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                cuda_active = True
        except Exception:
            cuda_active = False

    embedder = get_embedder(spec, device=resolved_device)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        store = PatternStore(persist_dir=Path(tmp_dir) / "chroma", embedder=embedder)
        store.build(reset=True)
        tool = RAGRetrievalTool(store, top_k=3)

        retrieved_ids: List[List[str]] = []
        latencies_ms: List[float] = []
        for q in queries:
            t0 = time.perf_counter()
            res = tool.retrieve(
                q["query"],
                top_k=3,
                level=q.get("level"),
                ui_type=q.get("ui_type"),
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            retrieved_ids.append([h["id"] for h in res.get("results", [])])

    metrics = compute_retrieval_metrics(queries, retrieved_ids)
    peak_vram_mb: Optional[float] = 0.0 if resolved_device == "cpu" else None
    if cuda_active:
        import torch
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    return {
        "embedder": spec,
        "device": resolved_device,
        "query_count": len(queries),
        "recall_at_3": metrics["recall_at_3"],
        "mrr": metrics["mrr"],
        "mean_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 3),
        "peak_rss_mb": _peak_rss_mb(),
        "peak_vram_mb": peak_vram_mb,
    }


def render_gate1_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Benchmark Gate 1: RAG Embedding Model Evaluation (`ISSUE-049`)",
        "",
        f"- **Query Set:** `{report.get('queries_path', 'tests/fixtures/rag_benchmark_queries.json')}` ({report.get('query_count', 0)} queries across `page_shell`, `section`, `component`)",
        "- **Decision Rule:** Retain `qwen3-0.6b` (CPU) as universal default if `Recall@3` is within `<= 3%` (`0.03`) of `qwen3-8b`; otherwise promote `qwen3-4b` for `--profile benchmark`.",
        "",
        "## Observed Results",
        "",
        "| Embedder | Device | Recall@3 | MRR | Mean Query Latency (ms) | Peak RSS (MB) | Peak VRAM (MB) |",
        "|---|---|---|---|---|---|---|",
    ]
    observed = {a["embedder"]: a for a in report.get("arms", [])}
    for arm in report.get("arms", []):
        rss = f"{arm['peak_rss_mb']:.1f}" if arm.get("peak_rss_mb") is not None else "N/A"
        vram = f"{arm['peak_vram_mb']:.1f}" if arm.get("peak_vram_mb") is not None else "N/A"
        lines.append(
            f"| `{arm['embedder']}` | `{arm['device']}` | {arm['recall_at_3']:.4f} | {arm['mrr']:.4f} | "
            f"{arm['mean_latency_ms']:.3f} | {rss} | {vram} |"
        )
    for pending, tier in (("qwen3-0.6b", "CPU"), ("qwen3-4b", ">= 16 GB VRAM"), ("qwen3-8b", ">= 24 GB VRAM")):
        if pending not in observed:
            lines.append(f"| `{pending}` | `{tier}` | Pending | Pending | Pending | Pending | Pending |")

    decision = report.get("decision", {})
    lines.extend([
        "",
        "## Gate 1 Status",
        "",
        f"- **Status:** `{decision.get('status', 'pending_remote_gpu_arms')}`",
        f"- **Active Default (`configs/config.py`):** `{decision.get('selected_default', 'qwen3-0.6b')}`",
        f"- **Notes:** {decision.get('reason', '')}",
        "",
        "## Reproducible Commands",
        "",
        "```bash",
        "# Smoke check (deterministic HashEmbedder)",
        "python -m src.evaluation.gate1_embeddings --embedders hash --out eval_results/gate1_smoke.json --md-out docs/benchmarks/gate1_embeddings.md",
        "# CPU baseline",
        "python -m src.evaluation.gate1_embeddings --embedders qwen3-0.6b --device cpu --out eval_results/gate1_0.6b.json",
        "# Benchmark GPU arms (>= 16 GB VRAM for 4B; >= 24 GB VRAM for 8B FP16)",
        "python -m src.evaluation.gate1_embeddings --embedders qwen3-4b qwen3-8b --device cuda --out eval_results/gate1_gpu.json",
        "```",
    ])
    return "\n".join(lines) + "\n"


def run_gate1(
    queries_path: Path = Path("tests/fixtures/rag_benchmark_queries.json"),
    embedders: Sequence[str] = ("hash",),
    device: Optional[str] = None,
) -> Dict[str, Any]:
    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    arms = [benchmark_embedder(spec, queries, device=device) for spec in embedders]
    return {
        "queries_path": str(queries_path).replace("\\", "/"),
        "query_count": len(queries),
        "arms": arms,
        "decision": apply_gate1_decision(arms),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Gate 1 RAG embeddings (ISSUE-049).")
    parser.add_argument("--queries", type=Path, default=Path("tests/fixtures/rag_benchmark_queries.json"))
    parser.add_argument("--embedders", nargs="+", default=["hash"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--from-json", nargs="+", type=Path, default=None, help="Merge existing per-arm JSON files.")
    parser.add_argument("--out", type=Path, default=Path("eval_results/gate1.json"))
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args()

    if args.from_json:
        merged_arms: List[Dict[str, Any]] = []
        seen = set()
        for jp in args.from_json:
            data = json.loads(jp.read_text(encoding="utf-8"))
            for arm in data.get("arms", []):
                if arm["embedder"] not in seen:
                    merged_arms.append(arm)
                    seen.add(arm["embedder"])
        report = {
            "queries_path": str(args.queries).replace("\\", "/"),
            "query_count": merged_arms[0]["query_count"] if merged_arms else 0,
            "arms": merged_arms,
            "decision": apply_gate1_decision(merged_arms),
        }
    else:
        report = run_gate1(args.queries, embedders=args.embedders, device=args.device)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_gate1_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
