"""
ISSUE-016: Containment threshold calibration script (RICO).

Usage:
    python -m src.calibration.containment --rico-dir data/rico/semantic_annotations --samples 200
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

from src.calibration.rico import iter_rico_trees, tree_edit_distance
from src.vision.stage4_containment import build_containment_tree

DEFAULT_GRID = (0.70, 0.75, 0.80, 0.85, 0.90)


def _node_count(node) -> int:
    total, stack = 0, [node]
    while stack:
        cur = stack.pop()
        total += 1
        stack.extend(cur.children)
    return total


def calibrate_containment(
    rico_dir: Path,
    samples: int = 200,
    thresholds: Sequence[float] = DEFAULT_GRID,
) -> Dict:
    dataset = list(iter_rico_trees(rico_dir, limit=samples))
    if not dataset:
        raise ValueError(f"No valid RICO JSON samples found in {rico_dir}")

    results: List[Dict] = []
    for thr in thresholds:
        teds: List[float] = []
        norm_teds: List[float] = []
        for elements, gt_tree, norm_size in dataset:
            pred = build_containment_tree(elements, norm_size, threshold=thr)
            d = tree_edit_distance(pred, gt_tree)
            teds.append(d)
            norm_teds.append(d / max(1, _node_count(gt_tree)))
        results.append(
            {
                "threshold": thr,
                "mean_ted": round(sum(teds) / len(teds), 4),
                "mean_norm_ted": round(sum(norm_teds) / len(norm_teds), 4),
                "samples": len(dataset),
            }
        )

    best = min(results, key=lambda r: (r["mean_ted"], abs(r["threshold"] - 0.80)))
    return {"best_threshold": best["threshold"], "table": results}


def format_markdown_table(report: Dict) -> str:
    lines = [
        "| Threshold | Mean TED | Mean Norm TED | Samples |",
        "|---|---|---|---|",
    ]
    for row in report["table"]:
        lines.append(
            f"| {row['threshold']:.2f} | {row['mean_ted']:.4f} | "
            f"{row['mean_norm_ted']:.4f} | {row['samples']} |"
        )
    lines.append(f"\nBest threshold: `{report['best_threshold']:.2f}`")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Stage 4 CONTAINMENT_THRESHOLD on RICO.")
    parser.add_argument("--rico-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("docs/calibration/containment.json"))
    args = parser.parse_args()

    report = calibrate_containment(args.rico_dir, samples=args.samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(format_markdown_table(report))


if __name__ == "__main__":
    main()
