"""
ISSUE-026: Tree Edit Distance (TED) evaluation harness for Stages 4-6 hierarchy.

Reuses RICO annotation loading and Zhang-Shasha TED from `src.calibration.rico`
and evaluates Stage 4 (containment) + Stage 5 (layout) + Stage 6 (patterns)
against RICO ground-truth view hierarchies.

Usage:
    python -m src.evaluation.hierarchy_ted --rico-dir data/rico/semantic_annotations --samples 200 --out eval_results/stage4_6_ted.json
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from src.calibration.containment import _node_count
from src.calibration.rico import iter_rico_trees, tree_edit_distance
from src.vision.stage4_containment import build_containment_tree
from src.vision.stage5_layout import annotate_layout
from src.vision.stage6_patterns import detect_patterns


def evaluate_hierarchy_ted(rico_dir: Path, samples: int = 200) -> Dict[str, Any]:
    """
    Run Stages 4 -> 5 -> 6 on RICO flat elements and compute mean TED and
    normalized TED against RICO ground-truth hierarchies.
    """
    dataset = list(iter_rico_trees(rico_dir, limit=samples))
    if not dataset:
        raise ValueError(f"No valid RICO JSON samples found in {rico_dir}")

    stage4_teds: List[float] = []
    stage4_norm_teds: List[float] = []
    stage4_6_teds: List[float] = []
    stage4_6_norm_teds: List[float] = []

    for elements, gt_tree, norm_size in dataset:
        gt_nodes = max(1, _node_count(gt_tree))

        stage4_tree = build_containment_tree(elements, norm_size)
        d4 = tree_edit_distance(stage4_tree, gt_tree)
        stage4_teds.append(d4)
        stage4_norm_teds.append(d4 / gt_nodes)

        annotated = annotate_layout(stage4_tree)
        stage6_tree = detect_patterns(annotated)
        d6 = tree_edit_distance(stage6_tree, gt_tree)
        stage4_6_teds.append(d6)
        stage4_6_norm_teds.append(d6 / gt_nodes)

    n = len(dataset)
    return {
        "mean_ted": round(sum(stage4_6_teds) / n, 4),
        "mean_norm_ted": round(sum(stage4_6_norm_teds) / n, 4),
        "stage4_only_mean_ted": round(sum(stage4_teds) / n, 4),
        "stage4_only_mean_norm_ted": round(sum(stage4_norm_teds) / n, 4),
        "sample_count": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 4-6 hierarchy TED on RICO (ISSUE-026).")
    parser.add_argument("--rico-dir", type=Path, default=Path("data/rico/semantic_annotations"))
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("eval_results/stage4_6_ted.json"))
    args = parser.parse_args()

    report = evaluate_hierarchy_ted(args.rico_dir, samples=args.samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
