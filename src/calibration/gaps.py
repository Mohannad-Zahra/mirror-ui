"""
ISSUE-019: Gap label calibration script (RICO).

Usage:
    python -m src.calibration.gaps --rico-dir data/rico/semantic_annotations --samples 200
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.calibration.rico import iter_rico_trees
from src.vision.stage5_layout import classify_direction, mean_gap_px

MAX_HIST_PX = 200


def jenks_breaks_from_histogram(counts: np.ndarray, k: int = 4) -> Tuple[int, ...]:
    """
    Compute ``k - 1`` optimal 1D natural break thresholds (Jenks) over a
    non-negative integer histogram ``counts[0..M]``.
    """
    n_bins = len(counts)
    # Prefix sums for O(1) weighted SSE on any bin interval [i, j].
    xs = np.arange(n_bins, dtype=np.float64)
    w = counts.astype(np.float64)
    pw = np.concatenate([[0.0], np.cumsum(w)])
    px = np.concatenate([[0.0], np.cumsum(w * xs)])
    px2 = np.concatenate([[0.0], np.cumsum(w * xs * xs)])

    def sse(i: int, j: int) -> float:
        wt = pw[j + 1] - pw[i]
        if wt <= 0.0:
            return 0.0
        s1 = px[j + 1] - px[i]
        s2 = px2[j + 1] - px2[i]
        return max(0.0, float(s2 - (s1 * s1) / wt))

    dp = np.full((k + 1, n_bins), np.inf)
    back = np.zeros((k + 1, n_bins), dtype=int)

    for j in range(n_bins):
        dp[1, j] = sse(0, j)

    for c in range(2, k + 1):
        for j in range(c - 1, n_bins):
            best_val = np.inf
            best_i = c - 1
            for i in range(c - 1, j + 1):
                val = dp[c - 1, i - 1] + sse(i, j)
                if val < best_val:
                    best_val = val
                    best_i = i
            dp[c, j] = best_val
            back[c, j] = best_i

    breaks: List[int] = []
    cur = n_bins - 1
    for c in range(k, 1, -1):
        split = int(back[c, cur])
        breaks.append(split)
        cur = split - 1
    breaks.reverse()
    return tuple(breaks)


def collect_rico_gaps(rico_dir: Path, samples: int = 200) -> Tuple[List[float], int]:
    """Collect mean gap (px, normalized space) for all GT parents with >= 2 children."""
    gaps: List[float] = []
    sample_count = 0
    for _, gt_tree, _ in iter_rico_trees(rico_dir, limit=samples):
        sample_count += 1
        stack = [gt_tree]
        while stack:
            node = stack.pop()
            if len(node.children) >= 2:
                boxes = [c.bounds for c in node.children]
                direction = classify_direction(boxes)
                g = mean_gap_px(boxes, direction)
                if g is not None:
                    gaps.append(g)
            stack.extend(node.children)
    return gaps, sample_count


def calibrate_gaps(rico_dir: Path, samples: int = 200) -> Dict:
    gaps, sample_count = collect_rico_gaps(rico_dir, samples=samples)
    if not gaps:
        raise ValueError(f"No multi-child containers found in {rico_dir}")

    hist = np.zeros(MAX_HIST_PX + 1, dtype=int)
    for g in gaps:
        b = min(MAX_HIST_PX, max(0, int(round(g))))
        hist[b] += 1

    breaks = jenks_breaks_from_histogram(hist, k=4)
    return {
        "samples": sample_count,
        "container_count": len(gaps),
        "thresholds_px": list(breaks),
        "histogram_0_to_200px": hist.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Stage 5 GAP_THRESHOLDS_PX on RICO.")
    parser.add_argument("--rico-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("docs/calibration/gaps.json"))
    args = parser.parse_args()

    report = calibrate_gaps(args.rico_dir, samples=args.samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Samples: {report['samples']}, Containers: {report['container_count']}")
    print(f"Calibrated GAP_THRESHOLDS_PX: {tuple(report['thresholds_px'])}")


if __name__ == "__main__":
    main()
