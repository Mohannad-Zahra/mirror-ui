"""
Ablation for the Stage 2A CV refinement (``src/vision/stage2a_cv_refine.py``).

ScreenVLM runs **once** per image; the same raw detections are then scored two ways against the
RICO semantic annotations (class-agnostic Hungarian IoU, the same matcher as ISSUE-025):

    A  VLM only
    B  VLM + CV refinement (recover / snap / relabel)

so the two arms differ in nothing but the refinement. Nothing here is estimated: every number in
the report is computed by this run, and ``--limit`` is recorded in the output.

    python -m src.evaluation.cv_refine_ablation --manifest data/rico/manifest.json --limit 100 \
        --device cuda --out eval_results/cv_refine_ablation.json \
        --md-out docs/benchmarks/cv_refine_ablation.md
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.common.types import BoundingBox
from src.evaluation.stage2a_iou import (
    _find_paired_image,
    _load_gt_from_annotation,
    _scale_pred_boxes_to_norm,
    match_predictions_to_gt,
)
from src.vision.stage2a_cv_refine import refine_elements
from src.vision.stage2a_vlm import ScreenVLMInference, infer_elements

Boxes = List[Tuple[str, BoundingBox]]


def _aggregate(per_sample: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    gt_ious: List[float] = []
    tp = n_gt = n_pred = 0
    for row in per_sample:
        gt_ious.extend(row["gt_ious"])
        tp += row["tp_50"]
        n_gt += row["n_gt"]
        n_pred += row["n_pred"]
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "mean_iou": round(float(np.mean(gt_ious)), 4) if gt_ious else 0.0,
        "precision_at_50": round(precision, 4),
        "recall_at_50": round(recall, 4),
        "f1_at_50": round(f1, 4),
        "predictions": n_pred,
        "ground_truth": n_gt,
    }


def run_ablation(
    samples: Sequence[Tuple[str, Path, Path]],
    vlm_engine: Any,
    *,
    progress: bool = True,
) -> Dict[str, Any]:
    rows_a: List[Dict[str, Any]] = []
    rows_b: List[Dict[str, Any]] = []
    totals = defaultdict(int)
    started = time.monotonic()

    for idx, (sample_id, ann_path, image_path) in enumerate(samples, start=1):
        loaded = _load_gt_from_annotation(ann_path)
        if loaded is None:
            continue
        gt_boxes, norm_size = loaded
        res = infer_elements(str(image_path), vlm_engine=vlm_engine)
        if res.status != "success":
            totals["failed_inference"] += 1
            continue

        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        refined, report = refine_elements(res.elements, rgb)
        totals["cv_added"] += report.added
        totals["cv_relabeled"] += report.relabeled
        totals["cv_snapped"] += report.snapped

        arms = (("A", res.elements, rows_a), ("B", refined, rows_b))
        for _, elements, sink in arms:
            preds: Boxes = _scale_pred_boxes_to_norm(
                [(e.type, e.bounds) for e in elements], image_path, res, norm_size
            )
            sink.append(match_predictions_to_gt(gt_boxes, preds, iou_threshold=0.50))
        totals["evaluated"] += 1

        if progress:
            a, b = rows_a[-1], rows_b[-1]
            print(
                f"[cv_refine_ablation] [{idx}/{len(samples)}] id={sample_id} "
                f"gt={a['n_gt']} pred A/B={a['n_pred']}/{b['n_pred']} "
                f"tp50 A/B={a['tp_50']}/{b['tp_50']} (+{report.added} added, "
                f"{report.relabeled} relabeled, {report.snapped} snapped) "
                f"[{time.monotonic() - started:.0f}s]",
                flush=True,
            )

    return {
        "sample_count": totals["evaluated"],
        "failed_inference_count": totals["failed_inference"],
        "vlm_only": _aggregate(rows_a),
        "vlm_plus_cv": _aggregate(rows_b),
        "cv_totals": {
            "added": totals["cv_added"],
            "relabeled": totals["cv_relabeled"],
            "snapped": totals["cv_snapped"],
        },
    }


def render_markdown(report: Mapping[str, Any], *, limit: int, device: str) -> str:
    a, b = report["vlm_only"], report["vlm_plus_cv"]
    rows = []
    for key, label in (
        ("mean_iou", "Mean IoU (per GT box)"),
        ("precision_at_50", "Precision @ IoU 0.5"),
        ("recall_at_50", "Recall @ IoU 0.5"),
        ("f1_at_50", "F1 @ IoU 0.5"),
        ("predictions", "Predicted boxes"),
    ):
        rows.append(f"| {label} | {a[key]} | {b[key]} |")
    return "\n".join(
        [
            "# Stage 2A CV Refinement Ablation",
            "",
            f"Live run: ScreenVLM on `{device}`, RICO samples requested={limit}, "
            f"evaluated={report['sample_count']}, failed inference={report['failed_inference_count']}.",
            f"Ground-truth boxes: {a['ground_truth']}.",
            "",
            "| Metric | A: VLM only | B: VLM + CV refine |",
            "| --- | --- | --- |",
            *rows,
            "",
            f"CV stage totals: {report['cv_totals']['added']} boxes added, "
            f"{report['cv_totals']['relabeled']} relabeled, {report['cv_totals']['snapped']} snapped.",
            "",
        ]
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2A CV refinement ablation on RICO.")
    parser.add_argument("--manifest", type=Path, default=Path("data/rico/manifest.json"))
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=Path("eval_results/cv_refine_ablation.json"))
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))[: args.limit]
    samples: List[Tuple[str, Path, Path]] = []
    for item in manifest:
        ann = Path(item["annotation"])
        img = Path(item["image"])
        if not img.exists():
            found = _find_paired_image(ann, img.parent)
            if found is None:
                continue
            img = found
        samples.append((str(item["id"]), ann, img))

    engine = ScreenVLMInference(device=args.device)
    report = run_ablation(samples, engine)
    report["config"] = {"limit": args.limit, "device": args.device, "manifest": str(args.manifest)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown(report, limit=args.limit, device=args.device)
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
