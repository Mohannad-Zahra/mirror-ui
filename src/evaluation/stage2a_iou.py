"""
ISSUE-025: IoU evaluation harness for Stage 2A UI element detection.

Supports:
- Live Stage 2A evaluation on paired images + RICO annotations (--images-dir or --manifest)
- Offline prediction evaluation (--predictions) against RICO or UIR-style GT annotations

Usage:
    python -m src.evaluation.stage2a_iou --rico-dir data/rico/semantic_annotations --images-dir <dir> --samples 100
    python -m src.evaluation.stage2a_iou --rico-dir data/rico/semantic_annotations --predictions preds.json
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from configs.config import MAX_IMAGE_DIMENSION, UI_TYPE_VOCABULARY
from src.calibration.rico import load_rico_sample
from src.common.types import BoundingBox, EnrichedUIElement
from src.vision.geometry import iou
from src.vision.stage2a_vlm import create_default_vlm_engine, infer_elements, map_screentag_label

# Exact class IDs from creative-graphic-design/Rico + string componentLabel variants
RICO_ID_TO_NAME: Dict[str, str] = {
    "0": "Text",
    "1": "Image",
    "2": "Icon",
    "3": "Text Button",
    "4": "List Item",
    "5": "Input",
    "6": "Background Image",
    "7": "Card",
    "8": "Web View",
    "9": "Radio Button",
    "10": "Drawer",
    "11": "Checkbox",
    "12": "Advertisement",
    "13": "Modal",
    "14": "Pager Indicator",
    "15": "Slider",
    "16": "On/Off Switch",
    "17": "Button Bar",
    "18": "Toolbar",
    "19": "Number Stepper",
    "20": "Multi-Tab",
    "21": "Date Picker",
    "22": "Map View",
    "23": "Video",
    "24": "Bottom Navigation",
}

RICO_TO_UIR_TYPE: Dict[str, str] = {
    "text": "text_block",
    "image": "image",
    "icon": "icon",
    "text button": "button",
    "list item": "container",
    "input": "input",
    "edittext": "input",
    "background image": "image",
    "card": "card",
    "web view": "section",
    "radio button": "radio",
    "drawer": "sidebar",
    "checkbox": "checkbox",
    "advertisement": "container",
    "modal": "modal",
    "pager indicator": "navbar",
    "slider": "input",
    "on/off switch": "switch",
    "button bar": "navbar",
    "toolbar": "navbar",
    "number stepper": "input",
    "multi-tab": "tab",
    "date picker": "select",
    "map view": "image",
    "video": "image",
    "bottom navigation": "navbar",
    "group": "container",
}


def normalize_rico_type(raw_label: str) -> str:
    """Map a RICO integer ID or componentLabel string into UI_TYPE_VOCABULARY."""
    key = str(raw_label).strip()
    if key in RICO_ID_TO_NAME:
        key = RICO_ID_TO_NAME[key]
    lowered = key.lower()
    if lowered in RICO_TO_UIR_TYPE:
        return RICO_TO_UIR_TYPE[lowered]
    mapped = map_screentag_label(lowered)
    return mapped if mapped in UI_TYPE_VOCABULARY else "container"


def _box_from_dict(raw: Mapping[str, Any]) -> Optional[BoundingBox]:
    b = raw.get("bounds", raw)
    if not isinstance(b, Mapping):
        return None
    try:
        x = float(b["x"])
        y = float(b["y"])
        w = float(b.get("w", b.get("width")))
        h = float(b.get("h", b.get("height")))
    except (KeyError, TypeError, ValueError):
        return None
    if w <= 0.0 or h <= 0.0:
        return None
    return BoundingBox(x=x, y=y, w=w, h=h)


def match_predictions_to_gt(
    gt_boxes: Sequence[Tuple[str, BoundingBox]],
    pred_boxes: Sequence[Tuple[str, BoundingBox]],
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Class-agnostic Hungarian assignment maximizing total IoU.
    Unmatched GT boxes count as 0.0 IoU in mean_iou and per_type_iou.
    """
    n_gt, n_pred = len(gt_boxes), len(pred_boxes)
    if n_gt == 0 or n_pred == 0:
        return {
            "gt_ious": [0.0] * n_gt,
            "tp_50": 0,
            "n_gt": n_gt,
            "n_pred": n_pred,
            "matches": [],
        }

    iou_mat = np.zeros((n_gt, n_pred), dtype=np.float64)
    for i, (_, g_box) in enumerate(gt_boxes):
        for j, (_, p_box) in enumerate(pred_boxes):
            iou_mat[i, j] = iou(g_box, p_box)

    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    gt_ious = [0.0] * n_gt
    tp_50 = 0
    matches = []
    for r, c in zip(row_ind, col_ind):
        val = float(iou_mat[r, c])
        gt_ious[r] = val
        if val >= iou_threshold:
            tp_50 += 1
        matches.append((int(r), int(c), val))

    return {
        "gt_ious": gt_ious,
        "tp_50": tp_50,
        "n_gt": n_gt,
        "n_pred": n_pred,
        "matches": matches,
    }


def _load_gt_from_annotation(path: Path) -> Optional[Tuple[List[Tuple[str, BoundingBox]], Tuple[int, int]]]:
    rico = load_rico_sample(path)
    if rico is not None:
        elements, _, norm_size = rico
        return [(normalize_rico_type(el.type), el.bounds) for el in elements], norm_size

    data = json.loads(path.read_text(encoding="utf-8"))
    raw_elems = data.get("elements") if isinstance(data, dict) else data
    if not isinstance(raw_elems, list):
        return None
    gt: List[Tuple[str, BoundingBox]] = []
    for item in raw_elems:
        if not isinstance(item, Mapping):
            continue
        box = _box_from_dict(item)
        if box is not None:
            gt.append((normalize_rico_type(str(item.get("type", "container"))), box))
    norm_size = (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION)
    if isinstance(data, dict):
        raw_size = data.get("size")
        if (
            isinstance(raw_size, (list, tuple))
            and len(raw_size) == 2
            and float(raw_size[0]) > 0
            and float(raw_size[1]) > 0
        ):
            norm_size = (int(round(float(raw_size[0]))), int(round(float(raw_size[1]))))
    return (gt, norm_size) if gt else None


def _find_paired_image(ann_path: Path, images_dir: Path) -> Optional[Path]:
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        cand = images_dir / f"{ann_path.stem}{ext}"
        if cand.exists():
            return cand
    return None


def _parse_prediction_list(items: Sequence[Mapping[str, Any]]) -> List[Tuple[str, BoundingBox]]:
    out: List[Tuple[str, BoundingBox]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        box = _box_from_dict(item)
        if box is not None:
            out.append((map_screentag_label(str(item.get("type", "container"))), box))
    return out


def _scale_pred_boxes_to_norm(
    pred_boxes: List[Tuple[str, BoundingBox]],
    image_path: Path,
    res: Any,
    norm_size: Tuple[int, int],
) -> List[Tuple[str, BoundingBox]]:
    if not pred_boxes or norm_size[0] <= 0 or norm_size[1] <= 0:
        return pred_boxes
    raw_size = getattr(res, "image_size", None)
    if (
        not isinstance(raw_size, (tuple, list))
        or len(raw_size) != 2
        or raw_size[0] <= 0
        or raw_size[1] <= 0
    ):
        from PIL import Image

        with Image.open(image_path) as im:
            raw_size = im.size
    raw_w, raw_h = float(raw_size[0]), float(raw_size[1])
    norm_w, norm_h = float(norm_size[0]), float(norm_size[1])
    if raw_w <= 0 or raw_h <= 0 or (int(round(raw_w)), int(round(raw_h))) == (int(norm_w), int(norm_h)):
        return pred_boxes
    sx, sy = norm_w / raw_w, norm_h / raw_h
    return [
        (t, BoundingBox(b.x * sx, b.y * sy, b.w * sx, b.h * sy))
        for t, b in pred_boxes
    ]


def _has_nonempty_background(style_hints: Any) -> bool:
    if isinstance(style_hints, Mapping):
        bg = style_hints.get("background")
    else:
        bg = getattr(style_hints, "background", None)
    return isinstance(bg, str) and bool(bg.strip())


def evaluate_stage2a_iou(
    samples: Sequence[Tuple[str, Path, Optional[Path]]],
    predictions_by_id: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    vlm_engine: Optional[Any] = None,
    progress: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Evaluate Stage 2A bounding-box IoU across samples of (sample_id, annotation_path, image_path).
    """
    all_gt_ious: List[float] = []
    per_type_ious: Dict[str, List[float]] = defaultdict(list)
    per_class_gt: Dict[str, int] = defaultdict(int)
    per_class_tp: Dict[str, int] = defaultdict(int)
    total_tp_50 = 0
    total_class_tp_50 = 0
    total_gt = 0
    total_pred = 0
    total_pred_nodes_for_style = 0
    pred_nodes_with_bg = 0
    evaluated = 0
    failed_samples = 0
    engine = vlm_engine
    show_progress = (predictions_by_id is None) if progress is None else progress
    total_samples = len(samples)
    eval_t0 = time.monotonic()

    if show_progress:
        print(f"[stage2a_iou] Evaluating {total_samples} samples (live VLM inference)...", flush=True)

    for idx, (sample_id, ann_path, image_path) in enumerate(samples, start=1):
        sample_t0 = time.monotonic()
        loaded = _load_gt_from_annotation(ann_path)
        if loaded is None:
            continue
        gt_boxes, norm_size = loaded

        pred_boxes: List[Tuple[str, BoundingBox]] = []
        sample_status = "offline"
        if predictions_by_id is not None:
            raw_preds = predictions_by_id.get(sample_id, [])
            pred_boxes = _parse_prediction_list(raw_preds)
            for item in raw_preds:
                if isinstance(item, Mapping) and _box_from_dict(item) is not None:
                    total_pred_nodes_for_style += 1
                    if _has_nonempty_background(item.get("style_hints")):
                        pred_nodes_with_bg += 1
        elif image_path is not None:
            if engine is None:
                engine = create_default_vlm_engine()
            res = infer_elements(str(image_path), vlm_engine=engine)
            sample_status = res.status
            if res.status != "success":
                failed_samples += 1
            for el in res.elements:
                total_pred_nodes_for_style += 1
                if _has_nonempty_background(getattr(el, "style_hints", None)):
                    pred_nodes_with_bg += 1
            pred_boxes = _scale_pred_boxes_to_norm(
                [(el.type, el.bounds) for el in res.elements],
                image_path,
                res,
                norm_size,
            )
        else:
            continue

        matched = match_predictions_to_gt(gt_boxes, pred_boxes, iou_threshold=0.50)
        for (gt_type, _), gt_iou in zip(gt_boxes, matched["gt_ious"]):
            all_gt_ious.append(gt_iou)
            per_type_ious[gt_type].append(gt_iou)
            per_class_gt[gt_type] += 1
        for r, c, val in matched["matches"]:
            if val >= 0.50:
                gt_type = gt_boxes[r][0]
                pred_type = pred_boxes[c][0]
                if gt_type == pred_type:
                    total_class_tp_50 += 1
                    per_class_tp[gt_type] += 1
        total_tp_50 += matched["tp_50"]
        total_gt += matched["n_gt"]
        total_pred += matched["n_pred"]
        evaluated += 1

        if show_progress:
            sample_dt = time.monotonic() - sample_t0
            elapsed = time.monotonic() - eval_t0
            eta = (elapsed / idx) * (total_samples - idx) if idx > 0 else 0.0
            gt_ious = matched["gt_ious"]
            sample_iou = (sum(gt_ious) / len(gt_ious)) if gt_ious else 0.0
            print(
                f"[stage2a_iou] [{idx}/{total_samples}] id={sample_id} status={sample_status} "
                f"gt={matched['n_gt']} pred={matched['n_pred']} sample_iou={sample_iou:.4f} "
                f"({sample_dt:.1f}s | elapsed={elapsed:.1f}s | eta={eta:.1f}s)",
                flush=True,
            )

    mean_iou = round(sum(all_gt_ious) / len(all_gt_ious), 4) if all_gt_ious else 0.0
    precision_50 = round(total_tp_50 / total_pred, 4) if total_pred > 0 else 0.0
    recall_50 = round(total_tp_50 / total_gt, 4) if total_gt > 0 else 0.0
    f1_50 = (
        round(2 * precision_50 * recall_50 / (precision_50 + recall_50), 4)
        if (precision_50 + recall_50) > 0
        else 0.0
    )
    class_acc_on_matched = (
        round(total_class_tp_50 / total_tp_50, 4) if total_tp_50 > 0 else 0.0
    )
    cls_prec_50 = (total_class_tp_50 / total_pred) if total_pred > 0 else 0.0
    cls_rec_50 = (total_class_tp_50 / total_gt) if total_gt > 0 else 0.0
    class_aware_f1_50 = (
        round(2 * cls_prec_50 * cls_rec_50 / (cls_prec_50 + cls_rec_50), 4)
        if (cls_prec_50 + cls_rec_50) > 0
        else 0.0
    )
    per_class_recall = {
        cls_name: round(per_class_tp.get(cls_name, 0) / gt_cnt, 4)
        for cls_name, gt_cnt in sorted(per_class_gt.items())
        if gt_cnt > 0
    }
    style_bg_coverage = (
        round(pred_nodes_with_bg / total_pred_nodes_for_style, 4)
        if total_pred_nodes_for_style > 0
        else 0.0
    )

    return {
        "mean_iou": mean_iou,
        "per_type_iou": {
            t: round(sum(vals) / len(vals), 4)
            for t, vals in sorted(per_type_ious.items())
        },
        "precision_at_50": precision_50,
        "recall_at_50": recall_50,
        "f1_at_50": f1_50,
        "class_accuracy_on_matched": class_acc_on_matched,
        "class_aware_f1@0.50": class_aware_f1_50,
        "per_class_recall": per_class_recall,
        "style_background_coverage": style_bg_coverage,
        "sample_count": evaluated,
        "failed_inference_count": failed_samples,
    }


def render_stage2a_iou_markdown(report: Mapping[str, Any]) -> str:
    """Render a Stage 2A IoU evaluation report dictionary as Markdown."""
    lines = [
        "# Stage 2A Element Detection IoU Report (`ISSUE-025`)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Samples Evaluated | {report.get('sample_count', 0)} |",
        f"| Failed Inference Samples | {report.get('failed_inference_count', 0)} |",
        f"| Mean IoU | {report.get('mean_iou', 0.0):.4f} |",
        f"| Precision @ IoU 0.50 | {report.get('precision_at_50', 0.0):.4f} |",
        f"| Recall @ IoU 0.50 | {report.get('recall_at_50', 0.0):.4f} |",
        f"| F1 @ IoU 0.50 | {report.get('f1_at_50', 0.0):.4f} |",
        f"| Class Accuracy on Matched | {report.get('class_accuracy_on_matched', 0.0):.4f} |",
        f"| Class-Aware F1 @ IoU 0.50 | {report.get('class_aware_f1@0.50', 0.0):.4f} |",
        f"| Style Background Coverage | {report.get('style_background_coverage', 0.0):.4f} |",
        "",
        "## Per-Type Mean IoU",
        "",
        "| UIR Type | Mean IoU |",
        "|---|---|",
    ]
    per_type = report.get("per_type_iou") or {}
    if per_type:
        for ui_type, val in sorted(per_type.items()):
            lines.append(f"| `{ui_type}` | {float(val):.4f} |")
    else:
        lines.append("| (none) | 0.0000 |")
    lines.append("")
    return "\n".join(lines)


def _load_samples_and_predictions(
    rico_dir: Optional[Path],
    images_dir: Optional[Path],
    manifest: Optional[Path],
    predictions_path: Optional[Path],
    limit: int,
) -> Tuple[List[Tuple[str, Path, Optional[Path]]], Optional[Dict[str, Any]]]:
    predictions_by_id: Optional[Dict[str, Any]] = None
    if predictions_path is not None:
        raw = json.loads(predictions_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "elements" in raw:
            # Single-file format (e.g. tests/fixtures/cards_page_vlm.json)
            predictions_by_id = {"default": raw["elements"]}
        elif isinstance(raw, dict):
            predictions_by_id = raw
        else:
            raise ValueError(f"Unsupported predictions JSON structure in {predictions_path}")

    samples: List[Tuple[str, Path, Optional[Path]]] = []
    if manifest is not None:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        for idx, entry in enumerate(entries[:limit]):
            ann = Path(entry["annotation"])
            img = Path(entry["image"]) if entry.get("image") else None
            sid = str(entry.get("id", ann.stem or f"sample_{idx}"))
            samples.append((sid, ann, img))
    elif rico_dir is not None:
        for ann in sorted(Path(rico_dir).rglob("*.json")):
            img = _find_paired_image(ann, images_dir) if images_dir is not None else None
            if predictions_by_id is None and img is None:
                continue
            sid = ann.stem if (predictions_by_id is None or ann.stem in predictions_by_id) else "default"
            if predictions_by_id is not None and sid not in predictions_by_id:
                continue
            samples.append((sid, ann, img))
            if len(samples) >= limit:
                break
    elif predictions_path is not None:
        # Self-contained fixture run (GT == predictions file unless manifest given)
        samples.append(("default", predictions_path, None))

    return samples, predictions_by_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 2A bounding-box IoU (ISSUE-025).")
    parser.add_argument("--rico-dir", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("eval_results/stage2a_iou.json"))
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args()

    samples, predictions_by_id = _load_samples_and_predictions(
        args.rico_dir, args.images_dir, args.manifest, args.predictions, args.samples
    )
    report = evaluate_stage2a_iou(samples, predictions_by_id=predictions_by_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_stage2a_iou_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
