"""
Multi-dimensional harness evaluation CLI and deterministic failure taxonomy.

Usage:
    python -m src.evaluation.harness_eval --split dev --arm 0 --profile laptop
    python -m src.evaluation.harness_eval --split dev --arm 1 --profile benchmark --output-dir eval_results/harness_ablations
"""

import argparse
import asyncio
import inspect
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from configs.profiles import get_profile
from src.evaluation._pipeline2_helper import evaluate_one_uir_async

DEFAULT_SPLITS_FILE = Path("tests/fixtures/harness_splits.json")
DEFAULT_OUTPUT_DIR = Path("eval_results/harness_ablations")

FAILURE_TAXONOMY: Tuple[str, ...] = (
    "VLM_MISSED_ELEMENT",
    "OCR_MISSED_TEXT",
    "UIR_FLAT_COLLAPSE",
    "UIR_MISSING_STYLE",
    "UIR_MISSING_SPACING_BOUNDS",
    "SLM_TRUNCATION",
    "SLM_SYNTAX_ERROR",
    "SLM_UNRESOLVED_IMPORT",
    "SLM_BAD_LUCIDE_ICON",
    "RUNTIME_BLANK_PAGE",
    "LAYOUT_HORIZONTAL_STRETCH",
    "COLOR_MISMATCH",
    "MISSING_TEXT",
)


def classify_failures(sample_record: Mapping[str, Any]) -> List[str]:
    """Deterministically classify a sample evaluation record into taxonomy labels."""
    labels: List[str] = []

    def _add(label: str) -> None:
        if label not in labels:
            labels.append(label)

    # 1. VLM_MISSED_ELEMENT
    recall_50 = sample_record.get("recall_at_50")
    if recall_50 is not None and float(recall_50) < 0.70:
        _add("VLM_MISSED_ELEMENT")
    elif sample_record.get("vlm_missed_elements"):
        _add("VLM_MISSED_ELEMENT")

    # 2. OCR_MISSED_TEXT
    ocr_recall = sample_record.get("ocr_recall")
    if ocr_recall is not None and float(ocr_recall) < 0.80:
        _add("OCR_MISSED_TEXT")
    elif sample_record.get("ocr_missed_texts"):
        _add("OCR_MISSED_TEXT")

    # 3. UIR_FLAT_COLLAPSE
    uir_depth = sample_record.get("uir_depth")
    uir_node_count = sample_record.get("uir_node_count")
    if sample_record.get("uir_flat_collapse"):
        _add("UIR_FLAT_COLLAPSE")
    elif uir_depth is not None and uir_node_count is not None:
        if int(uir_node_count) >= 4 and int(uir_depth) <= 2:
            _add("UIR_FLAT_COLLAPSE")

    # 4. UIR_MISSING_STYLE
    style_bg_cov = sample_record.get("style_background_coverage")
    if sample_record.get("uir_missing_style"):
        _add("UIR_MISSING_STYLE")
    elif style_bg_cov is not None and float(style_bg_cov) < 0.25:
        _add("UIR_MISSING_STYLE")

    # 5. UIR_MISSING_SPACING_BOUNDS
    missing_bounds = sample_record.get("uir_missing_bounds_count")
    if sample_record.get("uir_missing_spacing_bounds"):
        _add("UIR_MISSING_SPACING_BOUNDS")
    elif missing_bounds is not None and int(missing_bounds) > 0:
        _add("UIR_MISSING_SPACING_BOUNDS")

    # Gather text blobs for codegen/error inspection
    validation_status = str(sample_record.get("validation_status") or "").lower()
    render_error = str(sample_record.get("render_error") or "").lower()
    console_errors = " ".join(str(e).lower() for e in (sample_record.get("console_errors") or ()))
    gen_errors_raw = sample_record.get("generation_errors") or {}
    if isinstance(gen_errors_raw, Mapping):
        gen_errors = " ".join(str(v).lower() for v in gen_errors_raw.values())
    else:
        gen_errors = str(gen_errors_raw).lower()
    syntax_errors_raw = sample_record.get("syntax_errors") or ()
    syntax_errors = " ".join(str(e).lower() for e in syntax_errors_raw)
    combined_errors = " ".join([validation_status, render_error, console_errors, gen_errors, syntax_errors])

    # 6. SLM_TRUNCATION
    if sample_record.get("slm_truncated") or any(
        tok in combined_errors for tok in ("truncat", "unexpected end of input", "unterminated", "max_tokens")
    ):
        _add("SLM_TRUNCATION")

    # 7. SLM_SYNTAX_ERROR
    compiled = sample_record.get("compiled")
    if (
        sample_record.get("slm_syntax_error")
        or validation_status in ("syntax_failed", "needs_repair")
        or (compiled is False and validation_status not in ("missing_entrypoint", "validator_unavailable"))
        or "syntaxerror" in combined_errors
    ):
        _add("SLM_SYNTAX_ERROR")

    # 8. SLM_UNRESOLVED_IMPORT
    if sample_record.get("slm_unresolved_import") or any(
        tok in combined_errors
        for tok in ("failed to resolve import", "cannot find module", "unresolved import", "does not provide an export")
    ):
        _add("SLM_UNRESOLVED_IMPORT")

    # 9. SLM_BAD_LUCIDE_ICON
    if sample_record.get("slm_bad_lucide_icon") or (
        "lucide-react" in combined_errors
        and any(tok in combined_errors for tok in ("export", "not exported", "undefined", "invalid icon"))
    ):
        _add("SLM_BAD_LUCIDE_ICON")

    # 10. RUNTIME_BLANK_PAGE
    if sample_record.get("is_blank_page") or "nothing rendered" in render_error or "blank" in render_error:
        _add("RUNTIME_BLANK_PAGE")

    # 11. LAYOUT_HORIZONTAL_STRETCH
    stretch_violations = sample_record.get("stretch_violations") or ()
    if len(stretch_violations) > 0:
        _add("LAYOUT_HORIZONTAL_STRETCH")

    # 12. COLOR_MISMATCH
    color_sim = sample_record.get("color_sim")
    if color_sim is not None and float(color_sim) < 0.55:
        _add("COLOR_MISMATCH")

    # 13. MISSING_TEXT
    text_recall = sample_record.get("text_recall")
    missing_texts = sample_record.get("missing_texts") or ()
    if (text_recall is not None and float(text_recall) < 0.80) or len(missing_texts) > 0:
        _add("MISSING_TEXT")

    return labels


def load_split_manifest(splits_file: Path, split: str) -> List[Dict[str, Any]]:
    data = json.loads(Path(splits_file).read_text(encoding="utf-8"))
    splits = data.get("splits", {})
    if split not in splits:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(splits.keys())}")
    entries = splits[split]
    if not isinstance(entries, list):
        raise ValueError(f"Split {split!r} in {splits_file} must be a list")
    return entries


def _cache_path(output_dir: Path, split: str, arm: int) -> Path:
    return Path(output_dir) / f"cache_{split}_arm{arm}.jsonl"


def load_cached_results(cache_file: Path) -> Dict[str, Dict[str, Any]]:
    if not cache_file.exists():
        return {}
    cached: Dict[str, Dict[str, Any]] = {}
    for line in cache_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        sid = row.get("id") or row.get("sample")
        if sid:
            cached[str(sid)] = row
    return cached


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def _supports_arm_kwarg() -> bool:
    sig = inspect.signature(evaluate_one_uir_async)
    return "arm" in sig.parameters


def _mean_present(rows: Sequence[Mapping[str, Any]], key: str) -> Optional[float]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


async def run_harness_eval_async(
    *,
    split: str,
    arm: int,
    profile_name: str,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    splits_file: Path = DEFAULT_SPLITS_FILE,
    frontier_path: Optional[Path] = None,
    mock_llm: bool = False,
    render: bool = False,
    resume: bool = True,
) -> Dict[str, Any]:
    entries = load_split_manifest(splits_file, split)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(out_dir, split, arm)
    frontier_file = frontier_path or (out_dir / "frontier.jsonl")

    cached = load_cached_results(cache_file) if resume else {}
    profile = get_profile(profile_name)
    pass_arm = _supports_arm_kwarg()

    results: List[Dict[str, Any]] = []
    skipped_pending = 0
    for entry in entries:
        sid = str(entry["id"])
        if resume and sid in cached:
            results.append(cached[sid])
            continue

        uir_val = entry.get("uir")
        image_val = entry.get("image")
        if not uir_val or not Path(uir_val).exists():
            rec: Dict[str, Any] = {
                "id": sid,
                "split": split,
                "arm": arm,
                "profile": profile_name,
                "status": "Pending",
                "reason": "no_uir_fixture",
                "image": image_val,
                "gt_annotation": entry.get("gt_annotation"),
                "failure_labels": [],
            }
            skipped_pending += 1
            results.append(rec)
            append_jsonl(cache_file, rec)
            continue

        kwargs: Dict[str, Any] = {
            "profile": profile,
            "mock_llm": mock_llm,
            "render": render,
            "input_image": Path(image_val) if image_val else None,
            "work_dir": out_dir / f"work_{split}_arm{arm}",
        }
        if pass_arm:
            kwargs["arm"] = arm

        raw = await evaluate_one_uir_async(Path(uir_val), **kwargs)
        rec = {
            "id": sid,
            "split": split,
            "arm": arm,
            "profile": profile_name,
            "status": "completed",
            **raw,
        }
        rec["failure_labels"] = classify_failures(rec)
        results.append(rec)
        append_jsonl(cache_file, rec)

    completed = [r for r in results if r.get("status") == "completed"]
    failure_counts: Dict[str, int] = {}
    for r in completed:
        for lbl in r.get("failure_labels") or ():
            failure_counts[lbl] = failure_counts.get(lbl, 0) + 1

    status = "completed" if (entries and len(completed) == len(entries)) else "Pending"
    summary: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split": split,
        "arm": arm,
        "profile": profile_name,
        "status": status,
        "sample_count": len(entries),
        "completed_count": len(completed),
        "pending_count": len(entries) - len(completed) if entries else 0,
        "mean_ssim": _mean_present(completed, "ssim"),
        "mean_color_sim": _mean_present(completed, "color_sim"),
        "mean_text_f1": _mean_present(completed, "text_f1"),
        "mean_composite": _mean_present(completed, "composite"),
        "mean_mirror_score": _mean_present(completed, "mirror_score"),
        "failure_counts": dict(sorted(failure_counts.items())),
    }
    append_jsonl(frontier_file, summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Multi-dimensional Mirror-UI harness evaluation.")
    parser.add_argument("--split", choices=("dev", "val", "test"), required=True)
    parser.add_argument("--arm", type=int, choices=(0, 1, 2, 3), required=True)
    parser.add_argument("--profile", choices=("laptop", "benchmark"), required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--splits-file", type=Path, default=DEFAULT_SPLITS_FILE)
    parser.add_argument("--frontier-path", type=Path, default=None)
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    summary = asyncio.run(
        run_harness_eval_async(
            split=args.split,
            arm=args.arm,
            profile_name=args.profile,
            output_dir=args.output_dir,
            splits_file=args.splits_file,
            frontier_path=args.frontier_path,
            mock_llm=args.mock_llm,
            render=args.render,
            resume=not args.no_resume,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
