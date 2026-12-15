"""
ISSUE-046 (#47): Pipeline 1 integration runner on RICO samples (Stages 1-7 -> UIR).

Runs `src.vision.pipeline.run_pipeline` across up to `limit` images from a RICO
manifest, validates each generated `ui_tree.json` via `ingest_ui_tree()`, checks
non-root element counts and thresholds (100% schema valid, >= 80% with >= 1
non-root element), and updates the marked RICO section in `docs/integration_test_results.md`.

Usage:
    python -m src.evaluation.integration_rico --manifest data/rico/manifest.json --limit 20
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.codegen.ingestion import UIRValidationError, ingest_ui_tree
from src.vision.pipeline import run_pipeline

BEGIN_RICO_MARKER = "<!-- BEGIN_RICO_INTEGRATION -->"
END_RICO_MARKER = "<!-- END_RICO_INTEGRATION -->"
DEFAULT_MD_PATH = Path("docs/integration_test_results.md")


def upsert_marked_section(
    md_path: Path,
    begin_marker: str,
    end_marker: str,
    body: str,
    *,
    title: str = "# Integration Test Results",
) -> None:
    """Insert or replace a marker-delimited section in a Markdown report."""
    md_path = Path(md_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    block = f"{begin_marker}\n{body.strip()}\n{end_marker}\n"

    if not md_path.exists():
        md_path.write_text(f"{title}\n\n{block}", encoding="utf-8")
        return

    existing = md_path.read_text(encoding="utf-8")
    pattern = re.compile(
        re.escape(begin_marker) + r".*?" + re.escape(end_marker) + r"\n?",
        flags=re.DOTALL,
    )
    if pattern.search(existing):
        updated = pattern.sub(block, existing, count=1)
    else:
        sep = "\n\n" if existing.strip() else ""
        updated = existing.rstrip() + sep + block
    md_path.write_text(updated, encoding="utf-8")


def _count_non_root_elements(root: Dict[str, Any]) -> int:
    """Count all descendant nodes under the root container."""
    children = list(root.get("children") or [])
    total = 0
    stack = list(children)
    while stack:
        node = stack.pop()
        total += 1
        stack.extend(node.get("children") or [])
    return total


def _format_rico_markdown(report: Dict[str, Any]) -> str:
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        "## Pipeline 1: Stage 1-7 Integration on RICO (`#47`)",
        "",
        f"- **Status:** {status}",
        f"- **Samples Evaluated:** {report['evaluated_count']} (requested limit: {report['limit']})",
        f"- **Schema Valid:** {report['schema_valid_count']}/{report['evaluated_count']} ({report['schema_valid_rate']:.1%})",
        f"- **Non-Root Elements (>= 1):** {report['non_empty_count']}/{report['evaluated_count']} ({report['non_empty_rate']:.1%})",
        f"- **Mean Latency:** {report['mean_latency_s']:.3f}s",
        "",
        "| Sample ID | Schema Valid | Top-Level Children | Total Non-Root Elements | Latency (s) | Error |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for item in report["sample_results"]:
        err = item["error"] or "-"
        lines.append(
            f"| `{item['id']}` | {'Yes' if item['schema_valid'] else 'No'} | "
            f"{item['top_level_children']} | {item['non_root_elements']} | "
            f"{item['latency_s']:.3f} | {err} |"
        )
    return "\n".join(lines)


def run_rico_integration(
    manifest_path: Path,
    *,
    limit: int = 20,
    output_dir: Path = Path("eval_results/integration_rico"),
    md_path: Optional[Path] = DEFAULT_MD_PATH,
    vlm_engine: Optional[Any] = None,
    run_ocr: bool = False,
) -> Dict[str, Any]:
    """Run Stages 1-7 on up to `limit` RICO manifest entries and validate UIRs."""
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"Expected JSON list in manifest: {manifest_path}")

    selected = entries[:limit] if limit is not None else entries
    if not selected:
        raise ValueError(f"No entries found in manifest: {manifest_path}")

    sample_results: List[Dict[str, Any]] = []
    for idx, entry in enumerate(selected):
        sample_id = str(entry.get("id") or f"rico_{idx:03d}")
        image_path = Path(entry["image"])
        sample_out = output_dir / sample_id
        started = time.perf_counter()

        schema_valid = False
        top_level_children = 0
        non_root_elements = 0
        uir_path: Optional[str] = None
        error: Optional[str] = None

        try:
            res = run_pipeline(
                input_file_path=str(image_path),
                output_dir=str(sample_out),
                vlm_engine=vlm_engine,
                save_debug_image=False,
                run_ocr=run_ocr,
            )
            uir_path = res.get("uir_path")
            if not uir_path:
                raise FileNotFoundError("run_pipeline did not return uir_path")
            doc = ingest_ui_tree(uir_path)
            schema_valid = True
            root = doc["root"]
            top_level_children = len(root.get("children") or [])
            non_root_elements = _count_non_root_elements(root)
        except (UIRValidationError, Exception) as exc:
            error = f"{type(exc).__name__}: {exc}"

        elapsed_s = round(time.perf_counter() - started, 4)
        sample_results.append({
            "id": sample_id,
            "image": str(image_path),
            "uir_path": uir_path,
            "schema_valid": schema_valid,
            "top_level_children": top_level_children,
            "non_root_elements": non_root_elements,
            "has_non_root_element": top_level_children >= 1,
            "latency_s": elapsed_s,
            "error": error,
        })

    evaluated_count = len(sample_results)
    schema_valid_count = sum(1 for r in sample_results if r["schema_valid"])
    non_empty_count = sum(1 for r in sample_results if r["schema_valid"] and r["has_non_root_element"])
    schema_valid_rate = round(schema_valid_count / evaluated_count, 4)
    non_empty_rate = round(non_empty_count / evaluated_count, 4)
    mean_latency_s = round(sum(r["latency_s"] for r in sample_results) / evaluated_count, 4)

    passed = (schema_valid_count == evaluated_count) and (non_empty_rate >= 0.80)

    report: Dict[str, Any] = {
        "issue": "#47",
        "limit": limit,
        "evaluated_count": evaluated_count,
        "schema_valid_count": schema_valid_count,
        "schema_valid_rate": schema_valid_rate,
        "non_empty_count": non_empty_count,
        "non_empty_rate": non_empty_rate,
        "mean_latency_s": mean_latency_s,
        "thresholds": {
            "schema_valid_rate": 1.0,
            "non_empty_rate": 0.80,
        },
        "passed": passed,
        "sample_results": sample_results,
    }

    if md_path is not None:
        upsert_marked_section(
            Path(md_path),
            BEGIN_RICO_MARKER,
            END_RICO_MARKER,
            _format_rico_markdown(report),
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RICO Stage 1-7 integration test (#47).")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to RICO manifest JSON")
    parser.add_argument("--limit", type=int, default=20, help="Maximum number of RICO images to run")
    parser.add_argument("--output-dir", type=Path, default=Path("eval_results/integration_rico"))
    parser.add_argument("--out", type=Path, default=Path("eval_results/integration_rico.json"))
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_PATH)
    parser.add_argument("--run-ocr", action="store_true", help="Enable Stage 2B PaddleOCR")
    args = parser.parse_args()

    report = run_rico_integration(
        args.manifest,
        limit=args.limit,
        output_dir=args.output_dir,
        md_path=args.md_out,
        run_ocr=args.run_ocr,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "sample_results"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
