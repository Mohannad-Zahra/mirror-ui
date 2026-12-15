"""
ISSUE-047 (#48): Pipeline 2 integration runner on Design2Code (UIR -> App.jsx).

Reuses `run_person2_eval_async` across up to `limit` UIR samples from a
manifest, checks #48 thresholds (>= 10 samples completed without crashing and
Compilation Pass Rate >= 0.50), and updates the marked D2C section in
`docs/integration_test_results.md`.

Usage:
    python -m src.evaluation.integration_d2c --manifest eval_results/paired_manifest.json --limit 10
"""

import argparse
import asyncio
import inspect
import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.evaluation.integration_rico import DEFAULT_MD_PATH, upsert_marked_section
from src.evaluation.person2_eval import run_person2_eval_async

BEGIN_D2C_MARKER = "<!-- BEGIN_D2C_INTEGRATION -->"
END_D2C_MARKER = "<!-- END_D2C_INTEGRATION -->"


def _fmt_metric(value: Optional[float]) -> str:
    return f"{value:.4f}" if value is not None else "N/A"


def _format_d2c_markdown(report: Dict[str, Any]) -> str:
    status = "PASS" if report["passed"] else "FAIL"
    cpr = report.get("compilation_pass_rate")
    cpr_str = f"{cpr:.1%}" if cpr is not None else "N/A"
    lines = [
        "## Pipeline 2: UIR -> App.jsx Integration on Design2Code (`#48`)",
        "",
        f"- **Status:** {status}",
        f"- **Profile:** `{report['profile']}` (mock_llm={report['mock_llm']}, render={report['render']})",
        f"- **Samples Completed:** {report['sample_count']} (requested limit: {report['limit']})",
        f"- **Compilation Pass Rate (CPR):** {cpr_str} (threshold: >= 50.0%)",
        f"- **Mean CW-SSIM:** {_fmt_metric(report.get('mean_cwssim'))}",
        f"- **Mean CLIP:** {_fmt_metric(report.get('mean_clip_score'))}",
        f"- **Mean SSIM:** {_fmt_metric(report.get('mean_ssim'))}",
        f"- **Mean Latency:** {_fmt_metric(report.get('mean_latency_s'))}s",
        "",
        "| Sample | Compiled | Status | Files | CW-SSIM | CLIP | Latency (s) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for item in report.get("sample_results", []):
        compiled = item.get("compiled")
        compiled_str = "Yes" if compiled is True else ("No" if compiled is False else "N/A")
        lines.append(
            f"| `{item['sample']}` | {compiled_str} | `{item.get('validation_status')}` | "
            f"{item.get('files_generated', 0)} | {_fmt_metric(item.get('cw_ssim'))} | "
            f"{_fmt_metric(item.get('clip'))} | {_fmt_metric(item.get('latency_s'))} |"
        )
    return "\n".join(lines)


async def run_d2c_integration_async(
    manifest_path: Path,
    *,
    limit: int = 10,
    profile_name: str = "benchmark",
    mock_llm: bool = False,
    render: bool = True,
    enable_deep_metrics: bool = True,
    device: str = "cpu",
    validator: Optional[Any] = None,
    retrieval_tool: Optional[Any] = None,
    md_path: Optional[Path] = DEFAULT_MD_PATH,
) -> Dict[str, Any]:
    """Run Pipeline 2 evaluation on Design2Code manifest entries and check #48 thresholds."""
    manifest_path = Path(manifest_path)

    eval_kwargs: Dict[str, Any] = {
        "profile_name": profile_name,
        "mock_llm": mock_llm,
        "use_rag": True,
        "use_loops": True,
        "render": render,
        "manifest_path": manifest_path,
        "enable_deep_metrics": enable_deep_metrics,
        "device": device,
        "validator": validator,
        "limit": limit,
    }
    if retrieval_tool is not None and "retrieval_tool" in inspect.signature(run_person2_eval_async).parameters:
        eval_kwargs["retrieval_tool"] = retrieval_tool

    eval_report = await run_person2_eval_async(**eval_kwargs)
    sample_count = int(eval_report.get("sample_count", 0))
    cpr = eval_report.get("compilation_pass_rate")
    passed = (sample_count >= 10) and (cpr is not None and float(cpr) >= 0.50)

    report: Dict[str, Any] = {
        "issue": "#48",
        "limit": limit,
        "profile": profile_name,
        "mock_llm": mock_llm,
        "render": render,
        "thresholds": {
            "min_samples": 10,
            "compilation_pass_rate": 0.50,
        },
        "passed": passed,
        **eval_report,
    }

    if md_path is not None:
        upsert_marked_section(
            Path(md_path),
            BEGIN_D2C_MARKER,
            END_D2C_MARKER,
            _format_d2c_markdown(report),
        )

    return report


def run_d2c_integration(
    manifest_path: Path,
    *,
    limit: int = 10,
    profile_name: str = "benchmark",
    mock_llm: bool = False,
    render: bool = True,
    enable_deep_metrics: bool = True,
    device: str = "cpu",
    validator: Optional[Any] = None,
    retrieval_tool: Optional[Any] = None,
    md_path: Optional[Path] = DEFAULT_MD_PATH,
) -> Dict[str, Any]:
    """Synchronous wrapper around `run_d2c_integration_async`."""
    return asyncio.run(
        run_d2c_integration_async(
            manifest_path,
            limit=limit,
            profile_name=profile_name,
            mock_llm=mock_llm,
            render=render,
            enable_deep_metrics=enable_deep_metrics,
            device=device,
            validator=validator,
            retrieval_tool=retrieval_tool,
            md_path=md_path,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Design2Code Pipeline 2 integration test (#48).")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to D2C UIR manifest JSON")
    parser.add_argument("--limit", type=int, default=10, help="Maximum number of D2C samples to run")
    parser.add_argument("--profile", type=str, default="benchmark", choices=["laptop", "benchmark"])
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic mock LLM responses")
    parser.add_argument("--no-render", action="store_true", help="Skip Playwright rendering")
    parser.add_argument("--no-deep-metrics", action="store_true", help="Skip CW-SSIM/CLIP/LPIPS metrics")
    parser.add_argument("--device", type=str, default="cpu", help="Device for deep metrics (cpu or cuda)")
    parser.add_argument("--out", type=Path, default=Path("eval_results/integration_d2c.json"))
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_PATH)
    args = parser.parse_args()

    report = run_d2c_integration(
        args.manifest,
        limit=args.limit,
        profile_name=args.profile,
        mock_llm=args.mock_llm,
        render=not args.no_render,
        enable_deep_metrics=not args.no_deep_metrics,
        device=args.device,
        md_path=args.md_out,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "sample_results"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
