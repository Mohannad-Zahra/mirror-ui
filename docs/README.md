# Project Documentation

This directory contains the unified specification, brand and architectural SVGs, evaluation logs, and contract schemas for **Mirror-UI**:

- [`Project Vision/MIRROR_UI_UNIFIED_SPEC.md`](Project%20Vision/MIRROR_UI_UNIFIED_SPEC.md): Unified Business Requirements Document (BRD) & Technical Architecture Specification.
- [`architecture/`](architecture/):
  - [`mirror_ui_architecture.svg`](architecture/mirror_ui_architecture.svg): Warm-editorial end-to-end architecture SVG covering Pipeline 1, Frozen UIR v1.0.0 Contract, and Pipeline 2.
  - [`structural_signature_spec.md`](architecture/structural_signature_spec.md): Structural signature DFS encoding specification (ref: `ISSUE-002`).
  - [`codegen_fanout.md`](architecture/codegen_fanout.md): Top-down fan-out/fan-in code generation, assembly rules and concurrency caps (ref: `ISSUE-034`).
  - [`codegen_syntax_gate.md`](architecture/codegen_syntax_gate.md): Babel gate, error classification, auto-fixes and the LLM repair loop (ref: `ISSUE-035`/`ISSUE-036`).
  - [`codegen_render.md`](architecture/codegen_render.md): Booting Vite for a generated project and render verification (ref: `ISSUE-038`).
  - [`codegen_output.md`](architecture/codegen_output.md): Output assembly specification.
- [`assets/`](assets/):
  - [`mirror_ui_logo.svg`](assets/mirror_ui_logo.svg): Standalone Mirror-UI circular emblem with vertical terracotta mirror axis.
  - [`mirror_ui_banner.svg`](assets/mirror_ui_banner.svg): README hero banner matching the warm-editorial presentation design system.
  - [`meta_harness_loop.svg`](assets/meta_harness_loop.svg): Trace-driven Meta-Harness evolution loop and verified progression chart.
  - [`remote_gpu_topology.svg`](assets/remote_gpu_topology.svg): Local CPU + Google Colab/Kaggle GPU tunnel topology diagram.
  - [`demo_live_studio.png`](assets/demo_live_studio.png): Live Studio screenshot from `src/demo/app.py`.
  - [`demo_architecture_xray.png`](assets/demo_architecture_xray.png): Architecture & Live X-Ray screenshot from `src/demo/app.py`.
- [`guides/`](guides/):
  - [`serving_profiles.md`](guides/serving_profiles.md): Runtime profiles, `.env` auto-loading, remote cloud GPU offloading, per-agent model routing, and troubleshooting (ref: `ISSUE-032`).
  - [`observability.md`](guides/observability.md): OpenTelemetry tracing and span conventions (ref: `ISSUE-044`).
- [`evaluation/`](evaluation/):
  - [`harness_evolution_log.md`](evaluation/harness_evolution_log.md): Meta-Harness Iterations 1-5 dev and unseen validation results.
  - [`evaluation_results.md`](evaluation/evaluation_results.md): Stage 2A CV evaluation results.
  - [`evaluation_results_codegen.md`](evaluation/evaluation_results_codegen.md): Pipeline 2 codegen evaluation and gate results.
  - [`vlm_selection_and_finetuning.md`](evaluation/vlm_selection_and_finetuning.md): Stage 2A VLM selection and fine-tuning comparison (ref: `ISSUE-027`).
  - [`calibration_results.md`](evaluation/calibration_results.md): RICO containment and gap calibration results.
  - [`us03_test_report.md`](evaluation/us03_test_report.md): US-03 test and verification report (Stages 3-7).
- [`planning/github_issues_backlog.md`](planning/github_issues_backlog.md): Approved GitHub Issues Backlog.
- [`schemas/`](schemas/): UIR JSON schema (`ui_tree.schema.json`) and contract examples (ref: `ISSUE-001`).
- [`calibration/`](calibration/): Calibration artifacts.
- [`benchmarks/`](benchmarks/): Benchmark Gate 1 and Gate 2 reports.
- **Entry Points & Shared Contracts**:
  - [`../src/common/env.py`](../src/common/env.py): Zero-dependency `.env` auto-loader used by CLI and Gradio entry points.
  - [`../src/demo/app.py`](../src/demo/app.py): Interactive 2-page warm-editorial Gradio portfolio studio.
  - [`../notebooks/remote_model_server.ipynb`](../notebooks/remote_model_server.ipynb): Unified Google Colab / Kaggle FastAPI GPU server with `cloudflared` tunnel.
  - [`../src/common/types.py`](../src/common/types.py) (re-exported by [`../src/types.py`](../src/types.py)): Shared UIR dataclasses aligned with `ui_tree.schema.json`.
  - [`../configs/config.py`](../configs/config.py): Central configuration constants (model IDs, resolution caps, thresholds, label vocabularies).
