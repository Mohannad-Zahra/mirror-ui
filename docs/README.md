# Project Documentation

This directory contains the unified specification, architectural diagram, and contract schemas for **Mirror-UI**:

- [`Project Vision/MIRROR_UI_UNIFIED_SPEC.md`](Project%20Vision/MIRROR_UI_UNIFIED_SPEC.md): Unified Business Requirements Document (BRD) & Technical Architecture Specification (single source of truth, including 3-Milestone roadmap, User Story map, and Benchmark Decision Gates).
- [`architecture/`](architecture/):
  - [`mirror_ui_architecture.svg`](architecture/mirror_ui_architecture.svg): End-to-end architecture diagram covering Pipeline 1, Frozen UIR Contract, and Pipeline 2.
  - [`structural_signature_spec.md`](architecture/structural_signature_spec.md): Structural signature DFS encoding specification (ref: `ISSUE-002`).
  - [`codegen_fanout.md`](architecture/codegen_fanout.md): Top-down fan-out/fan-in code generation, assembly rules and concurrency caps (ref: `ISSUE-034`).
  - [`codegen_syntax_gate.md`](architecture/codegen_syntax_gate.md): Babel gate, error classification, auto-fixes and the LLM repair loop (ref: `ISSUE-035`/`ISSUE-036`).
  - [`codegen_render.md`](architecture/codegen_render.md): Booting Vite for a generated project, and why a boot that succeeds is not a project that compiles (ref: `ISSUE-038`).
  - [`codegen_output.md`](architecture/codegen_output.md): Output assembly specification.
- [`guides/`](guides/):
  - [`serving_profiles.md`](guides/serving_profiles.md): Runtime profiles, per-agent model routing, server commands and troubleshooting (ref: `ISSUE-032`).
  - [`observability.md`](guides/observability.md): OpenTelemetry tracing and span conventions (ref: `ISSUE-044`).
- [`evaluation/`](evaluation/):
  - [`evaluation_results.md`](evaluation/evaluation_results.md): Stage 2A CV evaluation results.
  - [`evaluation_results_codegen.md`](evaluation/evaluation_results_codegen.md): Pipeline 2 codegen evaluation and gate results.
  - [`vlm_selection_and_finetuning.md`](evaluation/vlm_selection_and_finetuning.md): Stage 2A VLM selection and fine-tuning comparison (ref: `ISSUE-027`).
  - [`calibration_results.md`](evaluation/calibration_results.md): RICO containment and gap calibration results.
  - [`us03_test_report.md`](evaluation/us03_test_report.md): US-03 test and verification report (Stages 3-7).
- [`planning/github_issues_backlog.md`](planning/github_issues_backlog.md): Approved GitHub Issues Backlog.
- [`schemas/`](schemas/): UIR JSON schema (`ui_tree.schema.json`) and contract examples (ref: `ISSUE-001`).
- [`calibration/`](calibration/): Calibration scripts and artifacts.
- [`benchmarks/`](benchmarks/): Benchmark scripts and results.
- **Shared Code Contract & Defaults** (ref: `ISSUE-003`):
  - [`../src/common/types.py`](../src/common/types.py) (re-exported by [`../src/types.py`](../src/types.py)): Shared dataclasses (`UIElement`, `TextRegion`, `EnrichedUIElement`, `RepeatedPattern`, `UIRNode`) aligned with `ui_tree.schema.json`.
  - [`../configs/config.py`](../configs/config.py): Central configuration constants (model IDs, resolution caps, OCR/IoU/containment/gap thresholds, and schema-synced label vocabularies).
