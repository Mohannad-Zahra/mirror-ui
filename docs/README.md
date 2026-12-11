# Project Documentation

This directory contains the unified specification, architectural diagram, and contract schemas for **Mirror-UI**:

- `Project Vision/MIRROR_UI_UNIFIED_SPEC.md`: Unified Business Requirements Document (BRD) & Technical Architecture Specification (single source of truth, including 3-Milestone roadmap, User Story map, and Benchmark Decision Gates).
- `Project Vision/mirror_ui_architecture.svg`: End-to-end architecture diagram covering Pipeline 1, Frozen UIR Contract, and Pipeline 2.
- `schemas/`: UIR JSON schema (`ui_tree.schema.json`) and contract examples (ref: `ISSUE-001`).
- `structural_signature_spec.md`: Structural signature DFS encoding specification (ref: `ISSUE-002`).
- `serving_profiles.md`: Runtime profiles, per-agent model routing, server commands and troubleshooting (ref: `ISSUE-032`).
- `codegen_fanout.md`: Top-down fan-out/fan-in code generation, assembly rules and concurrency caps (ref: `ISSUE-034`).
- `codegen_syntax_gate.md`: Babel gate, error classification, auto-fixes and the LLM repair loop (ref: `ISSUE-035`/`ISSUE-036`).
- `codegen_render.md`: booting Vite for a generated project, and why a boot that succeeds is not a project that compiles (ref: `ISSUE-038`).
- **Shared Code Contract & Defaults** (ref: `ISSUE-003`):
  - `../src/common/types.py` (re-exported by `../src/types.py`): Shared dataclasses (`UIElement`, `TextRegion`, `EnrichedUIElement`, `RepeatedPattern`, `UIRNode`) aligned with `ui_tree.schema.json`.
  - `../configs/config.py`: Central configuration constants (model IDs, resolution caps, OCR/IoU/containment/gap thresholds, and schema-synced label vocabularies).
