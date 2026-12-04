# Project Documentation

This directory contains the unified specification, architectural diagram, and contract schemas for **Mirror-UI**:

- `Project Vision/MIRROR_UI_UNIFIED_SPEC.md`: Unified Business Requirements Document (BRD) & Technical Architecture Specification (single source of truth, including 3-Milestone roadmap, User Story map, and Benchmark Decision Gates).
- `Project Vision/mirror_ui_architecture.svg`: End-to-end architecture diagram covering Pipeline 1, Frozen UIR Contract, and Pipeline 2.
- `schemas/`: UIR JSON schema (`ui_tree.schema.json`) and contract examples (ref: `ISSUE-001`).
- `structural_signature_spec.md`: Structural signature DFS encoding specification (ref: `ISSUE-002`).
- **Shared Code Contract & Defaults** (ref: `ISSUE-003`):
  - `../src/common/types.py` (re-exported by `../src/types.py`): Shared dataclasses (`UIElement`, `TextRegion`, `EnrichedUIElement`, `RepeatedPattern`, `UIRNode`) aligned with `ui_tree.schema.json`.
  - `../configs/config.py`: Central configuration constants (model IDs, resolution caps, OCR/IoU/containment/gap thresholds, and schema-synced label vocabularies).
