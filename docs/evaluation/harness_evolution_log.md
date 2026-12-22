# Mirror-UI Meta-Harness Evolution Log

Methodology: iterative harness evolution around frozen weights (`docling-project/ScreenVLM` for Stage 2A detection, CPU `EasyOCR` for Stage 2B OCR, and `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` served via vLLM on `>= 40 GB VRAM` for Pipeline 2).

## Split Status

- `dev` (`tests/fixtures/landing_page.png`): Live runs recorded below.
- `dev` (`tests/fixtures/cards_page.png`): Pipeline 1 live run recorded (`band_0` recovered 3-card row; EasyOCR returned 0 regions); Pipeline 2 arms `Pending`.
- `val` (unseen validation split): `Pending`.
- `test` (held-out test split): `Pending`.

## Live Results — `dev` / `landing_page.png` (`1280x800`)

| Iteration | Arm | Harness Configuration | Syntax Gate | Syntax Repairs | Render Status | Score | CLI Exit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `Arm 0` | Baseline raw SLM fanout (no `visual_context`/bounds, no correction) | N/A | N/A | Blank page (`16/33` untagged) | `N/A` | `1` |
| 1 | `Arm 1` | Grounded UIR + fixed gates/repair + correction (raw SLM fanout) | `passed` | `0` | Blank page (`21/33` untagged) | `null` | `0` |
| 1 | `Arm 3` | Deterministic `layout_compiler.py` only (0 LLM calls) | `passed` | `0` | Rendered (`1` iter) | `0.3512` (`visual_composite`) | `0` |
| 1 | `Arm 2` | `layout_compiler.py` + SLM JSON refinement patches + closed-loop correction | `passed` | `0` | Rendered (`3` iters, best iter `3`) | `0.5200` (`best_score`) | `0` |
| 2 | `Arm 3` | After Iteration 2 live-trace fixes (below) | `passed` | `0` | Rendered (`1` iter) | `0.4162` (`visual_composite`) | `0` |
| 2 | `Arm 2` | After Iteration 2 live-trace fixes (below) | `passed` | `0` | Rendered (`3` iters, best iter `3`) | `0.5927` (`best_score`) | `0` |

## Failure Trace Diagnosis & Iteration 2 Fixes

Inspecting Iteration 1 live traces (`ui_tree.json`, `landing_page_debug_overlay.png`, and `landing_arm3/src/App.jsx`) exposed six general harness defects:

1. **Full-width horizontal band misclassified as `button`** (`src/vision/stage2a_cv_refine.py`): restricted `button` width to `< 0.50 * W` and classified non-header/non-footer bands with `w >= 0.85 * W` as `section`.
2. **Empty overlapping ghost `text_block` blocking horizontal banding** (`src/vision/stage4_containment.py`): added `prune_empty_ghost_text_blocks()` before containment and Stage 4.5 banding; recovered `band_2` (2-column signup card + image row).
3. **OCR text attaching to outer structural containers instead of inner `text_block` leaves** (`src/vision/stage3_fusion.py`): prioritized `text_block` and leaf elements over structural containers when `overlap_ratio >= assignment_threshold`; recovered all four KPI card labels (`Users`, `Uptime`, `Teams`, `Rating`) and header brand text (`Acme`).
4. **Synthetic `band_*` wrappers sampling child colors/borders** (`src/vision/visual_attributes.py`): kept synthetic `band_*` nodes transparent (`background=None`, `border=None`, `rounded="none"`, `shadow="none"`).
5. **Layout compiler full-width containment, `justify-between` gap, and container text loss** (`src/codegen/layout_compiler.py`): rendered full-width children outside `max-w-[content_max_w] mx-auto`, omitted oversized literal `gap-[...]` on `justify-between` rows when `gap_x_px > 120`, and rendered unrepresented container `node.text` and tiny `image` brand labels.
6. **Unnecessary RAG initialization on deterministic `Arm 3`** (`run_codegen_pipeline.py`): skipped `PatternStore` initialization when `arm == 3`.

## Remaining Open Defect Observed in Iteration 2

- In `landing_page.png`, `cv_0` (`section`, `#1E293B`) currently captures only the top `96px` strip of the dark hero banner, leaving the headline (`elem_2`), subtitle (`elem_3`), and button row (`band_0`) rendered below it on `#F1F5F9` instead of inside the dark `#1E293B` hero section.
- On `cards_page.png`, CPU `EasyOCR` returned `0` text regions at the current threshold/scale while `band_0` successfully grouped the 3 cards into a horizontal row.
