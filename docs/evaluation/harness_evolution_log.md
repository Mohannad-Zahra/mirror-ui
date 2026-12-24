# Mirror-UI Meta-Harness Evolution Log

Methodology: iterative harness evolution around frozen weights (`docling-project/ScreenVLM` for Stage 2A detection, CPU `EasyOCR` for Stage 2B OCR, and `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` served via vLLM on `>= 40 GB VRAM` for Pipeline 2).

## Split Status

- `dev`: 5 pages (`landing_page.png`, `cards_page.png`, `data/rico/images/0000.png`, `data/rico/images/0002.png`, `tests/fixtures/sketch_dashboard.png`). Live results recorded below.
- `val`: 2 unseen RICO dataset pages (`data/rico/images/0025.png`, `data/rico/images/0010.png`). Live Iteration 5 results recorded below.
- `test` (held-out test split): `Pending`.

## Multi-Page Progression — `Arm 3` (Deterministic `layout_compiler.py`, 0 LLM Calls)

| Page | Type | Iter 1 | Iter 2 | Iter 3 | Iter 4 | Iter 5 | Total Lift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `landing_page` | Desktop (`1280x800`) | `0.3512` | `0.4162` | `0.4242` | `0.4475` | `0.6294` | `+0.2782` (`+79.2%`) |
| `cards_page` | Desktop (`1600x1000`) | — | — | `0.6730` | `0.6803` | `0.7268` | `+0.0538` (`+8.0%`) |
| `sketch_dashboard` | Generated sketch (`1344x756`) | — | — | `0.4381` | `0.4800` | `0.5331` | `+0.0950` (`+21.7%`) |
| `rico_0000` | Mobile wireframe (`1440x2560`) | — | — | `0.9102` | `0.9102` | `0.9127` | `+0.0025` |
| `rico_0002` | Mobile wireframe (`1440x2560`) | — | — | `0.3977` | `0.3977` | `0.3965` | `-0.0012` |
| `rico_0025` (unseen `val`) | Mobile wireframe (`1440x2560`) | — | — | — | — | `0.4380` | `exit 0` |
| `rico_0010` (unseen `val`) | Mobile wireframe (`1440x2560`) | — | — | — | — | `0.4332` | `exit 0` |

## Live Results — `Arm 0`, `Arm 1`, and `Arm 2` (`Qwen/Qwen2.5-Coder-7B-Instruct-AWQ`)

| Page | Split | Iteration | Arm | Syntax Gate | Syntax Repairs | Render Status | Score | CLI Exit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `landing_page` | `dev` | 1 | `Arm 0` | N/A | N/A | Blank page (`16/33` untagged) | `N/A` | `1` |
| `landing_page` | `dev` | 1 | `Arm 1` | `passed` | `0` | Blank page (`21/33` untagged) | `null` | `0` |
| `landing_page` | `dev` | 1 | `Arm 2` | `passed` | `0` | Rendered (`3` iters) | `0.5200` (`best_score`) | `0` |
| `landing_page` | `dev` | 2 | `Arm 2` | `passed` | `0` | Rendered (`3` iters) | `0.5927` (`best_score`) | `0` |
| `landing_page` | `dev` | 5 | `Arm 2` | `passed` | `0` | Rendered | `0.7695` | `0` |
| `sketch_dashboard` | `dev` | 3 | `Arm 2` | `passed` | `0` | Rendered (`3` iters) | `0.6636` | `0` |
| `sketch_dashboard` | `dev` | 5 | `Arm 2` | `passed` | `0` | Rendered | `0.8578` | `0` |
| `rico_0000` | `dev` | 3 | `Arm 2` | `passed` | `0` | Rendered (`1` iter) | `0.6972` | `0` |
| `rico_0025` | `val` | 5 | `Arm 2` | `passed` | `0` | Rendered | `0.3949` | `0` |

Note: Iteration 3 `Arm 2` timeouts on `landing_page`, `cards_page`, and `rico_0002` occurred during a temporary remote session disconnect and are excluded from score averages.

## Summary of Harness Changes by Iteration

- **Iteration 2 (`5bb562e`)**: Prevented full-width bands from being classified as `button` (`src/vision/stage2a_cv_refine.py`); added `prune_empty_ghost_text_blocks()` (`src/vision/stage4_containment.py`); prioritized inner `text_block`/leaf elements during OCR assignment (`src/vision/stage3_fusion.py`); kept synthetic `band_*` wrappers transparent (`src/vision/visual_attributes.py`); rendered full-width bands outside `max-w-[content_max_w]`, omitted oversized `gap-[...]` on `justify-between`, and rendered unrepresented container text (`src/codegen/layout_compiler.py`); skipped RAG initialization on `arm == 3` (`run_codegen_pipeline.py`).
- **Iteration 3 (`29f9c8e`)**: Added `_detect_full_width_bands()` margin-strip scanner and vertical band extension so dark hero banners enclose headline, subtitle, and buttons across text crossings (`src/vision/stage2a_cv_refine.py`). Added generated wireframe sketch fixture `tests/fixtures/sketch_dashboard.png`.
- **Iteration 4 (`29f9c8e`)**: Fixed double-indented full-width band inner wrappers (`max-w-[{canvas_w}px]` when horizontal padding is present), added `content_max_w` fallback, and clamped oversized literal `gap-[...]` to `120px` (`src/codegen/layout_compiler.py`); filtered degenerate full-page `text_block`s (`>= 0.70 * page_area`) before OCR assignment (`src/vision/stage3_fusion.py`); added low-saturation `adaptiveThreshold` outlined-box detector for sketches (`src/vision/stage2a_cv_refine.py`) and enabled CV refinement for `sketch` modality (`src/vision/pipeline.py`).
- **Utility (`4c07b17`)**: Saved Playwright `render.png` in every rendered arm directory (`run_codegen_pipeline.py`) and failed fast on remote VLM HTTP timeouts in 1 attempt instead of 3 (`src/vision/stage2a_vlm.py`).
- **Iteration 5 (`aa04fae`)**: Replaced uniform root `gap-[...]` with exact pairwise `mt-[{mt_px}px]` (`0px` flush `header -> hero` seam, keeping the footer visible) and stacked multi-line `child_text_nodes` (`src/codegen/layout_compiler.py`); added `_detect_ink_border()` for thin dark-ink borders on light backgrounds, prevented `rounded="full"` on full-width bars, and capped/guarded structural container `font_size_px` (`src/vision/visual_attributes.py`).

## Remaining Observations for Future Iterations

- On `sketch_dashboard`, `Save` button text color sampled close to the button background (low contrast) and the 3 checklist items (`Audit layout`, `Check colors`, `Run tests`) were merged on one line by upstream OCR clustering.
- On `cards_page` and RICO semantic wireframe masks, CPU `EasyOCR` returned `0` text regions (expected for RICO color masks, worth checking threshold/scaling for `cards_page`).
- Held-out `test` split evaluation remains `Pending`.
