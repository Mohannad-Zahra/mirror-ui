# Evaluation Results (Milestone 2 — Computer Vision)

Baseline results produced by the Person 1 evaluation harnesses in `src/evaluation/`.

---

## 1. Stage 4–6 Hierarchy Tree Edit Distance (`ISSUE-026`)

Evaluated across **200** RICO view-hierarchy samples from `data/rico/semantic_annotations/` using `src/evaluation/hierarchy_ted.py`:

```bash
python -m src.evaluation.hierarchy_ted --rico-dir data/rico/semantic_annotations --samples 200 --out eval_results/stage4_6_ted.json
```

| Pipeline Scope | Mean TED | Mean Normalized TED | Samples |
|---|---|---|---|
| Stage 4 only (`build_containment_tree`, `CONTAINMENT_THRESHOLD = 0.75`) | **1.9350** | **0.2656** | 200 |
| Stages 4–6 (`build_containment_tree` → `annotate_layout` → `detect_patterns`) | **1.9700** | **0.2675** | 200 |

*(The small `0.035` TED delta between Stage 4 and Stages 4–6 reflects row/column child reordering inside `annotate_layout`, which affects ordered Zhang-Shasha tree edit distance.)*

---

## 2. Stage 2A Element Detection IoU (`ISSUE-025`)

Harness implemented in `src/evaluation/stage2a_iou.py` (Hungarian-matched IoU with 26-class `RICO_TO_UIR_TYPE` normalization).

* **Offline Prediction Contract Check (`tests/fixtures/cards_page_vlm.json`):** `mean_iou = 1.0`, `f1_at_50 = 1.0` across 6 UIR classes (`button`, `container`, `image`, `navbar`, `section`, `text_block`).
* **VLM Selection & ScreenParse v2 Evaluation (`ISSUE-027`):** See [vlm_selection_and_finetuning.md](vlm_selection_and_finetuning.md) for the held-out 150-image `Qwen2-VL-7B` checkpoint-1400 metrics (`F1@0.50 = 0.3233`, `Matched mIoU = 0.7198`, `JSON validity = 87.33%`) and `docling-project/ScreenVLM` published ScreenParse benchmarks (`PageIoU = 0.606`, `Label PageIoU = 0.197`, `mAP@50 = 0.303`).
* **Full 100-Sample Paired RICO Screenshot Run (`eval_results/stage2a_iou.md`):** Reproducible 2-step workflow (requires paired screenshot download + GPU/VLM inference):
  ```bash
  python -m src.evaluation.fetch_rico_pairs --limit 100
  python -m src.evaluation.stage2a_iou --manifest data/rico/manifest.json --samples 100 --out eval_results/stage2a_iou.json --md-out eval_results/stage2a_iou.md
  ```
  - **Samples Evaluated:** `81` out of `100` fetched (`19` fetched RICO samples were skipped by `load_rico_sample` due to `< 2` valid ground-truth elements or invalid root bounds; `0` failed inferences).
  - **Aggregate Metrics (`ScreenVLM`, GPU run):**

  | Metric | Value |
  |---|---|
  | Samples Evaluated | 81 |
  | Failed Inference Samples | 0 |
  | Mean IoU | 0.2307 |
  | Precision @ IoU 0.50 | 0.0420 |
  | Recall @ IoU 0.50 | 0.1887 |
  | F1 @ IoU 0.50 | 0.0687 |

  - **Per-Type Mean IoU:**

  | UIR Type | Mean IoU |
  |---|---|
  | `card` | 0.2802 |
  | `container` | 0.1979 |
  | `icon` | 0.0000 |
  | `image` | 0.0391 |
  | `modal` | 0.1288 |
  | `navbar` | 0.5841 |
  | `section` | 0.1267 |
  | `sidebar` | 0.0579 |
  | `tab` | 0.5680 |
