# Stage 2A VLM Selection & Fine-Tuning Comparison (`ISSUE-027`)

This document explains the `Qwen2-VL-7B` fine-tuning experiment in [notebooks/VLN Fine Tuning.ipynb](../../notebooks/VLN%20Fine%20Tuning.ipynb), why `docling-project/ScreenVLM` was selected as the default Stage 2A UI element detector, and how both models compare across accuracy, output reliability, and footprint.

---

## 1. Qwen2-VL-7B Fine-Tuning Run (`VLN Fine Tuning.ipynb`)

### Setup & Variance from `ISSUE-027` Spec
* While [notebooks/qwen2_vl_finetuning_kaggle.ipynb](../../notebooks/qwen2_vl_finetuning_kaggle.ipynb) provides the lightweight 4-bit QLoRA (`r=16, lora_alpha=32`) template for Kaggle T4 GPUs, [notebooks/VLN Fine Tuning.ipynb](../../notebooks/VLN%20Fine%20Tuning.ipynb) scaled up training to an **NVIDIA A100-SXM4-80GB** in native **BF16** (avoiding 4-bit quantization loss) with:
  * **Model:** `Qwen/Qwen2-VL-7B-Instruct` (`8,539,532,288` total params)
  * **Adaptation:** Multimodal LoRA (`r=64, lora_alpha=128, dropout=0.05`) across LLM projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) + Vision Encoder (`qkv`, `proj`, `fc1`, `fc2`) + full `visual.merger` (`248,156,672` trainable params / `2.9060%`).
  * **Dataset:** `11,838` train / `500` validation screenshots streamed from `docling-project/screenparse` (`main`, ScreenParse v2), sorted in top-to-bottom, left-to-right reading order, filtered to `MAX_TARGET_TOKENS = 3500`, `MIN_PIXELS = 256*28*28`, `MAX_PIXELS = 1280*28*28`.
  * **Training Schedule:** Effective batch size `16` (`4 × 4`), cosine LR `1.5e-4`. Interrupted at **step `1600`** (~2.16 epochs); best validation checkpoint selected at **step `1400`** (`eval_loss = 0.3412`, `token_accuracy = 90.17%`), after which validation loss rose slightly at step `1500` (`0.3459`) and step `1600` (`0.3473`).

### Held-Out Validation Metrics (150 ScreenParse v2 Images, Checkpoint 1400)
Evaluated with optimal Hungarian box matching (`scipy.optimize.linear_sum_assignment`):

| Metric | Value |
|---|---|
| JSON Validity Rate | **87.33%** (12.67% malformed / truncated at `MAX_NEW_TOKENS = 4096`) |
| Detection Precision @ IoU 0.50 | **0.3582** |
| Detection Recall @ IoU 0.50 | **0.2946** |
| Detection F1 @ IoU 0.50 | **0.3233** |
| Detection F1 @ IoU 0.75 | **0.1405** (`P = 0.1557`, `R = 0.1280`) |
| Class-Aware Micro F1 @ IoU 0.50 | **0.2606** (`Macro F1 = 0.1389`, `Weighted F1 = 0.2490`) |
| Class-Aware Micro F1 @ IoU 0.75 | **0.1217** |
| Matched Element Classification Accuracy | **80.51%** |
| Matched Element Mean IoU | **0.7198** |
| Matched Text Exact Match / Avg Similarity | **77.35%** / **0.8754** |

### Why It Fell Short as the Default Parser
1. **Low Complete-Screen Recall (`29.46%`):** Training on 11.8k samples (~0.8% of ScreenParse v2) left the model missing ~70% of UI elements on dense pages.
2. **Verbose JSON Token Overhead & Failures (`12.67%` invalid):** Repeating `{"id": ..., "type": ..., "bounds": {"x": ..., "y": ..., "width": ..., "height": ...}, "text": ...}` consumes ~35–45 tokens per element, hitting `MAX_NEW_TOKENS = 4096` or breaking JSON syntax on dense screens.

---

## 2. Selected Alternative: `docling-project/ScreenVLM`

[`docling-project/ScreenVLM`](https://huggingface.co/docling-project/ScreenVLM) is a compact **~316M-parameter** multimodal model (Idefics3 architecture with `siglip2-base-patch16-512` vision encoder and Granite `165M` LLM) trained specifically for **complete screen parsing** across **1,447,100** ScreenParse v2 screenshots (~122× more supervision than the fine-tuning subset).

### Key Design Properties
* **Compact `ScreenTag` Output:** Emits `<tag><loc_l><loc_t><loc_r><loc_b>...</tag>` with normalized `[0, 500]` location tokens, avoiding verbose JSON keys and single-bracket syntax failures.
* **55-to-26 Vocabulary Integration:** `src/vision/stage2a_vlm.py` (`map_screentag_label`, `parse_screentag_to_raw_elements`) maps all 55 ScreenParse classes into Mirror UI's frozen 26-class `UI_TYPE_VOCABULARY` with `"container"` fallback.
* **Published ScreenParse Test Set Benchmarks ([arXiv:2602.14276](https://arxiv.org/abs/2602.14276)):**
  * **PageIoU:** `0.606` (vs. `0.294` for off-the-shelf `Qwen3-VL-8B-Instruct` and `0.585` for `Qwen3-VL-2B` fine-tuned on ScreenParse)
  * **Label PageIoU:** `0.197`
  * **mAP@50:** `0.303`

---

## 3. Side-by-Side Comparison

> Note: The fine-tuned `Qwen2-VL-7B` run reports Hungarian box F1 on 150 ScreenParse v2 validation images, while `ScreenVLM` publishes `PageIoU` / `Label PageIoU` / `mAP@50` on the ScreenParse test split.

| Criterion | Fine-Tuned `Qwen2-VL-7B` (`checkpoint-1400`) | `docling-project/ScreenVLM` |
|---|---|---|
| **Parameters / Footprint** | ~8.54B params (~16.3 GiB BF16; ~5–6 GB 4-bit) | ~316M params (~0.7 GB BF16/FP16) |
| **ScreenParse v2 Training Scale** | 11,838 train / 500 val | 1,447,100 screenshots |
| **Output Format** | Verbose JSON array (87.33% valid) | Compact `ScreenTag` `[0, 500]` tokens (regex-parsed) |
| **Reported Quality** | `Recall@0.50 = 0.2946`, `F1@0.50 = 0.3233`, `Matched mIoU = 0.7198` | `PageIoU = 0.606`, `Label PageIoU = 0.197`, `mAP@50 = 0.303` |
| **Max Input Resolution** | Up to ~1.0M px (`1280 * 28 * 28`) | 512 px longest edge (`siglip2-base-patch16-512`) |
| **Modality Trade-off** | Stronger general reasoning for sketches/wireframes & remote Gradio Space | Optimized for web screenshots; warns on `wireframe` / `sketch` inputs |

### Decision
Set `DEFAULT_MODEL_NAME = "docling-project/ScreenVLM"` in `configs/config.py` for Stage 2A because of its ~122× larger ScreenParse v2 supervision, compact `ScreenTag` parsing (eliminating JSON syntax truncation), and ~23× smaller weight footprint, while keeping `Qwen2VLInference` (`QWEN_MODEL_NAME`) for explicit `wireframe`/`sketch` runs and `STAGE2A_REMOTE_ENABLED=True` Gradio Space inference.
