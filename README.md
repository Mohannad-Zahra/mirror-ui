# Mirror UI: Screenshot-to-Code Pipeline

An end-to-end multi-stage pipeline converting raw UI mockups, screenshots, and hand-drawn sketches into responsive, clean React + Tailwind components.

The project is structured according to the **GitHub Issues Backlog** across two primary pipelines connected by a frozen **Intermediate UI Representation (UIR)** JSON contract:
- **Person 1 (Computer Vision & VLM Pipeline)**: Ingests raw pixels, extracts structure via Qwen2-VL and PaddleOCR, performs spatial fusion, containment detection, layout classification, and outputs `ui_tree.json`.
- **Person 2 (Multi-Agent Code Synthesis & Validation Pipeline)**: Ingests `ui_tree.json`, componentizes trees, generates JSX via Qwen2.5-Coder with RAG, and runs syntax & visual comparison validation loops.

---

## 1. Architecture & Pipeline Overview

```
Input File (PNG / JPG / PDF / Sketch Photo)
                   │
                   ▼
  Stage 1 — Input Preprocessing (`src/vision/stage1_preprocessing.py`)
                   │
                   ├─ Multi-format ingestion (PNG, JPEG, PDF at 150 DPI)
                   ├─ Modality detection (screenshot / wireframe / sketch)
                   ├─ Modality-specific cleaning (CLAHE contrast for sketches only)
                   ├─ Capped resize (longest dimension ≤ 1280px)
                   └─ Coordinate tracking (stores `resize_ratio` for Stage 7)
                   │
                   ▼
  Stage 2A — VLM Element Inference (`src/vision/stage2a_vlm.py`)
                   │
                   ├─ Model: Qwen2-VL-7B-Instruct (4-bit quantized)
                   ├─ 4-part strict prompt + agreed UI vocabulary
                   ├─ Structured JSON extraction with retry loop (max 2 retries)
                   ├─ Post-parse bounding box boundary validation
                   │
                   │   ┌─ Stage 2B — OCR Text Extraction (`src/vision/stage2b_ocr.py`)
                   ├───┤     ├─ Engine: PaddleOCR 3.x (`enable_mkldnn=False` on CPU)
                   │   │     ├─ Polygon → axis-aligned bbox per text line
                   │   │     └─ Confidence threshold filtering (0.55)
                   │   └─ Runs in parallel with Stage 2A on the same normalized image
                   │
                   ▼
  Stage 2 Output (`outputs/<filename>_stage2a_output.json`)
     ├─ `stage1_preprocessing`      — modality, sizes, resize ratio
     ├─ `stage2a_vlm_elements`      — VLM UI elements
     └─ `stage2b_ocr_text_regions`  — OCR text regions (status, count, regions)
                   │
                   ▼
  Stages 3–7 (`src/vision/stage3_fusion.py` → `stage7_serialize.py`)
     ├─ Stage 3: Overlap-ratio spatial fusion & orphan text blocks
     ├─ Stage 4: Containment tree (`CONTAINMENT_THRESHOLD = 0.75`) + cycle resolution
     ├─ Stage 5: Layout labels (`direction`, `gap`, `align`, `justify`)
     ├─ Stage 6: Repeated subtree detection (`compute_signature`)
     └─ Stage 7: Hard/soft validation, back-scaling, `ui_tree.json`, `debug_overlay.png`
```

---

## 2. Repository Directory Structure

```text
mirror-ui/
├── configs/
│   └── config.py                           # Central constants: models, thresholds, vocabularies (synced with the UIR schema)
├── docs/
│   ├── Project Vision/                     # Unified spec (source of truth)
│   ├── architecture/                       # Architecture diagram, structural signature, and codegen stage specs
│   ├── benchmarks/                         # Benchmark scripts and results
│   ├── calibration/                        # Calibration scripts and artifacts
│   ├── evaluation/                         # Evaluation results, calibration reports, and test assets
│   ├── guides/                             # Serving profiles and observability guides
│   ├── planning/                           # Approved GitHub Issues Backlog
│   ├── schemas/                            # Frozen UIR v1.0.0 JSON schema + login_form example
│   └── README.md                           # Documentation overview
├── notebooks/
│   └── qwen2_vl_finetuning_kaggle.ipynb    # Kaggle notebook for QLoRA fine-tuning on UI datasets
├── src/
│   ├── __init__.py
│   ├── common/                             # Shared contracts across both pipelines
│   │   ├── types.py                        # Dataclasses: BoundingBox, StyleHints, UIElement, EnrichedUIElement, TextRegion, RepeatedPattern, UIRNode, Stage1Result, Stage2AResult
│   │   └── structural_signature.py         # compute_signature (shared by Stage 6 and SubtreeHashTool)
│   ├── vision/                             # Pipeline 1: CV & VLM (Stages 1-7)
│   ├── codegen/                            # Pipeline 2: ADK multi-agent code generation
│   ├── pipeline.py                         # Backward-compatibility alias
│   ├── stage1_preprocessing.py             # Backward-compatibility alias
│   ├── stage2a_vlm.py                      # Backward-compatibility alias
│   ├── stage2b_ocr.py                      # Backward-compatibility alias
│   └── types.py                            # Backward-compatibility alias for src.common.types
├── tests/                                  # pytest suite (+ fixtures/ shared test vectors)
├── tools/                                  # Node.js toolchain for Babel, Vite, and Playwright
├── outputs/                                # Created at runtime (gitignored)
├── run_pipeline.py                         # Top-level CLI entry point
├── requirements.txt                        # Runtime + training dependencies
├── requirements-dev.txt                    # requirements.txt + pytest, pytest-cov
└── LICENSE
```

---

## 3. Getting Started

### Step 1: Install

**Prerequisites:** 64-bit Python 3.10-3.13, git, and (recommended) an NVIDIA GPU with an up-to-date driver. The default setup below uses the GPU. A CPU-only fallback is listed after it.

1. **Clone and enter the repo**
   ```bash
   git clone https://github.com/Mohannad-Zahra/mirror-ui.git
   cd mirror-ui
   ```
2. **Create and activate a virtual environment**
   ```powershell
   # Windows PowerShell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   ```bash
   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install PyTorch with CUDA first** (a plain `pip install torch` can give a CPU-only wheel on Windows). Pick the CUDA version that matches your driver (see https://pytorch.org/get-started/locally/):
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```
4. **Install the project dependencies**
   ```bash
   pip install -r requirements.txt          # users
   pip install -r requirements-dev.txt      # contributors (adds pytest, pytest-cov)
   ```
5. **Switch PaddleOCR to its GPU build** (Stage 2B). `requirements.txt` lists the CPU `paddlepaddle` wheel because the GPU wheel needs a different index:
   ```bash
   pip uninstall -y paddlepaddle
   pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
   ```
6. **Verify the install**
   ```bash
   python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
   python -c "from src.types import UIRNode, TextRegion, EnrichedUIElement"
   python -m pytest
   ```

**CPU-only fallback:** skip steps 3 and 5 (`pip install -r requirements.txt` installs CPU builds). Stage 2A (Qwen2-VL-7B 4-bit) needs a CUDA GPU; on CPU use `LIGHTWEIGHT_MODEL_NAME` from `configs/config.py` and expect it to be slow.

**Troubleshooting**
- *PowerShell blocks `Activate.ps1`:* run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- *`torch.cuda.is_available()` is `False`:* a CPU wheel was installed. Re-run step 3 with `--force-reinstall`.
- *`bitsandbytes` 4-bit errors:* it requires a CUDA GPU. Set `USE_4BIT_QUANTIZATION = False` in `configs/config.py` only if you have enough VRAM.
- *Run code with `python -m ...` from the repo root.* Never run files inside `src/` directly: `src/types.py` would shadow Python's built-in `types` module.
- The first run downloads the Qwen2-VL weights (several GB).
### Step 2: Run the Vision Pipeline
Run via the top-level CLI:
```bash
python run_pipeline.py path/to/your/mockup.png
```
Or via module execution:
```bash
python -m src.vision.pipeline path/to/your/mockup.png
```

Generated outputs appear in `outputs/`:
1. `outputs/normalized/<name>_normalized.png` — Capped to $\le 1280\text{px}$ with cleaning applied if sketch.
2. `outputs/<name>_stage2a_output.json` — JSON with the Stage 1 result, the Stage 2A UI elements and the Stage 2B OCR text regions.
3. `outputs/<name>_debug_overlay.png` — Visual debug image with colored bounding boxes and labels drawn over the UI.

**Remote Stage 2A (optional, no local GPU)**
Stage 2A can send the image and prompt to a hosted Gradio Space that runs Qwen2-VL instead of loading the model locally. It is off by default; local transformers inference is unchanged.
1. `pip install gradio_client`
2. In `configs/config.py` set `STAGE2A_REMOTE_ENABLED = True` and point `STAGE2A_REMOTE_SPACE` / `STAGE2A_REMOTE_API_NAME` at a Space whose API takes an image and a prompt. The defaults target a public Qwen2-VL-7B Space, which is fine for testing; use your own Space for private images.
3. Optionally set `STAGE2A_REMOTE_HF_TOKEN` in the environment to raise the Space's daily GPU quota.

Everything after the model call (JSON extraction, retries, bounding-box validation, Stage 2B, outputs) is identical in both modes.

---

## 4. Running Tests

Run the test suite with `pytest`:
```bash
pytest
```

---

## 5. Fine-Tuning on Kaggle (`notebooks/qwen2_vl_finetuning_kaggle.ipynb`)

A dedicated Jupyter notebook is provided in `notebooks/qwen2_vl_finetuning_kaggle.ipynb` tailored for Kaggle GPUs (T4 x 2 or P100):
- **4-bit QLoRA**: Fits within Kaggle's free GPU limits.
- **Multi-modal batch processing**: Converts UI screenshots and bounding boxes into Qwen2-VL chat format.
- **PEFT / LoRA target modules**: Fine-tunes attention projection layers (`q_proj`, `v_proj`, `o_proj`, etc.).
- **Adapter Export**: Saves trained adapters to `/kaggle/working/qwen2_vl_ui_lora` for downloading or publishing to Hugging Face Hub.

---

## 6. Downstream Roadmap (Stages 3 through 7 & Codegen)

- **Stage 3 (Spatial Fusion)**: Pairs VLM bounding boxes with OCR text regions via IoU bipartite matching.
- **Stage 4 (Containment)**: Builds parent-child hierarchy tree.
- **Stage 5 (Layout)**: Infers flex direction, semantic gap sizes, and alignment.
- **Stage 6 (Patterns)**: Identifies repeated structural subtrees.
- **Stage 7 (UIR Serialization)**: Back-scales coordinates via `1 / resize_ratio` and exports `ui_tree.json`.
- **Person 2 (Codegen)**: Generates React JSX using Qwen2.5-Coder, validated by Babel AST parsing and Playwright visual diffs.
