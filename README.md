# Mirror UI: Screenshot-to-Code Pipeline

An end-to-end multi-stage pipeline converting raw UI mockups, screenshots, and hand-drawn sketches into responsive, clean React + Tailwind components.

The project is structured across two primary pipelines connected by a frozen **Unified Intermediate Representation (UIR)** JSON contract (`docs/schemas/ui_tree.schema.json`):
- **Pipeline 1 (Computer Vision & VLM Pipeline)**: Ingests raw pixels or PDFs, extracts structure via ScreenVLM / Qwen2-VL and PaddleOCR, performs spatial fusion, containment detection, layout classification, and pattern grouping, and outputs `ui_tree.json`.
- **Pipeline 2 (Multi-Agent Code Synthesis & Validation Pipeline)**: Ingests `ui_tree.json`, componentizes subtrees, retrieves Tailwind/React patterns via RAG, synthesizes JSX via Qwen2.5-Coder, validates and repairs syntax with Babel AST parsing, optionally renders via Vite + Playwright for visual comparison, and assembles the final React output.

---

## 1. Architecture & Pipeline Overview

```text
Input File (PNG / JPG / PDF / Sketch Photo)
                   |
                   v
  Stage 1 — Input Preprocessing (`src/vision/stage1_preprocessing.py`)
     |- Multi-format ingestion (PNG, JPEG, PDF at 150 DPI)
     |- Modality detection (`screenshot` / `wireframe` / `sketch`)
     |- Modality-specific cleaning + capped resize (longest side <= 1280px)
                   |
                   +-----------------------------------+
                   v                                   v
  Stage 2A — VLM Inference               Stage 2B — OCR Text Extraction
  (`src/vision/stage2a_vlm.py`)          (`src/vision/stage2b_ocr.py`)
     |- ScreenVLM / Qwen2-VL (4-bit)        |- PaddleOCR 3.x
     |- Strict JSON extraction + retries    |- Polygon -> axis-aligned bbox
                   |                                   |
                   +-----------------+-----------------+
                                     v
  Stages 3-7 (`src/vision/stage3_fusion.py` -> `stage7_serialize.py`)
     |- Stage 3: Overlap-ratio spatial fusion & orphan text blocks
     |- Stage 4: Containment tree (`CONTAINMENT_THRESHOLD = 0.75`)
     |- Stage 5: Layout labels (`direction`, `gap`, `align`, `justify`)
     |- Stage 6: Repeated subtree detection (`compute_signature`)
     |- Stage 7: Validation, coordinate back-scaling, `ui_tree.json`
                   |
                   v
  Pipeline 2 (`run_codegen_pipeline.py` / `src/codegen/`)
     |- Ingestion (`ingestion.py`) -> Componentization (`componentization.py`)
     |- RAG Retrieval (`rag/retrieval.py`) -> Fan-Out CodeGen (`fanout.py`)
     |- Babel Syntax Gate (`syntax_gate.py`) + JSX Repair (`repair.py`)
     |- Vite + Playwright Render (`browser_render.py`) + Visual Comparison (`visual_comparison.py`)
     |- Output Assembly (`assembly.py`) -> `src/App.jsx`, `src/components/*.jsx`, `codegen_report.json`
```

---

## 2. Quick Start

### Step 1: Install Dependencies

**Prerequisites:** 64-bit Python 3.10-3.13, Node.js 18+, and git.

1. **Clone and create a virtual environment**
   ```bash
   git clone https://github.com/Mohannad-Zahra/mirror-ui.git
   cd mirror-ui
   python -m venv .venv
   ```
   Activate on Windows PowerShell: `.\.venv\Scripts\Activate.ps1`  
   Activate on Linux / macOS: `source .venv/bin/activate`

2. **Install Python dependencies**
   ```bash
   pip install -r requirements-dev.txt
   ```

3. **Install Node.js tools (Babel AST validator, Vite, Playwright)**
   ```bash
   cd tools
   npm ci
   npx playwright install chromium
   cd ..
   ```

### Step 2: Run an End-to-End Smoke Test (No GPU Required)

Verify Pipeline 2 end-to-end using a sample UIR fixture and `--mock-llm`:

```bash
python run_codegen_pipeline.py \
  --input tests/fixtures/uir_samples/01_login_form.json \
  --output out/cli_smoke \
  --mock-llm \
  --no-render \
  --debug-trace out/cli_smoke/trace.json
```

### Step 3: Run Pipeline 1 + Pipeline 2 with Live Models

1. **Vision Pipeline (Image/PDF -> `ui_tree.json`)**
   ```bash
   python run_pipeline.py path/to/your/mockup.png
   ```
   Or via module execution:
   ```bash
   python -m src.vision.pipeline path/to/your/mockup.png
   ```

2. **CodeGen Pipeline (`ui_tree.json` -> React + Tailwind)**
   ```bash
   python run_codegen_pipeline.py \
     --input outputs/mockup/ui_tree.json \
     --input-image path/to/your/mockup.png \
     --output dist \
     --profile laptop \
     --render \
     --debug-trace dist/trace.json
   ```

---

## 3. Serving Profiles & Hardware Tiers

Pipeline 2 routes LLM calls using `--profile laptop` or `--profile benchmark` (configured in `configs/profiles.py`):

| Profile | Target Tier | Serving Setup | Intended Use |
| :--- | :--- | :--- | :--- |
| `--profile laptop` | `>= 16 GB VRAM` | Single 3B coder model (`127.0.0.1:11434`) | Local development and lightweight inference |
| `--profile benchmark` | `>= 24 GB VRAM` | Co-resident 3B + 7B-AWQ models (`127.0.0.1:8000`) | High-accuracy code generation and routing |
| `--profile benchmark` (co-resident demo) | `>= 40 GB VRAM` | ScreenVLM + 3B + 7B-AWQ + CLIP co-resident | Full interactive live demo without model swapping |

### Key `run_codegen_pipeline.py` Flags

- `--input PATH`: Path to input `ui_tree.json` (required).
- `--output PATH`: Output directory for generated React files and report (default: `./dist`).
- `--profile {laptop,benchmark}`: Serving profile for live LLM inference.
- `--input-image PATH`: Reference UI screenshot for Playwright visual comparison.
- `--render` / `--no-render`: Enable or skip Playwright rendering and visual comparison (default: `--no-render`).
- `--no-rag`: Disable RAG pattern retrieval.
- `--no-loops`: Disable automated syntax repair loop.
- `--mock-llm`: Run deterministic mock LLM responses (for offline tests and smoke checks).
- `--debug-trace PATH`: Write OpenTelemetry stage spans to `PATH`.

---

## 4. Expected Output Tree

Running Pipeline 1 (`outputs/<name>/`) followed by Pipeline 2 (`dist/`) produces:

```text
outputs/<name>/
├── ui_tree.json                  # Validated UIR v1.0.0 intermediate tree
└── debug_overlay.png             # Bounding-box overlay image (when enabled)

dist/
├── src/
│   ├── App.jsx                   # Root React + Tailwind component
│   └── components/
│       └── *.jsx                 # Extracted reusable child components
├── codegen_report.json           # Compilation status, scores, and file manifest
└── trace.json                    # Stage-level OpenTelemetry span timings (with --debug-trace)
```

---

## 5. Repository Structure

```text
mirror-ui/
├── configs/                      # Central constants, model IDs, and serving profiles
├── docs/                         # Schemas, architecture specs, benchmarks, and guides
├── notebooks/                    # Kaggle / Colab notebooks for fine-tuning and evaluation
├── src/
│   ├── common/                   # Shared UIR dataclasses and structural signature helpers
│   ├── vision/                   # Pipeline 1: Stages 1-7 (ScreenVLM, OCR, UIR assembly)
│   ├── codegen/                  # Pipeline 2: RAG, fan-out CodeGen, syntax gate, repair, render, assembly
│   ├── evaluation/               # Integration runners (#47 RICO, #48 D2C) and benchmark harnesses
│   └── observability/            # OpenTelemetry span tracing (`src/observability/tracing.py`)
├── tests/                        # pytest unit and integration test suite
├── tools/                        # Node.js toolchain (Babel parser, Vite, Playwright)
├── run_pipeline.py               # Pipeline 1 CLI entry point
└── run_codegen_pipeline.py       # Pipeline 2 CLI entry point
```

---

## 6. Running Tests

Run the full test suite:
```bash
pytest
```

Run targeted integration and CLI tests:
```bash
pytest tests/test_integration_rico.py tests/test_integration_d2c.py tests/test_cli_codegen.py -v
```

**Troubleshooting**
- *PowerShell blocks `Activate.ps1`:* run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- *Babel or Playwright errors:* run `cd tools && npm ci && npx playwright install chromium`.
- *Run modules from the repository root* with `python -m ...` so `src/types.py` does not shadow Python's built-in `types` module.
