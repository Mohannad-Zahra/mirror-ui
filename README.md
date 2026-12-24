<p align="center">
  <img src="docs/assets/mirror_ui_banner.svg" alt="Mirror-UI Banner" width="100%" />
</p>

<p align="center">
  <a href="#serving-profiles--hardware-tiers"><img src="https://img.shields.io/badge/Python-3.10--3.13-262522?style=flat-square&logo=python&logoColor=FAF7F4" alt="Python 3.10-3.13" /></a>
  <a href="#system-architecture"><img src="https://img.shields.io/badge/Output-React%2018%20%2B%20Tailwind-C85A31?style=flat-square&logo=react&logoColor=FFFFFF" alt="React 18 + Tailwind" /></a>
  <a href="docs/schemas/ui_tree.schema.json"><img src="https://img.shields.io/badge/Contract-UIR%20v1.0.0-262522?style=flat-square" alt="UIR v1.0.0" /></a>
  <a href="docs/evaluation/harness_evolution_log.md"><img src="https://img.shields.io/badge/Harness%20Lift-%2B79.2%25-C85A31?style=flat-square" alt="Harness Lift +79.2%" /></a>
  <a href="#testing--observability"><img src="https://img.shields.io/badge/Tests-834%20passing-262522?style=flat-square" alt="834 passing tests" /></a>
</p>

---

**Mirror-UI** is an end-to-end, open-weight **Screenshot- and Sketch-to-React** system built around a frozen **Unified Intermediate Representation (UIR v1.0.0)** contract, CPU-pinned **Retrieval-Augmented Generation (RAG)**, role-routed **Small Language Models (SLMs)**, and a **self-evolving verification harness**. Rather than asking a vision-language model to guess raw JSX directly from pixels, Mirror-UI first extracts deterministic layout geometry, text, and visual attributes into a validated `ui_tree.json` tree, then synthesizes modular React + Tailwind components verified by Babel AST parsing, import allowlisting, and headless Playwright rendering with automatic rollback.

> **Why not zero-shot VLM-to-JSX?** Raw zero-shot code generation frequently drops spatial geometry, emits broken JSX or nonexistent imports, and produces blank renders with no safety net. Mirror-UI separates perception from synthesis across a frozen schema boundary so every stage is inspectable, testable, and iteratively improvable without retraining model weights.

---

## Verified Results at a Glance

All live metrics below come directly from [`docs/evaluation/harness_evolution_log.md`](docs/evaluation/harness_evolution_log.md) and the project benchmark gates. Unrun splits are explicitly marked `Pending`.

| Evaluation Setup | Split | Page / Scope | Syntax Gate | Render Status | Verified Score | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Arm 0` (0-shot SLM) | `dev` | `landing_page` | N/A | Blank page (`16/33` untagged) | `N/A` | Exit `1` (baseline failure) |
| `Arm 1` (SLM + fixes) | `dev` | `landing_page` | `passed` | Blank page (`21/33` untagged) | `null` | Exit `0`, empty canvas |
| `Arm 3` (Deterministic compiler, Iter 1) | `dev` | `landing_page` | `passed` | Rendered | `0.3512` | `0` LLM calls |
| `Arm 3` (Deterministic compiler, Iter 5) | `dev` | `landing_page` | `passed` | Rendered | **`0.6294`** | **`+0.2782` (`+79.2%` lift)** |
| `Arm 2` (SLM + RAG + Loop, Iter 5) | `dev` | `landing_page` | `passed` | Rendered | **`0.7695`** | `0` syntax repairs |
| `Arm 2` (SLM + RAG + Loop, Iter 5) | `dev` | `sketch_dashboard` | `passed` | Rendered | **`0.8578`** | `0` syntax repairs |
| `Arm 2` (SLM + RAG + Loop, Iter 3) | `dev` | `rico_0000` | `passed` | Rendered | `0.6972` | `1` iteration |
| `Arm 3` / `Arm 2` (unseen `val`, Iter 5) | `val` | `rico_0025` | `passed` | Rendered | `0.4380` / `0.3949` | Exit `0` |
| `Arm 3` (unseen `val`, Iter 5) | `val` | `rico_0010` | `passed` | Rendered | `0.4332` | Exit `0` |
| Held-out `test` split | `test` | Full held-out set | — | — | `Pending` | Not yet evaluated |

**Benchmark Decision Gates**
- **Gate 1 (CPU RAG, 30 queries):** `qwen3-0.6b` on CPU achieves **`1.00 Recall@3 & MRR`** using **`0 MB VRAM`** (`404 ms` latency).
- **Gate 2 (Hybrid SLM Routing):** `3B` for naming/leaf roles + `7B-AWQ` for shell/repair roles, **`18.3 GB` peak VRAM**.

---

## Interactive Web Studio

Mirror-UI includes a 2-page warm-editorial **Gradio Portfolio Studio** (`src/demo/app.py`) with a 6-stage visual execution ribbon, an interactive diamond-axis **Mirror Comparison slider**, an inline SVG **Score Progression chart**, runnable Vite + Tailwind zip bundling, and an **Architecture & Live X-Ray** inspector.

| Live Studio — Full Execution, Mirror Compare & Generated Code | How It Works — Architecture & Live X-Ray |
| :---: | :---: |
| ![Mirror-UI Live Studio](docs/assets/demo_live_studio.png) | ![Mirror-UI Architecture X-Ray](docs/assets/demo_architecture_xray.png) |

**Live Studio Inspector Tabs**

| UIR Tree (`ui_tree.json` & Repeated Patterns) | Raw VLM vs. CV-Refined Box Overlay |
| :---: | :---: |
| ![Mirror-UI UIR Tree Tab](docs/assets/demo_tab_uir_tree.png) | ![Mirror-UI Overlay Tab](docs/assets/demo_tab_overlay.png) |

| Upload & Preview Output (`.zip` / `App.jsx`) | Activity Log & Stage Timings |
| :---: | :---: |
| ![Mirror-UI Upload and Preview Tab](docs/assets/demo_tab_upload_preview.png) | ![Mirror-UI Activity Log Tab](docs/assets/demo_tab_activity_log.png) |

Launch the studio locally (no GPU needed with `--mock-llm`, or connect a cloud GPU via `.env`):

```bash
python -m src.demo.app --mock-llm --port 7860
```

---

## System Architecture

<p align="center">
  <img src="docs/architecture/mirror_ui_architecture.svg" alt="Mirror-UI End-to-End Architecture" width="100%" />
</p>

### Pipeline 1 — Vision & Deterministic Spatial Parsing (`src/vision/`)

1. **Stage 1 (`stage1_preprocessing.py`)**: Multi-format ingestion (PNG, JPEG, PDF at 150 DPI), automatic modality detection (`screenshot` / `wireframe` / `sketch`), modality-specific cleaning, and aspect-preserving resize (`longest side <= 1280px`).
2. **Stage 2A (`stage2a_vlm.py` + `stage2a_cv_refine.py`)**: Layout detection via **ScreenVLM (316M)** using compact `ScreenTag` tokens, optionally refined by OpenCV contour/band detection for hero banners and sketch wireframes.
3. **Stage 2B (`stage2b_ocr.py`)**: Exact text extraction pinned to CPU (**EasyOCR** / **PaddleOCR**) producing axis-aligned bounding boxes without contending for GPU VRAM.
4. **Stages 3-7 (`stage3_fusion.py` -> `stage7_serialize.py`)**: Spatial fusion with orphan text recovery, containment hierarchy (`CONTAINMENT_THRESHOLD = 0.75`), row/column/gap/alignment inference, DFS structural signatures for repeated components, visual attribute sampling (fills, ink borders, font caps), coordinate back-scaling, and JSON Schema validation into `ui_tree.json`.

**Why ScreenVLM (316M) instead of fine-tuned Qwen2-VL-7B LoRA?**

| Criterion | Qwen2-VL-7B (LoRA) | ScreenVLM (Default) |
| :--- | :--- | :--- |
| Parameters | `8.54B` (BF16) | **`316M` (27x smaller)** |
| Training Data | `11.8K` samples | **`1.45M` screens (122x more)** |
| Output Format | JSON (`87.3%` valid) | Compact `ScreenTag` (regex-parsed) |
| Key Detection Metric | `R@50: 0.295` | **`PageIoU: 0.606`** |

Our LoRA run reached `80.5%` class accuracy on matched boxes but missed `70%` of dense UI elements. ScreenVLM is the default detector; Qwen2-VL remains available as an optional fallback.

### Pipeline 2 — AI Harness, RAG & Bounded Code Synthesis (`src/codegen/`)

- **Ingestion & Componentization**: Validates `ui_tree.json` against `docs/schemas/ui_tree.schema.json` and splits the UI tree into shell, section, and reusable leaf scopes.
- **Hierarchical CPU RAG (`rag/`)**: Retrieves top-3 React + Tailwind patterns per scope using `qwen3-0.6b` on CPU (`0 MB VRAM`).
- **Role-Routed SLM Fan-Out (`fanout.py`, `llm_client.py`)**: Dispatches plain-text JSX generation (`tool_calls=False` enforced by construction) across `Qwen2.5-Coder` `3B` / `7B-AWQ` roles, paired with deterministic `layout_compiler.py` (`Arm 3`).
- **Syntax & Import Gates (`syntax_gate.py`, `import_gate.py`, `repair.py`)**: Validates every generated file with Babel AST parsing, resolves local imports and package exports, blocks undeclared packages, and invokes bounded `RepairAgent` retries.
- **Render, Visual Scoring & Rollback (`browser_render.py`, `visual_comparison.py`, `assembly.py`)**: Builds the project with Vite, captures a Playwright Chromium screenshot, scores it with `SSIM`, `CW-SSIM`, `LPIPS`, and `CLIP` (CPU-pinned), and only replaces the best verified render when the score improves.

---

## Research Inspiration & Meta-Harness Evolution

<p align="center">
  <img src="docs/assets/meta_harness_loop.svg" alt="Meta-Harness Self-Evolving Loop and Verified Score Progression" width="100%" />
</p>

Mirror-UI adopts the methodology from ***"Don't Train the Model, Evolve the Harness"*** (Joel Niklaus, 2026): keep model weights frozen (`ScreenVLM 316M`, CPU `EasyOCR`, `qwen3-0.6b`, `Qwen2.5-Coder-7B-Instruct-AWQ`) and systematically improve the surrounding deterministic harness using execution traces, Playwright renders, and OpenTelemetry spans.

| Page | Type | Iter 1 | Iter 2 | Iter 3 | Iter 4 | Iter 5 | Total Lift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `landing_page` | Desktop (`1280x800`) | `0.3512` | `0.4162` | `0.4242` | `0.4475` | `0.6294` | `+0.2782` (`+79.2%`) |
| `cards_page` | Desktop (`1600x1000`) | — | — | `0.6730` | `0.6803` | `0.7268` | `+0.0538` (`+8.0%`) |
| `sketch_dashboard` | Sketch (`1344x756`) | — | — | `0.4381` | `0.4800` | `0.5331` | `+0.0950` (`+21.7%`) |
| `rico_0000` | Mobile (`1440x2560`) | — | — | `0.9102` | `0.9102` | `0.9127` | `+0.0025` |
| `rico_0002` | Mobile (`1440x2560`) | — | — | `0.3977` | `0.3977` | `0.3965` | `-0.0012` |
| `rico_0025` (unseen `val`) | Mobile (`1440x2560`) | — | — | — | — | `0.4380` | `exit 0` |
| `rico_0010` (unseen `val`) | Mobile (`1440x2560`) | — | — | — | — | `0.4332` | `exit 0` |

Full trace summaries and iteration-by-iteration patches are documented in [`docs/evaluation/harness_evolution_log.md`](docs/evaluation/harness_evolution_log.md).

---

## Quick Start & Running Mirror-UI

### Prerequisites & Installation

Requires 64-bit Python `3.10-3.13`, Node.js `18+`, and `git`.

```bash
git clone https://github.com/Mohannad-Zahra/mirror-ui.git
cd mirror-ui
python -m venv .venv
```

Activate the virtual environment:
- **Windows PowerShell:** `.\.venv\Scripts\Activate.ps1`
- **Linux / macOS:** `source .venv/bin/activate`

Install Python and Node.js dependencies (Babel validator, Vite, Playwright):

```bash
pip install -r requirements-dev.txt
cd tools && npm ci && npx playwright install chromium && cd ..
```

---

### Mode 1: Offline Smoke Test (No GPU Required)

Verify the full Pipeline 2 CLI deterministically with `--mock-llm`:

```bash
python run_codegen_pipeline.py \
  --input tests/fixtures/uir_samples/01_login_form.json \
  --output out/cli_smoke \
  --mock-llm \
  --no-render \
  --debug-trace out/cli_smoke/trace.json
```

Or launch the interactive Gradio Web Studio in mock mode:

```bash
python -m src.demo.app --mock-llm --port 7860
```

---

### Mode 2: Cloud GPU Notebook + `.env` (Recommended Without `>= 24 GB VRAM`)

If your local machine does not have `>= 24 GB VRAM`, run the unified FastAPI GPU server in **Google Colab** or **Kaggle** and connect your local CLI or Gradio Web Studio via a `.env` file. All entry points (`run_pipeline.py`, `run_codegen_pipeline.py`, `src/demo/app.py`, `src/codegen/llm_client.py`) automatically load `.env` from the repository root on startup via `src/common/env.py`.

<p align="center">
  <img src="docs/assets/remote_gpu_topology.svg" alt="Remote Cloud GPU Topology" width="100%" />
</p>

1. **Start the remote server notebook:**
   - Open [`notebooks/remote_model_server.ipynb`](notebooks/remote_model_server.ipynb) in Google Colab or Kaggle with a GPU runtime (`>= 24 GB VRAM` default for single `7B-AWQ`; set `DUAL_SLM = True` on `>= 40 GB VRAM`).
   - Run Cells 1 through 4. Cell 4 starts a `cloudflared` HTTPS quick tunnel, runs live smoke tests, and prints a ready-to-paste `.env` block.

2. **Create your local `.env` file:**
   ```bash
   cp .env.example .env
   ```
   Paste the values printed by Cell 4 into `.env`:
   ```env
   MIRROR_UI_REMOTE_URL=https://your-tunnel.trycloudflare.com
   MIRROR_UI_REMOTE_API_KEY=your-printed-api-key
   MIRROR_UI_LLM_BASE_URL=https://your-tunnel.trycloudflare.com/v1
   MIRROR_UI_LLM_API_KEY=your-printed-api-key
   MIRROR_UI_PROFILE=benchmark
   ```
   *(Do not commit `.env`; it is already listed in `.gitignore`.)*

3. **Run the Web Studio or CLI locally against the cloud GPU:**
   ```bash
   # Interactive Gradio Web Studio
   python -m src.demo.app --profile benchmark --port 7860

   # Or CLI: Pipeline 1 (Image/PDF -> ui_tree.json) then Pipeline 2 (UIR -> React + Tailwind)
   python run_pipeline.py path/to/mockup.png
   python run_codegen_pipeline.py \
     --input outputs/mockup/ui_tree.json \
     --input-image path/to/mockup.png \
     --output dist \
     --profile benchmark \
     --render \
     --debug-trace dist/trace.json
   ```

---

### Mode 3: Hosted Gemini API (`--profile laptop`)

To run Pipeline 2 CodeGen with zero local LLM GPU using Google Gemini's OpenAI-compatible endpoint, set `GEMINI_API_KEY` in `.env`:

```env
GEMINI_API_KEY=your-gemini-api-key
```

Then run with `--profile laptop` (or `--profile gemini`):

```bash
python -m src.demo.app --profile laptop --port 7860
```

---

### Mode 4: Local High-VRAM GPU (`>= 24 GB VRAM` / `>= 40 GB VRAM`)

When running directly on a GPU host with `vllm` serving `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` on `http://localhost:8000/v1`:

```bash
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
  --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.85

python -m src.codegen.llm_client --profile benchmark --check
python -m src.demo.app --profile benchmark --port 7860
```

---

## Serving Profiles & Hardware Tiers

Configured in [`configs/profiles.py`](configs/profiles.py) and documented in [`docs/guides/serving_profiles.md`](docs/guides/serving_profiles.md):

| Profile | Target Tier | Provider & Endpoint | Model Assignment |
| :--- | :--- | :--- | :--- |
| `--profile laptop` | Hosted API (no local LLM GPU) | Gemini OpenAI-compatible API | `GEMINI_MODEL` via `GEMINI_API_KEY` |
| `--profile gemini` | Hosted API (alias of `laptop`) | Gemini OpenAI-compatible API | `GEMINI_MODEL` via `GEMINI_API_KEY` |
| `--profile benchmark` | `>= 24 GB VRAM` / `>= 40 GB VRAM` | `vLLM` (`localhost:8000/v1` or tunnel) | `7B-AWQ` (shell/repair/correction) + `3B` (naming/leaf) |

### Key `run_codegen_pipeline.py` Flags

| Flag | Description |
| :--- | :--- |
| `--input PATH` | Path to input `ui_tree.json` (required). |
| `--output PATH` | Output directory for generated React project and report (default: `./dist`). |
| `--profile {laptop,benchmark,gemini}` | Serving profile for live LLM inference. |
| `--arm {0,1,2,3}` | Evaluation arm (`0`=baseline, `1`=visual+correction, `2`=compiler+SLM, `3`=compiler only). |
| `--input-image PATH` | Reference UI screenshot for Playwright visual comparison. |
| `--render` / `--no-render` | Enable or skip Playwright rendering (default: `--no-render`). |
| `--no-correction` | Disable closed-loop visual correction when `--render` is enabled. |
| `--no-rag` | Disable RAG pattern retrieval. |
| `--no-loops` | Disable automated syntax repair loop. |
| `--mock-llm` | Run deterministic mock LLM responses (offline smoke tests). |
| `--debug-trace PATH` | Write OpenTelemetry stage spans to `PATH`. |

---

## Reliability, Guardrails & Known Limitations

**Safety & Reliability Guardrails**
- **API key auth & 15 MB upload cap** on the remote FastAPI gateway (`notebooks/remote_model_server.ipynb`).
- **Zero tool-calling invariant** (`ModelRoute.tool_calls = False`): code agents emit plain text only; loop control stays in Python.
- **Babel AST check + import denylist & export validation** (`src/codegen/import_gate.py`) before bundling runnable zip archives.
- **60% token hollowing guard & best-render rollback**: broken patches or score regressions never overwrite the best verified render.
- **Fail-fast remote timeouts & GPU `asyncio.Lock`** prevent queue stalls on remote GPU sessions.

**Known Limitations**
- `ScreenVLM` internal resolution is capped at `512px`, which can merge tightly packed labels on dense pages.
- On `sketch_dashboard`, low-contrast button text and clustered checklist OCR lines remain open targets for future harness iterations.
- Animations, stateful interactions, and backend logic are outside current scope.
- Held-out `test` split evaluation remains `Pending`.

---

## Repository Structure & Documentation Index

| Path | Responsibility |
| :--- | :--- |
| [`configs/`](configs/) | Central constants, model IDs, and serving profiles (`configs/profiles.py`) |
| [`docs/`](docs/) | UIR schema, architecture SVGs, evaluation logs, and operational guides ([`docs/README.md`](docs/README.md)) |
| [`notebooks/`](notebooks/) | Remote GPU server (`remote_model_server.ipynb`), benchmarks, and fine-tuning notebooks |
| [`src/common/`](src/common/) | Shared UIR dataclasses, structural signature helpers, and `.env` loader (`env.py`) |
| [`src/vision/`](src/vision/) | Pipeline 1: Stages 1-7 (`ScreenVLM`, OpenCV refine, CPU OCR, UIR serialization) |
| [`src/codegen/`](src/codegen/) | Pipeline 2: RAG, fan-out SLM, `layout_compiler.py`, syntax/import gates, render, assembly |
| [`src/demo/`](src/demo/) | Warm-editorial 2-page Gradio portfolio studio (`app.py`, `visuals.py`) |
| [`src/evaluation/`](src/evaluation/) | RICO, Design2Code, and Meta-Harness evaluation runners |
| [`src/observability/`](src/observability/) | OpenTelemetry span tracing (`tracing.py`) |
| [`tools/`](tools/) | Node.js toolchain (Babel parser, Vite, Playwright Chromium) |

**Key Docs:** [`UIR v1.0.0 Schema`](docs/schemas/ui_tree.schema.json) · [`Harness Evolution Log`](docs/evaluation/harness_evolution_log.md) · [`Serving Profiles Guide`](docs/guides/serving_profiles.md) · [`Observability Guide`](docs/guides/observability.md) · [`CodeGen Fan-Out`](docs/architecture/codegen_fanout.md) · [`Syntax Gate`](docs/architecture/codegen_syntax_gate.md)

---

## Testing & Observability

Run the full test suite or targeted slices from the repository root:

```bash
# Full suite
pytest

# Demo, .env loader, and serving profile tests
pytest tests/test_env_loader.py tests/test_demo_app.py tests/test_serving_profiles.py -v

# CLI & integration tests
pytest tests/test_integration_rico.py tests/test_integration_d2c.py tests/test_cli_codegen.py -v
```

Pass `--debug-trace trace.json` to either `run_pipeline.py` or `run_codegen_pipeline.py` to export OpenTelemetry stage timing spans (or set `MIRROR_UI_TRACE=trace.json` in `.env`).

---

## Academic Context

Developed at the **Egyptian Chinese University (ECU)**, **Faculty of Computer Science — Major: Artificial Intelligence**.

- **Dean:** Dr. Soha Safwat
- **Course Instructors:** Dr. Marian Wagih (Computer Vision) · Dr. Noha Yehia (Natural Language Processing)
- **Teaching Assistants:** Eng. Mohamed Hamdan · Eng. Mina Nasser
