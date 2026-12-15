# Mirror-UI — Unified Project Specification (BRD & Technical Architecture)

> **Project:** Mirror-UI (Raw UI Image → Intermediate UI Representation → Verified React + Tailwind Application)  
> **Repository:** `Mohannad-Zahra/mirror-ui` (Team Size: 5 members across CV & Multi-Agent CodeGen tracks)  
> **Document Version:** 2.0 (Unified & Reconciled Source of Truth)  
> **Supersedes:** `Detailed Technical Architecture Explanation.pdf`, `person2-multiagent-architecture.md`, `docs/planning/github_issues_backlog.md`  

---

## 1. Executive Summary & Business Requirements (BRD)

### 1.1 Vision & Problem Statement
Frontend developers, designers, and product teams frequently start from static visual artifacts—screenshots, low-fidelity wireframes, hand-drawn sketches, or PDF mockups—that contain **zero structural metadata**. Turning those pixels into clean, modular, responsive React + Tailwind code manually is slow, repetitive, and error-prone. Naive one-shot Vision-to-Code prompts hallucinate text, emit monolithic non-reusable JSX, fail to compile, or drift visually from the source layout.

**Mirror-UI** solves this with a **decoupled two-pipeline architecture** connected by a frozen, framework-agnostic **Intermediate UI Representation (`ui_tree.json`)**:
1. **Pipeline 1 (CV & Spatial Parsing):** Extracts semantic UI elements, exact deterministic text, spatial containment hierarchy, layout rules, and repeated structural patterns into `ui_tree.json`.
2. **Pipeline 2 (Google ADK Multi-Agent Code Synthesis):** Abstracts repeated patterns into reusable React components, retrieves hierarchy-matched Tailwind+JSX examples via **Hierarchical RAG**, generates code in parallel across hardware-tiered profiles (`--profile laptop` vs. `--profile benchmark`), validates syntax at AST speed, and visually self-corrects rendered output in a real headless browser.

### 1.2 Target Personas & User Outcomes
- **Frontend Engineer / Rapid Prototyper:** Supplies a screenshot, wireframe, or sketch and receives a compiling, multi-file React + Tailwind project (`App.jsx` + reusable components) ready to extend.
- **Personal Laptop Developer (4 GB VRAM):** Runs the full pipeline locally (`--profile laptop`) without cloud API costs or OOM crashes to verify, test, and prototype offline.
- **ML / Systems Researcher & Evaluator:** Runs reproducible evaluations (`--profile benchmark` on 16 GB+ GPUs) with full OpenTelemetry traces, ablation metrics, and benchmark decision gates.
- **External Reviewer / Portfolio Visitor:** Interacts with a zero-setup web demo (Hugging Face Spaces ZeroGPU) to upload a UI image and inspect the generated UIR, repair loop progress, and final React output.

### 1.3 Scope & Boundaries

#### In Scope
- **Input Modalities:** Clean UI screenshots, gray-box wireframes, hand-drawn sketches, and single-page PDFs (page 1 rendered to PNG).
- **Pipeline 1 (Stages 1–7):** Preprocessing, modality detection, parallel VLM element detection + deterministic OCR, bipartite IoU spatial fusion, pure-Python containment/layout/DFS-subtree parser, UIR validation, coordinate back-scaling, and debug overlay generation.
- **Frozen Contract (`UIR v1.0.0`):** `ui_tree.json` + `ui_tree.schema.json` including `modality` (`screenshot` | `wireframe` | `sketch`).
- **Pipeline 2 (Google ADK Workflow-of-Agents):** `IngestionAgent`, `ComponentizationAgent`, `CodeGenerationPipeline` (fan-out/fan-in + Hierarchical RAG), Loop #1 `ValidationLoop` (Babel AST + repair), Loop #2 `RenderCompareLoop` (Vite + Playwright + profile-tiered visual ensemble + targeted correction + syntax guard), and `OutputAssemblyAgent`.
- **Dual Runtime Profiles & Per-Agent Routing:** `--profile laptop` (4 GB VRAM, Ollama 3B) and `--profile benchmark` (16 GB+ Kaggle/HF, vLLM 7B AWQ + full 5-metric visual stack).
- **Mandatory Benchmark Decision Gates:** Empirical comparisons for RAG embedding size (0.6B vs. 4B/8B) and 3B vs. 7B routing + M3 CLIP visual re-ranking.
- **Observability, Evaluation & Demo:** OpenTelemetry tracing on ADK events, RICO/WebSight & Design2Code evaluation harnesses, and a public ZeroGPU Gradio demo.

#### Out of Scope
- Prescribing Tailwind classes, React component names, or prop names inside Pipeline 1 (`ui_tree.json` remains strictly framework-agnostic).
- Emitting raw pixel CSS values in UIR layout fields (semantic labels only).
- **Fine-tuning a 1B–4B code LLM** (explicitly rejected due to synthetic UIR→JSX dataset cost, catastrophic forgetting in visual repair loops, and duplication of Person 1's QLoRA track).
- Multi-page PDF parsing (v1 renders page 1 only), multi-tenant SaaS auth, or CAPTCHA/anti-bot bypasses.

### 1.4 Business & Technical KPIs

| Track | Metric | Target / Purpose |
|---|---|---|
| **Pipeline 1 (CV)** | Element Detection IoU / mAP | Evaluated on RICO & WebSight held-out samples |
| **Pipeline 1 (Hierarchy)** | Tree Edit Distance (TED) | Measures Stage 4–6 structural accuracy vs. ground truth |
| **Pipeline 2 (Syntax)** | Compilation Pass Rate (CPR) | High first-pass + post-`ValidationLoop` Vite build success |
| **Pipeline 2 (Visual)** | CW-SSIM, Element Match, LPIPS, CLIP, DreamSim | Composite convergence score on Design2Code benchmark |
| **Efficiency & Access** | Local 4 GB VRAM Execution | `--profile laptop` runs end-to-end without CUDA OOM |
| **Observability** | OpenTelemetry Trace Coverage | 100% of ADK agent & tool stages emit latency/status spans |

### 1.5 Objective Progress Tracking Model
Progress is measured directly from **GitHub Milestones, Parent User Stories, and Child Task Issues** in `Mohannad-Zahra/mirror-ui`:

$$\text{Milestone Progress (\%)} = \frac{\text{Closed Child Issues in Milestone}}{\text{Total Active Child Issues in Milestone}} \times 100$$

$$\text{User Story Progress (\%)} = \frac{\text{Checked Child Issues in Story Tasklist}}{\text{Total Child Issues in Story Tasklist}} \times 100$$

- **Definition of Ready (DoR):** Issue belongs to a Milestone (`milestone-1/2/3`), is linked under a Parent User Story (`type:user-story`), has clear scope, and has testable BDD/checklist Acceptance Criteria.
- **Definition of Done (DoD):** All Acceptance Criteria checked, unit/integration tests pass, OpenTelemetry/contract checks pass (where applicable), PR reviewed and merged, and parent User Story checklist updated.

---

## 2. End-to-End Technical Architecture

![Mirror-UI End-to-End Architecture](../architecture/mirror_ui_architecture.svg)

### 2.1 Architecture Philosophy (Reconciled Decisions)
This specification reconciles earlier planning drafts into one authoritative design:
1. **Open-Weight, Local-First Inference:** Uses self-hosted `docling-project/ScreenVLM` (default Stage 2A screenshot parser, with `Qwen2-VL-7B` available as fallback/remote option) and `Qwen2.5-Coder` via `vLLM` / `Ollama` (Pipeline 2) instead of paid external frontier APIs (Claude/GPT-4o).
2. **Workflow-of-Agents over Unconstrained Swarms:** Pipeline 2 uses Google ADK (`SequentialAgent`, `ParallelAgent`, `LoopAgent`, `Custom` agents). Deterministic tools handle everything except the four places needing generative flexibility backed by external non-LLM verification: component naming, code generation, syntax repair, and visual self-correction.
3. **Profile-Tiered Visual Ensemble:** Replaces single-metric or 2-metric (SSIM+CLIP) checks with CW-SSIM + element matching + CLIP in Laptop mode, expanding to the full 5-metric ensemble (+ LPIPS + DreamSim gate) in Benchmark mode.
4. **CLI + Gradio Portfolio Demo:** Primary interface is a reproducible CLI (`run_codegen_pipeline.py`) paired with a Hugging Face Spaces ZeroGPU Gradio web demo (replacing an unbuilt standalone FastAPI service).

---

### 2.2 Pipeline 1 — Computer Vision & Spatial Parsing (Person 1)
Pipeline 1 is **feedforward and deterministic at inference time** (no visual self-correction loops; only a syntactic JSON-parse retry in Stage 2A):

1. **Stage 1 — Input Preprocessing:**
   - Multi-format image loader + PDF page-1 renderer (`PDF → PNG`).
   - Modality detection classifying input as `screenshot`, `wireframe`, or `sketch`.
   - Sketch cleaning (thresholding/denoising) and resolution capping while recording `(scale_x, scale_y)`.
2. **Stage 2A — VLM Element Detection (Parallel Branch A):**
   - `docling-project/ScreenVLM` (default compact 316M ScreenTag parser mapped across 55 classes into the 26-type UIR vocabulary) with `Qwen2-VL-7B-Instruct` retained via `QWEN_MODEL_NAME` for sketch/wireframe fallback and remote Gradio Space inference.
   - Emits element `type` (from 26-type vocabulary), bounding box, and optional style hints, with retry + post-parse validation.
3. **Stage 2B — Deterministic OCR (Parallel Branch B):**
   - `PaddleOCR` (`DB++` detector + `SVTR`/`CRNN` recognizer) extracting exact text strings and polygon → AABB bounding boxes.
4. **Stage 3 — Spatial Fusion:**
   - Bipartite IoU matching (`IoU ≥ 0.5` assigns text label to smallest containing VLM element; multi-OCR container hits become `child_text_nodes`; unmatched OCR regions become orphaned text nodes; icons/images allow `text = null`).
5. **Stages 4–6 — Pure-Python Deterministic Spatial/Layout Parser (No ML):**
   - **Stage 4 (Containment Tree):** Area-sorted parent lookup (`intersection / child_area ≥ 0.8`, calibrated via RICO grid search) + cycle detection and overlapping-sibling resolution.
   - **Stage 5 (Layout Annotation):** Resolution-independent `row`/`column`/`grid` classifier (center-coordinate std-dev relative to element size), RICO-calibrated semantic `gap` (`none` | `small` | `medium` | `large`), `align` (`start` | `center` | `end` | `stretch`), and `justify` (`start` | `center` | `end` | `between`).
   - **Stage 6 (Pattern Detection):** Linear $O(n)$ DFS structural-signature hashing (`docs/architecture/structural_signature_spec.md`) flagging repeated sibling subtrees (`repeated_pattern`).
6. **Stage 7 — UIR Validation & Serialization:**
   - Hard/soft structural validation, coordinate back-scaling to original input pixel space, debug overlay image export, and serialization to `ui_tree.json`.

---

### 2.3 The Frozen Interface Contract (`ui_tree.json`, UIR v1.0.0)
- **Allowed `type` vocabulary (26 types):** `container`, `card`, `button`, `input`, `image`, `icon`, `navbar`, `sidebar`, `modal`, `tab`, `checkbox`, `radio`, `switch`, `avatar`, `divider`, `badge`, `link`, `text_block`, `section`, `header`, `footer`, `form`, `list`, `table`, `select`, `textarea`.
- **Top-level metadata:** `schema_version` (`1.0.0`), `modality` (`screenshot` | `wireframe` | `sketch`), `image_dimensions` (`width`, `height`), `root`.
- **Node fields:** `id`, `type`, `bounds` (`x`, `y`, `w`, `h` in original pixels), `text`, `child_text_nodes`, `style_hints`, `direction`, `gap`, `align`, `justify`, `parent_id`, `children`, `repeated_pattern` (`is_repeated`, `instance_count`, `suggested_component_name`, `variable_props`).

---

### 2.4 Pipeline 2 — Google ADK Multi-Agent Code Synthesis (Person 2)
Root orchestrator is an ADK `SequentialAgent` chaining six stages, keeping large binary payloads (screenshots, code bundles) in **ADK Artifacts** and lightweight structured data in **Session State**:

1. **`IngestionAgent` (Custom, No LLM):** Validates `ui_tree.json` against `ui_tree.schema.json` using Pydantic/JSON Schema; fails fast on contract violations.
2. **`ComponentizationAgent` (`SubtreeHashTool` + `ComponentNamingAgent`):**
   - `SubtreeHashTool` independently recomputes DFS structural signatures to verify Person 1's `repeated_pattern` flags.
   - `ComponentNamingAgent` (uses small 3B model with vLLM guided JSON decoding) names reusable components (`ProductCard`, `NavBar`, `Form`) and diffs variable vs. constant fields into typed React props + `.map()` data arrays.
3. **`CodeGenerationPipeline` (`ParallelAgent` Fan-Out / Fan-In + Hierarchical RAG):**
   - **Hierarchical RAG (`RAGRetrievalTool`):** ChromaDB persisted on disk with metadata filtering (`level` ∈ {`page_shell`, `section`, `component`}, `ui_type`, `layout_direction`, `parent_id`). Default embedder is **`Qwen3-Embedding-0.6B` on CPU** (preventing VRAM OOM while awaiting Benchmark Gate 1), with graceful fallback to unfiltered search at the same level if strict filters return 0 hits.
   - **Milestone 3 Conditional Multimodal Re-Ranker:** When `modality == "screenshot"`, reuses the already-loaded CLIP encoder to visually re-rank top candidates against the cropped node region; **automatically disabled** for `wireframe` and `sketch` inputs to avoid domain-gap noise.
   - **Fan-Out / Fan-In `CodeGenAgent`:** Generates the top-level page shell first, fans out sibling UIR subtrees concurrently via `ParallelAgent`, and merges them with parent context. Coder agents emit pure JSX text (zero ADK tool-calls) to bypass Qwen2.5-Coder's `hermes` parser mismatch in vLLM.
4. **Loop #1 — `ValidationLoop` (`LoopAgent` — Fast Syntax / AST Gate):**
   - `JSXValidatorAgent` (Custom) invokes `tools/babel_validate.js` (`@babel/parser` with `errorRecovery: true`) and validates Tailwind class names in milliseconds.
   - Auto-fixes trivial issues deterministically; routes non-trivial syntax errors with exact line/column diagnostics to `RepairAgent`, rewriting only the failing file.
5. **Loop #2 — `RenderCompareLoop` (`LoopAgent` — Visual Self-Correction):**
   - `BrowserRenderAgent` (Custom) boots `tools/vite_render.mjs` and captures a headless Chromium PNG via `tools/playwright_shoot.mjs` at the exact input image viewport (or captures compiler/runtime stderr on build failure).
   - `VisualComparisonAgent` (Custom) runs the profile-tiered ensemble:
     - **Laptop Profile:** `CW-SSIM` + `Design2Code Bbox/Text/Color Matching` (Jonker-Volgenant) + `CLIP`.
     - **Benchmark Profile:** Adds `LPIPS` (patch perceptual diff) every iteration + `DreamSim` on accept/reject gating.
   - `CorrectionPlannerAgent` maps low-scoring regions back to UIR node IDs and notes any score regressions.
   - `TargetedCorrectionAgent` edits **only** the implicated components and runs a fast Babel syntax check before re-rendering.
   - Terminated by a deterministic **Python `exit_condition`** (`max_iterations` = 3–5 or composite threshold met). Tracks the **highest composite-score candidate** across all iterations.
6. **`OutputAssemblyAgent` (Custom, No LLM):** Writes the best-scoring candidate (`App.jsx`, modular components, data files) and exports OpenTelemetry execution traces.

---

### 2.5 Dual Runtime Profiles & Compute Tiering

| Tier / Profile | Hardware | Serving & Models | Visual Metrics | Purpose |
|---|---|---|---|---|
| **`--profile laptop`** | Personal Laptop (GTX 1650 4 GB VRAM + CPU) | `Ollama` (`Qwen2.5-Coder-3B` GGUF Q4_K_M) + `Qwen3-Embedding-0.6B` (CPU) | `CW-SSIM` + `Bbox/Text/Color` + `CLIP` | Zero-cost offline dev, plumbing, local user execution |
| **`--profile benchmark`** | Kaggle (`P100` 16 GB / `2×T4`) or Azure GPU | `vLLM` (`Qwen2.5-Coder-7B` AWQ 4-bit, `3B` for naming/leaf) + `Qwen2-VL-7B` | Full 5-Metric Stack (`+ LPIPS + DreamSim`) | Evaluation runs, ablations, benchmark gates |
| **Public Demo** | Hugging Face Spaces (`ZeroGPU` H200) | Gradio interactive web app | Full / Fast toggle | Shareable portfolio & academic demo |

---

## 3. Mandatory Benchmark Decision Gates

Forward architectural choices on embeddings, model sizing, and multimodal retrieval are **gated by empirical benchmarks in Milestone 2** rather than assumptions:

| Gate | Experiment | Metrics Measured | Decision Rule |
|---|---|---|---|
| **Benchmark Gate 1 (`ISSUE-049`)** | `Qwen3-Embedding-0.6B` (CPU) vs. `Qwen3-Embedding-4B` vs. `Qwen3-Embedding-8B` on the Hierarchical UI Pattern Corpus | Recall@3, MRR, query latency (ms), peak co-resident GPU VRAM (GB) | Keep `0.6B` as default if Recall@3 is within ≤3% of `8B` and avoids GPU OOM; otherwise promote `4B` for `--profile benchmark` only. |
| **Benchmark Gate 2 (`ISSUE-050`)** | Ablation on Design2Code subset: (A) `3B` one-shot, (B) `3B` + Hier-RAG + Loops, (C) `7B` + Hier-RAG + Loops, (D) Per-Agent `3B/7B` Hybrid | Compilation Pass Rate, CW-SSIM, CLIP, DreamSim, end-to-end latency, VRAM | Lock default per-agent routing table (`3B` vs `7B` per agent) and confirm whether `--profile laptop` 3B visual loop improves or degrades scores (adjusting `max_iterations` accordingly). |
| **M3 Visual Re-Rank Gate (`ISSUE-051`)** | Hierarchical Text RAG vs. Text + CLIP Visual Re-Ranker on clean screenshots | Top-3 pattern relevance & downstream CW-SSIM / DreamSim delta | Enable CLIP re-ranker by default for `modality == "screenshot"` only if it improves visual scores without regressing latency. |

---

## 4. Unresolved Questions & Calibration Registry

| ID | Question | Current Decision / Resolution Path | Owner |
|---|---|---|---|
| **UQ-01** | Final UIR v1.0.0 schema fields & `modality` field | Freeze in `ISSUE-001` (`ui_tree.schema.json` + login example). | Person 1 & 2 |
| **UQ-02** | Exact DFS structural signature format | Freeze in `ISSUE-002` (`docs/architecture/structural_signature_spec.md`). | Person 1 & 2 |
| **UQ-03** | Containment threshold final value | Grid search `[0.70, 0.75, 0.80, 0.85, 0.90]` on RICO (`ISSUE-016`). | Person 1 |
| **UQ-04** | Gap semantic label thresholds | Calibrate on RICO gap distribution (`ISSUE-019`). | Person 1 |
| **UQ-05** | Visual ensemble composite weights | Calibrate on 20–30 hand-labeled pages (`ISSUE-041` / `ISSUE-045`). | Person 2 |
| **UQ-06** | Max `RenderCompareLoop` iterations | Default `3` for `laptop`, `5` for `benchmark` (confirmed in Gate 2). | Person 2 |
| **UQ-07** | Multi-page PDF handling | v1 renders page 1 only (`ISSUE-004`). | Person 1 |
| **UQ-08** | Wireframe vs. screenshot modality detection | Explicit 3-way `modality` tag (`screenshot` / `wireframe` / `sketch`) in `ISSUE-005` so M3 CLIP re-ranking cleanly skips non-screenshots. | Person 1 |

---

## 5. Three-Milestone Roadmap & User Story Map

Because Mirror-UI spans two independent pipelines, a visual self-correction loop, empirical benchmark gates, and a public demo, work is organized into **3 Milestones** and **11 Parent User Stories**:

### Milestone 1 — Foundation, CV Perception & Core Single-Pass CodeGen
*Goal: Lock the UIR v1.0.0 contract, deliver working Stage 1–7 CV→UIR generation, and deliver a compiling single-pass React+Tailwind generator with Hierarchical RAG and `--profile laptop` / `--profile benchmark` support.*
- **US-01:** Establish Shared UIR Contract & Project Foundation (`ISSUE-001`, `ISSUE-002`, `ISSUE-003`)
- **US-02:** Preprocess Multi-Modal UI Inputs & Extract Visual Elements + Exact Text (`ISSUE-004` to `ISSUE-011`)
- **US-03:** Reconstruct Semantic UI Hierarchy, Layout & Repeated Patterns into Validated UIR (`ISSUE-012` to `ISSUE-024`, deduplicating `ISSUE-019`)
- **US-04:** Validate UIR, Abstract Reusable Components & Enable Hierarchical Pattern Retrieval (`ISSUE-028` to `ISSUE-031`)
- **US-05:** Generate & Syntax-Validate Modular UI Code Across Hardware Profiles (`ISSUE-032` to `ISSUE-037`)

### Milestone 2 — Visual Self-Correction, Benchmarking & Evaluation Harness
*Goal: Close Loop #2 (`RenderCompareLoop`), instrument OpenTelemetry, fine-tune/evaluate CV perception, and execute Benchmark Gates 1 & 2 to lock final embedder and 3B/7B routing decisions.*
- **US-06:** Render Generated UI & Iteratively Self-Correct Visual Discrepancies (`ISSUE-038` to `ISSUE-043`)
- **US-07:** Instrument End-to-End Pipeline Observability & Execution Tracing (`ISSUE-044`)
- **US-08:** Evaluate Visual Perception Accuracy & Fine-Tune UI Detection (`ISSUE-025`, `ISSUE-026`, `ISSUE-027`)
- **US-09:** Evaluate Code Generation Quality & Execute Mandatory Benchmark Decision Gates (`ISSUE-045`, `ISSUE-049`, `ISSUE-050`)

### Milestone 3 — Multimodal RAG Enhancement, E2E Integration & Public Demo
*Goal: Add conditional screenshot CLIP re-ranking (if justified), validate Image→UIR→App.jsx end-to-end on RICO and Design2Code, polish CLI docs, and launch the interactive portfolio demo.*
- **US-10:** Enhance Screenshot Pattern Retrieval with Conditional Visual Re-Ranking (`ISSUE-051`)
- **US-11:** Verify End-to-End System Integration, CLI Usability & Public Interactive Demo (`ISSUE-046`, `ISSUE-047`, `ISSUE-048`, `ISSUE-052`)

---

## 6. Industry-Standard Issue & User Story Governance

- **Parent User Stories (`type:user-story`):** Written following **INVEST** (*Independent, Negotiable, Valuable, Estimable, Small, Testable*), using the `As a / I want / So that` persona format, **BDD (`Given / When / Then`) Acceptance Criteria**, an **Outcome-Focused Tasklist** linking child issues (`- [ ] #N`), and a **Definition of Done (DoD)**. Stories define **what objective must be achieved**, giving engineers freedom on implementation details.
- **Child Issues (`type:task` / `type:benchmark`):** Retain the structured backlog format (`Epic`, `Priority`, `Dependencies`, `Purpose`, `Scope`, `Acceptance Criteria`) while staying outcome-oriented and tagged with:
  - **GitHub Milestone:** `Milestone 1`, `Milestone 2`, or `Milestone 3`
  - **Milestone Label:** `milestone-1`, `milestone-2`, `milestone-3`
  - **Type Label:** `type:user-story`, `type:task`, `type:benchmark`
  - **Track Label:** `pipeline:shared`, `pipeline:cv`, `pipeline:codegen`, `pipeline:demo`
  - **Priority Label:** `priority:p0`, `priority:p1`, `priority:p2`
