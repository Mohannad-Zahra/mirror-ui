"""
Project Configuration
Contains standard settings for Stage 1 (Preprocessing) and Stage 2A (ScreenVLM / Qwen2-VL Inference).
"""

# Maximum resolution for the longest dimension of the image
MAX_IMAGE_DIMENSION = 1280

# PDF rendering resolution (DPI)
PDF_DPI = 150

# Default Hugging Face model identifier for Stage 2A VLM
DEFAULT_MODEL_NAME = "docling-project/ScreenVLM"

# ScreenVLM defaults (compact 316M Idefics3-based complete screen parser)
SCREENVLM_MODEL_NAME = "docling-project/ScreenVLM"
SCREENVLM_NORM_SIZE = 500
SCREENVLM_MAX_NEW_TOKENS = 3072
SCREENVLM_NO_REPEAT_NGRAM_SIZE = 0
SCREENVLM_NMS_IOU_THRESHOLD = 0.85
SCREENVLM_PROMPT = "Generate the screen representation for this UI:"

# Stage 2A-CV deterministic refinement enabled by default for screenshot modality
CV_REFINE_ENABLED = True

# Qwen2-VL fallback / sketch-capable model identifiers
QWEN_MODEL_NAME = "Qwen/Qwen2-VL-7B-Instruct"

# Smaller model option for quick local testing on lower VRAM
LIGHTWEIGHT_MODEL_NAME = "Qwen/Qwen2-VL-2B-Instruct"

# 4-bit Quantization setting (recommended for 12GB GPUs)
USE_4BIT_QUANTIZATION = True

# Maximum number of retries if the VLM returns invalid JSON
MAX_PARSE_RETRIES = 2

# ISSUE-035/036: how many times loop #1 hands a file to the RepairAgent before giving up and
# reporting status="syntax_failed". Three attempts is the backlog's number; a fourth only burns
# tokens on a file the model has already failed to fix twice.
MAX_REPAIR_ATTEMPTS = 3

# Strict UI Element Type Vocabulary (26 types, synced with docs/schemas/ui_tree.schema.json)
UI_TYPE_VOCABULARY = [
    "container",
    "card",
    "button",
    "input",
    "image",
    "icon",
    "navbar",
    "sidebar",
    "modal",
    "tab",
    "checkbox",
    "radio",
    "switch",
    "avatar",
    "divider",
    "badge",
    "link",
    "text_block",
    "section",
    "header",
    "footer",
    "form",
    "list",
    "table",
    "select",
    "textarea"
]


# Schema contract version (synced with docs/schemas/ui_tree.schema.json)
SCHEMA_VERSION = "1.0.0"

# --- Stage 2B: OCR -----------------------------------------------------------
# Keep OCR regions with confidence >= this value (ISSUE-010).
CONFIDENCE_THRESHOLD_OCR = 0.6

# --- Stage 3: Spatial fusion -------------------------------------------------
# Overlap ratio (intersection / text_area) >= this assigns an OCR region to a VLM element.
IOU_ASSIGNMENT_THRESHOLD = 0.5
# An OCR region whose best overlap ratio is below this is definitely orphaned (0.3-0.5 also orphaned).
IOU_ORPHAN_THRESHOLD = 0.3
# If the top-two overlap ratios differ by <= this margin, prefer the smaller element.
IOU_AMBIGUITY_MARGIN = 0.05
# OCR regions in one element with Y-centre spread <= this (px) are merged into one line.
TEXT_SAME_LINE_Y_TOLERANCE_PX = 5

# --- Stage 4: Containment ----------------------------------------------------
# intersection / child_area >= this assigns a parent.
# Calibrated via grid search on 200 RICO samples (UQ-03 / ISSUE-016, mean TED = 1.9350;
# see docs/calibration/containment.json).
CONTAINMENT_THRESHOLD = 0.75

# --- Stage 5: Layout ---------------------------------------------------------
# Gap label cut-offs in px: < 11 "none", < 37 "small", < 91 "medium", else "large".
# Calibrated via Jenks natural breaks (k=4) on 200 RICO samples / 208 containers
# (UQ-04 / ISSUE-019; see docs/calibration/gaps.json).
GAP_THRESHOLDS_PX = (11, 37, 91)
# Coefficient-of-variation cut-off for row/column classification (ISSUE-017).
DIRECTION_CV_THRESHOLD = 0.3
# Centres within this fraction of mean element size fall in the same grid band (ISSUE-017).
GRID_BAND_TOLERANCE = 0.5
# std(edge) / mean(cross-size) below this = aligned on that edge (ISSUE-018).
ALIGN_CV_THRESHOLD = 0.1
# Leading/trailing space <= this fraction of parent extent = touches edge (ISSUE-018).
JUSTIFY_EDGE_TOLERANCE_RATIO = 0.05

# --- Stage 7: UIR Validation & Serialization ---------------------------------
# Rounding slack (px) before clamping back-scaled boxes to original image bounds (ISSUE-023).
BOUNDS_TOLERANCE_PX = 1.0

# Semantic label vocabularies (synced with docs/schemas/ui_tree.schema.json)
MODALITY_VOCABULARY = ("screenshot", "wireframe", "sketch")
DIRECTION_VOCABULARY = ("row", "column", "grid", "none")
GAP_VOCABULARY = ("none", "small", "medium", "large")
ALIGN_VOCABULARY = ("start", "center", "end", "stretch")
JUSTIFY_VOCABULARY = ("start", "center", "end", "between")

# --- Stage 2A: remote inference (optional) -----------------------------------
# Off by default: Stage 2A loads Qwen2-VL locally with transformers.
# When True, Stage 2A sends the image and prompt to a hosted Gradio Space
# (for example a free Hugging Face ZeroGPU Space) instead of loading the model.
STAGE2A_REMOTE_ENABLED = False
STAGE2A_REMOTE_SPACE = "GanymedeNil/Qwen2-VL-7B"
STAGE2A_REMOTE_API_NAME = "/run_example"
STAGE2A_REMOTE_IMAGE_PARAM = "image"
STAGE2A_REMOTE_TEXT_PARAM = "text_input"

# --- Pipeline 2: Hierarchical RAG (ISSUE-030 / ISSUE-031) --------------------
# Regression fix: these five names are imported by src/codegen/rag/* and were
# missing from main after the US-04 merge, which made every RAG import fail.
# The RAG corpus is split into the three hierarchy levels from spec section 2.4.
RAG_LEVELS = ("page_shell", "section", "component")
# ChromaDB collection name inside the persistent directory.
RAG_COLLECTION = "ui_patterns"
# Persisted index location, relative to the repository root (gitignored build artifact).
RAG_PERSIST_DIR = "data/rag/chroma"
# Hits returned per retrieval stage.
# 3 matches the retrieval contract in docs/planning/github_issues_backlog.md (ISSUE-031:
# "top_k=3 returns exactly 3 results") and the default of rag_retrieval_tool().
# Benchmark Gate 1 (ISSUE-049) may tune it later.
RAG_TOP_K = 3
# Embedder spec consumed by src.codegen.rag.embeddings.get_embedder().
# CPU-only by design: keeps GPU VRAM free for the coder model (revisited in Gate 1).
RAG_EMBEDDER_DEFAULT = "qwen3-0.6b"
# Conditional hybrid visual re-ranker for screenshot-modality RAG retrieval (#52).
RAG_VISUAL_RERANK_ENABLED: bool = False  # Enabled only after before/after benchmark passes
RAG_VISUAL_RERANK_ALPHA: float = 0.30    # Weight on CLIP visual similarity [0, 1]
RAG_VISUAL_CANDIDATE_K: int = 10         # Text candidates fetched before visual re-ranking
RAG_THUMBNAILS_DIR: str = "data/rag/thumbnails"
