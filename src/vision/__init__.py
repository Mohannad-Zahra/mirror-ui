"""
Vision & VLM Pipeline (Person 1: Stages 1 through 7)
"""

from src.vision.stage1_preprocessing import (
    load_pdf_as_image,
    detect_modality,
    clean_sketch_image,
    resize_image_capped,
    preprocess_image,
)
from src.vision.remote_vlm import RemoteQwen2VLInference
from src.vision.stage2a_vlm import (
    build_system_prompt,
    extract_json_from_text,
    map_screentag_label,
    parse_screentag_to_raw_elements,
    validate_and_filter_elements,
    Qwen2VLInference,
    ScreenVLMInference,
    infer_elements,
)
from src.vision.stage2b_ocr import (
    extract_text_regions,
    parse_paddle_result,
    polygon_to_bbox,
)
from src.vision.stage3_fusion import (
    assign_regions,
    fuse_elements,
    orphans_to_text_blocks,
    overlap_matrix,
    run_stage3,
)
from src.vision.stage4_containment import (
    build_containment_tree,
    classify_overlap,
    detect_cycles,
    find_parents,
    resolve_cycles,
)
from src.vision.stage5_layout import (
    annotate_layout,
    classify_align,
    classify_direction,
    classify_justify,
    estimate_gap,
    mean_gap_px,
)
from src.vision.stage6_patterns import (
    detect_patterns,
    subtree_signatures,
    suggest_component_name,
    variable_props,
)
from src.vision.stage7_serialize import (
    ValidationError,
    ValidationIssue,
    ValidationReport,
    back_scale,
    draw_uir_overlay,
    serialize_uir,
    validate_uir,
)
from src.vision.pipeline import (
    draw_debug_overlay,
    run_pipeline,
    run_stage2b,
)

__all__ = [
    "load_pdf_as_image",
    "detect_modality",
    "clean_sketch_image",
    "resize_image_capped",
    "preprocess_image",
    "build_system_prompt",
    "extract_json_from_text",
    "map_screentag_label",
    "parse_screentag_to_raw_elements",
    "validate_and_filter_elements",
    "Qwen2VLInference",
    "ScreenVLMInference",
    "RemoteQwen2VLInference",
    "infer_elements",
    "extract_text_regions",
    "parse_paddle_result",
    "polygon_to_bbox",
    "draw_debug_overlay",
    "run_pipeline",
    "run_stage2b",
    "assign_regions",
    "fuse_elements",
    "orphans_to_text_blocks",
    "overlap_matrix",
    "run_stage3",
    "build_containment_tree",
    "classify_overlap",
    "detect_cycles",
    "find_parents",
    "resolve_cycles",
    "annotate_layout",
    "classify_align",
    "classify_direction",
    "classify_justify",
    "estimate_gap",
    "mean_gap_px",
    "detect_patterns",
    "subtree_signatures",
    "suggest_component_name",
    "variable_props",
    "ValidationError",
    "ValidationIssue",
    "ValidationReport",
    "back_scale",
    "draw_uir_overlay",
    "serialize_uir",
    "validate_uir",
]
