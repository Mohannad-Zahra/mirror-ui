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
    validate_and_filter_elements,
    Qwen2VLInference,
    infer_elements,
)
from src.vision.stage2b_ocr import (
    extract_text_regions,
    parse_paddle_result,
    polygon_to_bbox,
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
    "validate_and_filter_elements",
    "Qwen2VLInference",
    "RemoteQwen2VLInference",
    "infer_elements",
    "extract_text_regions",
    "parse_paddle_result",
    "polygon_to_bbox",
    "draw_debug_overlay",
    "run_pipeline",
    "run_stage2b",
]
