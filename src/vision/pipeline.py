"""
Pipeline Orchestrator (Person 1 CV Pipeline: Stage 1 -> Stage 2A + Stage 2B)

Connects Input Preprocessing, then runs ScreenVLM / Qwen2-VL Element Inference (Stage 2A)
and PaddleOCR Text Extraction (Stage 2B) in parallel on the same normalized image.
Includes an optional debug visualization tool to overlay bounding boxes.
"""

import os
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from configs.config import (
    CV_REFINE_ENABLED,
    DEFAULT_MODEL_NAME,
    PDF_DPI,
    STAGE2A_REMOTE_ENABLED,
)
from src.vision.stage1_preprocessing import load_pdf_as_image, preprocess_image
from src.vision.remote_vlm import resolve_remote_vlm_url
from src.vision.stage2a_vlm import infer_elements, Qwen2VLInference, ScreenVLMInference
from src.vision.stage2a_cv_refine import refine_stage2a_result
from src.vision.stage2b_ocr import extract_text_regions
from src.vision.stage3_fusion import orphans_to_text_blocks, run_stage3
from src.vision.stage4_containment import build_containment_tree, group_horizontal_bands
from src.vision.stage5_layout import annotate_layout
from src.vision.stage6_patterns import detect_patterns
from src.vision.stage7_serialize import scale_uir_tree, serialize_uir
from src.vision.visual_attributes import extract_visual_attributes
from src.common.types import Stage1Result, Stage2AResult, TextRegion


def run_stage2b(
    normalized_image_path: str,
    ocr_engine: Optional[Any] = None
) -> Tuple[List[TextRegion], Dict[str, Any]]:
    """
    Runs Stage 2B and never raises: an OCR failure must not stop Stage 2A's result.

    Returns the text regions and a result dict with status ('success' or 'failed'),
    error_message, region_count and text_regions (the shape stored in the output JSON).
    """
    try:
        regions = extract_text_regions(normalized_image_path, ocr_engine=ocr_engine)
        status, error = "success", None
    except Exception as exc:  # OCR is optional for the VLM result, report and carry on
        regions, status, error = [], "failed", f"{type(exc).__name__}: {exc}"
    return regions, {
        "status": status,
        "error_message": error,
        "region_count": len(regions),
        "text_regions": [r.to_dict() for r in regions],
    }


def draw_debug_overlay(
    image_path: str,
    stage2_result: Stage2AResult,
    output_path: str
) -> None:
    """
    Draws predicted bounding boxes and type labels onto the image.
    Helpful for visually inspecting VLM predictions during development.
    """
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Simple distinct colors for element types
    color_palette = {
        "button": "#FF3B30",
        "container": "#007AFF",
        "card": "#34C759",
        "input": "#FF9500",
        "image": "#AF52DE",
        "icon": "#5856D6",
        "navbar": "#5AC8FA",
        "sidebar": "#FF2D55",
        "text_block": "#8E8E93"
    }
    default_color = "#32D74B"

    for elem in stage2_result.elements:
        b = elem.bounds
        x0, y0 = b.x, b.y
        x1, y1 = b.x + b.w, b.y + b.h

        color = color_palette.get(elem.type, default_color)

        # Draw bounding rectangle
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)

        # Draw label tag
        label = f"{elem.type} [{elem.id}]"
        # Background badge for text label
        draw.rectangle([x0, max(0, y0 - 16), x0 + len(label) * 8 + 4, y0], fill=color)
        draw.text((x0 + 2, max(0, y0 - 15)), label, fill="white")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image.save(output_path)
    print(f"[Debug] Saved visualization overlay to: {output_path}")


def run_pipeline(
    input_file_path: str,
    output_dir: str = "outputs",
    model_name: str = DEFAULT_MODEL_NAME,
    use_4bit: bool = True,
    vlm_engine: Optional[Any] = None,
    save_debug_image: bool = True,
    run_ocr: bool = True,
    ocr_engine: Optional[Any] = None,
    on_stage: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    modality_override: Optional[str] = None,
    cv_refine: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Runs the vision pipeline: Stage 1, then Stage 2A (VLM) and Stage 2B (OCR) in parallel.

    Parameters:
        input_file_path: Path to raw input image or PDF.
        output_dir: Folder to store normalized images, debug overlays, and JSON results.
        model_name: Hugging Face model id.
        use_4bit: Whether to load model with 4-bit quantization.
        vlm_engine: Optional pre-loaded VLM inference instance (ScreenVLMInference or Qwen2VLInference).
        save_debug_image: Whether to generate a bounding box overlay PNG.
        run_ocr: Whether to run Stage 2B (PaddleOCR). On by default.
        ocr_engine: Optional pre-built OCR engine (mainly for tests).
        on_stage: Optional callback ``(stage_name, payload)`` invoked after Stage 1, Stage 2A/2B, and Stages 3-7.
        modality_override: Optional forced modality (``"screenshot"``, ``"wireframe"``, or ``"sketch"``).
        cv_refine: Opt-in. Recover / snap / relabel the VLM boxes with flat-colour region evidence
            (``stage2a_cv_refine``). Off by default so published Stage 2A numbers are unchanged.

    Returns:
        Dictionary containing metadata, the Stage 1 result, the Stage 2A element list
        and the Stage 2B text regions. Stage 3 (fusion) is what combines the two.
    """
    os.makedirs(output_dir, exist_ok=True)

    forced_type = modality_override if modality_override in ("screenshot", "wireframe", "sketch") else None

    print(f"\n=== [Stage 1] Preprocessing Input: {input_file_path} ===")
    stage1_res = preprocess_image(
        input_path=input_file_path,
        output_dir=os.path.join(output_dir, "normalized"),
        max_dim=1280,
        forced_input_type=forced_type,
    )
    print(f"  Modality detected : {stage1_res.input_type}")
    print(f"  Original size     : {stage1_res.original_size}")
    print(f"  Normalized size   : {stage1_res.normalized_size}")
    print(f"  Resize ratio      : {stage1_res.resize_ratio:.4f}")
    if on_stage is not None:
        on_stage(
            "stage1",
            {
                "modality": stage1_res.input_type,
                "original_size": stage1_res.original_size,
                "normalized_size": stage1_res.normalized_size,
                "resize_ratio": stage1_res.resize_ratio,
                "normalized_image_path": stage1_res.normalized_image_path,
            },
        )

    print(f"\n=== [Stage 2A] VLM element inference ({model_name}) + [Stage 2B] OCR, in parallel ===")
    if vlm_engine is None:
        if resolve_remote_vlm_url():
            vlm_engine = ScreenVLMInference(use_remote=True)
        elif STAGE2A_REMOTE_ENABLED:
            vlm_engine = Qwen2VLInference(use_remote=True)
        elif "screenvlm" in model_name.lower():
            if stage1_res.input_type in ("wireframe", "sketch"):
                print(
                    f"  [2A] Warning: ScreenVLM is optimized for web screenshots "
                    f"(detected modality: {stage1_res.input_type}); consider passing "
                    "QWEN_MODEL_NAME for sketch/wireframe inputs."
                )
            vlm_engine = ScreenVLMInference(model_name=model_name, use_4bit=use_4bit)
        else:
            vlm_engine = Qwen2VLInference(model_name=model_name, use_4bit=use_4bit)

    image_path = stage1_res.normalized_image_path
    # Both stages only read the same normalized image file and share no state.
    with ThreadPoolExecutor(max_workers=2) as pool:
        vlm_future = pool.submit(infer_elements, normalized_image_path=image_path, vlm_engine=vlm_engine)
        ocr_future = pool.submit(run_stage2b, image_path, ocr_engine) if run_ocr else None
        stage2_res = vlm_future.result()
        if ocr_future is not None:
            ocr_regions, stage2b_dict = ocr_future.result()
        else:
            ocr_regions = []
            stage2b_dict = {
                "status": "skipped", "error_message": None, "region_count": 0, "text_regions": []
            }

    print(f"  [2A] Inference status  : {stage2_res.status}")
    print(f"  [2A] Elements detected : {len(stage2_res.elements)}")
    if stage2_res.error_message:
        print(f"  [2A] Warning / Error   : {stage2_res.error_message}")
    print(f"  [2B] OCR status        : {stage2b_dict['status']}")
    print(f"  [2B] Text regions      : {stage2b_dict['region_count']}")
    if stage2b_dict["error_message"]:
        print(f"  [2B] Warning / Error   : {stage2b_dict['error_message']}")

    # Optional debug visualization
    base_name = os.path.splitext(os.path.basename(input_file_path))[0]
    debug_path: Optional[str] = None
    raw_debug_path: Optional[str] = None
    cv_report: Optional[Dict[str, Any]] = None
    effective_cv_refine = (
        cv_refine
        if cv_refine is not None
        else (CV_REFINE_ENABLED and stage1_res.input_type in ("screenshot", "sketch"))
    )
    if effective_cv_refine and stage2_res.status == "success":
        if save_debug_image:
            # Keep what the VLM alone said so the before/after is inspectable.
            raw_debug_path = os.path.join(output_dir, f"{base_name}_debug_overlay_vlm.png")
            draw_debug_overlay(stage1_res.normalized_image_path, stage2_res, raw_debug_path)
        stage2_res, refine_report = refine_stage2a_result(
            stage2_res, image_path, ocr_regions=ocr_regions
        )
        cv_report = refine_report.to_dict()
        print(
            f"  [2A-CV] regions={refine_report.regions_proposed} added={refine_report.added} "
            f"relabeled={refine_report.relabeled} snapped={refine_report.snapped}"
        )
    if save_debug_image and stage2_res.status == "success":
        debug_path = os.path.join(output_dir, f"{base_name}_debug_overlay.png")
        draw_debug_overlay(stage1_res.normalized_image_path, stage2_res, debug_path)

    if on_stage is not None:
        on_stage(
            "stage2",
            {
                "vlm_status": stage2_res.status,
                "elements_count": len(stage2_res.elements),
                "ocr_status": stage2b_dict["status"],
                "ocr_region_count": stage2b_dict["region_count"],
                "debug_overlay_path": debug_path,
                "raw_overlay_path": raw_debug_path,
                "cv_refine": cv_report,
            },
        )

    # Stages 3-7: Spatial fusion -> Containment -> Banding -> Layout -> Patterns -> Visual attrs -> Serialize UIR
    enriched, orphans = run_stage3(stage2_res, ocr_regions, image_size=stage1_res.normalized_size)
    orphan_blocks = orphans_to_text_blocks(orphans, taken_ids=[e.id for e in enriched])
    uir_root = build_containment_tree([*enriched, *orphan_blocks], stage1_res.normalized_size)
    uir_root = group_horizontal_bands(uir_root)
    annotate_layout(uir_root)
    detect_patterns(uir_root)

    uir_dir = os.path.join(output_dir, base_name)
    os.makedirs(uir_dir, exist_ok=True)
    if input_file_path.lower().endswith(".pdf"):
        original_img = load_pdf_as_image(input_file_path, dpi=PDF_DPI)
    else:
        original_img = ImageOps.exif_transpose(Image.open(input_file_path)).convert("RGB")

    scaled_root = scale_uir_tree(uir_root, stage1_res)
    orig_rgb = np.asarray(original_img, dtype=np.uint8)
    visual_context = extract_visual_attributes(orig_rgb, scaled_root)
    visual_context_path = os.path.join(uir_dir, "visual_context.json")
    with open(visual_context_path, "w", encoding="utf-8") as f:
        json.dump(visual_context, f, indent=2, ensure_ascii=False)

    uir_path, validation_report = serialize_uir(
        scaled_root,
        stage1_res,
        output_dir=uir_dir,
        save_debug_image=save_debug_image,
        original_image=original_img,
        pre_scaled=True,
    )

    if on_stage is not None:
        on_stage(
            "stages3_7",
            {
                "uir_path": uir_path,
                "visual_context_path": visual_context_path,
                "schema_valid": len(validation_report.hard_errors) == 0,
                "elements_count": len(scaled_root.children),
            },
        )

    # Package output payload
    combined_output = {
        "source_file": input_file_path,
        "stage1_preprocessing": stage1_res.to_dict(),
        "stage2a_vlm_elements": stage2_res.to_dict(),
        "stage2b_ocr_text_regions": stage2b_dict,
        "uir_tree": scaled_root.to_dict(),
        "uir_path": uir_path,
        "visual_context_path": visual_context_path,
        "validation_report": validation_report.to_dict(),
    }

    # Save output JSON
    json_path = os.path.join(output_dir, f"{base_name}_stage2a_output.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(combined_output, f, indent=2)
    print(f"  Saved JSON output to: {json_path}")

    return combined_output


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        test_file = sys.argv[1]
        run_pipeline(test_file)
    else:
        print("Usage: python -m src.vision.pipeline <path_to_image_or_pdf>")
