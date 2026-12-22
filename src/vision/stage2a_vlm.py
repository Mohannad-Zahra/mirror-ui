"""
Stage 2A — VLM Element Inference (ScreenVLM / Qwen2-VL) (Person 1 CV Pipeline)

Responsibilities:
1. Run inference using ScreenVLM (default, compact ScreenTag parser) or Qwen2-VL (JSON).
2. Parse ScreenTag markup (with 55-to-26 class mapping) or JSON with retry attempts.
3. Post-parse validation: Discard out-of-bounds bounding boxes and normalize types.
4. Return a clean Stage2AResult without crashing downstream stages.
"""

import os
import re
import json
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image

from src.common.types import UIElement, BoundingBox, StyleHints, Stage2AResult
from configs.config import (
    DEFAULT_MODEL_NAME,
    QWEN_MODEL_NAME,
    SCREENVLM_MODEL_NAME,
    SCREENVLM_NORM_SIZE,
    SCREENVLM_MAX_NEW_TOKENS,
    SCREENVLM_NO_REPEAT_NGRAM_SIZE,
    SCREENVLM_NMS_IOU_THRESHOLD,
    SCREENVLM_PROMPT,
    USE_4BIT_QUANTIZATION,
    MAX_PARSE_RETRIES,
    STAGE2A_REMOTE_ENABLED,
    UI_TYPE_VOCABULARY
)
from src.vision.geometry import iou
from src.vision.remote_vlm import (
    RemoteFastAPIVLMClient,
    RemoteQwen2VLInference,
    resolve_remote_api_key,
    resolve_remote_vlm_url,
)


def build_system_prompt(image_width: int, image_height: int) -> str:
    """
    Constructs the 4-part prompt for the VLM:
    1. Role instruction
    2. Concrete JSON output schema
    3. Strict type vocabulary
    4. Hard negative output constraint
    """
    vocab_str = ", ".join([f'"{t}"' for t in UI_TYPE_VOCABULARY])

    prompt = f"""You are an expert UI layout analyzer.
Your task is to analyze the user interface in the provided image and extract all visual elements and containers.

Image Resolution: {image_width} width x {image_height} height (in pixels).

Strict Type Vocabulary:
Only use these types: [{vocab_str}].

Output Schema:
Output must be a valid JSON array of element objects. Do NOT detect text content (text is extracted separately by OCR).
Each element object must follow this exact format:
[
  {{
    "id": "elem_0",
    "type": "button",
    "bounds": {{
      "x": 45,
      "y": 120,
      "w": 180,
      "h": 40
    }},
    "style_hints": {{
      "background": "#007bff",
      "border": "none",
      "rounded": "md",
      "shadow": "sm"
    }}
  }}
]

Bounding Box Rules:
- "x": left coordinate in pixels (0 to {image_width}).
- "y": top coordinate in pixels (0 to {image_height}).
- "w": width of element in pixels.
- "h": height of element in pixels.
- Ensure all bounding boxes fit completely within the image dimensions ({image_width}x{image_height}).

Hard Constraint:
Output ONLY the raw JSON array. Do not include markdown formatting (like ```json), commentary, or notes before or after.
"""
    return prompt


# Mapping from ScreenParse / ScreenVLM's 55-class taxonomy (and common aliases)
# to Mirror UI's frozen 26-class UI_TYPE_VOCABULARY.
SCREENVLM_TO_UIR_TYPE: Dict[str, str] = {
    # Structural & layout
    "table": "table",
    "column": "container",
    "column_browser": "container",
    "browser": "container",
    "window": "container",
    "screen": "container",
    "list": "list",
    "list_item": "container",
    "side_bar": "sidebar",
    "sidebar": "sidebar",
    "toolbar": "navbar",
    "navigation_bar": "navbar",
    "navbar": "navbar",
    "status_bar": "header",
    "tab_bar": "navbar",
    "bottom_navigation": "navbar",
    "breadcrumb": "navbar",
    "page_control": "navbar",
    "menu": "list",
    "pagination": "navbar",
    "tab": "tab",
    "carousel": "section",
    "section": "section",
    "header": "header",
    "footer": "footer",
    "form": "form",
    "card": "card",
    "container": "container",
    "divider": "divider",
    # Interactive controls
    "button": "button",
    "utility_button": "button",
    "app_icon": "icon",
    "icon": "icon",
    "search_field": "input",
    "search_bar": "input",
    "text_input": "input",
    "input": "input",
    "textarea": "textarea",
    "tooltip": "modal",
    "slider": "input",
    "picker": "select",
    "date_time_picker": "select",
    "calendar": "select",
    "select": "select",
    "context_menu": "modal",
    "contextmenu": "modal",
    "dock_menu": "modal",
    "dockmenu": "modal",
    "edit_menu": "modal",
    "editmenu": "modal",
    "popup_menu": "modal",
    "modal": "modal",
    "scroll": "container",
    "switch": "switch",
    "toggle": "switch",
    "toggles": "switch",
    "stepper": "input",
    "steppers": "input",
    "checkbox": "checkbox",
    "radiobox": "radio",
    "radio": "radio",
    "link": "link",
    # Content & media
    "image": "image",
    "video": "image",
    "file_icon": "icon",
    "chart": "image",
    "rating_indicator": "badge",
    "avatar": "avatar",
    "badge": "badge",
    "alert": "modal",
    "notification": "badge",
    "progress_bar": "badge",
    "text": "text_block",
    "heading": "text_block",
    "code_snippet": "text_block",
    "text_block": "text_block",
    "logo": "image",
}

_SCREENTAG_PATTERN = re.compile(
    r"<(?P<tag>[a-zA-Z][a-zA-Z0-9_-]*)>"
    r"\s*<loc_(?P<l>\d+)><loc_(?P<t>\d+)><loc_(?P<r>\d+)><loc_(?P<b>\d+)>"
)


def map_screentag_label(label: str) -> str:
    """Map a ScreenVLM / ScreenParse tag name to Mirror UI's 26-class vocabulary."""
    normalized = re.sub(r"[-\s]+", "_", str(label).strip().lower())
    mapped = SCREENVLM_TO_UIR_TYPE.get(normalized, normalized)
    return mapped if mapped in UI_TYPE_VOCABULARY else "container"


def parse_screentag_to_raw_elements(
    raw_text: str,
    image_width: int,
    image_height: int,
    norm_size: int = SCREENVLM_NORM_SIZE,
) -> Optional[List[Dict[str, Any]]]:
    """
    Parse ScreenVLM's ScreenTag output into raw element dicts compatible with
    ``validate_and_filter_elements``.

    Returns None if no valid ScreenTag elements are found so the retry loop
    can treat empty/malformed output consistently.
    """
    elements: List[Dict[str, Any]] = []
    for idx, match in enumerate(_SCREENTAG_PATTERN.finditer(raw_text)):
        tag = match.group("tag").lower()
        if tag in ("screentag", "layout"):
            continue

        left, top, right, bottom = [
            max(0, min(int(match.group(k)), norm_size))
            for k in ("l", "t", "r", "b")
        ]
        if right < left:
            left, right = right, left
        if bottom < top:
            top, bottom = bottom, top

        x = left / norm_size * image_width
        y = top / norm_size * image_height
        w = (right - left) / norm_size * image_width
        h = (bottom - top) / norm_size * image_height

        elements.append({
            "id": f"elem_{len(elements)}",
            "type": map_screentag_label(tag),
            "bounds": {"x": x, "y": y, "w": w, "h": h},
            "style_hints": {},
        })

    return elements if elements else None


def extract_json_from_text(raw_text: str) -> Optional[List[Dict[str, Any]]]:
    """
    Safely extracts and parses a JSON array from model output.
    Handles potential markdown code fences and whitespace.
    """
    text = raw_text.strip()

    # Strip markdown code blocks if the model wrapped them
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    # Try direct parsing
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and "elements" in parsed:
            return parsed["elements"]
    except Exception:
        pass

    # Regex search for the outermost JSON array [...]
    match = re.search(r"\[\s*\{.*\}\s*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass

    return None


def deduplicate_elements(
    elements: List[UIElement],
    iou_threshold: float = SCREENVLM_NMS_IOU_THRESHOLD,
) -> List[UIElement]:
    """
    Deduplicate heavily overlapping UI elements using deterministic NMS precedence.

    When two boxes overlap with ``iou(a.bounds, b.bounds) >= iou_threshold``:
    - Same ``type``: keep the first-seen element.
    - One ``"container"`` and one specific non-container type: keep the specific
      type (replacing ``"container"`` in place if it appeared first).
    - Distinct non-container types: keep both.
    """
    kept: List[UIElement] = []
    for elem in elements:
        drop = False
        replaced = False
        for i, existing in enumerate(kept):
            if iou(existing.bounds, elem.bounds) < iou_threshold:
                continue
            if existing.type == elem.type:
                drop = True
                break
            if existing.type != "container" and elem.type == "container":
                drop = True
                break
            if existing.type == "container" and elem.type != "container":
                kept[i] = elem
                replaced = True
                break
        if not drop and not replaced:
            kept.append(elem)
    return kept


def validate_and_filter_elements(
    raw_elements: List[Dict[str, Any]],
    image_width: int,
    image_height: int
) -> List[UIElement]:
    """
    Post-parse validation:
    - Discards out-of-bounds boxes (hallucinations).
    - Checks for minimum width/height.
    - Normalizes types against the agreed vocabulary.
    """
    valid_elements: List[UIElement] = []

    for idx, item in enumerate(raw_elements):
        if not isinstance(item, dict):
            continue

        elem_id = str(item.get("id", f"elem_{idx}"))
        raw_type = str(item.get("type", "container")).lower().strip()

        # Check vocabulary
        if raw_type in UI_TYPE_VOCABULARY:
            elem_type = raw_type
        else:
            elem_type = "container"

        # Check bounds
        bounds_dict = item.get("bounds", {})
        if not isinstance(bounds_dict, dict):
            continue

        try:
            x = float(bounds_dict.get("x", -1))
            y = float(bounds_dict.get("y", -1))
            w = float(bounds_dict.get("w", -1))
            h = float(bounds_dict.get("h", -1))
        except (ValueError, TypeError):
            continue

        # Post-parse boundary check: discard if out of bounds or negative
        if x < 0 or y < 0:
            continue
        if w <= 1 or h <= 1:
            continue
        if (x + w) > (image_width + 5) or (y + h) > (image_height + 5):
            # Allow a tiny 5px tolerance by clamping, otherwise discard
            if x >= image_width or y >= image_height:
                continue
            w = min(w, image_width - x)
            h = min(h, image_height - y)

        bbox = BoundingBox(x=x, y=y, w=w, h=h)

        # Style hints
        raw_style = item.get("style_hints", {})
        if not isinstance(raw_style, dict):
            raw_style = {}

        style = StyleHints(
            background=raw_style.get("background"),
            border=raw_style.get("border"),
            rounded=raw_style.get("rounded"),
            shadow=raw_style.get("shadow")
        )

        valid_elements.append(UIElement(
            id=elem_id,
            type=elem_type,
            bounds=bbox,
            style_hints=style
        ))

    return deduplicate_elements(valid_elements)


def _resolve_cuda_dtype(torch_module: Any) -> Any:
    """Return bfloat16 when supported by the CUDA device, else float16."""
    if torch_module.cuda.is_available() and torch_module.cuda.is_bf16_supported():
        return torch_module.bfloat16
    return torch_module.float16


class Qwen2VLInference:
    """
    Wrapper for Qwen2-VL model inference using Hugging Face Transformers.
    Supports 4-bit quantization (BitsAndBytes) for running on GPUs with <=12GB VRAM.
    """

    def __init__(
        self,
        model_name: str = QWEN_MODEL_NAME,
        use_4bit: bool = USE_4BIT_QUANTIZATION,
        device: Optional[str] = None,
        use_remote: Optional[bool] = None
    ):
        self.model_name = model_name
        self.use_4bit = use_4bit
        self.use_remote = STAGE2A_REMOTE_ENABLED if use_remote is None else use_remote
        self.model = None
        self.processor = None
        self.remote_engine = None

        if self.use_remote:
            # No local model, no torch needed: the Space holds the weights.
            self.device = device or "remote"
        elif device:
            self.device = device
        else:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load_model(self):
        """
        Loads the Qwen2-VL model and processor into memory.
        In remote mode this only prepares the Space client.
        """
        if self.use_remote:
            if self.remote_engine is None:
                self.remote_engine = RemoteQwen2VLInference()
                print(f"[Stage 2A] Remote inference via Space: '{self.remote_engine.space_id}'")
            return

        if self.model is not None:
            return

        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

        print(f"Loading Qwen2-VL model: '{self.model_name}' (device={self.device}, 4bit={self.use_4bit})...")

        # Load processor
        self.processor = AutoProcessor.from_pretrained(self.model_name)

        # Load model weights
        cuda_dtype = _resolve_cuda_dtype(torch) if self.device == "cuda" else torch.float32
        if self.use_4bit and self.device == "cuda":
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=cuda_dtype,
                bnb_4bit_use_double_quant=True
            )
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto"
            )
        else:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=cuda_dtype,
                device_map="auto" if self.device == "cuda" else None
            )
            if self.device == "cpu":
                self.model = self.model.to("cpu")

        print("Qwen2-VL model loaded successfully.")

    def generate_response(self, pil_image: Image.Image, prompt_text: str) -> str:
        """
        Runs forward inference through the Qwen2-VL model.
        In remote mode the image and prompt go to the hosted Space instead.
        """
        if self.use_remote:
            if self.remote_engine is None:
                self.load_model()
            return self.remote_engine.generate_response(pil_image, prompt_text)

        from qwen_vl_utils import process_vision_info

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt_text}
                ]
            }
        ]

        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)

        import torch
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=0.1,
                do_sample=False
            )

        # Trim input prompt tokens from output
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        return output_text


class ScreenVLMInference:
    """
    Wrapper for docling-project/ScreenVLM (Idefics3-based 316M complete screen parser).
    Outputs compact ScreenTag markup with [0, 500] normalized location tokens.
    """

    def __init__(
        self,
        model_name: str = SCREENVLM_MODEL_NAME,
        use_4bit: bool = False,
        device: Optional[str] = None,
        use_remote: Optional[bool] = None,
    ):
        self.model_name = model_name
        # ScreenVLM is ~0.3B params (~0.7GB in FP16/BF16), so 4-bit quantization is unnecessary
        self.use_4bit = use_4bit
        self.model = None
        self.processor = None
        self.remote_engine: Optional[RemoteFastAPIVLMClient] = None
        self.remote_url: Optional[str] = None

        if use_remote:
            remote_url = resolve_remote_vlm_url()
            if not remote_url:
                raise ValueError(
                    "ScreenVLMInference(use_remote=True) requires STAGE2A_REMOTE_URL or "
                    "MIRROR_UI_REMOTE_URL to be set; use Qwen2VLInference(use_remote=True) "
                    "for remote Gradio inference."
                )
            self.use_remote = True
            self.remote_url = remote_url
            self.device = device or "remote"
        else:
            self.use_remote = False
            if device:
                self.device = device
            else:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load_model(self):
        """Loads the ScreenVLM model and processor into memory (idempotent)."""
        if self.use_remote:
            if self.remote_engine is None:
                self.remote_engine = RemoteFastAPIVLMClient(
                    base_url=self.remote_url or "",
                    api_key=resolve_remote_api_key(),
                    engine="screenvlm",
                    max_new_tokens=SCREENVLM_MAX_NEW_TOKENS,
                    no_repeat_ngram_size=SCREENVLM_NO_REPEAT_NGRAM_SIZE,
                )
                print(f"[Stage 2A] Remote ScreenVLM inference via FastAPI: '{self.remote_engine.base_url}'")
            return

        if self.model is not None:
            return

        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as _AutoVLMModel
        except ImportError:
            from transformers import AutoModelForVision2Seq as _AutoVLMModel

        print(f"Loading ScreenVLM model: '{self.model_name}' (device={self.device})...")
        self.processor = AutoProcessor.from_pretrained(self.model_name)

        dtype = _resolve_cuda_dtype(torch) if self.device == "cuda" else torch.float32
        self.model = _AutoVLMModel.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()
        print("ScreenVLM model loaded successfully.")

    def generate_response(
        self,
        pil_image: Image.Image,
        prompt_text: str = SCREENVLM_PROMPT,
        *,
        do_sample: bool = False,
        temperature: Optional[float] = None,
    ) -> str:
        """Runs forward inference through ScreenVLM and returns raw ScreenTag text."""
        if self.use_remote:
            if self.remote_engine is None:
                self.load_model()
            return self.remote_engine.generate_response(pil_image, prompt_text)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(
            text=prompt,
            images=[pil_image],
            return_tensors="pt",
        ).to(self.device)

        generate_kwargs: Dict[str, Any] = {
            "max_new_tokens": SCREENVLM_MAX_NEW_TOKENS,
            "do_sample": do_sample,
        }
        if do_sample and temperature is not None:
            generate_kwargs["temperature"] = temperature
        if SCREENVLM_NO_REPEAT_NGRAM_SIZE > 0:
            generate_kwargs["no_repeat_ngram_size"] = SCREENVLM_NO_REPEAT_NGRAM_SIZE

        import torch
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, **generate_kwargs)

        prompt_length = inputs.input_ids.shape[1]
        output_text = self.processor.batch_decode(
            generated_ids[:, prompt_length:],
            skip_special_tokens=False,
        )[0].lstrip()
        return output_text


def _is_screentag_engine(vlm_engine: Any) -> bool:
    if isinstance(vlm_engine, ScreenVLMInference):
        return True
    if isinstance(vlm_engine, Qwen2VLInference):
        return False
    model_name = str(getattr(vlm_engine, "model_name", "")).lower()
    return "screenvlm" in model_name


def create_default_vlm_engine() -> Any:
    """Instantiate the default Stage 2A VLM engine based on env and config."""
    if resolve_remote_vlm_url():
        return ScreenVLMInference(use_remote=True)
    if STAGE2A_REMOTE_ENABLED:
        return Qwen2VLInference(use_remote=True)
    if "screenvlm" in DEFAULT_MODEL_NAME.lower():
        return ScreenVLMInference()
    return Qwen2VLInference()


def infer_elements(
    normalized_image_path: str,
    vlm_engine: Optional[Any] = None,
    max_retries: int = MAX_PARSE_RETRIES
) -> Stage2AResult:
    """
    Main entry point for Stage 2A.
    Analyzes the normalized image, generates elements (ScreenTag for ScreenVLM or
    JSON for Qwen2-VL), and applies retry logic on parse failure.
    """
    if not os.path.exists(normalized_image_path):
        return Stage2AResult(
            elements=[],
            status="failed",
            error_message=f"Image file not found: {normalized_image_path}"
        )

    pil_image = Image.open(normalized_image_path).convert("RGB")
    img_w, img_h = pil_image.size

    # Initialize default model if not passed in
    if vlm_engine is None:
        vlm_engine = create_default_vlm_engine()
    vlm_engine.load_model()

    use_screentag = _is_screentag_engine(vlm_engine)
    prompt = SCREENVLM_PROMPT if use_screentag else build_system_prompt(img_w, img_h)
    raw_response = ""
    parsed_elements = None

    # Retry loop (attempt 0 + up to max_retries)
    for attempt in range(max_retries + 1):
        try:
            if attempt > 0 and not use_screentag:
                print(f"[Stage 2A] Parse retry {attempt}/{max_retries} with error correction prompt...")
                correction_prompt = (
                    prompt + "\n\nCRITICAL ERROR: Your previous response was not valid JSON. "
                    "You must output ONLY a valid JSON array starting with '[' and ending with ']'. "
                    "No conversational text, no markdown."
                )
                raw_response = vlm_engine.generate_response(pil_image, correction_prompt)
            else:
                if attempt > 0:
                    print(f"[Stage 2A] ScreenTag parse retry {attempt}/{max_retries}...")
                    if isinstance(vlm_engine, ScreenVLMInference):
                        raw_response = vlm_engine.generate_response(
                            pil_image, prompt, do_sample=True, temperature=0.2
                        )
                    else:
                        raw_response = vlm_engine.generate_response(pil_image, prompt)
                else:
                    raw_response = vlm_engine.generate_response(pil_image, prompt)

            if use_screentag:
                parsed_elements = parse_screentag_to_raw_elements(raw_response, img_w, img_h)
            else:
                parsed_elements = extract_json_from_text(raw_response)

            if parsed_elements is not None:
                break
        except Exception as err:
            err_text = str(err)
            is_timeout = isinstance(err, TimeoutError) or "timed out" in err_text.lower()
            if is_timeout:
                return Stage2AResult(
                    elements=[],
                    status="failed",
                    error_message=f"Remote VLM request timed out on attempt {attempt + 1}: {err_text}",
                    raw_response=raw_response,
                )
            if attempt == max_retries:
                return Stage2AResult(
                    elements=[],
                    status="failed",
                    error_message=f"Inference error after {max_retries} retries: {err_text}",
                    raw_response=raw_response
                )

    # If parsing still failed after all retries, return graceful failure without crashing
    if parsed_elements is None:
        fmt_name = "ScreenTag" if use_screentag else "JSON"
        return Stage2AResult(
            elements=[],
            status="failed",
            error_message=f"Failed to parse valid {fmt_name} from VLM output after {max_retries} retries.",
            raw_response=raw_response
        )

    # Post-parse validation: validate and filter bounding boxes
    valid_elements = validate_and_filter_elements(parsed_elements, img_w, img_h)

    return Stage2AResult(
        elements=valid_elements,
        status="success",
        error_message=None,
        raw_response=raw_response
    )
