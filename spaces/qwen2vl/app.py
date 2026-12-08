"""
Hugging Face ZeroGPU Space app for Mirror-UI Stage 2A (Qwen2-VL-7B-Instruct).

Exposes Gradio API `/run_example(image, text_input) -> str` matching
`src/vision/remote_vlm.py` and `configs/config.py`.
"""

import os

import gradio as gr
import spaces
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

MODEL_ID = os.environ.get("QWEN2VL_MODEL_ID", "Qwen/Qwen2-VL-7B-Instruct")

# Load weights on CPU at startup; ZeroGPU attaches CUDA inside @spaces.GPU.
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
)
model.eval()


@spaces.GPU(duration=120)
def run_example(image: Image.Image, text_input: str) -> str:
    if image is None:
        return "[]"
    if next(model.parameters()).device.type != "cuda":
        model.to("cuda")

    pil_image = image.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": text_input or ""},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text_prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to("cuda")

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=2048)

    trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return output_text[0] if output_text else "[]"


demo = gr.Interface(
    fn=run_example,
    inputs=[
        gr.Image(type="pil", label="image"),
        gr.Textbox(label="text_input", lines=6),
    ],
    outputs=gr.Textbox(label="response", lines=12),
    title="Mirror-UI Qwen2-VL-7B (Stage 2A)",
    description="Remote VLM inference endpoint for Mirror-UI Stage 2A.",
    api_name="run_example",
)

if __name__ == "__main__":
    demo.launch()
