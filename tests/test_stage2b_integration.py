"""
Integration tests: Stage 1 -> Stage 2B with the real PaddleOCR engine (ISSUE-011).

Skipped automatically when paddleocr is not installed. The first run downloads the
OCR models, so it needs internet access once.
"""

import glob

import pytest
from PIL import Image, ImageDraw, ImageFont

pytest.importorskip("paddleocr")

from src.vision.stage1_preprocessing import preprocess_image  # noqa: E402
from src.vision.stage2b_ocr import extract_text_regions  # noqa: E402


def _font(size):
    candidates = glob.glob("/usr/share/fonts/**/DejaVuSans-Bold.ttf", recursive=True)
    candidates += glob.glob("C:/Windows/Fonts/arialbd.ttf")
    candidates += glob.glob("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
    if candidates:
        return ImageFont.truetype(candidates[0], size)
    return ImageFont.load_default(size)


@pytest.fixture(scope="module")
def login_screenshot(tmp_path_factory):
    """A clean 'screenshot': a heading and a Login button on a white page."""
    path = tmp_path_factory.mktemp("fixtures") / "login_screen.png"
    img = Image.new("RGB", (640, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.text((60, 40), "Welcome Back", font=_font(40), fill="black")
    draw.rectangle([60, 180, 260, 250], outline="black", width=3)
    draw.text((90, 190), "Login", font=_font(40), fill="black")
    img.save(path)
    return str(path)


@pytest.fixture(scope="module")
def stage1(login_screenshot, tmp_path_factory):
    out = tmp_path_factory.mktemp("normalized")
    return preprocess_image(login_screenshot, output_dir=str(out), forced_input_type="screenshot")


def _texts(regions):
    return sorted(r.text for r in regions)


def test_login_word_is_extracted_from_stage1_output(stage1):
    regions = extract_text_regions(stage1.normalized_image_path)
    login = [r for r in regions if r.text == "Login"]
    assert len(login) == 1
    box = login[0].bounds
    # The button text sits inside the drawn button rectangle (60..260 x 180..250).
    assert 60 <= box.x and box.x + box.w <= 260
    assert 180 <= box.y and box.y + box.h <= 250
    assert login[0].confidence >= 0.6


def test_both_strings_are_exact(stage1):
    assert _texts(extract_text_regions(stage1.normalized_image_path)) == ["Login", "Welcome Back"]


def test_repeated_calls_give_identical_results(stage1):
    first = extract_text_regions(stage1.normalized_image_path)
    second = extract_text_regions(stage1.normalized_image_path)
    assert [r.to_dict() for r in first] == [r.to_dict() for r in second]


def test_stage2b_runs_without_stage2a(stage1):
    # Only the Stage 1 file path is needed: no Stage 2A call, no model, no shared state.
    assert extract_text_regions(stage1.normalized_image_path)
