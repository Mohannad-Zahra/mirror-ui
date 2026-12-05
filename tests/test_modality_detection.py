"""
Tests for 3-way modality detection (ISSUE-005): screenshot / wireframe / sketch,
and the forced_input_type override. Fixtures are generated deterministically here.
"""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from configs.config import MODALITY_VOCABULARY
from src.vision.stage1_preprocessing import detect_modality, preprocess_image


def make_screenshot(size=(800, 600)):
    """Clean browser screenshot: white page, coloured header, blue button, text."""
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, size[0], 70], fill=(30, 100, 200))
    d.rectangle([60, 200, 260, 250], fill=(40, 140, 90))
    d.rectangle([60, 300, 700, 330], fill=(235, 238, 245), outline=(180, 190, 210))
    d.text((70, 215), "Sign in", fill=(255, 255, 255))
    d.text((70, 150), "Welcome", fill=(20, 20, 20))
    return img


def make_wireframe(size=(800, 600)):
    """Digital gray-box wireframe: flat white page, gray boxes, black outlines."""
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, size[0], 70], fill=(200, 200, 200), outline=(0, 0, 0), width=2)
    d.rectangle([60, 120, 360, 320], fill=(220, 220, 220), outline=(0, 0, 0), width=2)
    d.line([60, 120, 360, 320], fill=(0, 0, 0), width=2)
    d.line([60, 320, 360, 120], fill=(0, 0, 0), width=2)
    d.rectangle([420, 120, 740, 170], fill=(240, 240, 240), outline=(0, 0, 0), width=2)
    d.rectangle([420, 220, 540, 260], fill=(180, 180, 180), outline=(0, 0, 0), width=2)
    return img


def make_sketch_photo(size=(800, 600), seed=7):
    """Photo of pencil lines on paper: warm paper tint, uneven light, grain, no flat areas."""
    rng = np.random.default_rng(seed)
    h, w = size[1], size[0]
    yy, xx = np.mgrid[0:h, 0:w]
    light = 225 + 25 * (xx / w) - 20 * (yy / h)  # lighting gradient
    grain = rng.normal(0, 9, (h, w))
    base = light + grain
    paper = np.stack([base + 2, base + 1, base - 2], axis=-1)  # slight warm tint
    img = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle([60, 120, 360, 320], outline=(70, 70, 70), width=3)
    d.rectangle([420, 120, 740, 170], outline=(70, 70, 70), width=3)
    d.line([60, 400, 740, 410], fill=(80, 80, 80), width=3)
    return img


def test_clean_screenshot_is_screenshot():
    assert detect_modality(make_screenshot()) == "screenshot"


def test_gray_box_wireframe_is_wireframe():
    assert detect_modality(make_wireframe()) == "wireframe"


def test_sketch_photo_is_sketch():
    assert detect_modality(make_sketch_photo()) == "sketch"


def test_camera_exif_marks_a_sketch():
    img = make_wireframe()
    exif = Image.Exif()
    exif[0x010F] = "SomeCameraCo"  # Make
    exif[0x0110] = "Phone 1"  # Model
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    buf.seek(0)
    assert detect_modality(Image.open(buf)) == "sketch"


def test_blank_page_is_not_a_wireframe():
    assert detect_modality(Image.new("RGB", (640, 480), (240, 240, 240))) == "screenshot"


def test_grayscale_png_mode_l_wireframe():
    assert detect_modality(make_wireframe().convert("L")) == "wireframe"


@pytest.mark.parametrize("forced", ["screenshot", "wireframe", "sketch"])
@pytest.mark.parametrize("maker", [make_screenshot, make_wireframe, make_sketch_photo])
def test_forced_input_type_overrides_detection(tmp_path, maker, forced):
    path = str(tmp_path / "in.png")
    maker().save(path)
    result = preprocess_image(path, output_dir=str(tmp_path / "out"), forced_input_type=forced)
    assert result.input_type == forced


def test_preprocess_reports_detected_modality(tmp_path):
    for name, maker, expected in [
        ("a", make_screenshot, "screenshot"),
        ("b", make_wireframe, "wireframe"),
        ("c", make_sketch_photo, "sketch"),
    ]:
        path = str(tmp_path / f"{name}.png")
        maker().save(path)
        res = preprocess_image(path, output_dir=str(tmp_path / "out"))
        assert res.input_type == expected


def test_wireframe_is_not_cleaned_but_sketch_is(tmp_path):
    wf = make_wireframe()
    wf_path = str(tmp_path / "wf.png")
    wf.save(wf_path)
    res = preprocess_image(wf_path, output_dir=str(tmp_path / "out"))
    assert np.array_equal(np.array(Image.open(res.normalized_image_path)), np.array(wf))

    sk = make_sketch_photo()
    sk_path = str(tmp_path / "sk.png")
    sk.save(sk_path)
    res = preprocess_image(sk_path, output_dir=str(tmp_path / "out"))
    assert not np.array_equal(np.array(Image.open(res.normalized_image_path)), np.array(sk))


@pytest.mark.parametrize("maker", [make_screenshot, make_wireframe, make_sketch_photo])
def test_detected_modality_is_in_the_shared_vocabulary(maker):
    # Same three labels as the UIR schema enum (docs/schemas/ui_tree.schema.json).
    assert detect_modality(maker()) in MODALITY_VOCABULARY
