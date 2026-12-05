"""
Tests for Stage 1 input loading (ISSUE-004): PDF rendering, EXIF orientation,
PNG pass-through, unsupported types and PDF backend fallback order.
"""

import sys
import types

import pytest
from PIL import Image

from src.vision import stage1_preprocessing as s1
from src.vision.stage1_preprocessing import load_pdf_as_image, preprocess_image


def _make_pdf(path, size=(612, 792)):
    # Saved at 72 dpi, so 1 pixel = 1 point and the page is exactly `size` points.
    Image.new("RGB", size, "white").save(path, format="PDF", resolution=72.0)


# --- PDF rendering ----------------------------------------------------------


def test_pdf_rendered_at_150_dpi(tmp_path):
    pdf = str(tmp_path / "page.pdf")
    _make_pdf(pdf)  # US Letter, 612 x 792 pt
    img = load_pdf_as_image(pdf, dpi=150)
    assert img.mode == "RGB"
    # 612 x 792 pt at 150 DPI is 1275 x 1650 px (the renderer may round up by 1 px)
    assert abs(img.size[0] - 1275) <= 1 and abs(img.size[1] - 1650) <= 1


def test_pdf_size_scales_with_dpi(tmp_path):
    pdf = str(tmp_path / "page.pdf")
    _make_pdf(pdf)
    w72, _ = load_pdf_as_image(pdf, dpi=72).size
    w144, _ = load_pdf_as_image(pdf, dpi=144).size
    assert abs(w144 - 2 * w72) <= 1


def test_only_first_pdf_page_is_used(tmp_path):
    pdf = str(tmp_path / "two.pdf")
    first = Image.new("RGB", (300, 400), "white")
    second = Image.new("RGB", (600, 200), "white")
    first.save(pdf, format="PDF", resolution=72.0, save_all=True, append_images=[second])
    assert load_pdf_as_image(pdf, dpi=72).size == (300, 400)


def test_preprocess_accepts_pdf(tmp_path):
    pdf = str(tmp_path / "doc.pdf")
    _make_pdf(pdf)
    result = preprocess_image(pdf, output_dir=str(tmp_path / "out"))
    assert abs(result.original_size[0] - 1275) <= 1 and abs(result.original_size[1] - 1650) <= 1
    assert max(result.normalized_size) == 1280


# --- image formats ----------------------------------------------------------


def test_jpeg_with_exif_rotation_is_oriented(tmp_path):
    img = Image.new("RGB", (200, 100), "white")  # stored landscape
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 CW to display -> portrait
    path = str(tmp_path / "camera.jpg")
    img.save(path, format="JPEG", exif=exif)
    result = preprocess_image(path, output_dir=str(tmp_path / "out"), forced_input_type="screenshot")
    assert result.original_size == (100, 200)


def test_png_loads_without_modification(tmp_path):
    img = Image.new("RGB", (320, 240), (10, 120, 200))
    img.putpixel((5, 5), (255, 0, 0))
    path = str(tmp_path / "plain.png")
    img.save(path)
    result = preprocess_image(path, output_dir=str(tmp_path / "out"), forced_input_type="screenshot")
    assert result.resize_ratio == 1.0
    out = Image.open(result.normalized_image_path)
    assert out.size == (320, 240)
    assert out.getpixel((5, 5)) == (255, 0, 0)
    assert out.getpixel((100, 100)) == (10, 120, 200)


def test_rgba_png_is_normalized_to_rgb(tmp_path):
    path = str(tmp_path / "alpha.png")
    Image.new("RGBA", (50, 50), (1, 2, 3, 255)).save(path)
    result = preprocess_image(path, output_dir=str(tmp_path / "out"), forced_input_type="screenshot")
    assert Image.open(result.normalized_image_path).mode == "RGB"


# --- unsupported types ------------------------------------------------------


@pytest.mark.parametrize("name", ["logo.svg", "notes.txt", "archive.zip", "noextension"])
def test_unsupported_type_raises_value_error(tmp_path, name):
    path = tmp_path / name
    path.write_text("<svg></svg>")
    with pytest.raises(ValueError) as exc:
        preprocess_image(str(path), output_dir=str(tmp_path / "out"))
    assert "Unsupported file type" in str(exc.value)
    assert ".png" in str(exc.value) and ".pdf" in str(exc.value)


def test_uppercase_extension_is_accepted(tmp_path):
    path = str(tmp_path / "SHOT.PNG")
    Image.new("RGB", (64, 64), "white").save(path, format="PNG")
    preprocess_image(path, output_dir=str(tmp_path / "out"))


def test_missing_file_still_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess_image(str(tmp_path / "missing.svg"))


# --- PDF backend fallback ---------------------------------------------------


class _Boom:
    """Module stand-in whose every attribute access raises, like a broken backend."""

    def __getattr__(self, name):
        raise RuntimeError("backend failed")


def _fake_fitz(calls):
    mod = types.ModuleType("fitz")

    class Matrix:
        def __init__(self, a, b):
            pass

    class Pix:
        width, height, samples = 2, 2, bytes(12)

    class Page:
        def get_pixmap(self, matrix=None):
            calls.append("fitz")
            return Pix()

    mod.Matrix = Matrix
    mod.open = lambda path: [Page()]
    return mod


def _fake_pdf2image(calls):
    mod = types.ModuleType("pdf2image")

    def convert_from_path(path, dpi=150, first_page=1, last_page=1):
        calls.append("pdf2image")
        return [Image.new("RGB", (3, 3), "white")]

    mod.convert_from_path = convert_from_path
    return mod


def test_fallback_to_fitz_when_pypdfium2_fails(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "pypdfium2", _Boom())
    monkeypatch.setitem(sys.modules, "fitz", _fake_fitz(calls))
    img = load_pdf_as_image("any.pdf")
    assert calls == ["fitz"] and img.size == (2, 2)


def test_fallback_to_pdf2image_when_first_two_fail(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "pypdfium2", _Boom())
    monkeypatch.setitem(sys.modules, "fitz", _Boom())
    monkeypatch.setitem(sys.modules, "pdf2image", _fake_pdf2image(calls))
    assert load_pdf_as_image("any.pdf").size == (3, 3)
    assert calls == ["pdf2image"]


def test_backends_tried_in_order(monkeypatch):
    order = []

    class Recorder:
        def __init__(self, name):
            self.name = name

        def __getattr__(self, attr):
            order.append(self.name)
            raise RuntimeError("fail")

    for name in ("pypdfium2", "fitz", "pdf2image"):
        monkeypatch.setitem(sys.modules, name, Recorder(name))
    with pytest.raises(RuntimeError):
        load_pdf_as_image("any.pdf")
    assert list(dict.fromkeys(order)) == ["pypdfium2", "fitz", "pdf2image"]


def test_all_backends_failing_raises_clear_error(monkeypatch):
    for name in ("pypdfium2", "fitz", "pdf2image"):
        monkeypatch.setitem(sys.modules, name, _Boom())
    with pytest.raises(RuntimeError) as exc:
        load_pdf_as_image("broken.pdf")
    assert "Unable to read PDF file" in str(exc.value)
    assert "pypdfium2:" in str(exc.value)
