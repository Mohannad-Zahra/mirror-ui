"""Unit tests for Stage 7 debug overlay visualization (ISSUE-024)."""

from PIL import Image

from src.common.types import BoundingBox, Stage1Result, StyleHints, UIRNode
from src.vision.stage7_serialize import serialize_uir


def _tree_and_stage1(tmp_path):
    child = UIRNode(
        id="btn_0",
        type="button",
        bounds=BoundingBox(50.0, 40.0, 100.0, 40.0),
        style_hints=StyleHints(),
        text="OK",
        parent_id="root",
    )
    root = UIRNode(
        id="root",
        type="container",
        bounds=BoundingBox(0.0, 0.0, 400.0, 300.0),
        style_hints=StyleHints(),
        parent_id=None,
        children=[child],
    )
    stage1 = Stage1Result(
        normalized_image_path=str(tmp_path / "norm.png"),
        input_type="screenshot",
        resize_ratio=0.5,
        original_size=(800, 600),
        normalized_size=(400, 300),
    )
    orig = Image.new("RGB", (800, 600), "white")
    return root, stage1, orig


def test_debug_overlay_written_in_original_pixel_space_when_enabled(tmp_path):
    root, stage1, orig = _tree_and_stage1(tmp_path)
    out_dir = tmp_path / "out"
    uir_path, _ = serialize_uir(
        root, stage1, output_dir=out_dir, save_debug_image=True, original_image=orig
    )
    overlay_path = out_dir / "debug_overlay.png"
    assert (out_dir / "ui_tree.json").exists()
    assert str(out_dir / "ui_tree.json") == uir_path
    assert overlay_path.exists()

    overlay = Image.open(overlay_path)
    assert overlay.size == (800, 600)
    # Child box at normalized (50, 40, 100, 40) with ratio 0.5 -> original (100, 80, 200, 80)
    # Top edge at y=80, x=150 should be drawn (non-white).
    assert overlay.getpixel((150, 80)) != (255, 255, 255)


def test_debug_overlay_not_written_when_disabled(tmp_path):
    root, stage1, orig = _tree_and_stage1(tmp_path)
    out_dir = tmp_path / "out_disabled"
    serialize_uir(
        root, stage1, output_dir=out_dir, save_debug_image=False, original_image=orig
    )
    assert (out_dir / "ui_tree.json").exists()
    assert not (out_dir / "debug_overlay.png").exists()
