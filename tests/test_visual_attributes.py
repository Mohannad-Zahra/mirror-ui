"""Unit tests for deterministic pixel-space visual attribute extraction."""

import numpy as np

from src.common.types import BoundingBox, StyleHints, TextRegion, UIRNode
from src.vision.visual_attributes import extract_visual_attributes


def _node(
    nid: str,
    ntype: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    bg=None,
    text=None,
    child_text_nodes=None,
    children=None,
    direction="none",
) -> UIRNode:
    return UIRNode(
        id=nid,
        type=ntype,
        bounds=BoundingBox(x, y, w, h),
        style_hints=StyleHints(background=bg),
        text=text,
        child_text_nodes=child_text_nodes or [],
        children=children or [],
        direction=direction,
    )


def test_extract_colors_border_rounded_shadow_and_preserves_existing_bg():
    img = np.full((300, 400, 3), (240, 242, 245), dtype=np.uint8)  # #F0F2F5 canvas

    # Card with white fill, 1px gray border, rounded corners, and subtle shadow below
    x0, y0, w, h = 40, 40, 140, 100
    x1, y1 = x0 + w, y0 + h
    img[y0:y1, x0:x1] = (255, 255, 255)
    # 1px border #CCCCCC
    img[y0, x0:x1] = (204, 204, 204)
    img[y1 - 1, x0:x1] = (204, 204, 204)
    img[y0:y1, x0] = (204, 204, 204)
    img[y0:y1, x1 - 1] = (204, 204, 204)
    # 3px corner cutouts matching canvas
    for cy, dy, cx, dx in (
        (y0, 1, x0, 1),
        (y0, 1, x1 - 1, -1),
        (y1 - 1, -1, x0, 1),
        (y1 - 1, -1, x1 - 1, -1),
    ):
        for r in range(3):
            for c in range(3 - r):
                img[cy + dy * r, cx + dx * c] = (240, 242, 245)
    # Subtle drop shadow below card
    img[y1:y1 + 5, x0 + 4:x1 - 4] = (210, 212, 215)

    # Button with pre-populated background (must NOT be overwritten)
    bx0, by0, bw, bh = 220, 60, 120, 40
    img[by0:by0 + bh, bx0:bx0 + bw] = (30, 144, 255)  # blue fill
    # Centered white text bar inside button
    img[by0 + 14:by0 + 26, bx0 + 40:bx0 + 80] = (255, 255, 255)

    card = _node("card_1", "card", x0, y0, w, h)
    btn = _node(
        "btn_1",
        "button",
        bx0,
        by0,
        bw,
        bh,
        bg="#112233",
        text="Submit",
    )
    root = _node("root", "container", 0, 0, 400, 300, children=[card, btn])

    ctx = extract_visual_attributes(img, root)

    assert ctx["canvas"]["background_hex"] == "#F0F2F5"
    assert 1 <= len(ctx["palette"]) <= 6
    assert all("hex" in p and "ratio" in p for p in ctx["palette"])

    assert card.style_hints.background == "#FFFFFF"
    assert card.style_hints.border == "1px solid #CCCCCC"
    assert card.style_hints.rounded in ("sm", "md")
    assert card.style_hints.shadow in ("sm", "md")

    # Existing non-empty background must be preserved verbatim.
    assert btn.style_hints.background == "#112233"
    assert ctx["nodes"]["btn_1"]["text_color"] == "#FFFFFF"
    assert ctx["nodes"]["btn_1"]["font_size_px"] is not None
    assert ctx["nodes"]["btn_1"]["font_weight"] in ("normal", "semibold", "bold")
    assert ctx["nodes"]["btn_1"]["text_align"] == "center"

    # Minimal visual_context must not duplicate geometry.
    for node_ctx in ctx["nodes"].values():
        assert not ({"x", "y", "w", "h", "w_pct", "h_pct"} & set(node_ctx))


def test_dark_background_empty_ocr_and_grayscale_rgba_inputs():
    dark = np.full((120, 200), 20, dtype=np.uint8)  # grayscale HxW
    dark[20:60, 20:140] = 240  # bright text bar
    txt = _node(
        "t1",
        "text_block",
        20,
        20,
        120,
        40,
        text="Dark Title",
        child_text_nodes=[TextRegion(text="Dark Title", bounds=BoundingBox(20, 20, 120, 40))],
    )
    empty_box = _node("tiny", "icon", 180, 100, 2, 2)
    root = _node("root", "container", 0, 0, 200, 120, children=[txt, empty_box])

    ctx = extract_visual_attributes(dark, root)
    assert ctx["canvas"]["background_hex"] == "#141414"
    assert txt.style_hints.background is not None
    assert ctx["nodes"]["t1"]["font_size_px"] == max(8, int(round(40 * 0.78)))
    assert ctx["nodes"]["tiny"]["text_color"] is None

    # RGBA input array should also be handled cleanly.
    rgba = np.full((80, 80, 4), (10, 20, 30, 255), dtype=np.uint8)
    root_rgba = _node("r", "container", 0, 0, 80, 80)
    ctx_rgba = extract_visual_attributes(rgba, root_rgba)
    assert ctx_rgba["canvas"]["background_hex"] == "#0A141E"
    assert root_rgba.style_hints.background == "#0A141E"


def test_band_wrapper_skips_background_border_and_rounded_sampling():
    img = np.full((300, 600, 3), (248, 250, 252), dtype=np.uint8)
    # Two bright white cards inside a synthetic band_1 wrapper
    img[50:150, 20:260] = (255, 255, 255)
    img[50:150, 300:540] = (255, 255, 255)
    c1 = _node("card_1", "card", 20, 50, 240, 100)
    c2 = _node("card_2", "card", 300, 50, 240, 100)
    band = _node("band_1", "section", 20, 50, 520, 100, children=[c1, c2], direction="grid")
    root = _node("root", "container", 0, 0, 600, 300, children=[band])

    ctx = extract_visual_attributes(img, root)
    assert band.style_hints.background is None
    assert band.style_hints.border is None
    assert band.style_hints.rounded == "none"
    assert band.style_hints.shadow == "none"
    assert ctx["nodes"]["band_1"]["grid_columns"] == 2


def test_structural_card_does_not_get_giant_font_size_from_box_height():
    img = np.full((300, 400, 3), (255, 255, 255), dtype=np.uint8)
    # Draw tall dark stroke inside a card without child_text_nodes
    img[60:220, 80:160] = (30, 30, 30)
    card_no_ocr = _node("card_no_ocr", "card", 40, 40, 200, 200, text="Open")
    card_big_ocr = _node(
        "card_big_ocr",
        "card",
        250, 40, 120, 200,
        text="Big",
        child_text_nodes=[TextRegion(text="Big", bounds=BoundingBox(260, 60, 100, 100))],
    )
    root = _node("root", "container", 0, 0, 400, 300, children=[card_no_ocr, card_big_ocr])

    ctx = extract_visual_attributes(img, root)
    assert ctx["nodes"]["card_no_ocr"]["font_size_px"] is None
    assert ctx["nodes"]["card_big_ocr"]["font_size_px"] <= 36


def test_full_width_header_never_gets_rounded_full():
    img = np.full((200, 400, 3), (255, 255, 255), dtype=np.uint8)
    # Dark bar spanning full width with bright corner icons/cutouts simulating pill corners
    img[0:50, 0:400] = (40, 50, 60)
    for cy, dy, cx, dx in (
        (0, 1, 0, 1),
        (0, 1, 399, -1),
        (49, -1, 0, 1),
        (49, -1, 399, -1),
    ):
        for r in range(24):
            for c in range(24):
                if r + c < 24:
                    img[cy + dy * r, cx + dx * c] = (255, 255, 255)
    hdr = _node("hdr", "header", 0, 0, 400, 50)
    root = _node("root", "container", 0, 0, 400, 200, children=[hdr])

    extract_visual_attributes(img, root)
    assert hdr.style_hints.rounded != "full"
    assert hdr.style_hints.rounded == "none"


def test_white_card_with_thin_dark_ink_border_detected():
    img = np.full((200, 300, 3), (255, 255, 255), dtype=np.uint8)
    x0, y0, w, h = 30, 30, 140, 100
    x1, y1 = x0 + w, y0 + h
    # Hand-drawn-like dark ink border (1px inside a 3px perimeter band)
    img[y0 + 1, x0:x1] = (45, 45, 45)
    img[y1 - 2, x0:x1] = (45, 45, 45)
    img[y0:y1, x0 + 1] = (45, 45, 45)
    img[y0:y1, x1 - 2] = (45, 45, 45)
    card = _node("sketch_card", "card", x0, y0, w, h)
    root = _node("root", "container", 0, 0, 300, 200, children=[card])

    extract_visual_attributes(img, root)
    assert card.style_hints.border is not None
    assert card.style_hints.border.startswith("1px solid #")

