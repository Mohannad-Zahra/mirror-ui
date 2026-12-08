"""
Generates ``tests/fixtures/cards_page.png`` (1600x1000) and
``tests/fixtures/cards_page_vlm.json`` (normalized 1280x800 coordinates,
resize_ratio=0.8) for US-03 integration and live remote e2e tests.
"""

import json
from pathlib import Path

from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).parent


def make_fixture() -> None:
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), "#F8FAFC")
    draw = ImageDraw.Draw(img)

    # Navbar
    draw.rectangle([0, 0, w, 100], fill="#0F172A")
    draw.text((50, 40), "MirrorUI", fill="#FFFFFF")

    # Section heading
    draw.text((80, 160), "Featured Plans", fill="#0F172A")

    # 3 repeated cards (each 400x520 in 1600x1000 -> 320x416 in 1280x800)
    plans = [
        ("Starter", "$9/mo", "Choose Starter"),
        ("Pro", "$29/mo", "Choose Pro"),
        ("Team", "$79/mo", "Choose Team"),
    ]
    for i, (title, price, cta) in enumerate(plans):
        cx = 100 + i * 480
        cy = 240
        draw.rectangle([cx, cy, cx + 400, cy + 520], fill="#FFFFFF", outline="#CBD5E1", width=3)
        draw.rectangle([cx + 25, cy + 25, cx + 375, cy + 225], fill="#3B82F6")
        draw.text((cx + 30, cy + 250), title, fill="#0F172A")
        draw.text((cx + 30, cy + 310), price, fill="#475569")
        draw.rectangle([cx + 25, cy + 400, cx + 375, cy + 475], fill="#2563EB")
        draw.text((cx + 120, cy + 430), cta, fill="#FFFFFF")

    img.save(OUT_DIR / "cards_page.png")

    # Normalized 1280x800 coordinates (scale = 0.8)
    s = 0.8
    elements = [
        {
            "id": "navbar_0",
            "type": "navbar",
            "bounds": {"x": 0.0, "y": 0.0, "w": 1600 * s, "h": 100 * s},
            "style_hints": {"background": "#0F172A", "border": None, "rounded": None, "shadow": None},
        },
        {
            "id": "cards_row",
            "type": "section",
            "bounds": {"x": 60 * s, "y": 220 * s, "w": 1480 * s, "h": 560 * s},
            "style_hints": {"background": None, "border": None, "rounded": None, "shadow": None},
        },
    ]
    ocr_regions = [
        {"text": "MirrorUI", "bounds": {"x": 45 * s, "y": 35 * s, "w": 120 * s, "h": 30 * s}, "confidence": 0.99},
        {"text": "Featured Plans", "bounds": {"x": 75 * s, "y": 155 * s, "w": 220 * s, "h": 36 * s}, "confidence": 0.98},
    ]
    for i, (title, price, cta) in enumerate(plans):
        cx = 100 + i * 480
        cy = 240
        elements.extend([
            {
                "id": f"card_{i}",
                "type": "container",
                "bounds": {"x": cx * s, "y": cy * s, "w": 400 * s, "h": 520 * s},
                "style_hints": {"background": "#FFFFFF", "border": "1px solid #CBD5E1", "rounded": "md", "shadow": None},
            },
            {
                "id": f"img_{i}",
                "type": "image",
                "bounds": {"x": (cx + 25) * s, "y": (cy + 25) * s, "w": 350 * s, "h": 200 * s},
                "style_hints": {"background": "#3B82F6", "border": None, "rounded": None, "shadow": None},
            },
            {
                "id": f"title_{i}",
                "type": "text_block",
                "bounds": {"x": (cx + 25) * s, "y": (cy + 245) * s, "w": 200 * s, "h": 32 * s},
                "style_hints": {"background": None, "border": None, "rounded": None, "shadow": None},
            },
            {
                "id": f"price_{i}",
                "type": "text_block",
                "bounds": {"x": (cx + 25) * s, "y": (cy + 305) * s, "w": 160 * s, "h": 28 * s},
                "style_hints": {"background": None, "border": None, "rounded": None, "shadow": None},
            },
            {
                "id": f"btn_{i}",
                "type": "button",
                "bounds": {"x": (cx + 25) * s, "y": (cy + 400) * s, "w": 350 * s, "h": 75 * s},
                "style_hints": {"background": "#2563EB", "border": None, "rounded": "md", "shadow": None},
            },
        ])
        ocr_regions.extend([
            {"text": title, "bounds": {"x": (cx + 30) * s, "y": (cy + 248) * s, "w": 120 * s, "h": 24 * s}, "confidence": 0.99},
            {"text": price, "bounds": {"x": (cx + 30) * s, "y": (cy + 308) * s, "w": 100 * s, "h": 22 * s}, "confidence": 0.99},
            {"text": cta, "bounds": {"x": (cx + 115) * s, "y": (cy + 425) * s, "w": 180 * s, "h": 26 * s}, "confidence": 0.99},
        ])

    (OUT_DIR / "cards_page_vlm.json").write_text(
        json.dumps({"elements": elements, "ocr_regions": ocr_regions}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    make_fixture()
