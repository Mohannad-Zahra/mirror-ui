"""
Generates ``tests/fixtures/landing_page.png`` (1280x800) and ``landing_page_gt.json``.

A deliberately different layout from ``cards_page.png`` so the demo can be tried on something the
detector was not tuned on: white navbar with a button, dark hero band with a primary and a muted
secondary button, four stat cards, a sign-up form card (two inputs + a submit button), an image
placeholder, and a dark footer.

The ground-truth file lists every non-text element with its class so detection can be *scored*
(see tests/test_cv_refine.py) instead of eyeballed.
"""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).parent
W, H = 1280, 800


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_fixture() -> None:
    img = Image.new("RGB", (W, H), "#F1F5F9")
    d = ImageDraw.Draw(img)
    gt = []

    def box(kind, x, y, w, h):
        gt.append({"type": kind, "bounds": {"x": x, "y": y, "w": w, "h": h}})

    # Navbar (white) with a sign-up button
    d.rectangle([0, 0, W, 64], fill="#FFFFFF")
    d.text((40, 20), "Acme", fill="#0F172A", font=_font(24))
    d.rectangle([1100, 14, 1240, 50], fill="#2563EB")
    d.text((1136, 22), "Sign up", fill="#FFFFFF", font=_font(16))
    box("header", 0, 0, W, 64)
    box("button", 1100, 14, 140, 36)

    # Hero band (dark) with primary + muted secondary button
    d.rectangle([0, 64, W, 324], fill="#1E293B")
    d.text((80, 130), "Build faster with Acme", fill="#FFFFFF", font=_font(40))
    d.text((80, 190), "Ship interfaces from a screenshot.", fill="#CBD5E1", font=_font(20))
    d.rectangle([80, 240, 240, 288], fill="#2563EB")
    d.text((112, 254), "Get started", fill="#FFFFFF", font=_font(18))
    d.rectangle([260, 240, 420, 288], fill="#475569")
    d.text((290, 254), "Learn more", fill="#FFFFFF", font=_font(18))
    box("button", 80, 240, 160, 48)
    box("button", 260, 240, 160, 48)

    # Four stat cards
    for i, (num, label) in enumerate(
        [("12.4k", "Users"), ("98%", "Uptime"), ("340", "Teams"), ("4.9", "Rating")]
    ):
        x = 80 + i * 290
        d.rectangle([x, 360, x + 260, 500], fill="#FFFFFF", outline="#CBD5E1", width=2)
        d.text((x + 24, 392), num, fill="#0F172A", font=_font(32))
        d.text((x + 24, 446), label, fill="#64748B", font=_font(16))
        box("card", x, 360, 260, 140)

    # Sign-up form card
    d.rectangle([80, 540, 600, 740], fill="#FFFFFF", outline="#CBD5E1", width=2)
    d.rectangle([100, 560, 580, 596], fill="#F1F5F9", outline="#CBD5E1", width=2)
    d.text((112, 570), "Email address", fill="#64748B", font=_font(16))
    d.rectangle([100, 610, 580, 646], fill="#F1F5F9", outline="#CBD5E1", width=2)
    d.text((112, 620), "Password", fill="#64748B", font=_font(16))
    d.rectangle([100, 670, 580, 716], fill="#16A34A")
    d.text((290, 683), "Create account", fill="#FFFFFF", font=_font(18))
    box("card", 80, 540, 520, 200)
    box("input", 100, 560, 480, 36)
    box("input", 100, 610, 480, 36)
    box("button", 100, 670, 480, 46)

    # Image placeholder
    d.rectangle([640, 540, 1200, 740], fill="#94A3B8")
    box("image", 640, 540, 560, 200)

    # Footer
    d.rectangle([0, 760, W, H], fill="#0F172A")
    d.text((40, 772), "2026 Acme Inc.", fill="#94A3B8", font=_font(14))
    box("footer", 0, 760, W, 40)

    img.save(OUT_DIR / "landing_page.png")
    (OUT_DIR / "landing_page_gt.json").write_text(
        json.dumps({"image": "landing_page.png", "size": [W, H], "elements": gt}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    make_fixture()
