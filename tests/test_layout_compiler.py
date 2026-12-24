"""Tests for src/codegen/layout_compiler.py (Phase 4 deterministic layout compiler)."""

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from src.codegen.layout_compiler import (
    ALL_UIR_NODE_TYPES,
    compile_single_node_jsx,
    compile_uir_to_jsx,
    compute_node_geometry,
)
from src.codegen.syntax_gate import DEFAULT_TOOL, STATUS_PASSED, validate_files

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
NODE = shutil.which("node")
HAS_BABEL = NODE is not None and (TOOLS_DIR / "node_modules" / "@babel" / "parser").exists() and DEFAULT_TOOL.exists()
needs_babel = pytest.mark.skipif(not HAS_BABEL, reason="Node.js and/or tools/node_modules/@babel/parser not installed")


def _node(nid, ntype, x=0, y=0, w=200, h=48, text=None, children=(), **extra):
    out = {
        "id": nid,
        "type": ntype,
        "bounds": {"x": x, "y": y, "w": w, "h": h},
        "text": text,
        "child_text_nodes": [],
        "style_hints": {"background": None, "border": None, "rounded": None, "shadow": None},
        "direction": "none",
        "gap": "none",
        "align": "start",
        "justify": "start",
        "children": list(children),
    }
    out.update(extra)
    return out


def _landing_uir():
    gt = json.loads((Path(__file__).resolve().parent / "fixtures" / "landing_page_gt.json").read_text(encoding="utf-8"))
    w, h = gt["size"]
    children = []
    for idx, el in enumerate(gt["elements"]):
        b = el["bounds"]
        children.append(
            _node(
                f"{el['type']}_{idx}",
                el["type"],
                x=b["x"],
                y=b["y"],
                w=b["w"],
                h=b["h"],
                text=f"{el['type'].title()} {idx}",
            )
        )
    return {
        "image_dimensions": {"width": w, "height": h},
        "root": _node("root_page", "container", x=0, y=0, w=w, h=h, direction="column", children=children),
    }


# --- geometry projection ----------------------------------------------------

def test_compute_node_geometry_excludes_full_width_bands_from_content_max_w():
    tree = {
        "image_dimensions": {"width": 1280, "height": 800},
        "root": _node(
            "root",
            "container",
            0, 0, 1280, 800,
            children=[
                _node("nav", "header", 0, 0, 1280, 64),
                _node("hero_card", "card", 140, 100, 1000, 240),
                _node("cta", "button", 140, 380, 180, 48),
            ],
        ),
    }
    geom = compute_node_geometry(tree)
    assert geom["canvas"] == {"w": 1280, "h": 800, "content_max_w": 1000}
    assert geom["nodes"]["nav"]["is_full_width"] is True
    assert geom["nodes"]["hero_card"]["is_full_width"] is False
    assert geom["nodes"]["cta"]["w_pct"] == round(180 / 1280, 4)


def test_compute_node_geometry_falls_back_to_canvas_w_when_all_full_width():
    tree = {
        "image_dimensions": {"width": 1440, "height": 900},
        "root": _node("root", "container", 0, 0, 1440, 900, children=[
            _node("band", "section", 0, 0, 1400, 200),
        ]),
    }
    geom = compute_node_geometry(tree)
    assert geom["canvas"]["content_max_w"] == 1440


# --- all 26 node types ------------------------------------------------------

def test_compiles_all_26_uir_node_types_with_data_uir_id():
    children = [
        _node(f"n_{t}", t, x=20, y=i * 40, w=220, h=36, text=f"Sample {t}")
        for i, t in enumerate(ALL_UIR_NODE_TYPES)
    ]
    tree = {
        "image_dimensions": {"width": 1280, "height": 1200},
        "root": _node("root", "container", 0, 0, 1280, 1200, direction="column", children=children),
    }
    files = compile_uir_to_jsx(tree)
    assert list(files) == ["src/App.jsx"]
    jsx = files["src/App.jsx"]
    assert "export default function App()" in jsx
    for t in ALL_UIR_NODE_TYPES:
        assert f'data-uir-id="n_{t}"' in jsx, f"missing data-uir-id for node type {t}"


# --- escaping & input inference --------------------------------------------

def test_jsx_text_is_safely_escaped():
    tree = _node(
        "root",
        "container",
        0, 0, 800, 400,
        children=[
            _node("t1", "text_block", 10, 10, 300, 40, text="Price < $50 & {tax} > 0"),
            _node("b1", "button", 10, 60, 180, 44, text="Save & Continue <Now>"),
        ],
    )
    jsx = compile_uir_to_jsx(tree)["src/App.jsx"]
    assert "Price &lt; $50 &amp; &#123;tax&#125; &gt; 0" in jsx
    assert "Save &amp; Continue &lt;Now&gt;" in jsx


@pytest.mark.parametrize("placeholder,expected_type", [
    ("Enter your email address", "email"),
    ("Password", "password"),
    ("Search products...", "search"),
    ("Phone number", "tel"),
    ("Website URL", "url"),
    ("Quantity", "number"),
    ("First name", "text"),
])
def test_input_type_inference(placeholder, expected_type):
    tree = _node("root", "container", 0, 0, 400, 200, children=[
        _node("inp", "input", 10, 10, 240, 40, text=placeholder),
    ])
    jsx = compile_uir_to_jsx(tree)["src/App.jsx"]
    assert f'type="{expected_type}"' in jsx


# --- anti-stretch rules -----------------------------------------------------

def test_anti_stretch_classes_for_bands_boxes_and_single_child_alignment():
    tree = {
        "image_dimensions": {"width": 1280, "height": 800},
        "root": _node(
            "root",
            "container",
            0, 0, 1280, 800,
            direction="column",
            children=[
                _node("band", "header", 0, 0, 1280, 64, direction="row", children=[
                    _node("btn", "button", 100, 12, 160, 40, text="Click me"),
                ]),
                _node("centered_wrap", "container", 200, 100, 880, 200, align="center", children=[
                    _node("hero_img", "image", 300, 120, 400, 160, text="Hero",
                          style_hints={"background": "#334155"}),
                ]),
            ],
        ),
    }
    jsx = compile_uir_to_jsx(tree)["src/App.jsx"]
    assert "w-full min-h-[64px]" in jsx
    assert "max-w-[880px] mx-auto" in jsx
    assert 'data-uir-id="btn"' in jsx
    assert "w-[160px]" in jsx
    assert "flex flex-col items-center" in jsx
    assert "w-[400px]" in jsx and "aspect-[400/160]" in jsx and "bg-[#334155]" in jsx


# --- TRIZ patches inversion -------------------------------------------------

def test_patches_apply_safely_and_fallback_invalid_icon_to_circle():
    tree = {
        "image_dimensions": {"width": 1280, "height": 800},
        "root": _node(
            "root",
            "container",
            0, 0, 1280, 800,
            children=[
                _node("badge_1", "badge", 20, 20, 80, 24, text="New"),
                _node("icon_1", "icon", 120, 20, 24, 24),
                _node("icon_2", "icon", 160, 20, 24, 24),
            ],
        ),
    }
    patches = {
        "badge_1": {
            "tag": "span",
            "extra_classes": "tracking-wide uppercase bad{class}",
            "aria_label": "New feature badge",
        },
        "icon_1": {"icon_name": "DefinitelyNotARealLucideIcon"},
        "icon_2": {"icon_name": "Home"},
    }
    jsx = compile_uir_to_jsx(tree, patches=patches)["src/App.jsx"]
    assert "tracking-wide uppercase" in jsx
    assert "bad{class}" not in jsx
    assert 'aria-label="New feature badge"' in jsx
    assert 'data-uir-id="badge_1"' in jsx
    assert 'from "lucide-react";' in jsx
    assert "<Circle " in jsx
    assert "<Home " in jsx


def test_compile_single_node_jsx_produces_default_exported_component():
    node = _node("card_x", "card", 0, 0, 280, 160, text="Plan A")
    code = compile_single_node_jsx(node, component_name="PlanCard")
    assert "export default function PlanCard()" in code
    assert 'data-uir-id="card_x"' in code
    assert "Plan A" in code


# --- landing_page fixture + visual_context ----------------------------------

@needs_babel
def test_landing_page_compiles_and_passes_babel_validation():
    tree = _landing_uir()
    visual_context = {
        "canvas": {"background_hex": "#f8fafc"},
        "palette": [{"hex": "#f8fafc", "ratio": 0.8}],
        "nodes": {
            "header_0": {"text_color": "#0f172a", "font_size_px": 18, "font_weight": "semibold", "text_align": "left"},
            "card_4": {"text_color": "#1e293b", "font_size_px": 16, "font_weight": "normal", "text_align": "left"},
        },
    }
    files = compile_uir_to_jsx(tree, visual_context=visual_context)
    outcome = asyncio.run(validate_files(files))
    assert outcome.status == STATUS_PASSED, outcome.summary()
    assert "bg-[#f8fafc]" in files["src/App.jsx"]
    assert "text-[#0f172a]" in files["src/App.jsx"]


# --- live trace layout regression fixes ------------------------------------

def test_full_width_header_and_footer_stay_outside_max_w_wrapper():
    tree = {
        "image_dimensions": {"width": 1280, "height": 800},
        "root": _node(
            "root",
            "container",
            0, 0, 1280, 800,
            direction="column",
            children=[
                _node("hdr", "header", 0, 0, 1280, 64, direction="row", justify="between", children=[
                    _node("logo", "image", 20, 16, 80, 32, text="Acme"),
                    _node("nav_btn", "button", 1120, 16, 120, 32, text="Sign In"),
                ]),
                _node("card_a", "card", 100, 120, 1080, 200, text="Card Summary", children=[
                    _node("card_title", "text_block", 120, 140, 200, 24, text="Heading"),
                ]),
                _node("ftr", "footer", 0, 740, 1280, 60, text="Copyright"),
            ],
        ),
    }
    jsx = compile_uir_to_jsx(tree)["src/App.jsx"]
    # Header and footer must appear OUTSIDE any max-w-[1080px] wrapper
    max_w_idx = jsx.index("max-w-[1080px] mx-auto w-full flex flex-col")
    hdr_idx = jsx.index('<header data-uir-id="hdr"')
    card_idx = jsx.index('<article data-uir-id="card_a"')
    ftr_idx = jsx.index('<footer data-uir-id="ftr"')
    assert hdr_idx < max_w_idx < card_idx < ftr_idx

    # justify-between header must NOT emit a huge gap-[1000px]
    assert "gap-[1020px]" not in jsx
    assert "justify-between" in jsx

    # Container node.text not duplicated in descendants must be rendered
    assert "<span>Card Summary</span>" in jsx

    # Tiny image with brand text renders its text instead of a blank box
    assert ">Acme<" in jsx


def test_full_width_band_with_horizontal_padding_uses_canvas_max_w_no_double_indent():
    tree = {
        "image_dimensions": {"width": 1280, "height": 800},
        "root": _node(
            "root",
            "container",
            0, 0, 1280, 800,
            direction="column",
            children=[
                _node("hdr", "header", 0, 0, 1280, 72, direction="row", children=[
                    _node("brand", "text_block", 80, 20, 160, 32, text="MirrorUI"),
                    _node("cta", "button", 1040, 16, 160, 40, text="Launch"),
                ]),
                _node("body_card", "card", 160, 120, 960, 200, text="Content"),
            ],
        ),
    }
    jsx = compile_uir_to_jsx(tree)["src/App.jsx"]
    hdr_block = jsx.split('<header data-uir-id="hdr"', 1)[1].split("</header>", 1)[0]
    assert "max-w-[1280px] mx-auto w-full" in hdr_block
    assert "px-[80px]" in hdr_block
    assert "max-w-[960px]" not in hdr_block


def test_content_max_w_falls_back_when_only_narrow_elements_exist():
    tree = {
        "image_dimensions": {"width": 1344, "height": 756},
        "root": _node(
            "root",
            "container",
            0, 0, 1344, 756,
            children=[
                _node("search", "input", 40, 20, 276, 40, text="Search..."),
                _node("save", "button", 900, 20, 120, 40, text="Save"),
            ],
        ),
    }
    geom = compute_node_geometry(tree)
    assert geom["canvas"]["content_max_w"] == 1344


def test_large_gap_is_clamped_to_120px():
    tree = {
        "image_dimensions": {"width": 1280, "height": 800},
        "root": _node(
            "root",
            "container",
            0, 0, 1280, 800,
            direction="column",
            children=[
                _node("row_sparse", "container", 0, 0, 1280, 60, direction="row", justify="start", children=[
                    _node("left", "button", 20, 10, 120, 40, text="Left"),
                    _node("right", "button", 706, 10, 120, 40, text="Right"),
                ]),
                _node("row_between", "container", 0, 80, 1280, 60, direction="row", justify="between", children=[
                    _node("b_left", "button", 20, 90, 120, 40, text="Start"),
                    _node("b_right", "button", 706, 90, 120, 40, text="End"),
                ]),
            ],
        ),
    }
    jsx = compile_uir_to_jsx(tree)["src/App.jsx"]
    assert "gap-[566px]" not in jsx
    assert "gap-[120px]" in jsx


def test_flush_header_and_hero_use_pairwise_vertical_margin_with_zero_gap():
    tree = {
        "image_dimensions": {"width": 1280, "height": 800},
        "root": _node(
            "root",
            "container",
            0, 0, 1280, 800,
            direction="column",
            children=[
                _node("hdr", "header", 0, 0, 1280, 64, text="Top Bar"),
                _node("hero", "section", 0, 64, 1280, 261, text="Hero"),
                _node("cards", "card", 80, 360, 1120, 200, text="Cards"),
                _node("ftr", "footer", 0, 720, 1280, 80, text="Footer"),
            ],
        ),
    }
    jsx = compile_uir_to_jsx(tree)["src/App.jsx"]
    root_tag = jsx.split('<div data-uir-id="root"', 1)[1].split(">", 1)[0]
    assert "gap-" not in root_tag
    hero_tag = jsx.split('<section data-uir-id="hero"', 1)[1].split(">", 1)[0]
    assert "mt-[" not in hero_tag
    assert "gap-[35px]" not in jsx
    # Non-flush card group gets exact 360 - (64 + 261) = 35px top margin.
    assert "mt-[35px]" in jsx


def test_container_with_multiline_child_text_nodes_stacks_paragraphs():
    tree = {
        "image_dimensions": {"width": 600, "height": 400},
        "root": _node(
            "root",
            "container",
            0, 0, 600, 400,
            children=[
                _node(
                    "checklist",
                    "card",
                    20, 20, 240, 160,
                    child_text_nodes=[
                        {"text": "Run tests", "bounds": {"x": 36, "y": 110, "w": 120, "h": 20}},
                        {"text": "Audit layout", "bounds": {"x": 36, "y": 40, "w": 120, "h": 20}},
                        {"text": "Check colors", "bounds": {"x": 36, "y": 75, "w": 120, "h": 20}},
                    ],
                ),
            ],
        ),
    }
    jsx = compile_uir_to_jsx(tree)["src/App.jsx"]
    assert "flex flex-col gap-1" in jsx
    i_audit = jsx.index("<p>Audit layout</p>")
    i_colors = jsx.index("<p>Check colors</p>")
    i_tests = jsx.index("<p>Run tests</p>")
    assert i_audit < i_colors < i_tests


