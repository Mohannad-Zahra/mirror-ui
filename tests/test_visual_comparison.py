"""
Tests for ISSUE-041 (GitHub #42): from a UIR and a screenshot to a per-node score.

The seam being tested is the *scale*: UIR bounds are in profile pixels, the render is in viewport
pixels, and a comparison that mixes the two reports every node as broken. Everything here is
synthetic and exact, so a wrong scale cannot hide behind a "close enough" score.
"""

from pathlib import Path

import numpy as np
import pytest

from src.codegen.visual_comparison import (candidate_boxes_from_state, compare_render,
                                           load_image, reference_boxes_from_uir, resize_to,
                                           source_size)
from src.codegen.visual_metrics import VisualComparator


def write_png(path: Path, size=(64, 64), colour=(128, 128, 128)) -> Path:
    from PIL import Image

    Image.new("RGB", size, colour).save(path)
    return path


TREE = {
    "image_dimensions": {"width": 1170, "height": 2532},
    "root": {
        "id": "page", "type": "container", "bounds": {"x": 0, "y": 0, "w": 1170, "h": 2532},
        "children": [
            {"id": "header", "type": "header", "bounds": {"x": 0, "y": 0, "w": 1170, "h": 128}},
            {"id": "cards.Card", "type": "component_list", "bounds": {"x": 0, "y": 200, "w": 1170, "h": 600},
             "items": [{"node_id": "card_1"}, {"node_id": "card_2"}]},
            {"id": "footer", "type": "footer", "bounds": {"x": 0, "y": 2400, "w": 1170, "h": 132}},
        ],
    },
}


# --- what counts as a node ---------------------------------------------------

def test_only_nodes_with_id_and_bounds_are_comparable():
    boxes = reference_boxes_from_uir(TREE)
    assert set(boxes) == {"page", "header", "footer"}


def test_a_component_list_is_not_a_node_the_page_renders():
    assert "cards.Card" not in reference_boxes_from_uir(TREE)


def test_the_profile_size_comes_from_the_uir():
    assert source_size(TREE) == (1170, 2532)


def test_without_image_dimensions_the_bounds_cannot_be_placed():
    with pytest.raises(ValueError, match="image_dimensions"):
        source_size({"root": {}})


# --- boxes from the browser --------------------------------------------------

def test_browser_boxes_are_read_as_dicts_or_tuples():
    boxes = candidate_boxes_from_state({"a": {"x": 0, "y": 0, "w": 10, "h": 5},
                                        "b": [1, 2, 3, 4], "junk": "nope"})
    assert boxes == {"a": (0.0, 0.0, 10.0, 5.0), "b": (1.0, 2.0, 3.0, 4.0)}


# --- images ------------------------------------------------------------------

def test_resizing_keeps_the_content_and_the_shape(tmp_path):
    wide = np.zeros((40, 80, 3), np.uint8)
    out = resize_to(wide, (20, 10))
    assert out.shape == (10, 20, 3)


def test_an_image_round_trips_through_the_loader(tmp_path):
    path = write_png(tmp_path / "a.png", size=(32, 16), colour=(10, 20, 30))
    image = load_image(path)
    assert image.shape == (16, 32, 3)
    assert tuple(image[0, 0]) == (10, 20, 30)


# --- the comparison ----------------------------------------------------------

def test_a_perfect_render_scores_one_with_the_boxes_the_uir_asked_for(tmp_path):
    """The render is 1280x800, the profile is 1170x2532: the boxes must be scaled per axis, or the
    footer would be reported 3x too low."""
    profile = write_png(tmp_path / "profile.png", size=(1170, 2532))
    shot = write_png(tmp_path / "shot.png", size=(1280, 800))
    # Scaled footer: y = 2400/2532*800 = 758, h = 132/2532*800 = 42
    render_boxes = {
        "page": {"x": 0, "y": 0, "w": 1280, "h": 800},
        "header": {"x": 0, "y": 0, "w": 1280, "h": 40},
        "footer": {"x": 0, "y": 758, "w": 1280, "h": 42},
    }
    result = compare_render(TREE, shot, render_boxes, input_image=profile,
                            render_size=(1280, 800))
    assert result.matching.missing == ()
    assert all(not d.loud for d in result.matching.ranked()), result.brief()
    assert result.metrics["elements"] == pytest.approx(1.0, abs=0.02)


def test_a_card_that_moved_is_named_and_the_others_are_not(tmp_path):
    profile = write_png(tmp_path / "profile.png", size=(1170, 2532))
    shot = write_png(tmp_path / "shot.png", size=(1280, 800))
    render_boxes = {
        "page": {"x": 0, "y": 0, "w": 1280, "h": 800},
        "header": {"x": 0, "y": 0, "w": 1280, "h": 40},
        "footer": {"x": 0, "y": 790, "w": 1280, "h": 42},     # pushed 32px down, still overlapping
    }
    result = compare_render(TREE, shot, render_boxes, input_image=profile, render_size=(1280, 800))
    assert [d.node_id for d in result.loud] == ["footer"]
    assert "footer" in result.brief()


def test_a_node_pushed_off_the_page_is_missing_rather_than_enormous(tmp_path):
    """Zero overlap is a disappearance, not a 600px move: pairing them would send the correction to
    drag a component that is not there."""
    profile = write_png(tmp_path / "profile.png", size=(1170, 2532))
    shot = write_png(tmp_path / "shot.png", size=(1280, 800))
    render_boxes = {
        "page": {"x": 0, "y": 0, "w": 1280, "h": 800},
        "header": {"x": 0, "y": 0, "w": 1280, "h": 40},
        "footer": {"x": 0, "y": 1400, "w": 1280, "h": 42},    # off the page entirely
    }
    result = compare_render(TREE, shot, render_boxes, input_image=profile, render_size=(1280, 800))
    assert "footer" in result.matching.missing
    assert "footer" not in [d.node_id for d in result.loud]


def test_a_node_that_never_rendered_is_reported_as_missing(tmp_path):
    profile = write_png(tmp_path / "profile.png", size=(1170, 2532))
    shot = write_png(tmp_path / "shot.png", size=(1280, 800))
    result = compare_render(TREE, shot, {"header": {"x": 0, "y": 0, "w": 1280, "h": 40}},
                            input_image=profile, render_size=(1280, 800))
    assert "footer" in result.matching.missing
    assert not result.accepted


def test_an_aspect_mismatch_travels_with_the_score(tmp_path):
    """A 1280x800 render against a 1170x2532 profile gets stretched before SSIM. The number is still
    the best available, but it must not arrive looking trustworthy."""
    profile = write_png(tmp_path / "profile.png", size=(1170, 2532))
    shot = write_png(tmp_path / "shot.png", size=(1280, 800))
    result = compare_render(TREE, shot, {}, input_image=profile, render_size=(1280, 800))
    assert any("aspect mismatch" in w for w in result.warnings)
    assert "aspect mismatch" in result.brief()
    assert result.to_state()["visual_warnings"]


def test_matching_aspect_ratios_produce_no_warning(tmp_path):
    profile = write_png(tmp_path / "profile.png", size=(1280, 800))
    shot = write_png(tmp_path / "shot.png", size=(1280, 800))
    result = compare_render(TREE, shot, {}, input_image=profile, render_size=(1280, 800))
    assert result.warnings == ()


def test_without_a_profile_image_there_is_no_pixel_score(tmp_path):
    """Geometry-only is a valid half-answer; a perfect SSIM with nothing to compare against is not."""
    shot = write_png(tmp_path / "shot.png", size=(1280, 800))
    result = compare_render(TREE, shot, {"header": {"x": 0, "y": 0, "w": 1280, "h": 40}})
    assert result.metrics["ssim"] is None
    assert result.metrics["elements"] is not None


def test_the_decision_path_is_the_one_that_costs_a_dreamsim_call(tmp_path):
    profile = write_png(tmp_path / "profile.png", size=(64, 64))
    shot = write_png(tmp_path / "shot.png", size=(64, 64))

    class Counting:
        calls = 0

        def lpips(self, a, b):
            return 0.5

        def clip(self, a, b):
            return 0.5

        def dreamsim(self, a, b):
            Counting.calls += 1
            return 0.5

    comparator = VisualComparator(deep=Counting())
    compare_render(TREE, shot, {}, input_image=profile, comparator=comparator, decide=False)
    assert Counting.calls == 0
    compare_render(TREE, shot, {}, input_image=profile, comparator=comparator, decide=True)
    assert Counting.calls == 1
