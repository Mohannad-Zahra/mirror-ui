"""
Tests for ISSUE-041 (GitHub #42): the comparison half of the correction loop.

Two things are being pinned down here:

  * the numbers — identical pictures score the maximum, different ones score far below the
    threshold, and a node that moved is named with the direction it moved in;
  * the budget — DreamSim is asked once per iteration, at the decision, and a metric that is
    missing is recorded as missing rather than counted as zero.

No torch, no checkpoints: the deep metrics arrive through a fake, which is the seam the real
engines will sit behind.
"""

import numpy as np
import pytest

from src.codegen.visual_metrics import (DEFAULT_WEIGHTS, ComparisonResult, MatchResult,
                                        NodeDiscrepancy, TorchDeepMetrics, VisualComparator, area,
                                        box_from_dict, build_deep_metrics, compare_box,
                                        compute_color_fidelity, compute_mirror_score,
                                        compute_text_fidelity, cw_ssim,
                                        iou, match_boxes, scale_boxes, ssim)

RNG = np.random.default_rng(7)


def picture(seed: int, size=(64, 64)) -> np.ndarray:
    return (np.random.default_rng(seed).random((*size, 3)) * 255).astype(np.uint8)


def flat(value: int, size=(64, 64)) -> np.ndarray:
    return np.full((*size, 3), value, dtype=np.uint8)


REF_BOXES = {"header": (0, 0, 100, 40), "card": (0, 60, 100, 100), "footer": (0, 400, 100, 50)}


# --- boxes -------------------------------------------------------------------

def test_iou_of_the_same_box_is_one():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_of_disjoint_boxes_is_zero_and_area_never_goes_negative():
    assert iou((0, 0, 10, 10), (50, 50, 10, 10)) == 0.0
    assert area((0, 0, -5, 10)) == 0.0


def test_scaling_scales_the_two_axes_independently():
    """A phone profile (1170x2532) rendered at 1280x800: scaling both axes by the width would push
    every lower box off the page and blame the components for it."""
    scaled = scale_boxes({"a": (0, 1266, 1170, 100)}, source=(1170, 2532), target=(1280, 800))
    x, y, w, h = scaled["a"]
    assert round(y) == 400, "halfway down the phone is halfway down the render"
    assert round(w) == 1280


def test_a_box_dict_is_read_the_way_the_uir_writes_it():
    assert box_from_dict({"x": 1, "y": 2, "w": 3, "h": 4}) == (1.0, 2.0, 3.0, 4.0)


# --- per-node diffs ----------------------------------------------------------

def test_a_moved_box_is_described_in_its_own_units():
    d = compare_box("card", (0, 60, 100, 100), (0, 75, 100, 100))
    assert round(d.dy, 2) == 0.15
    assert "vertically" in d.describe()
    assert d.loud, "15% of its own height is worth correcting"


def test_a_good_match_is_not_loud():
    d = compare_box("header", (0, 0, 100, 40), (0, 0, 100, 40))
    assert not d.loud
    assert d.describe() == "placement is right"


def test_matching_is_by_geometry_not_by_order():
    """An element inserted in the middle shifts every index after it; index pairing would report
    ten wrong diffs and hide the one real problem."""
    reference = {"a": (0, 0, 100, 50), "b": (0, 100, 100, 50), "c": (0, 200, 100, 50)}
    candidate = {"c": (0, 200, 100, 50), "a": (0, 0, 100, 50), "b": (0, 110, 100, 50)}
    result = match_boxes(reference, candidate)
    assert set(result.pairs) == {"a", "b", "c"}
    assert result.pairs["b"].magnitude > result.pairs["a"].magnitude
    assert not result.missing and not result.extra


def test_the_diff_names_the_node_that_moved():
    candidate = dict(REF_BOXES, card=(0, 90, 100, 100))       # only the card moved
    result = match_boxes(REF_BOXES, candidate)
    loud = [d.node_id for d in result.ranked() if d.loud]
    assert loud == ["card"]


def test_a_deleted_node_is_not_paired_with_an_unrelated_new_one():
    """The assignment is forced to produce min(n, m) pairs. Without an overlap floor, a deleted node
    and an unrelated element elsewhere come back as one node that "moved 600px" — and the correction
    then moves the wrong component instead of adding the missing one."""
    reference = {"header": (0, 0, 100, 40), "card": (0, 100, 100, 100)}
    candidate = {"card": (0, 100, 100, 100), "banner": (0, 600, 100, 40)}
    result = match_boxes(reference, candidate)
    assert set(result.pairs) == {"card"}
    assert result.missing == ("header",)
    assert result.extra == ("banner",)


def test_a_node_that_moved_but_still_overlaps_stays_a_pair():
    """The floor is "some overlap", not "a good match": a node that shifted is a diff to fix, not a
    disappearance to chase."""
    result = match_boxes({"a": (0, 0, 100, 100)}, {"a": (0, 90, 100, 100)})
    assert set(result.pairs) == {"a"}
    assert result.pairs["a"].loud


def test_a_node_that_is_not_rendered_is_reported_as_missing():
    candidate = {k: v for k, v in REF_BOXES.items() if k != "footer"}
    result = match_boxes(REF_BOXES, candidate)
    assert result.missing == ("footer",)
    assert result.score < 1.0


def test_an_invented_wrapper_is_reported_as_extra():
    candidate = dict(REF_BOXES, wrapper=(0, 0, 100, 450))
    result = match_boxes(REF_BOXES, candidate)
    assert result.extra == ("wrapper",)


def test_matching_nothing_is_not_a_crash():
    empty = match_boxes({}, {})
    assert empty.score == 1.0 and empty.pairs == {}
    assert match_boxes(REF_BOXES, {}).missing == ("card", "footer", "header")


# --- the pictures ------------------------------------------------------------

def test_identical_pictures_score_the_maximum():
    image = picture(1)
    comparator = VisualComparator()
    result = comparator.compare(image, image.copy(), reference_boxes=REF_BOXES,
                                candidate_boxes=dict(REF_BOXES))
    assert result.metrics["ssim"] == pytest.approx(1.0)
    assert result.composite == pytest.approx(1.0), "identical images must be the maximum"
    assert result.accepted


def test_two_different_pictures_score_far_below_the_threshold():
    result = VisualComparator().compare(picture(1), picture(2),
                                        reference_boxes=REF_BOXES, candidate_boxes=dict(REF_BOXES))
    assert result.metrics["ssim"] < 0.2
    # Equal weights, so random pixels cannot be rescued by boxes that happen to line up (1.0 here
    # because the same boxes were passed twice) — the composite stays far under the 0.85 threshold.
    assert result.composite < 0.6
    assert not result.accepted
    assert not result.accepted


def test_black_against_white_is_the_floor():
    result = VisualComparator().compare(flat(0), flat(255))
    # Standard SSIM does not reach exactly 0 for 0 vs 255: the stabilising constants (C1 = 6.5) put
    # the floor near 1e-4. Treating that as "not zero" is honest; the composite is what a loop reads.
    assert result.metrics["ssim"] == pytest.approx(0.0, abs=1e-3)


def test_float_images_in_the_zero_to_one_range_are_not_scored_as_identical():
    """C1 = (0.01 * 255)^2 assumes 0-255. A float pair in 0..1 scored 0.998 for two completely
    different pictures — every difference smaller than the stabilising constant."""
    a = RNG.random((32, 32, 3)).astype(np.float32)
    b = RNG.random((32, 32, 3)).astype(np.float32)
    assert ssim(a, b) < 0.3
    assert ssim(a, a) == pytest.approx(1.0)
    # and the same pictures as uint8 land in the same place
    assert ssim((a * 255).astype(np.uint8), (b * 255).astype(np.uint8)) == pytest.approx(
        ssim(a, b), abs=0.02)


def test_ssim_refuses_two_different_sizes():
    with pytest.raises(ValueError, match="same size"):
        ssim(picture(1, (64, 64)), picture(1, (32, 32)))


# --- the composite -----------------------------------------------------------

def test_the_raw_metrics_are_kept_apart_from_the_composite():
    """A single number hides which metric moved; the loop's threshold is only meaningful if the
    parts are visible."""
    result = VisualComparator().compare(picture(1), picture(3), reference_boxes=REF_BOXES,
                                        candidate_boxes=dict(REF_BOXES))
    assert set(result.metrics) >= {"ssim", "elements"}
    assert result.weights == DEFAULT_WEIGHTS
    assert result.composite != result.metrics["ssim"]


def test_without_boxes_the_geometry_is_not_scored_as_perfect():
    """No per-node answer must not be averaged in as a 1.0 — that would reward an empty report."""
    result = VisualComparator().compare(picture(1), picture(1))
    assert result.metrics["elements"] is None
    assert result.composite == pytest.approx(result.metrics["ssim"])


def test_the_brief_names_nodes_not_adjectives():
    candidate = dict(REF_BOXES, card=(0, 120, 100, 100))
    result = VisualComparator().compare(picture(1), picture(1), reference_boxes=REF_BOXES,
                                        candidate_boxes=candidate)
    text = result.brief()
    assert "card" in text and "vertically" in text
    assert "score" in text


def test_the_state_delta_is_flat_enough_to_serialize():
    result = VisualComparator().compare(picture(1), picture(1), reference_boxes=REF_BOXES,
                                        candidate_boxes=dict(REF_BOXES))
    state = result.to_state()
    assert state["visual_composite"] == pytest.approx(1.0)
    assert isinstance(state["visual_discrepancies"], list)
    assert state["visual_missing_nodes"] == []


# --- the budget --------------------------------------------------------------

class RecordingDeep:
    """A fake engine that counts how often it is asked — the budget is the point."""

    def __init__(self, fail=()):
        self.calls = {"lpips": 0, "clip": 0, "dreamsim": 0}
        self.fail = set(fail)

    def _answer(self, name):
        self.calls[name] += 1
        if name in self.fail:
            raise RuntimeError(f"{name} is not installed here")
        return 0.9

    def lpips(self, reference, candidate):
        return self._answer("lpips")

    def clip(self, reference, candidate):
        return self._answer("clip")

    def dreamsim(self, reference, candidate):
        return self._answer("dreamsim")


def test_dreamsim_is_asked_once_per_iteration_at_the_decision():
    deep = RecordingDeep()
    comparator = VisualComparator(deep=deep)
    image = picture(1)
    for _ in range(5):
        comparator.compare(image, picture(2))
    assert deep.calls["dreamsim"] == 0, "an intermediate comparison must not pay for DreamSim"

    comparator.decide(image, picture(2))
    assert deep.calls["dreamsim"] == 1
    assert comparator.dreamsim_calls == 1
    assert deep.calls["lpips"] == 6, "LPIPS runs on every comparison"


def test_a_metric_that_raises_is_unavailable_not_zero():
    comparator = VisualComparator(deep=RecordingDeep(fail={"lpips"}))
    result = comparator.compare(picture(1), picture(2))
    assert result.metrics["lpips"] is None
    assert result.metrics["clip"] == pytest.approx(0.9)


def test_without_a_deep_engine_the_metrics_are_unavailable_not_invented():
    result = VisualComparator().compare(picture(1), picture(1))
    assert result.metrics["lpips"] is None and result.metrics["dreamsim"] is None
    assert result.composite == pytest.approx(1.0), "unavailable metrics must not drag the score down"


def test_the_composite_is_the_weighted_mean_of_the_metrics_that_answered():
    """Equal weights (the issue's starting point). A metric that did not run is left out of both the
    numerator and the denominator instead of counting as zero."""
    comparator = VisualComparator(deep=RecordingDeep(), threshold=0.5)

    with_boxes = comparator.compare(picture(1), picture(1), reference_boxes=REF_BOXES,
                                    candidate_boxes=dict(REF_BOXES))
    # ssim 1.0, elements 1.0, lpips 0.9, clip 0.9 — dreamsim only exists at the decision
    assert with_boxes.composite == pytest.approx((1.0 + 1.0 + 0.9 + 0.9) / 4)

    no_boxes = comparator.compare(picture(1), picture(1))
    assert no_boxes.metrics["elements"] is None
    assert no_boxes.composite == pytest.approx((1.0 + 0.9 + 0.9) / 3)


# --- cw_ssim & TorchDeepMetrics ----------------------------------------------

def test_cw_ssim_identical_shifted_different_and_shape_mismatch():
    img = picture(4, (64, 64))
    assert cw_ssim(img, img) == pytest.approx(1.0)
    assert cw_ssim(img, picture(5, (64, 64))) < 0.6

    # Small 2px translation hurts pixel-wise SSIM more than phase-based CW-SSIM
    shifted = np.roll(img, shift=2, axis=1)
    assert cw_ssim(img, shifted) > ssim(img, shifted)

    with pytest.raises(ValueError, match="same size"):
        cw_ssim(picture(1, (64, 64)), picture(1, (32, 32)))


def test_torch_deep_metrics_missing_packages_record_none(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _block_optional(name, *args, **kwargs):
        if name in ("lpips", "open_clip", "dreamsim"):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_optional)
    deep = build_deep_metrics(device="cpu")
    assert isinstance(deep, TorchDeepMetrics)

    result = VisualComparator(deep=deep).decide(picture(1), picture(2))
    assert result.metrics["lpips"] is None
    assert result.metrics["clip"] is None
    assert result.metrics["dreamsim"] is None


def test_torch_deep_metrics_with_mocked_backends(monkeypatch):
    import sys
    import types

    torch = pytest.importorskip("torch")

    class _FakeLPIPSModel:
        def to(self, _dev):
            return self

        def eval(self):
            return self

        def __call__(self, _a, _b):
            return torch.tensor(0.25)

    fake_lpips = types.SimpleNamespace(LPIPS=lambda net="alex": _FakeLPIPSModel())

    class _FakeCLIPModel:
        def to(self, _dev):
            return self

        def eval(self):
            return self

        def encode_image(self, x):
            return torch.ones((x.shape[0], 4), dtype=torch.float32)

    fake_open_clip = types.SimpleNamespace(
        create_model_and_transforms=lambda *_a, **_kw: (_FakeCLIPModel(), None, lambda img: torch.zeros((3, 224, 224)))
    )

    class _FakeDreamSimModel:
        def eval(self):
            return self

        def __call__(self, _a, _b):
            return torch.tensor(0.1)

    fake_dreamsim = types.SimpleNamespace(
        dreamsim=lambda pretrained=True, device="cpu": (_FakeDreamSimModel(), lambda img: torch.zeros((1, 3, 224, 224)))
    )

    monkeypatch.setitem(sys.modules, "lpips", fake_lpips)
    monkeypatch.setitem(sys.modules, "open_clip", fake_open_clip)
    monkeypatch.setitem(sys.modules, "dreamsim", fake_dreamsim)

    deep = build_deep_metrics(device="cpu")
    img_a = picture(1, (32, 32))
    img_b = picture(2, (32, 32))
    assert deep.lpips(img_a, img_b) == pytest.approx(0.75)
    assert deep.clip(img_a, img_b) == pytest.approx(1.0)
    assert deep.dreamsim(img_a, img_b) == pytest.approx(0.9)


# --- Phase 2: color fidelity, text fidelity, stretch violations, mirror_score -

def test_visual_comparator_deep_false_treated_as_none():
    comparator = VisualComparator(deep=False)  # type: ignore[arg-type]
    result = comparator.decide(picture(1), picture(1))
    assert result.metrics["lpips"] is None
    assert result.metrics["clip"] is None
    assert result.metrics["dreamsim"] is None
    assert comparator.dreamsim_calls == 0


def test_compute_color_fidelity_identical_and_mismatched():
    red = np.zeros((40, 64, 3), dtype=np.uint8)
    red[..., 0] = 220
    blue = np.zeros((40, 64, 3), dtype=np.uint8)
    blue[..., 2] = 220

    same = compute_color_fidelity(red, red.copy())
    assert same["delta_e_mean"] == pytest.approx(0.0, abs=1e-4)
    assert same["color_sim"] == pytest.approx(1.0, abs=1e-4)
    assert same["bg_color_sim"] == pytest.approx(1.0, abs=1e-4)
    assert same["palette_sim"] == pytest.approx(1.0, abs=1e-4)

    diff = compute_color_fidelity(red, blue)
    assert diff["delta_e_mean"] > 50.0
    assert diff["color_sim"] < 0.3
    assert diff["bg_color_sim"] < 0.3
    assert diff["palette_sim"] == pytest.approx(0.0)


def test_compute_text_fidelity_normalization_and_missing():
    uir_doc = {
        "root": {
            "id": "root",
            "type": "container",
            "children": [
                {"id": "h1", "type": "text_block", "text": "Welcome, Mirror-UI!"},
                {
                    "id": "card",
                    "type": "card",
                    "child_text_nodes": [{"text": "Starter Plan"}, "Get Started"],
                },
            ],
        }
    }
    full = compute_text_fidelity(uir_doc, ["welcome mirror ui", "Starter plan", "get started!"])
    assert full["text_recall"] == pytest.approx(1.0)
    assert full["text_precision"] == pytest.approx(1.0)
    assert full["text_f1"] == pytest.approx(1.0)
    assert full["missing_texts"] == []

    partial = compute_text_fidelity(uir_doc, ["Welcome Mirror UI", "Extra Footer"])
    assert 0.0 < partial["text_recall"] < 1.0
    assert 0.0 < partial["text_f1"] < 1.0
    assert "Starter Plan" in partial["missing_texts"]
    assert "Get Started" in partial["missing_texts"]

    empty_both = compute_text_fidelity({"root": {"id": "r"}}, [])
    assert empty_both["text_f1"] == pytest.approx(1.0)
    assert empty_both["missing_texts"] == []


def test_match_boxes_prefer_ids_and_stretch_violations():
    reference = {
        "card_a": (40.0, 100.0, 300.0, 200.0),
        "card_b": (400.0, 100.0, 300.0, 200.0),
        "orphan": (800.0, 100.0, 200.0, 200.0),
    }
    candidate = {
        "card_a": (0.0, 100.0, 1200.0, 200.0),  # stretched from 300 (<0.75*1280) to 1200 (>=0.90*1280)
        "card_b": (400.0, 100.0, 300.0, 200.0),
        "renamed_orphan": (810.0, 100.0, 200.0, 200.0),  # paired by Hungarian fallback
    }
    res = match_boxes(reference, candidate, prefer_ids=True, canvas_size=(1280, 800))
    assert set(res.pairs.keys()) == {"card_a", "card_b", "orphan"}
    assert res.missing == ()
    assert res.extra == ()
    assert len(res.stretch_violations) == 1
    assert res.stretch_violations[0]["node_id"] == "card_a"
    assert res.width_ratio_error is not None and res.width_ratio_error > 0.5
    assert res.position_error is not None and res.position_error > 0.0


def test_mirror_score_renormalization_and_to_state():
    base_only = {
        "elements": 0.8,
        "color_sim": 0.6,
        "text_f1": 1.0,
        "ssim": 0.5,
        "lpips": None,
        "clip": None,
    }
    expected_base = 0.8 * 0.30 + 0.6 * 0.25 + 1.0 * 0.25 + 0.5 * 0.20
    assert compute_mirror_score(base_only) == pytest.approx(expected_base)

    with_deep = dict(base_only, lpips=0.9, clip=0.7)
    expected_deep = (expected_base + 0.9 * 0.10 + 0.7 * 0.10) / 1.20
    assert compute_mirror_score(with_deep) == pytest.approx(expected_deep)

    partial = {"elements": None, "color_sim": 0.8, "text_f1": None, "ssim": 0.4, "lpips": None, "clip": None}
    expected_partial = (0.8 * 0.25 + 0.4 * 0.20) / (0.25 + 0.20)
    assert compute_mirror_score(partial) == pytest.approx(expected_partial)

    comparator = VisualComparator()
    res = comparator.compare(
        picture(1),
        picture(1),
        reference_boxes={"card": (10, 10, 200, 100)},
        candidate_boxes={"card": (0, 10, 1200, 100)},
        prefer_ids=True,
        canvas_size=(1280, 800),
    )
    state = res.to_state()
    assert "mirror_score" in state
    assert "visual_composite" in state
    assert len(state["stretch_violations"]) == 1
