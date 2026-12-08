"""Unit tests for Stage 4 RICO containment calibration (ISSUE-016)."""

from pathlib import Path

from src.calibration.containment import calibrate_containment, format_markdown_table
from src.calibration.rico import iter_rico_trees, tree_edit_distance

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "rico"


def test_rico_loader_and_zero_self_ted():
    samples = list(iter_rico_trees(FIXTURE_DIR, limit=5))
    assert len(samples) == 1
    elements, gt_tree, norm_size = samples[0]
    assert len(elements) == 8
    assert norm_size == (720, 1280)
    assert tree_edit_distance(gt_tree, gt_tree) == 0.0


def test_containment_calibration_grid_returns_five_rows():
    report = calibrate_containment(FIXTURE_DIR, samples=5)
    assert len(report["table"]) == 5
    assert report["best_threshold"] in {0.70, 0.75, 0.80, 0.85, 0.90}
    md = format_markdown_table(report)
    assert "| Threshold | Mean TED |" in md
