"""Unit tests for Stage 5 RICO gap calibration (ISSUE-019)."""

from pathlib import Path

import numpy as np

from src.calibration.gaps import calibrate_gaps, jenks_breaks_from_histogram

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "rico"


def test_jenks_recovers_four_known_clusters():
    hist = np.zeros(201, dtype=int)
    hist[1:3] = 50    # cluster 1 around 1-2
    hist[8:11] = 50   # cluster 2 around 8-10
    hist[22:26] = 50  # cluster 3 around 22-25
    hist[55:60] = 50  # cluster 4 around 55-59

    b1, b2, b3 = jenks_breaks_from_histogram(hist, k=4)
    assert 3 <= b1 <= 8
    assert 11 <= b2 <= 22
    assert 26 <= b3 <= 55


def test_gap_calibration_runs_on_rico_fixture():
    report = calibrate_gaps(FIXTURE_DIR, samples=5)
    assert report["samples"] == 1
    assert report["container_count"] >= 1
    t = report["thresholds_px"]
    assert len(t) == 3 and t[0] <= t[1] <= t[2]
