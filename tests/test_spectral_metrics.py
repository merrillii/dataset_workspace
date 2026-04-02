"""Tests for spectral metric helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.spectral_metrics import MetricError, auc_in_range, find_peaks_report


def _gaussian(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _fwhm_gaussian_sigma(sigma: float) -> float:
    return 2.0 * sigma * np.sqrt(2.0 * np.log(2.0))


def test_auc_rectangle():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 2.0, 2.0, 0.0])
    # [1, 2]: width 1, height 2 → area 2
    assert auc_in_range(x, y, 1.0, 2.0) == pytest.approx(2.0)


def test_auc_swapped_bounds_same_as_ordered():
    x = np.linspace(0, 10, 101)
    y = np.ones_like(x)
    a = auc_in_range(x, y, 2.0, 8.0)
    b = auc_in_range(x, y, 8.0, 2.0)
    assert a == pytest.approx(b)
    assert a == pytest.approx(6.0)


def test_auc_no_points_raises():
    x = np.array([0.0, 1.0])
    y = np.array([1.0, 1.0])
    with pytest.raises(MetricError):
        auc_in_range(x, y, 5.0, 10.0)


def test_find_peaks_two_gaussians():
    x = np.linspace(0.0, 100.0, 2001)
    sigma = 2.0
    y = _gaussian(x, 30.0, sigma, 1.0) + _gaussian(x, 70.0, sigma, 0.5)
    rows = find_peaks_report(
        x,
        y,
        0.0,
        100.0,
        threshold_pct=1.0,
        find_minima=False,
        max_peaks=50,
    )
    assert len(rows) == 2
    assert rows[0][0] == pytest.approx(30.0, abs=0.15)
    assert rows[1][0] == pytest.approx(70.0, abs=0.15)
    expected_w = _fwhm_gaussian_sigma(sigma)
    assert rows[0][2] == pytest.approx(expected_w, rel=0.08)
    assert rows[1][2] == pytest.approx(expected_w, rel=0.08)


def test_find_peaks_threshold_filters_shoulder():
    x = np.linspace(0.0, 100.0, 2001)
    y = _gaussian(x, 30.0, 2.0, 1.0) + _gaussian(x, 70.0, 2.0, 0.04)
    all_peaks = find_peaks_report(
        x, y, 0.0, 100.0, threshold_pct=1.0, find_minima=False, max_peaks=50
    )
    assert len(all_peaks) == 2
    hi = find_peaks_report(
        x, y, 0.0, 100.0, threshold_pct=25.0, find_minima=False, max_peaks=50
    )
    assert len(hi) == 1
    assert hi[0][0] == pytest.approx(30.0, abs=0.2)


def test_find_peaks_minima_valley():
    x = np.linspace(0.0, 50.0, 501)
    dip = 0.9 * _gaussian(x, 25.0, 2.0, 1.0)
    y = np.ones_like(x) - dip
    rows = find_peaks_report(
        x, y, 0.0, 50.0, threshold_pct=1.0, find_minima=True, max_peaks=10
    )
    assert len(rows) >= 1
    assert rows[0][0] == pytest.approx(25.0, abs=0.2)
    assert rows[0][1] < 0.5


def test_find_peaks_max_peaks_cap():
    x = np.linspace(0.0, 120.0, 2401)
    y = (
        _gaussian(x, 20.0, 1.5, 1.0)
        + _gaussian(x, 50.0, 1.5, 0.85)
        + _gaussian(x, 80.0, 1.5, 0.5)
    )
    rows = find_peaks_report(
        x, y, 0.0, 120.0, threshold_pct=1.0, find_minima=False, max_peaks=2
    )
    assert len(rows) == 2
    xs = sorted(r[0] for r in rows)
    assert xs[0] == pytest.approx(20.0, abs=0.2)
    assert xs[1] == pytest.approx(50.0, abs=0.2)


def test_find_peaks_no_points_in_range_raises():
    x = np.linspace(0, 10, 50)
    y = np.sin(x)
    with pytest.raises(MetricError, match="No data points"):
        find_peaks_report(
            x, y, 20.0, 30.0, threshold_pct=5.0, find_minima=False, max_peaks=10
        )


def test_find_peaks_too_few_points_raises():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    with pytest.raises(MetricError, match="at least three points"):
        find_peaks_report(
            x, y, 0.0, 1.0, threshold_pct=5.0, find_minima=False, max_peaks=10
        )


def test_find_peaks_invalid_threshold_raises():
    x = np.linspace(0, 10, 100)
    y = np.exp(-((x - 5) / 1) ** 2)
    with pytest.raises(MetricError, match="Threshold"):
        find_peaks_report(
            x, y, 0.0, 10.0, threshold_pct=0.5, find_minima=False, max_peaks=10
        )


def test_find_peaks_swapped_bounds_same_as_ordered():
    x = np.linspace(0.0, 100.0, 1001)
    y = _gaussian(x, 40.0, 2.0, 1.0)
    a = find_peaks_report(
        x, y, 10.0, 90.0, threshold_pct=5.0, find_minima=False, max_peaks=10
    )
    b = find_peaks_report(
        x, y, 90.0, 10.0, threshold_pct=5.0, find_minima=False, max_peaks=10
    )
    assert len(a) == len(b) == 1
    assert a[0][0] == pytest.approx(b[0][0])
