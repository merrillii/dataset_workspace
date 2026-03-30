"""Tests for spectral metric helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.spectral_metrics import MetricError, auc_in_range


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
