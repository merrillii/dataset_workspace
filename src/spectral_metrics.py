"""Spectral metrics: scalar measurements from (x, y) series."""

from __future__ import annotations

import numpy as np


class MetricError(Exception):
    """Invalid inputs or empty range for a metric."""


def auc_in_range(
    x: np.ndarray,
    y: np.ndarray,
    x_lo: float,
    x_hi: float,
) -> float:
    """
    Area under the curve (trapezoidal) for points whose x lies in [x_lo, x_hi] inclusive.

    Points are sorted by x before integration. Overlapping x samples are integrated in order.
    """
    if x_hi < x_lo:
        x_lo, x_hi = x_hi, x_lo

    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size != ya.size:
        raise MetricError("x and y must have the same length.")
    if xa.size < 2:
        raise MetricError("Need at least two points to integrate.")

    mask = (xa >= x_lo) & (xa <= x_hi)
    if not np.any(mask):
        raise MetricError("No data points fall in the selected x range.")

    xp = xa[mask]
    yp = ya[mask]
    order = np.argsort(xp, kind="stable")
    xp = xp[order]
    yp = yp[order]
    _trapz = getattr(np, "trapezoid", np.trapz)
    return float(_trapz(yp, xp))
