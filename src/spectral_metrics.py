"""Spectral metrics: scalar measurements from (x, y) series."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, peak_prominences, peak_widths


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


def find_peaks_report(
    x: np.ndarray,
    y: np.ndarray,
    x_lo: float,
    x_hi: float,
    *,
    threshold_pct: float,
    find_minima: bool,
    max_peaks: int,
) -> list[tuple[float, float, float]]:
    """
    Detect local maxima (or minima if find_minima) in [x_lo, x_hi] and return peak metrics.

    Points are restricted to the inclusive x interval, then sorted by x (same spirit as
    ``auc_in_range``). Only finite x and y are used.

    **Threshold (1–95%):** Among all local maxima of the working signal (``y`` or ``-y``),
    SciPy peak **prominences** are computed. Let P_max be the largest prominence in-range.
    A peak is kept only if its prominence >= (threshold_pct / 100) * P_max. So 100% would
    keep only tie(s) for the most prominent peak; 5% keeps peaks at least 5% as prominent
    as the strongest.

    **FWHM:** ``scipy.signal.peak_widths`` at ``rel_height=0.5`` (full width at half
    **prominence**). On a flat baseline this matches full width at half maximum. Width is
    converted from fractional indices to x units via linear interpolation along the sorted
    x array. Non-finite width yields NaN for that peak's FWHM.

    Returns:
        Rows ``(x_position, height, fwhm)`` sorted by increasing x. ``height`` is the
        original ``y`` at the peak index (not the working signal). ``fwhm`` is in the same
        units as ``x`` (e.g. cm⁻¹).
    """
    if x_hi < x_lo:
        x_lo, x_hi = x_hi, x_lo

    if threshold_pct < 1.0 or threshold_pct > 95.0:
        raise MetricError("Threshold must be between 1 and 95 percent.")
    if max_peaks < 1:
        raise MetricError("Max peaks must be at least 1.")

    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size != ya.size:
        raise MetricError("x and y must have the same length.")

    mask = (xa >= x_lo) & (xa <= x_hi) & np.isfinite(xa) & np.isfinite(ya)
    if not np.any(mask):
        raise MetricError("No data points fall in the selected x range.")

    xp = xa[mask]
    yp = ya[mask]
    order = np.argsort(xp, kind="stable")
    xp = xp[order]
    yp = yp[order]
    n = int(xp.size)
    if n < 3:
        raise MetricError("Need at least three points in range for peak finding.")

    y_work = -yp if find_minima else yp

    peaks_all, _ = find_peaks(y_work, prominence=0.0)
    if peaks_all.size == 0:
        return []

    prom_all = peak_prominences(y_work, peaks_all)[0]
    max_prom = float(np.max(prom_all))
    if not np.isfinite(max_prom) or max_prom <= 0:
        return []

    min_prom = (float(threshold_pct) / 100.0) * max_prom
    sel = prom_all >= min_prom
    peaks = peaks_all[sel]
    prom = prom_all[sel]
    if peaks.size == 0:
        return []

    if peaks.size > int(max_peaks):
        top = np.argsort(-prom)[: int(max_peaks)]
        peaks = peaks[top]
        prom = prom[top]

    by_x = np.argsort(xp[peaks])
    peaks = peaks[by_x]

    _, _h, left_ips, right_ips = peak_widths(y_work, peaks, rel_height=0.5)
    idx = np.arange(n, dtype=np.float64)
    rows: list[tuple[float, float, float]] = []
    for i, pk in enumerate(peaks):
        x_peak = float(xp[pk])
        height = float(yp[pk])
        li, ri = float(left_ips[i]), float(right_ips[i])
        if not (np.isfinite(li) and np.isfinite(ri)):
            fwhm = float("nan")
        else:
            x_left = float(np.interp(li, idx, xp))
            x_right = float(np.interp(ri, idx, xp))
            fwhm = abs(x_right - x_left)
            if not np.isfinite(fwhm):
                fwhm = float("nan")
        rows.append((x_peak, height, fwhm))
    return rows
