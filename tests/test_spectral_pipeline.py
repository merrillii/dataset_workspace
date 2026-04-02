"""Unit tests for spectral alignment and operations (synthetic data, no zip)."""

from __future__ import annotations

import numpy as np
import pytest

from src.spectral_pipeline import (
    ResampleAlignError,
    SpectrumRef,
    SpectralPipelineError,
    op_average,
    op_average_one_or_many,
    op_stddev,
    op_baseline,
    op_abs,
    op_derivative,
    op_divide,
    op_normalize,
    op_smooth,
    op_crop,
    op_interpolate,
    op_subtract,
    op_subtract_reference_from_each,
    op_subtract_scaled,
    resample_align,
    spectrum_refs_same_operand,
)


def test_spectrum_refs_same_operand():
    a = SpectrumRef(legend_label="a", zip_inner_path="z/a.h5")
    b = SpectrumRef(legend_label="b", zip_inner_path="z/a.h5")
    assert spectrum_refs_same_operand(a, b)
    c = SpectrumRef(legend_label="", prior_step_index=2, prior_series_index=1)
    d = SpectrumRef(legend_label="x", prior_step_index=2, prior_series_index=1)
    assert spectrum_refs_same_operand(c, d)
    e = SpectrumRef(legend_label="", prior_step_index=2, prior_series_index=0)
    assert not spectrum_refs_same_operand(c, e)
    assert not spectrum_refs_same_operand(a, c)


def test_resample_align_two_series_overlap():
    x1 = np.array([1.0, 2.0, 3.0])
    y1 = np.array([0.0, 1.0, 4.0])
    x2 = np.array([2.0, 2.5, 3.0])
    y2 = np.array([10.0, 11.0, 12.0])
    xo, ys = resample_align([(x1, y1), (x2, y2)])
    assert xo.size >= 2
    assert len(ys) == 2
    assert ys[0].shape == xo.shape
    np.testing.assert_allclose(ys[0], np.interp(xo, x1, y1), rtol=0, atol=1e-9)


def test_resample_align_disjoint_raises():
    x1 = np.array([1.0, 2.0])
    y1 = np.array([1.0, 1.0])
    x2 = np.array([5.0, 6.0])
    y2 = np.array([2.0, 2.0])
    with pytest.raises(ResampleAlignError):
        resample_align([(x1, y1), (x2, y2)])


def test_op_subtract():
    x = np.linspace(0, 1, 50)
    y1 = np.sin(x)
    y2 = 0.5 * np.sin(x)
    xo, yd = op_subtract([(x, y1), (x, y2)])
    np.testing.assert_allclose(xo, x, rtol=0, atol=1e-9)
    np.testing.assert_allclose(yd, y1 - y2, rtol=0, atol=1e-9)


def test_op_subtract_scaled_matches_subtract_at_scale_one():
    x = np.linspace(0, 1, 50)
    y1 = np.sin(x)
    y2 = 0.5 * np.sin(x)
    xa, ys = op_subtract([(x, y1), (x, y2)])
    xb, yb = op_subtract_scaled([(x, y1), (x, y2)], scale=1.0)
    np.testing.assert_allclose(xa, xb, rtol=0, atol=1e-9)
    np.testing.assert_allclose(ys, yb, rtol=0, atol=1e-9)
    _, y2x = op_subtract_scaled([(x, y1), (x, y2)], scale=2.0)
    np.testing.assert_allclose(y2x, y1 - 2.0 * y2, rtol=0, atol=1e-9)


def test_op_crop_keeps_band():
    x = np.array([4000.0, 3500.0, 3000.0, 2500.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    xc, yc = op_crop(x, y, x_min=3000.0, x_max=4000.0)
    np.testing.assert_allclose(xc, np.array([4000.0, 3500.0, 3000.0]))
    np.testing.assert_allclose(yc, np.array([1.0, 2.0, 3.0]))


def test_op_crop_swapped_limits():
    x = np.linspace(0, 1, 11)
    y = x**2
    xc, yc = op_crop(x, y, x_min=0.8, x_max=0.2)
    assert xc.size >= 2
    assert float(xc.min()) >= 0.2 - 1e-9
    assert float(xc.max()) <= 0.8 + 1e-9


def test_op_crop_empty_interval_raises():
    x = np.linspace(0, 1, 20)
    y = np.sin(x)
    with pytest.raises(SpectralPipelineError):
        op_crop(x, y, x_min=2.0, x_max=3.0)


def test_op_interpolate_uniform_spacing():
    x = np.array([0.0, 0.7, 1.0, 2.0])
    y = x**2
    xi, yi = op_interpolate(x, y, dx=0.5)
    np.testing.assert_allclose(xi, np.array([0.0, 0.5, 1.0, 1.5, 2.0]))
    xs = np.sort(x)
    np.testing.assert_allclose(yi, np.interp(xi, xs, y[np.argsort(x)]), rtol=0, atol=1e-9)


def test_op_interpolate_non_monotonic_x():
    x = np.array([2.0, 0.0, 1.0])
    y = np.array([4.0, 0.0, 1.0])
    xi, yi = op_interpolate(x, y, dx=1.0)
    np.testing.assert_allclose(xi, np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(yi, xi**2, rtol=0, atol=1e-9)


def test_op_interpolate_duplicate_x_averages_y():
    x = np.array([1.0, 1.0, 3.0])
    y = np.array([0.0, 2.0, 9.0])
    xi, yi = op_interpolate(x, y, dx=1.0)
    np.testing.assert_allclose(xi, np.array([1.0, 2.0, 3.0]))
    # Merged knot at x=1 has y=1; line to (3,9) gives y(2)=5.
    np.testing.assert_allclose(yi, np.array([1.0, 5.0, 9.0]), rtol=0, atol=1e-9)


def test_op_interpolate_bad_dx_raises():
    x = np.array([0.0, 1.0, 2.0])
    y = x
    with pytest.raises(SpectralPipelineError):
        op_interpolate(x, y, dx=0.0)
    with pytest.raises(SpectralPipelineError):
        op_interpolate(x, y, dx=5.0)


def test_op_abs():
    x = np.linspace(0, 1, 20)
    y = np.array([-2.0, 1.0, -0.5] + [0.0] * 17)
    xo, ya = op_abs(x, y)
    np.testing.assert_allclose(xo, x, rtol=0, atol=1e-9)
    np.testing.assert_allclose(ya, np.abs(y), rtol=0, atol=1e-9)


def test_op_divide():
    x = np.linspace(0, 1, 50)
    y1 = np.sin(x) + 2.0
    y2 = 0.5 * np.sin(x) + 2.0
    xo, yq = op_divide([(x, y1), (x, y2)])
    np.testing.assert_allclose(xo, x, rtol=0, atol=1e-9)
    np.testing.assert_allclose(yq, y1 / y2, rtol=0, atol=1e-9)


def test_op_subtract_reference_from_each():
    x = np.linspace(0, 1, 40)
    y0 = np.zeros_like(x)
    y1 = np.ones_like(x)
    y2 = np.full_like(x, 2.0)
    xo, diffs = op_subtract_reference_from_each([(x, y0), (x, y1), (x, y2)], reference_index=1)
    np.testing.assert_allclose(diffs[0], -1.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(diffs[1], 0.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(diffs[2], 1.0, rtol=0, atol=1e-9)


def test_op_average():
    x = np.linspace(0, 1, 30)
    y1 = np.ones_like(x)
    y2 = np.full_like(x, 3.0)
    xo, ym = op_average([(x, y1), (x, y2)])
    np.testing.assert_allclose(ym, np.full_like(xo, 2.0), rtol=0, atol=1e-9)


def test_op_stddev():
    x = np.linspace(0, 1, 30)
    y1 = np.ones_like(x)
    y2 = np.full_like(x, 3.0)
    xo, ys = op_stddev([(x, y1), (x, y2)])
    np.testing.assert_allclose(ys, np.full_like(xo, 1.0), rtol=0, atol=1e-9)


def test_op_average_one_or_many_single():
    x = np.linspace(0, 1, 10)
    y = np.sin(x)
    xo, yo = op_average_one_or_many([(x, y)])
    np.testing.assert_allclose(xo, x, rtol=0, atol=1e-9)
    np.testing.assert_allclose(yo, y, rtol=0, atol=1e-9)


def test_op_average_one_or_many_two_matches_op_average():
    x = np.linspace(0, 1, 30)
    y1 = np.ones_like(x)
    y2 = np.full_like(x, 3.0)
    xa, ya = op_average_one_or_many([(x, y1), (x, y2)])
    xb, yb = op_average([(x, y1), (x, y2)])
    np.testing.assert_allclose(xa, xb, rtol=0, atol=1e-9)
    np.testing.assert_allclose(ya, yb, rtol=0, atol=1e-9)


def test_op_normalize_max():
    x = np.linspace(0, 1, 20)
    y = np.array([2.0, -4.0, 1.0] + [0.0] * 17)
    _, yn = op_normalize(x, y, mode="max")
    assert abs(np.max(np.abs(yn))) == pytest.approx(1.0)


def test_op_smooth_moving_average():
    x = np.linspace(0, 1, 21)
    y = np.arange(21, dtype=float)
    _, ys = op_smooth(x, y, method="moving_average", window_length=5, polyorder=1)
    assert ys.shape == y.shape


def test_op_smooth_savgol():
    x = np.linspace(0, 1, 31)
    y = np.sin(10 * x)
    _, ys = op_smooth(x, y, method="savgol", window_length=11, polyorder=3)
    assert ys.shape == y.shape


def test_op_smooth_savgol_permutes_x_same_as_sorted():
    """SG runs along index; unsorted x must be sorted first or the curve is mangled."""
    x_sorted = np.linspace(0, 1, 31)
    rng = np.random.default_rng(42)
    perm = rng.permutation(31)
    x_perm = x_sorted[perm]
    y = np.sin(10 * x_sorted) + rng.normal(0, 0.08, 31)
    y_perm = y[perm]
    xs, ys_perm = op_smooth(x_perm, y_perm, method="savgol", window_length=11, polyorder=3)
    _, ys_sorted = op_smooth(x_sorted, y, method="savgol", window_length=11, polyorder=3)
    np.testing.assert_allclose(xs, x_sorted, rtol=0, atol=1e-15)
    np.testing.assert_allclose(ys_perm, ys_sorted, rtol=1e-9, atol=1e-9)


def test_op_derivative_first_quadratic():
    x = np.linspace(-1, 1, 101)
    y = x**2
    _, d1 = op_derivative(x, y, derivative_order=1, window_length=11, polyorder=3)
    mid = slice(20, -20)
    np.testing.assert_allclose(d1[mid], 2.0 * x[mid], rtol=0.02, atol=0.02)


def test_op_derivative_second_quadratic():
    x = np.linspace(-1, 1, 101)
    y = x**2
    _, d2 = op_derivative(x, y, derivative_order=2, window_length=11, polyorder=3)
    mid = slice(25, -25)
    np.testing.assert_allclose(d2[mid], 2.0, rtol=0.05, atol=0.05)


def test_op_derivative_poly_order_raises():
    x = np.linspace(0, 1, 50)
    y = np.sin(x)
    with pytest.raises(SpectralPipelineError):
        op_derivative(x, y, derivative_order=2, window_length=11, polyorder=1)


def test_op_baseline_polynomial():
    x = np.linspace(0, 1, 50)
    baseline = 0.5 + 2.0 * x + 0.1 * x**2
    y = baseline + 0.01 * np.sin(50 * x)
    _, yc = op_baseline(x, y, method="polynomial", degree=2)
    assert np.std(yc) < np.std(y)


def test_op_baseline_polynomial_disjoint_regions():
    """Fit linear baseline using only left and right x windows; middle excluded."""
    x = np.linspace(0, 1, 201)
    y = 1.0 + 2.0 * x
    _, yc = op_baseline(
        x,
        y,
        method="polynomial",
        degree=1,
        x_fit_regions=[(0.0, 0.35), (0.65, 1.0)],
    )
    np.testing.assert_allclose(yc, 0.0, atol=1e-9)


def test_op_baseline_polynomial_regions_reverse_order_ok():
    x = np.array([0.0, 0.5, 1.0])
    y = np.array([0.0, 1.0, 2.0])
    _, yc = op_baseline(
        x,
        y,
        method="polynomial",
        degree=1,
        x_fit_regions=[(1.0, 0.0)],
    )
    np.testing.assert_allclose(yc, 0.0, atol=1e-9)
