"""In-memory spectral processing pipeline: steps, alignment, and core operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import zipfile

from .h5_large_reader import read_plot_xy_from_zip_member

OPERATION_ORIGINAL = "original"
OPERATION_SUBTRACT_TWO = "subtract_two"
OPERATION_SUBTRACT_SCALED = "subtract_scaled"
OPERATION_DIVIDE_TWO = "divide_two"
OPERATION_SUBTRACT_FROM_ALL = "subtract_from_all"
OPERATION_CROP = "crop"
OPERATION_SMOOTH = "smooth"
OPERATION_DERIVATIVE = "derivative"
OPERATION_ABS = "abs"
OPERATION_NORMALIZE = "normalize"
OPERATION_BASELINE = "baseline"
OPERATION_AVERAGE = "average"
OPERATION_STDDEV = "stddev"
OPERATION_AVERAGE_REPLICATES = "average_replicates"
OPERATION_CONVERT_ABS_AU = "convert_abs_au"
OPERATION_INTERPOLATE = "interpolate"


class SpectralPipelineError(Exception):
    """User-facing pipeline / alignment failure."""


class ResampleAlignError(SpectralPipelineError):
    """Raised when spectra cannot be aligned to a common x grid."""


@dataclass
class SpectrumRef:
    """Points to one spectrum: zip member or a prior step's cached output (exactly one set)."""

    legend_label: str = ""
    zip_inner_path: str | None = None
    prior_step_index: int | None = None
    # Index into prior step's cached_series (required when that step has multiple traces).
    prior_series_index: int | None = None


def spectrum_refs_same_operand(a: SpectrumRef, b: SpectrumRef) -> bool:
    """True if both refs resolve to the same zip member or the same prior-step output series."""
    if a.zip_inner_path is not None and b.zip_inner_path is not None:
        return a.zip_inner_path == b.zip_inner_path
    pa, pb = a.prior_step_index, b.prior_step_index
    sa, sb = a.prior_series_index, b.prior_series_index
    if pa is not None and pb is not None and sa is not None and sb is not None:
        return pa == pb and sa == sb
    return False


@dataclass
class PipelineStep:
    """One pipeline step: metadata, inputs, and optional cached plot series."""

    breadcrumb_label: str
    operation_id: str
    params: dict[str, Any] = field(default_factory=dict)
    input_refs: list[SpectrumRef] = field(default_factory=list)
    cached_series: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    cached_series_labels: list[str] = field(default_factory=list)
    # For processed steps: whether each cached trace is checked in the operand tree (plot + tools).
    operand_series_checked: list[bool] = field(default_factory=list)


@dataclass
class PipelineState:
    """Ordered steps; step 0 is always Original (live from archive selection)."""

    steps: list[PipelineStep] = field(default_factory=list)
    active_step_index: int = 0

    def __post_init__(self) -> None:
        if not self.steps:
            self.steps = [
                PipelineStep(breadcrumb_label="Original", operation_id=OPERATION_ORIGINAL)
            ]
            self.active_step_index = 0

    def reset_to_original(self) -> None:
        self.steps = [PipelineStep(breadcrumb_label="Original", operation_id=OPERATION_ORIGINAL)]
        self.active_step_index = 0

    def truncate_after(self, last_kept_index: int) -> None:
        """Keep steps 0..last_kept_index inclusive."""
        if last_kept_index < 0 or last_kept_index >= len(self.steps):
            raise IndexError("last_kept_index out of range")
        del self.steps[last_kept_index + 1 :]

    def append_step(self, step: PipelineStep) -> None:
        self.steps.append(step)

    @property
    def active_step(self) -> PipelineStep:
        return self.steps[self.active_step_index]

    def is_at_last_step(self) -> bool:
        return self.active_step_index == len(self.steps) - 1


def load_xy_for_ref(
    ref: SpectrumRef,
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
) -> tuple[np.ndarray, np.ndarray]:
    has_zip = ref.zip_inner_path is not None
    has_prior = ref.prior_step_index is not None
    if has_zip == has_prior:
        raise SpectralPipelineError("Spectrum reference must set exactly one of zip path or prior step.")
    if ref.zip_inner_path is not None:
        x, y = read_plot_xy_from_zip_member(zf, ref.zip_inner_path)
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    idx = ref.prior_step_index
    assert idx is not None
    if not (0 <= idx < len(steps)):
        raise SpectralPipelineError(f"Prior step index {idx} is out of range.")
    prior = steps[idx]
    if not prior.cached_series:
        raise SpectralPipelineError(f"Step {idx} has no cached output yet.")
    n = len(prior.cached_series)
    si = ref.prior_series_index
    if si is None:
        if n != 1:
            raise SpectralPipelineError(
                f"Step {idx} has {n} output traces; each operand must specify a series index."
            )
        si = 0
    elif si < 0 or si >= n:
        raise SpectralPipelineError(
            f"Series index {si} is out of range for step {idx} ({n} trace(s))."
        )
    x, y = prior.cached_series[si]
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def resample_align(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    range_eps: float = 1e-9,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Align multiple (x, y) series onto a common x grid.

    Uses the sorted union of all x samples, linearly interpolates each y onto that grid,
    then keeps points where all interpolated values are finite (overlap of all x-domains).
    """
    if len(pairs) < 1:
        raise ResampleAlignError("Need at least one (x, y) pair.")
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for x, y in pairs:
        xa = np.asarray(x, dtype=np.float64).ravel()
        ya = np.asarray(y, dtype=np.float64).ravel()
        if xa.size != ya.size:
            raise ResampleAlignError("x and y must have the same length.")
        if xa.size < 2:
            raise ResampleAlignError("Each series needs at least two points.")
        xs.append(xa)
        ys.append(ya)

    lo = max(float(x.min()) for x in xs)
    hi = min(float(x.max()) for x in xs)
    if lo > hi + range_eps:
        raise ResampleAlignError("Spectra have disjoint x ranges (no overlap).")

    x_union = np.unique(np.concatenate(xs))
    if x_union.size < 2:
        raise ResampleAlignError("Union x grid has fewer than two points.")

    aligned: list[np.ndarray] = []
    for x, y in zip(xs, ys):
        yi = np.interp(x_union, x, y, left=np.nan, right=np.nan)
        aligned.append(yi)

    stack = np.stack(aligned, axis=0)
    valid = np.all(np.isfinite(stack), axis=0)
    if not np.any(valid):
        raise ResampleAlignError("No overlapping x domain after alignment.")

    x_out = x_union[valid]
    y_out_list = [row[valid] for row in aligned]
    return x_out, y_out_list


def op_subtract(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    minuend_index: int = 0,
    subtrahend_index: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    if len(pairs) < 2:
        raise SpectralPipelineError("Subtract Two requires two spectra.")
    x, ys = resample_align(pairs)
    i, j = minuend_index, subtrahend_index
    if not (0 <= i < len(ys) and 0 <= j < len(ys)):
        raise SpectralPipelineError("Invalid minuend/subtrahend index.")
    y_diff = ys[i] - ys[j]
    return x, y_diff


def op_subtract_scaled(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    minuend_index: int = 0,
    subtrahend_index: int = 1,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Aligned grid: y_minuend − scale × y_subtrahend (second ΔA / reference subtraction)."""
    if len(pairs) < 2:
        raise SpectralPipelineError("Scaled subtract requires two spectra.")
    x, ys = resample_align(pairs)
    i, j = minuend_index, subtrahend_index
    if not (0 <= i < len(ys) and 0 <= j < len(ys)):
        raise SpectralPipelineError("Invalid minuend/subtrahend index.")
    s = float(scale)
    if not np.isfinite(s):
        raise SpectralPipelineError("Scale must be a finite number.")
    y_diff = ys[i] - s * ys[j]
    return x, y_diff


def op_divide(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    numerator_index: int = 0,
    denominator_index: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    if len(pairs) < 2:
        raise SpectralPipelineError("Divide Two requires two spectra.")
    x, ys = resample_align(pairs)
    i, j = numerator_index, denominator_index
    if not (0 <= i < len(ys) and 0 <= j < len(ys)):
        raise SpectralPipelineError("Invalid numerator/denominator index.")
    num, den = ys[i], ys[j]
    y_out = np.divide(
        num,
        den,
        out=np.full_like(num, np.nan, dtype=np.float64),
        where=np.abs(den) > 1e-15,
    )
    return x, y_out


def op_subtract_reference_from_each(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    reference_index: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Align all spectra, then for each i return y_i − y_reference on the common x grid.
    """
    n = len(pairs)
    if n < 2:
        raise SpectralPipelineError("Subtract from All requires at least two spectra.")
    if not (0 <= reference_index < n):
        raise SpectralPipelineError("Invalid reference spectrum index.")
    x, ys = resample_align(pairs)
    y_ref = ys[reference_index]
    diff_ys = [yi - y_ref for yi in ys]
    return x, diff_ys


def _xy_sorted_unique_x_mean_y(
    x: np.ndarray, y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sort by x and average y at duplicate x.

    Savitzky–Golay and moving-average filters operate along the sample index; they only
    approximate smoothing vs. wavelength when adjacent rows are adjacent in x. If x is
    out of order (or y is not permuted with x), the filter can severely distort the curve.
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    order = np.argsort(xa, kind="stable")
    xa, ya = xa[order], ya[order]
    if xa.size < 2 or np.all(np.diff(xa) != 0):
        return xa, ya
    ux, inv = np.unique(xa, return_inverse=True)
    count = np.bincount(inv)
    sumy = np.bincount(inv, weights=ya)
    return ux, sumy / count


def _moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if window < 1 or window % 2 == 0:
        raise SpectralPipelineError("Moving average window must be a positive odd integer.")
    if window > y.size:
        raise SpectralPipelineError("Window length cannot exceed series length.")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(y, kernel, mode="same")


def op_smooth(
    x: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "savgol",
    window_length: int = 11,
    polyorder: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.float64).ravel()
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 3:
        raise SpectralPipelineError("Smooth needs at least three points.")
    x, y = _xy_sorted_unique_x_mean_y(x, y)
    if x.size < 3:
        raise SpectralPipelineError(
            "Smooth needs at least three points after sorting and merging duplicate x."
        )
    if method == "moving_average":
        y_s = _moving_average(y, window_length)
        return x, y_s
    if method == "savgol":
        from scipy.signal import savgol_filter

        wl = int(window_length)
        po = int(polyorder)
        if wl % 2 == 0:
            wl += 1
        if wl < po + 2:
            raise SpectralPipelineError("Savitzky–Golay window must exceed polynomial order + 1.")
        if wl > y.size:
            raise SpectralPipelineError("SG window cannot exceed series length.")
        y_s = savgol_filter(y, window_length=wl, polyorder=po, mode="interp")
        return x, np.asarray(y_s, dtype=np.float64)
    raise SpectralPipelineError(f"Unknown smooth method {method!r}.")


def op_derivative(
    x: np.ndarray,
    y: np.ndarray,
    *,
    derivative_order: int = 1,
    window_length: int = 11,
    polyorder: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Savitzky–Golay smoothed derivative (first or second) with respect to x."""
    y = np.asarray(y, dtype=np.float64).ravel()
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 3:
        raise SpectralPipelineError("Derivative needs at least three points.")
    x, y = _xy_sorted_unique_x_mean_y(x, y)
    if x.size < 3:
        raise SpectralPipelineError(
            "Derivative needs at least three points after sorting and merging duplicate x."
        )
    order = int(derivative_order)
    if order not in (1, 2):
        raise SpectralPipelineError("Derivative order must be 1 or 2.")
    from scipy.signal import savgol_filter

    wl = int(window_length)
    if wl % 2 == 0:
        wl += 1
    po = int(polyorder)
    if po < order:
        raise SpectralPipelineError(
            "Savitzky–Golay polynomial order must be ≥ derivative order."
        )
    if wl < po + 2:
        raise SpectralPipelineError("Savitzky–Golay window must exceed polynomial order + 1.")
    if wl > y.size:
        raise SpectralPipelineError("SG window cannot exceed series length.")
    dx = float(np.mean(np.diff(x)))
    if not np.isfinite(dx) or dx == 0.0:
        raise SpectralPipelineError("Cannot estimate x spacing for derivative (delta).")
    y_d = savgol_filter(
        y,
        window_length=wl,
        polyorder=po,
        deriv=order,
        delta=dx,
        mode="interp",
    )
    return x, np.asarray(y_d, dtype=np.float64)


def op_abs(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 1:
        raise SpectralPipelineError("Absolute value needs a non-empty series.")
    return x, np.abs(y)


def op_normalize(
    x: np.ndarray,
    y: np.ndarray,
    *,
    mode: str = "max",
    x_min: float | None = None,
    x_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 1:
        raise SpectralPipelineError("Normalize needs a non-empty series.")

    mask = np.ones_like(x, dtype=bool)
    if x_min is not None:
        mask &= x >= x_min
    if x_max is not None:
        mask &= x <= x_max
    if not np.any(mask):
        raise SpectralPipelineError("x-range limits exclude all points.")

    y_work = y.copy()
    if mode == "max":
        m = float(np.max(np.abs(y_work[mask])))
        if m == 0.0 or not np.isfinite(m):
            raise SpectralPipelineError("Cannot normalize: max is zero or non-finite in range.")
        y_out = y_work / m
    elif mode == "area":
        xp = x[mask]
        yp = y_work[mask]
        area = float(np.trapz(yp, xp))
        if area == 0.0 or not np.isfinite(area):
            raise SpectralPipelineError("Cannot normalize: integrated area is zero or non-finite.")
        y_out = y_work / area
    elif mode == "l2":
        seg = y_work[mask]
        n = float(np.linalg.norm(seg))
        if n == 0.0 or not np.isfinite(n):
            raise SpectralPipelineError("Cannot normalize: L2 norm is zero or non-finite.")
        y_out = y_work / n
    else:
        raise SpectralPipelineError(f"Unknown normalize mode {mode!r}.")
    return x, y_out


def _baseline_als(y: np.ndarray, lam: float, p: float, n_iter: int = 10) -> np.ndarray:
    """Asymmetric least squares baseline (Eilers & Boelens); pure numpy."""
    L = y.size
    # Second difference matrix D' D
    d = np.diff(np.eye(L), n=2, axis=0)
    ddt = d.T @ d
    w = np.ones(L, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    z = y.copy()
    for _ in range(n_iter):
        w_mat = np.diag(w)
        z = np.linalg.solve(w_mat + lam * ddt, w * y)
        w = p * (y > z) + (1.0 - p) * (y <= z)
    return z


def _baseline_polynomial_fit_mask(
    x: np.ndarray,
    *,
    x_fit_min: float | None,
    x_fit_max: float | None,
    x_fit_regions: Sequence[tuple[float, float]] | None,
) -> np.ndarray:
    """Points to use for polynomial baseline: union of closed intervals."""
    if x_fit_regions is not None and len(x_fit_regions) > 0:
        mask = np.zeros_like(x, dtype=bool)
        for lo, hi in x_fit_regions:
            a = float(min(lo, hi))
            b = float(max(lo, hi))
            mask |= (x >= a) & (x <= b)
        return mask
    mask = np.ones_like(x, dtype=bool)
    if x_fit_min is not None:
        mask &= x >= x_fit_min
    if x_fit_max is not None:
        mask &= x <= x_fit_max
    return mask


def op_baseline(
    x: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "polynomial",
    degree: int = 2,
    x_fit_min: float | None = None,
    x_fit_max: float | None = None,
    x_fit_regions: Sequence[tuple[float, float]] | None = None,
    als_lambda: float = 1e4,
    als_p: float = 0.001,
    als_iterations: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        raise SpectralPipelineError("Baseline correction needs at least two points.")

    if method == "polynomial":
        mask = _baseline_polynomial_fit_mask(
            x,
            x_fit_min=x_fit_min,
            x_fit_max=x_fit_max,
            x_fit_regions=x_fit_regions,
        )
        if int(np.sum(mask)) < degree + 1:
            raise SpectralPipelineError("Not enough points in fit range for polynomial degree.")
        coef = np.polyfit(x[mask], y[mask], degree)
        baseline = np.polyval(coef, x)
        return x, y - baseline

    if method == "als":
        bl = _baseline_als(y, lam=float(als_lambda), p=float(als_p), n_iter=int(als_iterations))
        return x, y - bl

    raise SpectralPipelineError(f"Unknown baseline method {method!r}.")


def op_average(pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    if len(pairs) < 2:
        raise SpectralPipelineError("Average requires at least two spectra.")
    x, ys = resample_align(pairs)
    mean_y = np.mean(np.stack(ys, axis=0), axis=0)
    return x, mean_y


def op_stddev(pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Aligned grid: population standard deviation of y across spectra at each x (ddof=0)."""
    if len(pairs) < 2:
        raise SpectralPipelineError("StdDev requires at least two spectra.")
    x, ys = resample_align(pairs)
    std_y = np.std(np.stack(ys, axis=0), axis=0, ddof=0)
    return x, std_y


def op_average_one_or_many(pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Mean spectrum on a common x grid, or the lone spectrum if only one input."""
    if len(pairs) < 1:
        raise SpectralPipelineError("Need at least one spectrum.")
    if len(pairs) == 1:
        x, y = pairs[0]
        xa = np.asarray(x, dtype=np.float64).ravel()
        ya = np.asarray(y, dtype=np.float64).ravel()
        if xa.size != ya.size:
            raise SpectralPipelineError("x and y must have the same length.")
        if xa.size < 2:
            raise SpectralPipelineError("Each series needs at least two points.")
        return xa, ya
    return op_average(pairs)


def run_convert_abs_au_step(
    ww_ref: SpectrumRef,
    bw_ref: SpectrumRef | None,
    sample_groups: Sequence[tuple[str, Sequence[SpectrumRef]]],
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    *,
    model_path: str = "",
    use_protein_library: bool = True,
    water_csv_path: str,
    water_x_col: str,
    water_y_col: str,
    pathlength_um: float,
    dataset_fit_params: dict[str, dict[str, Any]],
    normalize_abs_au_to_concentration: bool = True,
    normalize_abs_au_to_1um_pathlength: bool = True,
) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """
    For each sample spectrum (SB), form sb_ww_corr = -sb + ww (notebook convention), align
    model library and water (and optional bw_ww_corr), grid-search cf/df, form the sample
    term ``library * pathlength * (cf/1000)`` on the fit grid, then apply RedShift §7-style
    scaling by default: ``/ (1e-3 * fitted_cf)`` and ``/ pathlength_um`` so spectra match
    “100 % concentration” at 1 µm pathlength for linear Beer–Lambert-style scaling.

    If *use_protein_library* is false, the library term is omitted from alignment and the
    forward model uses water (and buffer) only; §7 scaling is applied to the corrected
    differential spectrum.

    *dataset_fit_params* maps dataset folder name to keys: concentration, displacement,
    conc_range_percent, displ_range_percent, cf_iterations, df_iterations.
    """
    from .abs_au_convert import (
        AbsAuConvertError,
        abs_au_normalize_corrected_differential,
        absolute_absorbance_sample,
        align_for_abs_au_fit,
        grid_search_cf_df,
        load_model_rp_json,
        load_water_coeff_csv,
        normalize_abs_au_redshift_section7,
    )

    x_lib: np.ndarray | None
    y_lib: np.ndarray | None
    if use_protein_library:
        mp = (model_path or "").strip()
        if not mp:
            raise SpectralPipelineError("Convert to Abs AU: protein model is enabled but no model path was given.")
        x_lib, y_lib = load_model_rp_json(mp)
    else:
        x_lib, y_lib = None, None
    x_wat, y_wat = load_water_coeff_csv(water_csv_path, water_x_col, water_y_col)
    x_ww, y_ww = load_xy_for_ref(ww_ref, zf, steps)
    x_bw = y_bw = None
    if bw_ref is not None:
        x_bw, y_bw = load_xy_for_ref(bw_ref, zf, steps)

    out_labels: list[str] = []
    out_series: list[tuple[np.ndarray, np.ndarray]] = []
    fit_details: list[dict[str, Any]] = []

    for folder, refs in sample_groups:
        if not refs:
            continue
        row = dataset_fit_params.get(folder)
        if row is None:
            raise SpectralPipelineError(f"No fit parameters for dataset folder {folder!r}.")
        conc = float(row["concentration"])
        displ = float(row["displacement"])
        crp = float(row.get("conc_range_percent", 50.0))
        drp = float(row.get("displ_range_percent", 30.0))
        n_cf = int(row.get("cf_iterations", 120))
        n_df = int(row.get("df_iterations", 120))

        for ref in refs:
            x_sb, y_sb = load_xy_for_ref(ref, zf, steps)
            try:
                x_a, sb_corr, lib_y, wat_y, bw_corr = align_for_abs_au_fit(
                    x_sb,
                    y_sb,
                    x_ww,
                    y_ww,
                    x_wat,
                    y_wat,
                    x_lib,
                    y_lib,
                    x_bw,
                    y_bw,
                    use_protein_library=use_protein_library,
                )
            except AbsAuConvertError as e:
                raise SpectralPipelineError(str(e)) from e

            best_cf, best_df, best_ssd = grid_search_cf_df(
                sb_corr,
                lib_y,
                wat_y,
                pathlength_um=pathlength_um,
                nominal_concentration=conc,
                nominal_displacement=displ,
                conc_range_percent=crp,
                displ_range_percent=drp,
                cf_iterations=n_cf,
                df_iterations=n_df,
                bw_ww_corr=bw_corr,
            )
            if use_protein_library:
                y_abs = absolute_absorbance_sample(
                    lib_y, pathlength_um=pathlength_um, cf=best_cf
                )
                y_abs = normalize_abs_au_redshift_section7(
                    y_abs,
                    concentration_best=best_cf,
                    pathlength_um=pathlength_um,
                    normalize_to_concentration=normalize_abs_au_to_concentration,
                    normalize_to_1um_pathlength=normalize_abs_au_to_1um_pathlength,
                )
                suffix = " — Abs AU"
            else:
                y_abs = abs_au_normalize_corrected_differential(
                    sb_corr,
                    concentration_best=best_cf,
                    pathlength_um=pathlength_um,
                    normalize_to_concentration=normalize_abs_au_to_concentration,
                    normalize_to_1um_pathlength=normalize_abs_au_to_1um_pathlength,
                )
                suffix = " — Abs AU (no protein model)"
            out_labels.append(f"{folder} / {ref.legend_label}{suffix}")
            out_series.append((x_a, y_abs))
            fit_details.append(
                {
                    "dataset_folder": folder,
                    "sample_legend": ref.legend_label,
                    "fitted_cf": best_cf,
                    "fitted_df": best_df,
                    "ssd": best_ssd,
                    "normalize_to_concentration": normalize_abs_au_to_concentration,
                    "normalize_to_1um_pathlength": normalize_abs_au_to_1um_pathlength,
                    "use_protein_library": use_protein_library,
                }
            )

    if not out_series:
        raise SpectralPipelineError("Convert to Abs AU produced no output traces.")
    return out_labels, out_series, fit_details


def run_average_replicates_by_dataset_step(
    groups: Sequence[tuple[str, Sequence[SpectrumRef]]],
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]:
    """
    For each (dataset_folder_name, refs) group, load checked replicates and return one mean
    spectrum per group (aligned grid when multiple replicates). Labels are folder names only.
    """
    out_labels: list[str] = []
    out_series: list[tuple[np.ndarray, np.ndarray]] = []
    for dataset_folder, refs in groups:
        if not refs:
            continue
        pairs = [load_xy_for_ref(r, zf, steps) for r in refs]
        x, y = op_average_one_or_many(pairs)
        out_labels.append(dataset_folder)
        out_series.append((x, y))
    return out_labels, out_series


def run_subtract_step(
    refs: Sequence[SpectrumRef],
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    *,
    minuend_index: int = 0,
    subtrahend_index: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    pairs = [load_xy_for_ref(r, zf, steps) for r in refs]
    return op_subtract(pairs, minuend_index=minuend_index, subtrahend_index=subtrahend_index)


def run_subtract_scaled_step(
    refs: Sequence[SpectrumRef],
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    *,
    minuend_index: int = 0,
    subtrahend_index: int = 1,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    pairs = [load_xy_for_ref(r, zf, steps) for r in refs]
    return op_subtract_scaled(
        pairs,
        minuend_index=minuend_index,
        subtrahend_index=subtrahend_index,
        scale=scale,
    )


def op_interpolate(
    x: np.ndarray,
    y: np.ndarray,
    *,
    dx: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Linearly interpolate y onto a uniform x grid from min(x) to max(x) with fixed step dx.

    Input x need not be evenly spaced; duplicate x values are merged (y averaged) before
    interpolation. Output x is strictly increasing: x0, x0+dx, x0+2*dx, ... up to ≤ max(x).
    """
    dx = float(dx)
    if not np.isfinite(dx) or dx <= 0:
        raise SpectralPipelineError("x step (spacing) must be a positive finite number.")
    xa, ya = _xy_sorted_unique_x_mean_y(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
    )
    if xa.size < 2:
        raise SpectralPipelineError("Interpolate needs at least two distinct x values.")
    lo, hi = float(xa[0]), float(xa[-1])
    span = hi - lo
    if span <= 0:
        raise SpectralPipelineError("x range is degenerate.")
    n = int(np.floor(span / dx)) + 1
    if n < 2:
        n = 2
    x_new = lo + dx * np.arange(n, dtype=np.float64)
    x_new = x_new[x_new <= hi + 1e-12 * max(1.0, abs(hi))]
    if x_new.size < 2:
        raise SpectralPipelineError(
            "x step is larger than the data span; use a smaller spacing or crop the range."
        )
    y_new = np.interp(x_new, xa, ya)
    return x_new, y_new


def op_crop(
    x: np.ndarray,
    y: np.ndarray,
    *,
    x_min: float,
    x_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep points with x in [lo, hi] inclusive, where lo/hi are min/max of the two limits."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        raise SpectralPipelineError("Crop needs at least two (x, y) points.")
    lo = float(min(x_min, x_max))
    hi = float(max(x_min, x_max))
    mask = (x >= lo) & (x <= hi)
    if int(np.sum(mask)) < 2:
        raise SpectralPipelineError(
            "Crop range leaves fewer than two points; widen the interval or check x units."
        )
    return x[mask].copy(), y[mask].copy()


def run_crop_step(
    ref: SpectrumRef,
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    x, y = load_xy_for_ref(ref, zf, steps)
    return op_crop(
        x,
        y,
        x_min=float(params["x_min"]),
        x_max=float(params["x_max"]),
    )


def run_interpolate_step(
    ref: SpectrumRef,
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    x, y = load_xy_for_ref(ref, zf, steps)
    return op_interpolate(x, y, dx=float(params["dx"]))


def run_divide_step(
    refs: Sequence[SpectrumRef],
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    *,
    numerator_index: int = 0,
    denominator_index: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    pairs = [load_xy_for_ref(r, zf, steps) for r in refs]
    return op_divide(pairs, numerator_index=numerator_index, denominator_index=denominator_index)


def run_subtract_from_all_step(
    refs: Sequence[SpectrumRef],
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    *,
    reference_index: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    pairs = [load_xy_for_ref(r, zf, steps) for r in refs]
    return op_subtract_reference_from_each(pairs, reference_index)


def run_average_step(
    refs: Sequence[SpectrumRef],
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
) -> tuple[np.ndarray, np.ndarray]:
    pairs = [load_xy_for_ref(r, zf, steps) for r in refs]
    return op_average(pairs)


def run_stddev_step(
    refs: Sequence[SpectrumRef],
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
) -> tuple[np.ndarray, np.ndarray]:
    pairs = [load_xy_for_ref(r, zf, steps) for r in refs]
    return op_stddev(pairs)


def run_smooth_step(
    ref: SpectrumRef,
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    x, y = load_xy_for_ref(ref, zf, steps)
    return op_smooth(
        x,
        y,
        method=str(params.get("method", "savgol")),
        window_length=int(params.get("window_length", 11)),
        polyorder=int(params.get("polyorder", 3)),
    )


def run_abs_step(
    ref: SpectrumRef,
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
) -> tuple[np.ndarray, np.ndarray]:
    x, y = load_xy_for_ref(ref, zf, steps)
    return op_abs(x, y)


def run_derivative_step(
    ref: SpectrumRef,
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    x, y = load_xy_for_ref(ref, zf, steps)
    return op_derivative(
        x,
        y,
        derivative_order=int(params.get("derivative_order", 1)),
        window_length=int(params.get("window_length", 11)),
        polyorder=int(params.get("polyorder", 3)),
    )


def run_normalize_step(
    ref: SpectrumRef,
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    x, y = load_xy_for_ref(ref, zf, steps)
    xm = params.get("x_min")
    xM = params.get("x_max")
    return op_normalize(
        x,
        y,
        mode=str(params.get("mode", "max")),
        x_min=float(xm) if xm is not None else None,
        x_max=float(xM) if xM is not None else None,
    )


def _parse_baseline_fit_regions(params: dict[str, Any]) -> list[tuple[float, float]] | None:
    raw = params.get("x_fit_regions")
    if raw is None:
        return None
    out: list[tuple[float, float]] = []
    for pair in raw:
        if pair is None:
            continue
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            out.append((float(pair[0]), float(pair[1])))
    return out


def run_baseline_step(
    ref: SpectrumRef,
    zf: zipfile.ZipFile,
    steps: Sequence[PipelineStep],
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    x, y = load_xy_for_ref(ref, zf, steps)
    method = str(params.get("method", "polynomial"))
    xm = params.get("x_fit_min")
    xM = params.get("x_fit_max")
    regions = _parse_baseline_fit_regions(params)
    if regions is not None and len(regions) == 0:
        regions = None
    return op_baseline(
        x,
        y,
        method=method,
        degree=int(params.get("degree", 2)),
        x_fit_min=float(xm) if xm is not None else None,
        x_fit_max=float(xM) if xM is not None else None,
        x_fit_regions=regions,
        als_lambda=float(params.get("als_lambda", 1e4)),
        als_p=float(params.get("als_p", 0.001)),
        als_iterations=int(params.get("als_iterations", 10)),
    )
