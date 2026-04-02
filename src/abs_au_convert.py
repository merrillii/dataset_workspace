"""Convert differential AU to absolute-style absorbance (notebook AuroraProcessAbsAU parity).

Sign convention for SB−WW corrected target matches the notebook:
``sb_ww_corr = -sb_diff + ww_diff`` where *sb_diff* and *ww_diff* are the same quantities
as ``CaDiffAUQuadCorrected`` vs ``WavelengthRead`` from slim HDF5 (analogous to the
notebook CSV column ``CA DNC Quad Corr Diff AU (mean)``).

After fitting cf/df, the pipeline forms the same *forward-model* sample term
``library × pathlength × (cf/1000)`` on the aligned grid (or zero library when no
protein model is used—fit is water/buffer only), then applies RedShift
*DataAnalysisProcessing* §7 normalizations when enabled: divide by ``(1e-3 × C_best)``
(normalize to concentration / “100 %”) and divide by instrument pathlength in µm
(normalize to 1 µm), matching the document order (concentration first, then pathlength).
With no protein model, the fitted curve is still ``sb_ww_corr`` vs. the water-only forward
model; §7 scaling is applied to that corrected differential spectrum so units stay comparable.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .spectral_pipeline import ResampleAlignError, SpectralPipelineError, resample_align

DEFAULT_PATHLENGTH_UM = 23.0


class AbsAuConvertError(SpectralPipelineError):
    """Invalid model file, water table, or alignment for Abs AU conversion."""


def ssd(a: np.ndarray, b: np.ndarray) -> float:
    """Sum of squared differences ``dot(a-b, a-b)``."""
    d = np.asarray(a, dtype=np.float64).ravel() - np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(d, d))


def load_model_rp_json(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse .rp.json-style text: alternating lines with ``"Wavenumber"`` and ``"AbsCoeff"``
    pairs (notebook ``load_json``), not standard JSON.
    """
    p = Path(path)
    if not p.is_file():
        raise AbsAuConvertError(f"Model spectrum file not found: {p}")
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    wns: list[float] = []
    coeffs: list[float] = []
    i = 0
    while i < len(lines):
        wave_text = lines[i]
        if '"Wavenumber"' not in wave_text:
            i += 1
            continue
        m_wn = re.search(r'"Wavenumber"\s*:\s*([^,}]+)', wave_text)
        if not m_wn:
            i += 1
            continue
        try:
            wn = float(m_wn.group(1).strip())
        except ValueError:
            i += 1
            continue
        if i + 1 >= len(lines):
            break
        val_line = lines[i + 1]
        m_ac = re.search(r'"AbsCoeff"\s*:\s*([^\s,}]+)', val_line)
        if not m_ac:
            i += 1
            continue
        try:
            ac = float(m_ac.group(1).strip())
        except ValueError:
            i += 1
            continue
        wns.append(wn)
        coeffs.append(ac)
        i += 2

    if len(wns) < 2:
        raise AbsAuConvertError(
            f"No valid Wavenumber/AbsCoeff pairs parsed from {p} (need at least two points)."
        )
    x = np.asarray(wns, dtype=np.float64)
    y = np.asarray(coeffs, dtype=np.float64)
    order = np.argsort(x)
    return x[order], y[order]


def _water_csv_resolve_column(requested: str, fieldnames: Sequence[str]) -> str:
    """Map user-entered column name to actual DictReader key (strip, BOM, case-insensitive)."""
    req = requested.strip()
    if not req:
        raise AbsAuConvertError("Water CSV column name is empty.")
    for fn in fieldnames:
        if fn is None:
            continue
        cleaned = fn.strip().lstrip("\ufeff")
        if cleaned == req or cleaned.lower() == req.lower():
            return fn
    # Also allow matching against cleaned header tokens
    for fn in fieldnames:
        if fn is None:
            continue
        cleaned = fn.strip().lstrip("\ufeff")
        if cleaned.replace(" ", "") == req.replace(" ", ""):
            return fn
    shown = [f.strip().lstrip("\ufeff") for f in fieldnames if f]
    raise AbsAuConvertError(
        f"CSV column {requested!r} not in header {shown!r}."
    )


def _infer_water_x_axis_mode(x_col: str) -> str:
    """Return 'wavelength_um' or 'wavenumber_cm-1' for absorption table x column."""
    s = x_col.lower()
    if "lambda" in s or "wavelength" in s:
        if "um" in s or "μm" in x_col or "micron" in s:
            return "wavelength_um"
        if "nm" in s:
            return "wavelength_nm"
    return "wavenumber_cm-1"


def _infer_water_abs_coeff_unit(y_col: str) -> str:
    """Return 'per_m' or 'per_um' for linear absorption coefficient column."""
    s = y_col.lower().replace(" ", "")
    if "[1/m]" in s or "/m]" in s or s.endswith("1/m"):
        return "per_m"
    return "per_um"


def load_water_coeff_csv(
    path: str | Path,
    x_col: str,
    y_col: str,
    *,
    water_x_axis: str = "auto",
    abs_coeff_unit: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load water absorption CSV; sort by x ascending (wavenumber cm⁻¹ after any conversion).

    *water_x_axis*: ``auto`` (infer from *x_col* name), ``wavenumber_cm-1`` (use as-is),
    ``wavelength_um`` (σ in cm⁻¹ = 10⁴/λ_µm), ``wavelength_nm`` (σ in cm⁻¹ = 10⁷/λ_nm).

    *abs_coeff_unit*: ``auto`` (infer from *y_col*), ``per_um`` (use with pathlength µm as now),
    ``per_m`` (convert to per µm: divide by 10⁶).
    """
    p = Path(path)
    if not p.is_file():
        raise AbsAuConvertError(f"Water coefficient CSV not found: {p}")
    xs: list[float] = []
    ys: list[float] = []
    with p.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise AbsAuConvertError(f"CSV has no header row: {p}")
        xf = _water_csv_resolve_column(x_col, reader.fieldnames)
        yf = _water_csv_resolve_column(y_col, reader.fieldnames)
        for row in reader:
            if row.get(xf) is None or row.get(yf) is None:
                continue
            sx, sy = row[xf].strip(), row[yf].strip()
            if not sx or not sy:
                continue
            try:
                xs.append(float(sx))
                ys.append(float(sy))
            except ValueError:
                continue
    if len(xs) < 2:
        raise AbsAuConvertError(f"Need at least two numeric rows in {p}.")
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)

    x_mode = water_x_axis.strip().lower() if water_x_axis else "auto"
    if x_mode == "auto":
        x_mode = _infer_water_x_axis_mode(x_col)
    if x_mode == "wavelength_um":
        if np.any(x <= 0):
            raise AbsAuConvertError("Water CSV wavelength (µm) must be positive for conversion to wavenumber.")
        # σ in cm⁻¹ from λ in µm: σ = 1/λ_cm = 10⁴/λ_µm (same as 10⁷/λ_nm, not 10⁷/λ_µm).
        x = 10000.0 / x
    elif x_mode == "wavelength_nm":
        if np.any(x <= 0):
            raise AbsAuConvertError("Water CSV wavelength (nm) must be positive for conversion to wavenumber.")
        x = 1.0e7 / x
    elif x_mode in ("wavenumber_cm-1", "wavenumber", "wavenumber_cm^-1"):
        pass
    else:
        raise AbsAuConvertError(f"Unknown water_x_axis {water_x_axis!r} (resolved: {x_mode!r}).")

    y_unit = abs_coeff_unit.strip().lower() if abs_coeff_unit else "auto"
    if y_unit == "auto":
        y_unit = _infer_water_abs_coeff_unit(y_col)
    if y_unit == "per_m":
        y = y / 1e6
    elif y_unit in ("per_um", "per_μm"):
        pass
    else:
        raise AbsAuConvertError(f"Unknown abs_coeff_unit {abs_coeff_unit!r} (resolved: {y_unit!r}).")

    order = np.argsort(x)
    return x[order], y[order]


def create_test_spectrum(
    library_abs_coeff: np.ndarray,
    water_abs_per_um: np.ndarray,
    *,
    pathlength_um: float,
    cf: float,
    df: float,
    bw_ww_corr: np.ndarray | None = None,
) -> np.ndarray:
    """
    Forward model on a common x grid (all arrays same length).

    *cf* and *df* are notebook units; internally ``cf_effective = cf / 1000`` as in the notebook.

    If *bw_ww_corr* is provided (buffer-water corrected curve, same sign convention as sb_ww_corr),
    ``test_buffer = cf * df * (bw_ww_corr + water_abs_per_um * pathlength_um)`` with *cf* not
    divided by 1000 (notebook branch when ``bw_file != ''``).

    Otherwise ``test_buffer = water_abs_per_um * pathlength_um * (cf/1000) * df``.
    """
    lib = np.asarray(library_abs_coeff, dtype=np.float64).ravel()
    wat = np.asarray(water_abs_per_um, dtype=np.float64).ravel()
    if lib.size != wat.size:
        raise AbsAuConvertError("library_abs_coeff and water_abs_per_um must have the same length.")
    cf_eff = float(cf) / 1000.0
    df_f = float(df)
    pl = float(pathlength_um)
    if not np.isfinite(cf_eff) or not np.isfinite(df_f) or not np.isfinite(pl):
        raise AbsAuConvertError("cf, df, and pathlength_um must be finite.")
    test_sample = lib * pl * cf_eff
    if bw_ww_corr is not None:
        bww = np.asarray(bw_ww_corr, dtype=np.float64).ravel()
        if bww.size != lib.size:
            raise AbsAuConvertError("bw_ww_corr must match library length on the aligned grid.")
        test_buffer = float(cf) * df_f * (bww + wat * pl)
    else:
        test_buffer = wat * pl * cf_eff * df_f
    return test_sample - test_buffer


def absolute_absorbance_sample(
    library_abs_coeff: np.ndarray,
    *,
    pathlength_um: float,
    cf: float,
) -> np.ndarray:
    """Sample-only absolute absorbance: ``AbsCoeff * pathlength_um * (cf/1000)`` (notebook test_sample)."""
    lib = np.asarray(library_abs_coeff, dtype=np.float64).ravel()
    cf_eff = float(cf) / 1000.0
    pl = float(pathlength_um)
    return lib * pl * cf_eff


def abs_au_normalize_corrected_differential(
    sb_ww_corr: np.ndarray,
    *,
    concentration_best: float,
    pathlength_um: float,
    normalize_to_concentration: bool = True,
    normalize_to_1um_pathlength: bool = True,
) -> np.ndarray:
    """
    Apply §7 scaling to the WW-corrected differential spectrum when no protein library
    is used (no ``library × pathlength × (cf/1000)`` sample term to normalize).
    """
    return normalize_abs_au_redshift_section7(
        np.asarray(sb_ww_corr, dtype=np.float64),
        concentration_best=concentration_best,
        pathlength_um=pathlength_um,
        normalize_to_concentration=normalize_to_concentration,
        normalize_to_1um_pathlength=normalize_to_1um_pathlength,
    )


def normalize_abs_au_redshift_section7(
    absolute_au_y: np.ndarray,
    *,
    concentration_best: float,
    pathlength_um: float,
    normalize_to_concentration: bool = True,
    normalize_to_1um_pathlength: bool = True,
) -> np.ndarray:
    """
    RedShift *DataAnalysisProcessing* §7 final scaling (after AbsoluteAu is formed).

    When *normalize_to_concentration* is true: ``Y /= (1e-3 * Concentrationsn-best)``.
    When *normalize_to_1um_pathlength* is true: ``Y /= Pathlength`` (µm).

    If both are true, concentration normalization is applied first, then pathlength, per the doc.
    """
    y = np.asarray(absolute_au_y, dtype=np.float64).copy()
    if normalize_to_concentration:
        c = float(concentration_best)
        if not np.isfinite(c) or c <= 0:
            raise AbsAuConvertError(
                "Normalize to concentration requires a finite, positive fitted concentration "
                "(Concentrationsn-best)."
            )
        y = y / (1e-3 * c)
    if normalize_to_1um_pathlength:
        pl = float(pathlength_um)
        if not np.isfinite(pl) or pl <= 0:
            raise AbsAuConvertError(
                "Normalize to 1 µm pathlength requires a finite, positive pathlength_um."
            )
        y = y / pl
    return y


def grid_search_cf_df(
    target_y: np.ndarray,
    library_abs_coeff: np.ndarray,
    water_abs_per_um: np.ndarray,
    *,
    pathlength_um: float = DEFAULT_PATHLENGTH_UM,
    nominal_concentration: float = 1.0,
    nominal_displacement: float = 1.0,
    conc_range_percent: float = 50.0,
    displ_range_percent: float = 30.0,
    cf_iterations: int = 120,
    df_iterations: int = 120,
    bw_ww_corr: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """
    Nested grid search minimizing SSD between *target_y* and ``create_testSpectrum`` output.

    Returns ``(best_cf, best_df, best_ssd)`` with *cf*, *df* in the same units as the notebook
    search (cf before internal /1000).
    """
    t = np.asarray(target_y, dtype=np.float64).ravel()
    if t.size < 2:
        raise AbsAuConvertError("target_y needs at least two points.")
    min_cf = float(nominal_concentration) - (
        float(nominal_concentration) * float(conc_range_percent) / 100.0
    )
    max_cf = float(nominal_concentration) + (
        float(nominal_concentration) * float(conc_range_percent) / 100.0
    )
    min_df = float(nominal_displacement) - (
        float(nominal_displacement) * float(displ_range_percent) / 100.0
    )
    max_df = float(nominal_displacement) + (
        float(nominal_displacement) * float(displ_range_percent) / 100.0
    )
    n_cf = max(1, int(cf_iterations))
    n_df = max(1, int(df_iterations))
    step_cf = (max_cf - min_cf) / n_cf if n_cf > 0 else 0.0
    step_df = (max_df - min_df) / n_df if n_df > 0 else 0.0

    best_cf = min_cf
    best_df = min_df
    best_err = float("inf")

    for i in range(n_cf):
        cf = min_cf + i * step_cf
        for j in range(n_df):
            df = min_df + j * step_df
            test = create_test_spectrum(
                library_abs_coeff,
                water_abs_per_um,
                pathlength_um=pathlength_um,
                cf=cf,
                df=df,
                bw_ww_corr=bw_ww_corr,
            )
            err = ssd(test, t)
            if err < best_err:
                best_err = err
                best_cf = cf
                best_df = df

    return best_cf, best_df, best_err


def align_for_abs_au_fit(
    x_sb: np.ndarray,
    y_sb: np.ndarray,
    x_ww: np.ndarray,
    y_ww: np.ndarray,
    x_wat: np.ndarray,
    y_wat: np.ndarray,
    x_lib: np.ndarray | None = None,
    y_lib: np.ndarray | None = None,
    x_bw: np.ndarray | None = None,
    y_bw: np.ndarray | None = None,
    *,
    use_protein_library: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """
    Build sb_ww_corr and align library + water (+ optional bw_ww_corr) to a common grid.

    When *use_protein_library* is false, the protein library is omitted from resampling;
    *lib_y* is returned as zeros matching *water_y* so ``create_test_spectrum`` uses
    only the water (and optional buffer) branch of the forward model.

    Returns
    -------
    x_out, sb_ww_corr, library_y, water_y, bw_ww_corr_or_none
    """
    if use_protein_library:
        if x_lib is None or y_lib is None:
            raise AbsAuConvertError("Protein library x/y are required when use_protein_library is true.")
    x0, ys0 = resample_align([(x_sb, y_sb), (x_ww, y_ww)])
    sb_ww = -ys0[0] + ys0[1]

    bw_ww: np.ndarray | None = None
    if x_bw is not None and y_bw is not None:
        x1, ys1 = resample_align([(x0, sb_ww), (x_bw, y_bw), (x_ww, y_ww)])
        sb_ww = ys1[0]
        bw_aligned = ys1[1]
        ww_aligned = ys1[2]
        bw_ww = -bw_aligned + ww_aligned
        x_grid = x1
    else:
        x_grid = x0

    if use_protein_library:
        pairs = [
            (x_grid, sb_ww),
            (x_lib, y_lib),
            (x_wat, y_wat),
        ]
        if bw_ww is not None:
            pairs.append((x_grid, bw_ww))
    else:
        pairs = [(x_grid, sb_ww), (x_wat, y_wat)]
        if bw_ww is not None:
            pairs.append((x_grid, bw_ww))

    try:
        xa, ylist = resample_align(pairs)
    except ResampleAlignError as e:
        raise AbsAuConvertError(str(e)) from e

    sb_ww_corr = ylist[0]
    if use_protein_library:
        lib_y = ylist[1]
        wat_y = ylist[2]
        bw_out: np.ndarray | None = ylist[3] if len(ylist) > 3 else None
    else:
        wat_y = ylist[1]
        lib_y = np.zeros_like(wat_y, dtype=np.float64)
        bw_out = ylist[2] if len(ylist) > 2 else None
    return xa, sb_ww_corr, lib_y, wat_y, bw_out
