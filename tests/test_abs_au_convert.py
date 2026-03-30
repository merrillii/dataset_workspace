"""Tests for Abs AU conversion core (NumPy, no Qt)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.abs_au_convert import (
    absolute_absorbance_sample,
    create_test_spectrum,
    grid_search_cf_df,
    load_model_rp_json,
    load_water_coeff_csv,
    normalize_abs_au_redshift_section7,
    ssd,
)
from src.spectral_pipeline import resample_align


def test_ssd():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 0.0, 3.0])
    assert ssd(a, b) == pytest.approx(4.0)


def test_create_test_spectrum_no_buffer():
    n = 5
    lib = np.ones(n)
    wat = 0.1 * np.ones(n)
    cf, df = 1000.0, 0.5
    out = create_test_spectrum(lib, wat, pathlength_um=10.0, cf=cf, df=df, bw_ww_corr=None)
    cf_eff = cf / 1000.0
    expect_sample = lib * 10.0 * cf_eff
    expect_buf = wat * 10.0 * cf_eff * df
    np.testing.assert_allclose(out, expect_sample - expect_buf)


def test_create_test_spectrum_with_buffer_branch():
    n = 4
    lib = np.linspace(0.1, 0.4, n)
    wat = 0.05 * np.ones(n)
    bww = np.linspace(0.01, 0.02, n)
    cf, df = 2.0, 0.8
    pl = 24.2
    out = create_test_spectrum(lib, wat, pathlength_um=pl, cf=cf, df=df, bw_ww_corr=bww)
    cf_eff = cf / 1000.0
    sample = lib * pl * cf_eff
    buf = cf * df * (bww + wat * pl)
    np.testing.assert_allclose(out, sample - buf)


def test_absolute_absorbance_sample():
    lib = np.array([2.0, 3.0])
    y = absolute_absorbance_sample(lib, pathlength_um=10.0, cf=500.0)
    np.testing.assert_allclose(y, lib * 10.0 * 0.5)


def test_normalize_abs_au_section7_matches_across_concentrations():
    """§7 scaling removes linear concentration and pathlength from library-shaped absorbance."""
    lib = np.array([0.1, 0.2, 0.15])
    pl = 23.0
    for cf in (1.0, 2.0, 0.5):
        raw = absolute_absorbance_sample(lib, pathlength_um=pl, cf=cf)
        norm = normalize_abs_au_redshift_section7(
            raw,
            concentration_best=cf,
            pathlength_um=pl,
        )
        np.testing.assert_allclose(norm, lib, rtol=0, atol=1e-12)


def test_grid_search_finds_minimum_on_toy_grid():
    x = np.linspace(0.0, 1.0, 50)
    target_cf, target_df = 1.5, 0.6
    lib = 0.3 * np.ones_like(x)
    wat = 0.1 * np.ones_like(x)
    truth = create_test_spectrum(
        lib, wat, pathlength_um=20.0, cf=target_cf, df=target_df, bw_ww_corr=None
    )
    best_cf, best_df, err = grid_search_cf_df(
        truth,
        lib,
        wat,
        pathlength_um=20.0,
        nominal_concentration=target_cf,
        nominal_displacement=target_df,
        conc_range_percent=5.0,
        displ_range_percent=5.0,
        cf_iterations=40,
        df_iterations=40,
        bw_ww_corr=None,
    )
    assert err < 1e-20
    assert abs(best_cf - target_cf) < 0.01
    assert abs(best_df - target_df) < 0.01


def test_load_model_rp_json_minimal(tmp_path: Path):
    p = tmp_path / "m.rp.json"
    p.write_text(
        '"Wavenumber": 1600.0,\n'
        '"AbsCoeff": 0.05\n'
        '"Wavenumber": 1601.0,\n'
        '"AbsCoeff": 0.06\n',
        encoding="utf-8",
    )
    x, y = load_model_rp_json(p)
    np.testing.assert_allclose(x, [1600.0, 1601.0])
    np.testing.assert_allclose(y, [0.05, 0.06])


def test_load_water_coeff_csv(tmp_path: Path):
    p = tmp_path / "w.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Wavenumber", "abs coeff [1/um]"])
        w.writeheader()
        w.writerow({"Wavenumber": "1700", "abs coeff [1/um]": "0.02"})
        w.writerow({"Wavenumber": "1600", "abs coeff [1/um]": "0.03"})
    x, y = load_water_coeff_csv(p, "Wavenumber", "abs coeff [1/um]")
    np.testing.assert_allclose(x, [1600.0, 1700.0])
    np.testing.assert_allclose(y, [0.03, 0.02])


def test_load_water_coeff_csv_redshift_lambda_um_and_abs_per_m(tmp_path: Path):
    """RedShift-style table: wavelength µm + α [1/m] → wavenumber cm⁻¹ + α [1/µm]."""
    p = tmp_path / "water_redshift.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["lambda [um]", "abs coeff [1/m]"])
        w.writeheader()
        w.writerow({"lambda [um]": "10", "abs coeff [1/m]": "2000000"})  # σ=1000, α=2 /µm
        w.writerow({"lambda [um]": "5", "abs coeff [1/m]": "1000000"})  # σ=2000, α=1 /µm
    x, y = load_water_coeff_csv(p, "lambda [um]", "abs coeff [1/m]")
    np.testing.assert_allclose(x, [1000.0, 2000.0])
    np.testing.assert_allclose(y, [2.0, 1.0])


def test_load_water_coeff_csv_bom_and_case_insensitive_header(tmp_path: Path):
    p = tmp_path / "w_bom.csv"
    raw = (
        "\ufefflambda [um],abs coeff [1/m]\n"
        "8,8000000\n"
        "10,2000000\n"
    )
    p.write_text(raw, encoding="utf-8")
    x, y = load_water_coeff_csv(p, "lambda [um]", "ABS COEFF [1/M]")
    np.testing.assert_allclose(x, [1000.0, 1250.0])
    np.testing.assert_allclose(y, [2.0, 8.0])


def test_resample_align_matches_create_test_spectrum_length():
    x = np.array([1600.0, 1601.0, 1602.0])
    y1 = np.ones(3)
    y2 = np.ones(3)
    xo, ys = resample_align([(x, y1), (x, y2)])
    out = create_test_spectrum(ys[0], ys[1], pathlength_um=23.0, cf=1000.0, df=1.0)
    assert out.shape == xo.shape
