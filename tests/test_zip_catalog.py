"""Tests for aggregate zip catalog and cproperties loading."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from src.zip_catalog import (
    build_aggregate_catalog,
    inlet1_name_from_cproperties,
)


def test_inlet1_name_from_cproperties():
    assert inlet1_name_from_cproperties(None) == ""
    assert inlet1_name_from_cproperties({}) == ""
    assert inlet1_name_from_cproperties({"Inlet1Name": "Empty"}) == "Empty"
    assert inlet1_name_from_cproperties({"Inlet1Name": 42}) == "42"


def _write_minimal_dataset_zip(
    path: Path,
    *,
    with_cproperties: bool,
    cproperties_obj: dict | None = None,
) -> None:
    props = cproperties_obj or {"Inlet1Name": "TestSample", "TestType": "SB"}
    buf = json.dumps(props).encode("utf-8")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("_SB.0001/R01/R01.slim.h5", b"notreal")
        if with_cproperties:
            zf.writestr("_SB.0001/cproperties.json", buf)


def test_build_aggregate_catalog_loads_cproperties(tmp_path: Path) -> None:
    zpath = tmp_path / "agg.zip"
    _write_minimal_dataset_zip(zpath, with_cproperties=True)
    cat = build_aggregate_catalog(zpath)
    assert len(cat.datasets) == 1
    ds = cat.datasets[0]
    assert ds.folder_name == "_SB.0001"
    assert ds.cproperties is not None
    assert ds.cproperties.get("Inlet1Name") == "TestSample"
    assert inlet1_name_from_cproperties(ds.cproperties) == "TestSample"


def test_build_aggregate_catalog_missing_cproperties(tmp_path: Path) -> None:
    zpath = tmp_path / "agg.zip"
    _write_minimal_dataset_zip(zpath, with_cproperties=False)
    cat = build_aggregate_catalog(zpath)
    assert len(cat.datasets) == 1
    assert cat.datasets[0].cproperties is None
