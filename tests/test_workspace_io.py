"""Round-trip tests for workspace bundle save/load."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.spectral_pipeline import (
    OPERATION_SUBTRACT_TWO,
    PipelineState,
    PipelineStep,
    SpectrumRef,
)
from src.workspace_io import (
    ARRAYS_NPZ_NAME,
    MANIFEST_NAME,
    SOURCE_ZIP_NAME,
    WORKSPACE_FORMAT_VERSION,
    WorkspaceIOError,
    load_workspace_bundle,
    save_workspace_bundle,
)


def _empty_aggregate_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w"):
        pass


def test_workspace_round_trip_arrays_and_manifest(tmp_path: Path) -> None:
    inner = tmp_path / "my_aggregate.zip"
    _empty_aggregate_zip(inner)

    x = np.linspace(0.0, 1.0, 6)
    y0 = np.sin(x)
    y1 = 0.5 * np.cos(x)
    ps = PipelineState()
    step = PipelineStep(
        breadcrumb_label="Subtract Two",
        operation_id=OPERATION_SUBTRACT_TWO,
        params={"minuend_index": 0, "subtrahend_index": 1},
        input_refs=[
            SpectrumRef(legend_label="A / R01", zip_inner_path="_SB.00002/R01/R01.slim.h5"),
            SpectrumRef(legend_label="A / R02", zip_inner_path="_SB.00002/R02/R02.slim.h5"),
        ],
        cached_series=[(x, y0), (x * 1.01, y1)],
        cached_series_labels=["trace a", "trace b"],
        operand_series_checked=[True, False],
    )
    ps.append_step(step)
    ps.active_step_index = 1

    tree_state = {"__root__": 2, "dataset:_SB.00002": 2, "rep:_SB.00002/R01/R01.slim.h5": 2}

    bundle = tmp_path / "session.dsw"
    save_workspace_bundle(
        bundle,
        archive_path=inner,
        pipeline=ps,
        original_tree_check_state=tree_state,
    )

    with zipfile.ZipFile(bundle, "r") as zf:
        names = set(zf.namelist())
        assert MANIFEST_NAME in names
        assert SOURCE_ZIP_NAME in names
        assert ARRAYS_NPZ_NAME in names
        with zf.open(MANIFEST_NAME) as mf:
            man = json.load(mf)
        assert man["format_version"] == WORKSPACE_FORMAT_VERSION
        assert man["source_archive_stem"] == "my_aggregate"
        assert man["active_step_index"] == 1
        assert len(man["steps"]) == 2
        assert man["steps"][1]["series_keys"] == [
            ["s1_0_x", "s1_0_y"],
            ["s1_1_x", "s1_1_y"],
        ]

    inner_bytes = inner.read_bytes()
    loaded = load_workspace_bundle(bundle)
    assert loaded.extracted_archive_path.read_bytes() == inner_bytes
    assert loaded.original_tree_check_state == tree_state
    assert loaded.active_step_index == 1
    assert len(loaded.pipeline.steps) == 2

    s0, s1 = loaded.pipeline.steps
    assert s0.operation_id == "original"
    assert s1.operation_id == OPERATION_SUBTRACT_TWO
    assert s1.params == {"minuend_index": 0, "subtrahend_index": 1}
    assert len(s1.input_refs) == 2
    assert s1.input_refs[0].zip_inner_path == "_SB.00002/R01/R01.slim.h5"
    assert s1.input_refs[1].legend_label == "A / R02"
    assert s1.cached_series_labels == ["trace a", "trace b"]
    assert s1.operand_series_checked == [True, False]
    assert len(s1.cached_series) == 2
    np.testing.assert_allclose(s1.cached_series[0][0], x, rtol=0, atol=1e-12)
    np.testing.assert_allclose(s1.cached_series[0][1], y0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(s1.cached_series[1][0], x * 1.01, rtol=0, atol=1e-12)
    np.testing.assert_allclose(s1.cached_series[1][1], y1, rtol=0, atol=1e-12)


def test_workspace_round_trip_find_peak_annotations(tmp_path: Path) -> None:
    inner = tmp_path / "agg_fp.zip"
    _empty_aggregate_zip(inner)
    ps = PipelineState()
    ps.active_step_index = 0
    fp = [
        {
            "spectrum_label": "trace A",
            "peaks": [[1650.5, 0.042, 12.3], [1701.0, 0.021, 8.0]],
        }
    ]
    bundle = tmp_path / "with_peaks.dsw"
    save_workspace_bundle(
        bundle,
        archive_path=inner,
        pipeline=ps,
        original_tree_check_state={},
        find_peak_annotations=fp,
    )
    with zipfile.ZipFile(bundle, "r") as zf:
        man = json.loads(zf.open(MANIFEST_NAME).read().decode())
    assert man["find_peak_annotations"] == fp
    loaded = load_workspace_bundle(bundle)
    assert loaded.find_peak_annotations == fp


def test_workspace_original_only_no_arrays_npz(tmp_path: Path) -> None:
    inner = tmp_path / "only.zip"
    _empty_aggregate_zip(inner)
    ps = PipelineState()
    ps.active_step_index = 0
    bundle = tmp_path / "orig.dsw"
    save_workspace_bundle(
        bundle,
        archive_path=inner,
        pipeline=ps,
        original_tree_check_state={},
    )
    with zipfile.ZipFile(bundle, "r") as zf:
        assert ARRAYS_NPZ_NAME not in zf.namelist()
    loaded = load_workspace_bundle(bundle)
    assert len(loaded.pipeline.steps) == 1
    assert loaded.pipeline.active_step_index == 0


def test_workspace_bad_format_version(tmp_path: Path) -> None:
    bundle = tmp_path / "bad.dsw"
    with zipfile.ZipFile(bundle, "w") as zf:
        zf.writestr(
            MANIFEST_NAME,
            json.dumps({"format_version": 999, "source_archive_stem": "x", "active_step_index": 0, "steps": []}),
        )
        zf.writestr(SOURCE_ZIP_NAME, b"not a zip")
    with pytest.raises(WorkspaceIOError, match="format_version"):
        load_workspace_bundle(bundle)
