"""Save and load workspace bundles (outer zip: manifest, embedded source archive, cached arrays)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .spectral_pipeline import (
    OPERATION_ORIGINAL,
    PipelineState,
    PipelineStep,
    SpectrumRef,
)

WORKSPACE_FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"
SOURCE_ZIP_NAME = "source.zip"
ARRAYS_NPZ_NAME = "arrays.npz"
CACHE_SUBDIR = "dataset_workspace_cache"


class WorkspaceIOError(Exception):
    """Invalid, corrupt, or unsupported workspace bundle."""


def _json_ref(ref: SpectrumRef) -> dict[str, Any]:
    return {
        "legend_label": ref.legend_label,
        "zip_inner_path": ref.zip_inner_path,
        "prior_step_index": ref.prior_step_index,
        "prior_series_index": ref.prior_series_index,
    }


def _ref_from_dict(d: dict[str, Any]) -> SpectrumRef:
    return SpectrumRef(
        legend_label=str(d.get("legend_label") or ""),
        zip_inner_path=_none_if_missing(d.get("zip_inner_path")),
        prior_step_index=_none_if_missing(d.get("prior_step_index")),
        prior_series_index=_none_if_missing(d.get("prior_series_index")),
    )


def _none_if_missing(v: Any) -> Any:
    if v is None:
        return None
    return v


def _make_series_keys(step_index: int, n_traces: int) -> list[list[str]]:
    s = step_index
    return [[f"s{s}_{j}_x", f"s{s}_{j}_y"] for j in range(n_traces)]


def save_workspace_bundle(
    dest: Path,
    *,
    archive_path: Path,
    pipeline: PipelineState,
    original_tree_check_state: dict[str, int],
    active_step_index: int | None = None,
    find_peak_annotations: list[dict[str, Any]] | None = None,
) -> None:
    """Write a workspace zip: manifest.json, source.zip (byte copy of aggregate), optional arrays.npz."""
    ap = Path(archive_path).expanduser().resolve()
    if not ap.is_file():
        raise WorkspaceIOError(f"Source archive not found: {ap}")

    active = pipeline.active_step_index if active_step_index is None else int(active_step_index)
    if not (0 <= active < len(pipeline.steps)):
        raise WorkspaceIOError("active_step_index is out of range for pipeline steps.")

    array_kw: dict[str, np.ndarray] = {}
    step_manifests: list[dict[str, Any]] = []

    for i, step in enumerate(pipeline.steps):
        n_traces = len(step.cached_series)
        if i == 0:
            if n_traces != 0:
                raise WorkspaceIOError("Original step must not have cached_series.")
            series_keys: list[list[str]] = []
        else:
            series_keys = _make_series_keys(i, n_traces)
            for j, (xk, yk) in enumerate(series_keys):
                x, y = step.cached_series[j]
                array_kw[xk] = np.asarray(x, dtype=np.float64)
                array_kw[yk] = np.asarray(y, dtype=np.float64)

        step_manifests.append(
            {
                "breadcrumb_label": step.breadcrumb_label,
                "operation_id": step.operation_id,
                "params": step.params,
                "input_refs": [_json_ref(r) for r in step.input_refs],
                "cached_series_labels": list(step.cached_series_labels),
                "operand_series_checked": list(step.operand_series_checked),
                "series_keys": series_keys,
            }
        )

    manifest: dict[str, Any] = {
        "format_version": WORKSPACE_FORMAT_VERSION,
        "source_archive_stem": ap.stem,
        "active_step_index": active,
        "original_tree_check_state": {str(k): int(v) for k, v in original_tree_check_state.items()},
        "steps": step_manifests,
    }
    if find_peak_annotations:
        manifest["find_peak_annotations"] = find_peak_annotations

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ap, arcname=SOURCE_ZIP_NAME)
        zf.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2) + "\n")
        if array_kw:
            fd, tmp_path = tempfile.mkstemp(suffix=".npz")
            os.close(fd)
            buf = Path(tmp_path)
            try:
                np.savez_compressed(buf, **array_kw)
                zf.write(buf, arcname=ARRAYS_NPZ_NAME)
            finally:
                buf.unlink(missing_ok=True)


def _load_manifest_bytes(data: bytes) -> dict[str, Any]:
    try:
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise WorkspaceIOError(f"Invalid manifest JSON: {e}") from e
    if not isinstance(obj, dict):
        raise WorkspaceIOError("Manifest must be a JSON object.")
    return obj


def _validate_manifest(m: dict[str, Any]) -> None:
    v = m.get("format_version")
    if v != WORKSPACE_FORMAT_VERSION:
        raise WorkspaceIOError(
            f"Unsupported workspace format_version {v!r} (expected {WORKSPACE_FORMAT_VERSION})."
        )
    if not isinstance(m.get("source_archive_stem"), str) or not m["source_archive_stem"]:
        raise WorkspaceIOError("Manifest missing source_archive_stem.")
    ai = m.get("active_step_index")
    if not isinstance(ai, int) or ai < 0:
        raise WorkspaceIOError("Manifest has invalid active_step_index.")
    steps = m.get("steps")
    if not isinstance(steps, list) or len(steps) < 1:
        raise WorkspaceIOError("Manifest must contain a non-empty steps list.")
    ots = m.get("original_tree_check_state")
    if ots is not None and not isinstance(ots, dict):
        raise WorkspaceIOError("original_tree_check_state must be an object.")


def _extract_source_to_temp(zf: zipfile.ZipFile, source_archive_stem: str) -> Path:
    if SOURCE_ZIP_NAME not in zf.namelist():
        raise WorkspaceIOError(f"Workspace bundle is missing {SOURCE_ZIP_NAME!r}.")
    subdir = Path(tempfile.gettempdir()) / CACHE_SUBDIR / str(uuid.uuid4())
    subdir.mkdir(parents=True, exist_ok=True)
    out = subdir / f"{source_archive_stem}.zip"
    with zf.open(SOURCE_ZIP_NAME, "r") as src, open(out, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return out.resolve()


def _load_arrays(zf: zipfile.ZipFile) -> dict[str, np.ndarray]:
    if ARRAYS_NPZ_NAME not in zf.namelist():
        return {}
    with zf.open(ARRAYS_NPZ_NAME, "r") as raw:
        loaded = np.load(raw)
        return {k: np.asarray(loaded[k]) for k in loaded.files}


def load_workspace_bundle(src: Path) -> LoadedWorkspace:
    """Read a workspace zip, extract source archive to a temp file, rebuild pipeline state."""
    path = Path(src).expanduser().resolve()
    if not path.is_file():
        raise WorkspaceIOError(f"Workspace file not found: {path}")

    try:
        with zipfile.ZipFile(path, "r") as zf:
            if MANIFEST_NAME not in zf.namelist():
                raise WorkspaceIOError(f"Workspace bundle is missing {MANIFEST_NAME!r}.")
            with zf.open(MANIFEST_NAME, "r") as mf:
                manifest = _load_manifest_bytes(mf.read())
            _validate_manifest(manifest)

            stem = str(manifest["source_archive_stem"])
            extracted = _extract_source_to_temp(zf, stem)
            arrays = _load_arrays(zf)

            steps_raw = manifest["steps"]
            active_step_index = int(manifest["active_step_index"])
            if active_step_index >= len(steps_raw):
                raise WorkspaceIOError("active_step_index out of range.")

            steps: list[PipelineStep] = []
            for i, sd in enumerate(steps_raw):
                if not isinstance(sd, dict):
                    raise WorkspaceIOError(f"Step {i} is not an object.")
                bid = sd.get("breadcrumb_label")
                oid = sd.get("operation_id")
                if not isinstance(bid, str) or not isinstance(oid, str):
                    raise WorkspaceIOError(f"Step {i} missing breadcrumb_label or operation_id.")
                params = sd.get("params")
                if not isinstance(params, dict):
                    params = {}
                refs_in = sd.get("input_refs")
                if not isinstance(refs_in, list):
                    raise WorkspaceIOError(f"Step {i} input_refs must be a list.")
                input_refs = [_ref_from_dict(r) for r in refs_in if isinstance(r, dict)]

                labels = sd.get("cached_series_labels")
                if not isinstance(labels, list):
                    labels = []
                labels = [str(x) for x in labels]

                op_checked = sd.get("operand_series_checked")
                if not isinstance(op_checked, list):
                    op_checked = []
                op_checked = [bool(x) for x in op_checked]

                sk = sd.get("series_keys")
                if not isinstance(sk, list):
                    raise WorkspaceIOError(f"Step {i} series_keys must be a list.")

                cached_series: list[tuple[np.ndarray, np.ndarray]] = []
                if i == 0:
                    if oid != OPERATION_ORIGINAL:
                        raise WorkspaceIOError("First step must be Original.")
                    if sk:
                        raise WorkspaceIOError("Original step must not have series_keys.")
                    step = PipelineStep(
                        breadcrumb_label=bid,
                        operation_id=oid,
                        params=params,
                        input_refs=input_refs,
                    )
                else:
                    for j, pair in enumerate(sk):
                        if (
                            not isinstance(pair, list)
                            or len(pair) != 2
                            or not all(isinstance(x, str) for x in pair)
                        ):
                            raise WorkspaceIOError(f"Step {i} trace {j}: invalid series_keys entry.")
                        xk, yk = pair[0], pair[1]
                        if xk not in arrays or yk not in arrays:
                            raise WorkspaceIOError(
                                f"Step {i} trace {j}: missing array keys {xk!r} / {yk!r} in {ARRAYS_NPZ_NAME}."
                            )
                        xa = np.asarray(arrays[xk], dtype=np.float64)
                        ya = np.asarray(arrays[yk], dtype=np.float64)
                        cached_series.append((xa, ya))

                    n = len(cached_series)
                    if len(labels) != n:
                        labels = [f"{bid} ({j + 1})" for j in range(n)]
                    oc = [bool(x) for x in op_checked[:n]]
                    while len(oc) < n:
                        oc.append(True)

                    step = PipelineStep(
                        breadcrumb_label=bid,
                        operation_id=oid,
                        params=params,
                        input_refs=input_refs,
                        cached_series=cached_series,
                        cached_series_labels=labels,
                        operand_series_checked=oc,
                    )

                steps.append(step)

            ots_raw = manifest.get("original_tree_check_state") or {}
            original_tree_check_state = {str(k): int(v) for k, v in ots_raw.items()}

            fp_raw = manifest.get("find_peak_annotations")
            find_peak_annotations: list[dict[str, Any]] | None
            if isinstance(fp_raw, list) and fp_raw:
                find_peak_annotations = [x for x in fp_raw if isinstance(x, dict)]
                if not find_peak_annotations:
                    find_peak_annotations = None
            else:
                find_peak_annotations = None

            pipeline = PipelineState(steps=steps, active_step_index=0)
            pipeline.active_step_index = active_step_index

            return LoadedWorkspace(
                extracted_archive_path=extracted,
                pipeline=pipeline,
                original_tree_check_state=original_tree_check_state,
                active_step_index=active_step_index,
                find_peak_annotations=find_peak_annotations,
            )
    except zipfile.BadZipFile as e:
        raise WorkspaceIOError(f"Not a valid zip file: {e}") from e


@dataclass
class LoadedWorkspace:
    """Result of loading a workspace bundle."""

    extracted_archive_path: Path
    pipeline: PipelineState
    original_tree_check_state: dict[str, int]
    active_step_index: int
    find_peak_annotations: list[dict[str, Any]] | None = None
