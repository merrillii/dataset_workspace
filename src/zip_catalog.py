"""Scan aggregate zip archives and build a logical dataset / replicate tree."""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# Immediate dataset folders: _SB.00002, _WW.01, etc.
_DATASET_DIR_RE = re.compile(r"^_(SB|WW|BW)\.(\d+)$")
_REPLICATE_NAME_RE = re.compile(r"^R\d+$")

_PREFIX_LABELS = {
    "SB": "Sample-buffer",
    "WW": "Water-water",
    "BW": "Buffer-water",
}


@dataclass(frozen=True)
class ReplicateNode:
    """One replicate folder with a slim HDF5 file (``Rxx/Rxx.slim.h5``)."""

    name: str
    zip_inner_prefix: str
    slim_h5_inner_path: str


@dataclass
class DatasetNode:
    """A top-level _SB/_WW/_BW folder with one or more R## replicates."""

    folder_name: str
    display_label: str
    replicates: list[ReplicateNode] = field(default_factory=list)
    #: Parsed ``cproperties.json`` when present in the zip (UTF-8 JSON object).
    cproperties: dict[str, Any] | None = None


@dataclass
class AggregateArchive:
    """Catalog of one opened zip: root display name and dataset nodes."""

    path: Path
    root_display_name: str
    datasets: list[DatasetNode] = field(default_factory=list)


def _normalize_member(name: str) -> str:
    return name.rstrip("/")


def _dataset_display_label(folder_name: str) -> str:
    m = _DATASET_DIR_RE.match(folder_name)
    if not m:
        return folder_name
    prefix, suffix = m.group(1), m.group(2)
    kind = _PREFIX_LABELS.get(prefix, prefix)
    return f"{kind} ({folder_name})"


def _read_cproperties_json(zf: zipfile.ZipFile, inner_path: str) -> dict[str, Any] | None:
    try:
        with zf.open(inner_path) as f:
            raw = f.read()
        data = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return {str(k): v for k, v in data.items()}


def inlet1_name_from_cproperties(cprops: dict[str, Any] | None) -> str:
    """Human-readable sample name from ``Inlet1Name`` when present."""
    if not cprops:
        return ""
    v = cprops.get("Inlet1Name")
    if isinstance(v, str):
        return v
    if v is None:
        return ""
    return str(v)


def build_aggregate_catalog(zip_path: Path) -> AggregateArchive:
    """Parse ``namelist()`` and return structured nodes (no full extraction)."""
    path = Path(zip_path).resolve()
    root_display = path.stem

    with zipfile.ZipFile(path, "r") as zf:
        names = {_normalize_member(n) for n in zf.namelist() if n.strip()}

        # Top-level directory names (first path segment).
        top_dirs: set[str] = set()
        for n in names:
            if "/" not in n:
                continue
            first = n.split("/", 1)[0]
            if first:
                top_dirs.add(first)

        datasets: list[DatasetNode] = []
        for folder in sorted(top_dirs):
            if not _DATASET_DIR_RE.match(folder):
                continue
            replicates = _find_replicates(names, folder)
            if replicates:
                cprop_path = f"{folder}/cproperties.json"
                cprops = (
                    _read_cproperties_json(zf, cprop_path)
                    if cprop_path in names
                    else None
                )
                datasets.append(
                    DatasetNode(
                        folder_name=folder,
                        display_label=_dataset_display_label(folder),
                        replicates=replicates,
                        cproperties=cprops,
                    )
                )

    return AggregateArchive(path=path, root_display_name=root_display, datasets=datasets)


def _find_replicates(all_names: set[str], dataset_folder: str) -> list[ReplicateNode]:
    prefix = dataset_folder + "/"
    found: dict[str, str] = {}
    for n in all_names:
        if not n.startswith(prefix) or not n.endswith(".slim.h5"):
            continue
        rel = n[len(prefix) :]
        parts = rel.split("/")
        if len(parts) != 2:
            continue
        rep, filename = parts[0], parts[1]
        if not _REPLICATE_NAME_RE.match(rep):
            continue
        if filename != f"{rep}.slim.h5":
            continue
        found[rep] = n

    return [
        ReplicateNode(
            name=rep,
            zip_inner_prefix=f"{dataset_folder}/{rep}",
            slim_h5_inner_path=found[rep],
        )
        for rep in sorted(found.keys(), key=_replicate_sort_key)
    ]


def _replicate_sort_key(name: str) -> tuple[int, str]:
    m = re.match(r"^R(\d+)$", name)
    if m:
        return (0, f"{int(m.group(1)):08d}")
    return (1, name)
