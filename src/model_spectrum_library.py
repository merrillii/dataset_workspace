"""Persist model spectrum library entries (rp.json paths) via Qt QSettings JSON."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSettings

SETTINGS_GROUP = "ModelSpectrumLibrary"
SETTINGS_KEY_ENTRIES = "entries_json"


def _default_settings() -> QSettings:
    return QSettings()


def _basename_or_default(path_val: Any) -> str:
    if not path_val:
        return "Model"
    return Path(str(path_val)).name


def load_model_entries(settings: QSettings | None = None) -> list[dict[str, Any]]:
    """Return list of ``{"id", "display_name", "file_path"}`` (file_path may be empty if missing)."""
    s = settings or _default_settings()
    s.beginGroup(SETTINGS_GROUP)
    raw = s.value(SETTINGS_KEY_ENTRIES, "")
    s.endGroup()
    if not raw or not isinstance(raw, str):
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("id", "") or uuid.uuid4().hex)
        fp = item.get("file_path", "") or ""
        name = str(item.get("display_name", "") or _basename_or_default(fp))
        path = str(fp)
        out.append({"id": eid, "display_name": name, "file_path": path})
    return out


def save_model_entries(entries: list[dict[str, Any]], settings: QSettings | None = None) -> None:
    """Replace stored library with *entries* (each dict needs id, display_name, file_path)."""
    s = settings or _default_settings()
    s.beginGroup(SETTINGS_GROUP)
    s.setValue(SETTINGS_KEY_ENTRIES, json.dumps(entries, ensure_ascii=False))
    s.endGroup()


def add_entry(
    file_path: str,
    display_name: str | None = None,
    settings: QSettings | None = None,
) -> dict[str, Any]:
    p = str(Path(file_path).resolve())
    name = display_name if display_name else Path(p).name
    eid = uuid.uuid4().hex
    entries = load_model_entries(settings)
    entries.append({"id": eid, "display_name": name, "file_path": p})
    save_model_entries(entries, settings)
    return entries[-1]
