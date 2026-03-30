"""Dialogs for managing the model spectrum library (rp.json paths)."""

from __future__ import annotations

from pathlib import Path

import uuid

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from .model_spectrum_library import load_model_entries, save_model_entries


class ManageModelSpectraDialog(QDialog):
    """Add, remove, rename model spectrum entries; paths point to .rp.json (or compatible) files."""

    def __init__(self, settings: QSettings | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Manage model spectra")
        self._settings = settings
        self.resize(520, 360)

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)

        self._btn_add = QPushButton("Add…")
        self._btn_remove = QPushButton("Remove")
        self._btn_rename = QPushButton("Rename…")
        self._btn_reveal = QPushButton("Reveal in folder")
        self._btn_add.clicked.connect(self._on_add)
        self._btn_remove.clicked.connect(self._on_remove)
        self._btn_rename.clicked.connect(self._on_rename)
        self._btn_reveal.clicked.connect(self._on_reveal)

        row = QHBoxLayout()
        row.addWidget(self._btn_add)
        row.addWidget(self._btn_remove)
        row.addWidget(self._btn_rename)
        row.addWidget(self._btn_reveal)
        row.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(
            QLabel(
                "Library entries store a display name and file path (e.g. lysozyme RS.rp.json). "
                "Use these from Convert to Abs AU…"
            )
        )
        lay.addWidget(self._list)
        lay.addLayout(row)
        lay.addWidget(buttons)

        self._reload_list()

    def _reload_list(self) -> None:
        self._list.clear()
        for e in load_model_entries(self._settings):
            path = e.get("file_path", "")
            name = e.get("display_name", path)
            it = QListWidgetItem(f"{name}")
            it.setData(Qt.ItemDataRole.UserRole, e.get("file_path", ""))
            it.setToolTip(str(path))
            self._list.addItem(it)

    def _on_add(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Add model spectrum",
            "",
            "Model files (*.rp.json *.json);;All files (*.*)",
        )
        if not path:
            return
        p = Path(path)
        name, ok = QInputDialog.getText(self, "Display name", "Name:", text=p.name)
        if not ok:
            return
        entries = load_model_entries(self._settings)
        entries.append(
            {
                "id": uuid.uuid4().hex,
                "display_name": name.strip() or p.name,
                "file_path": str(p.resolve()),
            }
        )
        save_model_entries(entries, self._settings)
        self._reload_list()

    def _on_remove(self) -> None:
        row = self._list.currentRow()
        if row < 0:
            return
        entries = load_model_entries(self._settings)
        if row >= len(entries):
            return
        del entries[row]
        save_model_entries(entries, self._settings)
        self._reload_list()

    def _on_rename(self) -> None:
        row = self._list.currentRow()
        if row < 0:
            return
        entries = load_model_entries(self._settings)
        if row >= len(entries):
            return
        cur = entries[row]["display_name"]
        name, ok = QInputDialog.getText(self, "Rename", "Display name:", text=cur)
        if not ok or not name.strip():
            return
        entries[row]["display_name"] = name.strip()
        save_model_entries(entries, self._settings)
        self._reload_list()

    def _on_reveal(self) -> None:
        row = self._list.currentRow()
        if row < 0:
            return
        entries = load_model_entries(self._settings)
        if row >= len(entries):
            return
        path = entries[row].get("file_path", "")
        p = Path(path)
        if not p.is_file():
            QMessageBox.warning(self, "Reveal in folder", f"File not found:\n{p}")
            return
        import subprocess
        import sys

        folder = p.resolve().parent
        try:
            if sys.platform == "win32":
                subprocess.run(["explorer", "/select,", str(p.resolve())], check=False)
            elif sys.platform == "darwin":
                subprocess.run(["open", "-R", str(p.resolve())], check=False)
            else:
                subprocess.run(["xdg-open", str(folder)], check=False)
        except OSError as e:
            QMessageBox.warning(self, "Reveal in folder", str(e))

    def _on_ok(self) -> None:
        self.accept()
