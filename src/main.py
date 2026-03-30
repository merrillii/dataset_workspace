"""Application entry point."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# PySide6 must load before matplotlib picks the qtagg backend; otherwise Windows can end up
# with a broken/hung GUI (taskbar icon, no window) or QtCore DLL load failures.
from PySide6.QtWidgets import QApplication

import matplotlib

matplotlib.use("qtagg")


def _configure_logging() -> None:
    """
    stderr logging for troubleshooting HDF5 reads.

    Default: WARNING and above. Set environment variable DATASET_WORKSPACE_LOG to
    DEBUG, INFO, WARNING, or ERROR to change verbosity (e.g. set before launching the app).
    """
    raw = os.environ.get("DATASET_WORKSPACE_LOG", "").strip().upper()
    level = logging.WARNING
    if raw == "DEBUG":
        level = logging.DEBUG
    elif raw == "INFO":
        level = logging.INFO
    elif raw == "ERROR":
        level = logging.ERROR
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )

# Running this file directly (IDE / `python src/main.py`) is not a package context;
# add project root so `src` is importable as a proper package.
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    from src.main_window import MainWindow
else:
    from .main_window import MainWindow


def main() -> int:
    _configure_logging()
    app = QApplication(sys.argv)
    app.setApplicationName("Dataset Workspace")
    app.setOrganizationName("DatasetWorkspace")

    window = MainWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
