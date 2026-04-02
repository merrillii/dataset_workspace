"""Dialogs for Metrics menu (ranges, results tables)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHeaderView,
    QLabel,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


def _tsv_cell(value: str) -> str:
    """Avoid breaking TSV columns if a cell contains tabs or line breaks."""
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


class AucRangeDialog(QDialog):
    """Prompt for inclusive x range used by Measure AUC."""

    def __init__(
        self,
        parent=None,
        *,
        spectrum_x_start: float | None = None,
        spectrum_x_end: float | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Measure AUC — x range")

        x0 = 0.0 if spectrum_x_start is None else float(spectrum_x_start)
        x1 = 1.0 if spectrum_x_end is None else float(spectrum_x_end)

        self._x_lo = QDoubleSpinBox()
        self._x_lo.setDecimals(6)
        self._x_lo.setRange(-1e12, 1e12)
        self._x_lo.setValue(x0)

        self._x_hi = QDoubleSpinBox()
        self._x_hi.setDecimals(6)
        self._x_hi.setRange(-1e12, 1e12)
        self._x_hi.setValue(x1)

        form = QFormLayout()
        form.addRow("x minimum (inclusive):", self._x_lo)
        form.addRow("x maximum (inclusive):", self._x_hi)

        lay = QVBoxLayout(self)
        lay.addWidget(
            QLabel(
                "Area is computed with the trapezoidal rule on all points whose x lies "
                "in the interval (endpoints included). Points are sorted by x before integrating."
            )
        )
        lay.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _on_ok(self) -> None:
        lo, hi = float(self._x_lo.value()), float(self._x_hi.value())
        if lo == hi:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(
                self,
                "Measure AUC",
                "x minimum and maximum must differ (need a non-empty interval).",
            )
            return
        self.accept()

    @property
    def x_lo(self) -> float:
        lo, hi = float(self._x_lo.value()), float(self._x_hi.value())
        return min(lo, hi)

    @property
    def x_hi(self) -> float:
        lo, hi = float(self._x_lo.value()), float(self._x_hi.value())
        return max(lo, hi)


class FindPeaksDialog(QDialog):
    """Prompt for x range and peak-finding options (Spekwin32-style threshold and minima)."""

    def __init__(
        self,
        parent=None,
        *,
        spectrum_x_start: float | None = None,
        spectrum_x_end: float | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Find Peaks — options")

        x0 = 0.0 if spectrum_x_start is None else float(spectrum_x_start)
        x1 = 1.0 if spectrum_x_end is None else float(spectrum_x_end)

        self._x_lo = QDoubleSpinBox()
        self._x_lo.setDecimals(6)
        self._x_lo.setRange(-1e12, 1e12)
        self._x_lo.setValue(x0)

        self._x_hi = QDoubleSpinBox()
        self._x_hi.setDecimals(6)
        self._x_hi.setRange(-1e12, 1e12)
        self._x_hi.setValue(x1)

        self._threshold = QSpinBox()
        self._threshold.setRange(1, 95)
        self._threshold.setValue(5)
        self._threshold.setSuffix(" %")

        self._max_peaks = QSpinBox()
        self._max_peaks.setRange(1, 10_000)
        self._max_peaks.setValue(200)

        self._find_minima = QCheckBox("Find minima (valleys instead of maxima)")

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form.addRow("x minimum (inclusive):", self._x_lo)
        form.addRow("x maximum (inclusive):", self._x_hi)
        form.addRow("Prominence threshold:", self._threshold)
        form.addRow("Max peaks per spectrum:", self._max_peaks)
        form.addRow(self._find_minima)

        help_lbl = QLabel(
            "Peaks are local maxima of y (or of −y if minima). Only points whose x lies in "
            "the interval are used; x is sorted before detection. A peak is kept if its "
            "SciPy prominence is at least the threshold percent of the largest prominence "
            "in that range. FWHM is full width at half prominence (half maximum on a flat "
            "baseline). Baseline-correct spectra first if needed."
        )
        help_lbl.setWordWrap(True)

        lay = QVBoxLayout(self)
        lay.addWidget(help_lbl)
        lay.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        self.setMinimumWidth(420)
        self.resize(520, self.sizeHint().height())

    def _on_ok(self) -> None:
        lo, hi = float(self._x_lo.value()), float(self._x_hi.value())
        if lo == hi:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(
                self,
                "Find Peaks",
                "x minimum and maximum must differ (need a non-empty interval).",
            )
            return
        self.accept()

    @property
    def x_lo(self) -> float:
        lo, hi = float(self._x_lo.value()), float(self._x_hi.value())
        return min(lo, hi)

    @property
    def x_hi(self) -> float:
        lo, hi = float(self._x_lo.value()), float(self._x_hi.value())
        return max(lo, hi)

    @property
    def threshold_pct(self) -> int:
        return int(self._threshold.value())

    @property
    def find_minima(self) -> bool:
        return self._find_minima.isChecked()

    @property
    def max_peaks(self) -> int:
        return int(self._max_peaks.value())


class MetricResultsDialog(QDialog):
    """Read-only table of metric results."""

    def __init__(
        self,
        title: str,
        headers: list[str],
        rows: list[list[str]],
        parent=None,
        *,
        on_annotate_plot: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(560, min(120 + 28 * max(len(rows), 1), 480))

        table = QTableWidget(len(rows), len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                table.setItem(r, c, item)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, len(headers)):
            table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)

        self._table = table

        lay = QVBoxLayout(self)
        lay.addWidget(table)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        copy_btn = buttons.addButton(
            "Copy for Excel",
            QDialogButtonBox.ButtonRole.ActionRole,
        )
        copy_btn.setToolTip(
            "Copy the table as tab-separated text (Windows line breaks) for pasting into Excel."
        )
        copy_btn.clicked.connect(self._copy_table_tsv_for_excel)
        if on_annotate_plot is not None:
            ann_btn = buttons.addButton(
                "Annotate on Plot",
                QDialogButtonBox.ButtonRole.ActionRole,
            )
            ann_btn.setToolTip(
                "Add peak position labels with leader lines to the main spectrum plot."
            )
            ann_btn.clicked.connect(on_annotate_plot)
        buttons.accepted.connect(self.accept)
        lay.addWidget(buttons)

    def _copy_table_tsv_for_excel(self) -> None:
        t = self._table
        lines: list[str] = []
        header_cells = [
            _tsv_cell(t.horizontalHeaderItem(c).text() if t.horizontalHeaderItem(c) else "")
            for c in range(t.columnCount())
        ]
        lines.append("\t".join(header_cells))
        for r in range(t.rowCount()):
            row_cells = []
            for c in range(t.columnCount()):
                it = t.item(r, c)
                row_cells.append(_tsv_cell(it.text() if it is not None else ""))
            lines.append("\t".join(row_cells))
        QGuiApplication.clipboard().setText("\r\n".join(lines))
