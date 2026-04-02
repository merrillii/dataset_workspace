"""Parameter dialogs for Tools → spectral operations."""

from __future__ import annotations

import numpy as np

from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from .model_spectrum_library import load_model_entries
from .spectral_pipeline import SpectrumRef

_SETTINGS_CONVERT_ABS_AU_GROUP = "ConvertToAbsAu"
_SETTINGS_MODEL_PATH = "model_path"
_SETTINGS_USE_PROTEIN_MODEL = "use_protein_model"
_SETTINGS_WATER_CSV_PATH = "water_csv_path"
_SETTINGS_WATER_X_COL = "water_x_column"
_SETTINGS_WATER_Y_COL = "water_y_column"

# QComboBox userData: omit protein library; fit uses water (and buffer) only.
MODEL_COMBO_NO_PROTEIN = "no_protein"


class SubtractOrderDialog(QDialog):
    def __init__(self, label_a: str, label_b: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Subtract Two — order")
        self._minuend_index = 0
        self._subtrahend_index = 1

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Minuend − subtrahend (aligned to common x grid):"))

        form = QFormLayout()
        self._min_combo = QComboBox()
        self._sub_combo = QComboBox()
        for c in (self._min_combo, self._sub_combo):
            c.addItem(label_a, 0)
            c.addItem(label_b, 1)
        self._sub_combo.setCurrentIndex(1)
        form.addRow("Minuend:", self._min_combo)
        form.addRow("Subtrahend:", self._sub_combo)
        lay.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _on_accept(self) -> None:
        self._minuend_index = int(self._min_combo.currentData())
        self._subtrahend_index = int(self._sub_combo.currentData())
        if self._minuend_index == self._subtrahend_index:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, "Subtract Two", "Minuend and subtrahend must differ.")
            return
        self.accept()

    @property
    def minuend_index(self) -> int:
        return self._minuend_index

    @property
    def subtrahend_index(self) -> int:
        return self._subtrahend_index


class SubtractScaledDialog(QDialog):
    """Primary spectrum − scale × reference on a common x grid (ΔA − s·B)."""

    def __init__(self, label_a: str, label_b: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Subtract scaled reference")
        self._minuend_index = 0
        self._subtrahend_index = 1
        self._scale = 1.0

        lay = QVBoxLayout(self)
        lay.addWidget(
            QLabel(
                "Subtract a scaled reference from a primary spectrum (aligned to a common x grid). "
                "Use scale 1 for a simple difference; other scales help match residual removal."
            )
        )

        form = QFormLayout()
        self._min_combo = QComboBox()
        self._sub_combo = QComboBox()
        for c in (self._min_combo, self._sub_combo):
            c.addItem(label_a, 0)
            c.addItem(label_b, 1)
        self._sub_combo.setCurrentIndex(1)
        form.addRow("Primary (minuend):", self._min_combo)
        form.addRow("Reference (subtrahend):", self._sub_combo)

        self._scale_spin = QDoubleSpinBox()
        self._scale_spin.setDecimals(8)
        self._scale_spin.setRange(-1e12, 1e12)
        self._scale_spin.setValue(1.0)
        self._scale_spin.setSingleStep(0.1)
        form.addRow("Scale s (primary − s×reference):", self._scale_spin)
        lay.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _on_accept(self) -> None:
        self._minuend_index = int(self._min_combo.currentData())
        self._subtrahend_index = int(self._sub_combo.currentData())
        if self._minuend_index == self._subtrahend_index:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(
                self,
                "Subtract scaled reference",
                "Primary and reference must be two different spectra.",
            )
            return
        s = float(self._scale_spin.value())
        if not np.isfinite(s):
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, "Subtract scaled reference", "Scale must be a finite number.")
            return
        self._scale = s
        self.accept()

    @property
    def minuend_index(self) -> int:
        return self._minuend_index

    @property
    def subtrahend_index(self) -> int:
        return self._subtrahend_index

    @property
    def scale(self) -> float:
        return self._scale


class CropRangeDialog(QDialog):
    """Inclusive x limits to keep; order of min/max does not matter."""

    def __init__(
        self,
        parent=None,
        *,
        spectrum_x_start: float | None = None,
        spectrum_x_end: float | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Crop x range")

        x0 = 0.0 if spectrum_x_start is None else float(spectrum_x_start)
        x1 = 1.0 if spectrum_x_end is None else float(spectrum_x_end)

        self._x_lo = QDoubleSpinBox()
        self._x_lo.setDecimals(6)
        self._x_lo.setRange(-1e12, 1e12)
        self._x_lo.setValue(min(x0, x1))

        self._x_hi = QDoubleSpinBox()
        self._x_hi.setDecimals(6)
        self._x_hi.setRange(-1e12, 1e12)
        self._x_hi.setValue(max(x0, x1))

        form = QFormLayout()
        form.addRow("x lower limit (inclusive):", self._x_lo)
        form.addRow("x upper limit (inclusive):", self._x_hi)

        lay = QVBoxLayout(self)
        lay.addWidget(
            QLabel(
                "Keep only points whose x lies in the interval (endpoints included). "
                "If x decreases with index (e.g. wavenumber), set limits numerically; "
                "the smaller value may go in either field."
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
                "Crop x range",
                "Lower and upper limits must differ (need an interval with width).",
            )
            return
        self.accept()

    @property
    def x_min(self) -> float:
        return float(self._x_lo.value())

    @property
    def x_max(self) -> float:
        return float(self._x_hi.value())


class InterpolateSpacingDialog(QDialog):
    """Uniform x-axis step for linear resampling (default 1 cm⁻¹ when x is wavenumber)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Interpolate — x spacing")

        self._dx_spin = QDoubleSpinBox()
        self._dx_spin.setDecimals(8)
        self._dx_spin.setRange(1e-12, 1e12)
        self._dx_spin.setValue(1.0)
        self._dx_spin.setSingleStep(0.5)

        form = QFormLayout()
        form.addRow("x step (spacing):", self._dx_spin)

        lay = QVBoxLayout(self)
        lay.addWidget(
            QLabel(
                "Resample each selected spectrum onto a uniform x grid from its minimum to "
                "maximum x, with the step you set. Default 1 matches 1 cm⁻¹ spacing when x "
                "is wavenumber; use the same numeric units as your data."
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
        dx = float(self._dx_spin.value())
        if not np.isfinite(dx) or dx <= 0:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(
                self,
                "Interpolate",
                "x step must be a positive finite number.",
            )
            return
        self.accept()

    def params(self) -> dict:
        return {"dx": float(self._dx_spin.value())}


class DivideOrderDialog(QDialog):
    def __init__(self, label_a: str, label_b: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Divide Two — order")
        self._numerator_index = 0
        self._denominator_index = 1

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Numerator ÷ denominator (aligned to common x grid):"))

        form = QFormLayout()
        self._num_combo = QComboBox()
        self._den_combo = QComboBox()
        for c in (self._num_combo, self._den_combo):
            c.addItem(label_a, 0)
            c.addItem(label_b, 1)
        self._den_combo.setCurrentIndex(1)
        form.addRow("Numerator:", self._num_combo)
        form.addRow("Denominator:", self._den_combo)
        lay.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _on_accept(self) -> None:
        self._numerator_index = int(self._num_combo.currentData())
        self._denominator_index = int(self._den_combo.currentData())
        if self._numerator_index == self._denominator_index:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, "Divide Two", "Numerator and denominator must differ.")
            return
        self.accept()

    @property
    def numerator_index(self) -> int:
        return self._numerator_index

    @property
    def denominator_index(self) -> int:
        return self._denominator_index


class SubtractFromAllDialog(QDialog):
    """Pick which checked spectrum is subtracted from every selected spectrum."""

    def __init__(self, spectrum_labels: list[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Subtract from All — reference spectrum")

        lay = QVBoxLayout(self)
        lay.addWidget(
            QLabel(
                "Choose the reference spectrum. Each selected spectrum will be replaced by "
                "(that spectrum − reference) on a common x grid, including the reference itself "
                "(which becomes a flat zero line)."
            )
        )
        lay.addWidget(QLabel("Subtract this spectrum from all selected:"))

        self._combo = QComboBox()
        for i, lab in enumerate(spectrum_labels):
            self._combo.addItem(lab, i)
        lay.addWidget(self._combo)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    @property
    def reference_index(self) -> int:
        return int(self._combo.currentData())


class SmoothDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Smooth")

        self._method = QComboBox()
        self._method.addItem("Savitzky–Golay", "savgol")
        self._method.addItem("Moving average", "moving_average")

        self._window = QSpinBox()
        self._window.setRange(3, 50001)
        self._window.setSingleStep(2)
        self._window.setValue(11)
        self._window.valueChanged.connect(self._snap_odd_window)

        self._poly = QSpinBox()
        self._poly.setRange(1, 10)
        self._poly.setValue(3)

        form = QFormLayout()
        form.addRow("Method:", self._method)
        form.addRow("Window length:", self._window)
        form.addRow("Polynomial order (SG):", self._poly)

        lay = QVBoxLayout(self)
        lay.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        self._method.currentIndexChanged.connect(self._sync_poly_enabled)
        self._sync_poly_enabled()

    def _snap_odd_window(self, v: int) -> None:
        if self._method.currentData() == "moving_average" and v % 2 == 0:
            self._window.blockSignals(True)
            self._window.setValue(v + 1)
            self._window.blockSignals(False)

    def _sync_poly_enabled(self) -> None:
        sg = self._method.currentData() == "savgol"
        self._poly.setEnabled(sg)
        if not sg:
            self._snap_odd_window(self._window.value())

    def params(self) -> dict:
        return {
            "method": self._method.currentData(),
            "window_length": int(self._window.value()),
            "polyorder": int(self._poly.value()),
        }


class DerivativeDialog(QDialog):
    """Savitzky–Golay derivative (1st or 2nd) in one step."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Derivative (Savitzky–Golay)")

        self._order = QComboBox()
        self._order.addItem("1st derivative", 1)
        self._order.addItem("2nd derivative", 2)

        self._window = QSpinBox()
        self._window.setRange(3, 50001)
        self._window.setSingleStep(2)
        self._window.setValue(11)

        self._poly = QSpinBox()
        self._poly.setRange(1, 10)
        self._poly.setValue(3)

        form = QFormLayout()
        form.addRow("Derivative order:", self._order)
        form.addRow("SG window length:", self._window)
        form.addRow("SG polynomial order:", self._poly)

        lay = QVBoxLayout(self)
        lay.addWidget(
            QLabel(
                "Computes a smoothed derivative using a single Savitzky–Golay fit "
                "(same family as Smooth → Savitzky–Golay)."
            )
        )
        lay.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        self._order.currentIndexChanged.connect(self._sync_poly_minimum)
        self._sync_poly_minimum()

    def _sync_poly_minimum(self) -> None:
        d = int(self._order.currentData())
        self._poly.setMinimum(d)

    def _on_accept(self) -> None:
        d = int(self._order.currentData())
        if int(self._poly.value()) < d:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(
                self,
                "Derivative",
                "Polynomial order must be at least the derivative order.",
            )
            return
        self.accept()

    def params(self) -> dict:
        return {
            "derivative_order": int(self._order.currentData()),
            "window_length": int(self._window.value()),
            "polyorder": int(self._poly.value()),
        }


class NormalizeDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Normalize")

        self._mode = QComboBox()
        self._mode.addItem("Max absolute value", "max")
        self._mode.addItem("Area (trapezoid)", "area")
        self._mode.addItem("L2 norm (segment)", "l2")

        self._use_lo = QCheckBox("Limit x ≥")
        self._xmin = QDoubleSpinBox()
        self._xmin.setDecimals(6)
        self._xmin.setRange(-1e12, 1e12)
        self._xmin.setEnabled(False)
        self._use_lo.toggled.connect(self._xmin.setEnabled)

        self._use_hi = QCheckBox("Limit x ≤")
        self._xmax = QDoubleSpinBox()
        self._xmax.setDecimals(6)
        self._xmax.setRange(-1e12, 1e12)
        self._xmax.setEnabled(False)
        self._use_hi.toggled.connect(self._xmax.setEnabled)

        form = QFormLayout()
        form.addRow("Mode:", self._mode)
        row_lo = QHBoxLayout()
        row_lo.addWidget(self._use_lo)
        row_lo.addWidget(self._xmin, stretch=1)
        form.addRow(row_lo)
        row_hi = QHBoxLayout()
        row_hi.addWidget(self._use_hi)
        row_hi.addWidget(self._xmax, stretch=1)
        form.addRow(row_hi)

        lay = QVBoxLayout(self)
        lay.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def params(self) -> dict:
        return {
            "mode": self._mode.currentData(),
            "x_min": float(self._xmin.value()) if self._use_lo.isChecked() else None,
            "x_max": float(self._xmax.value()) if self._use_hi.isChecked() else None,
        }


class BaselineDialog(QDialog):
    def __init__(
        self,
        parent=None,
        *,
        spectrum_x_start: float | None = None,
        spectrum_x_end: float | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Baseline")
        self.resize(440, 420)

        x0 = 0.0 if spectrum_x_start is None else float(spectrum_x_start)
        x1 = 1.0 if spectrum_x_end is None else float(spectrum_x_end)
        self._new_region_x_lo = min(x0, x1)
        self._new_region_x_hi = max(x0, x1)

        self._method = QComboBox()
        self._method.addItem("Polynomial fit", "polynomial")
        self._method.addItem("Asymmetric least squares (ALS)", "als")

        self._degree = QSpinBox()
        self._degree.setRange(0, 15)
        self._degree.setValue(2)

        self._regions_box = QGroupBox("Polynomial fit x regions")
        regions_hint = QLabel(
            "Leave the table empty to use all points. Add one or more rows for disjoint "
            "intervals (e.g. left and right wings, excluding a central band)."
        )
        regions_hint.setWordWrap(True)

        self._regions_table = QTableWidget(0, 2)
        self._regions_table.setHorizontalHeaderLabels(["x min", "x max"])
        self._regions_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._regions_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._regions_table.setMaximumHeight(160)

        add_btn = QPushButton("Add region")
        add_btn.clicked.connect(self._add_region_row)
        rem_btn = QPushButton("Remove selected")
        rem_btn.clicked.connect(self._remove_selected_regions)
        reg_btns = QHBoxLayout()
        reg_btns.addWidget(add_btn)
        reg_btns.addWidget(rem_btn)
        reg_btns.addStretch(1)

        regions_lay = QVBoxLayout(self._regions_box)
        regions_lay.addWidget(regions_hint)
        regions_lay.addWidget(self._regions_table)
        regions_lay.addLayout(reg_btns)

        self._als_lam = QDoubleSpinBox()
        self._als_lam.setDecimals(2)
        self._als_lam.setRange(1.0, 1e12)
        self._als_lam.setValue(1e4)

        self._als_p = QDoubleSpinBox()
        self._als_p.setDecimals(4)
        self._als_p.setRange(1e-6, 1.0)
        self._als_p.setValue(0.001)

        self._als_iter = QSpinBox()
        self._als_iter.setRange(1, 100)
        self._als_iter.setValue(10)

        form = QFormLayout()
        form.addRow("Method:", self._method)
        form.addRow("Polynomial degree:", self._degree)
        form.addRow(self._regions_box)
        form.addRow("ALS λ (smoothness):", self._als_lam)
        form.addRow("ALS p (asymmetry):", self._als_p)
        form.addRow("ALS iterations:", self._als_iter)

        lay = QVBoxLayout(self)
        lay.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        self._method.currentIndexChanged.connect(self._sync_fields)
        self._sync_fields()

    def _new_region_spin(self) -> QDoubleSpinBox:
        sb = QDoubleSpinBox()
        sb.setDecimals(6)
        sb.setRange(-1e12, 1e12)
        return sb

    def _add_region_row(self) -> None:
        r = self._regions_table.rowCount()
        self._regions_table.insertRow(r)
        lo = self._new_region_spin()
        hi = self._new_region_spin()
        lo.setValue(self._new_region_x_lo)
        hi.setValue(self._new_region_x_hi)
        self._regions_table.setCellWidget(r, 0, lo)
        self._regions_table.setCellWidget(r, 1, hi)

    def _remove_selected_regions(self) -> None:
        rows = sorted({idx.row() for idx in self._regions_table.selectedIndexes()}, reverse=True)
        for r in rows:
            self._regions_table.removeRow(r)

    def _sync_fields(self) -> None:
        poly = self._method.currentData() == "polynomial"
        self._degree.setEnabled(poly)
        self._regions_box.setEnabled(poly)
        self._als_lam.setEnabled(not poly)
        self._als_p.setEnabled(not poly)
        self._als_iter.setEnabled(not poly)

    def _collect_fit_regions(self) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for r in range(self._regions_table.rowCount()):
            w0 = self._regions_table.cellWidget(r, 0)
            w1 = self._regions_table.cellWidget(r, 1)
            if not isinstance(w0, QDoubleSpinBox) or not isinstance(w1, QDoubleSpinBox):
                continue
            lo, hi = float(w0.value()), float(w1.value())
            out.append((min(lo, hi), max(lo, hi)))
        return out

    def params(self) -> dict:
        return {
            "method": self._method.currentData(),
            "degree": int(self._degree.value()),
            "x_fit_regions": self._collect_fit_regions(),
            "als_lambda": float(self._als_lam.value()),
            "als_p": float(self._als_p.value()),
            "als_iterations": int(self._als_iter.value()),
        }


class ConvertToAbsAuDialog(QDialog):
    """
    Water–water / optional buffer–water references, pathlength, model path, water CSV,
    and per-dataset-folder cf/df search settings.
    """

    def __init__(
        self,
        spectrum_refs: list[SpectrumRef],
        dataset_folders: list[str],
        *,
        from_processed_step: bool = False,
        settings: QSettings | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Convert to Abs AU")
        self.resize(720, 520)
        self._refs = list(spectrum_refs)
        self._settings = settings
        self._ww_index = 0
        self._bw_index: int | None = None
        self._dataset_params: dict[str, dict] = {}

        lay = QVBoxLayout(self)
        intro = (
            "Water–water and buffer–water lists match the spectra listed in the archive tree "
            "(all slim HDF5 leaves). "
            "Checked samples in the tree, except the WW/BW you pick here, are converted; "
            "each dataset folder shares one cf/df search row."
            if not from_processed_step
            else
            "Water–water and buffer–water lists match every trace from the current pipeline step "
            "(the tree view). "
            "Checked traces, except the WW/BW you pick here, are converted; "
            "each table row is one output trace or dataset group from that step."
        )
        lay.addWidget(QLabel(intro))

        form = QFormLayout()
        self._ww_combo = QComboBox()
        self._bw_combo = QComboBox()
        self._bw_combo.addItem("(none)", -1)
        for i, ref in enumerate(self._refs):
            self._ww_combo.addItem(ref.legend_label or f"Trace {i + 1}", i)
            self._bw_combo.addItem(ref.legend_label or f"Trace {i + 1}", i)
        form.addRow("Water–water:", self._ww_combo)
        form.addRow("Buffer–water:", self._bw_combo)
        lay.addLayout(form)

        self._pathlen = QDoubleSpinBox()
        self._pathlen.setDecimals(4)
        self._pathlen.setRange(0.0001, 1e6)
        self._pathlen.setValue(23.0)
        self._pathlen.setSuffix(" µm")
        pl_row = QFormLayout()
        pl_row.addRow("Pathlength:", self._pathlen)
        lay.addLayout(pl_row)

        model_box = QGroupBox("Model spectrum (library AbsCoeff)")
        model_lay = QVBoxLayout(model_box)
        model_lay.addWidget(
            QLabel(
                "Optional: choose “No protein model” to fit only the water (and buffer) forward "
                "model to the WW-corrected spectrum, then apply §7 scaling to that curve."
            )
        )
        row_m = QHBoxLayout()
        self._model_combo = QComboBox()
        self._model_combo.addItem("— Select from library —", "")
        self._model_combo.addItem("(No protein model — water-only fit)", MODEL_COMBO_NO_PROTEIN)
        for e in load_model_entries(self._settings):
            fp = e.get("file_path", "")
            if not fp:
                continue
            self._model_combo.addItem(e.get("display_name", Path(fp).name), fp)
        self._model_combo.currentIndexChanged.connect(self._on_model_combo)
        self._model_path = QLineEdit()
        self._model_path.setPlaceholderText("Path to .rp.json (or Browse)")
        btn_model = QPushButton("Browse…")
        btn_model.clicked.connect(self._browse_model)
        row_m.addWidget(self._model_combo, stretch=1)
        row_m.addWidget(btn_model)
        model_lay.addLayout(row_m)
        model_lay.addWidget(self._model_path)
        lay.addWidget(model_box)

        water_box = QGroupBox("Water absorption coefficients (CSV)")
        water_lay = QGridLayout(water_box)
        self._water_path = QLineEdit()
        btn_w = QPushButton("Browse…")
        btn_w.clicked.connect(self._browse_water)
        water_lay.addWidget(QLabel("File:"), 0, 0)
        water_lay.addWidget(self._water_path, 0, 1)
        water_lay.addWidget(btn_w, 0, 2)
        self._water_x_col = QLineEdit("lambda [um]")
        self._water_y_col = QLineEdit("abs coeff [1/m]")
        self._water_x_col.setToolTip(
            "Exact CSV header. Wavenumber in cm⁻¹ is used as-is, or wavelength in µm "
            "(e.g. RedShift) is converted via σ (cm⁻¹) = 10⁴/λ — same as 10⁷/λ if λ were in nm, "
            "not 10⁷/λ with λ in µm."
        )
        self._water_y_col.setToolTip(
            "Exact CSV header for linear absorption α. Per µm or per m "
            "(e.g. “abs coeff [1/m]”) — per m is converted to per µm automatically."
        )
        water_lay.addWidget(QLabel("x column:"), 1, 0)
        water_lay.addWidget(self._water_x_col, 1, 1, 1, 2)
        water_lay.addWidget(QLabel("y column:"), 2, 0)
        water_lay.addWidget(self._water_y_col, 2, 1, 1, 2)
        lay.addWidget(water_box)

        lay.addWidget(
            QLabel(
                "Per-row search settings (checked samples that share a row use the same cf/df grid):"
            )
        )
        self._table = QTableWidget()
        self._table.setColumnCount(7)
        self._table.setHorizontalHeaderLabels(
            [
                "Dataset",
                "Nom. conc.",
                "Nom. displ.",
                "Conc ±%",
                "Displ ±%",
                "cf steps",
                "df steps",
            ]
        )
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._folder_rows: dict[str, dict[str, object]] = {}
        folders = sorted(set(dataset_folders))
        self._table.setRowCount(len(folders))
        for r, folder in enumerate(folders):
            name_item = QTableWidgetItem(folder)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(r, 0, name_item)

            c0 = QDoubleSpinBox()
            c0.setDecimals(6)
            c0.setRange(-1e9, 1e9)
            c0.setValue(1.0)
            d0 = QDoubleSpinBox()
            d0.setDecimals(6)
            d0.setRange(-1e9, 1e9)
            d0.setValue(0.72)
            cr = QDoubleSpinBox()
            cr.setDecimals(2)
            cr.setRange(0.0, 500.0)
            cr.setValue(50.0)
            dr = QDoubleSpinBox()
            dr.setDecimals(2)
            dr.setRange(0.0, 500.0)
            dr.setValue(30.0)
            ncf = QSpinBox()
            ncf.setRange(1, 500)
            ncf.setValue(120)
            ndf = QSpinBox()
            ndf.setRange(1, 500)
            ndf.setValue(120)
            self._table.setCellWidget(r, 1, c0)
            self._table.setCellWidget(r, 2, d0)
            self._table.setCellWidget(r, 3, cr)
            self._table.setCellWidget(r, 4, dr)
            self._table.setCellWidget(r, 5, ncf)
            self._table.setCellWidget(r, 6, ndf)
            self._folder_rows[folder] = {
                "conc": c0,
                "displ": d0,
                "conc_range": cr,
                "displ_range": dr,
                "n_cf": ncf,
                "n_df": ndf,
            }
        lay.addWidget(self._table)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        self._restore_convert_abs_au_settings()

    def _restore_convert_abs_au_settings(self) -> None:
        if self._settings is None:
            return
        s = self._settings
        s.beginGroup(_SETTINGS_CONVERT_ABS_AU_GROUP)
        model = s.value(_SETTINGS_MODEL_PATH, "", type=str)
        use_prot = s.value(_SETTINGS_USE_PROTEIN_MODEL, True)
        water = s.value(_SETTINGS_WATER_CSV_PATH, "", type=str)
        wx = s.value(_SETTINGS_WATER_X_COL, "", type=str)
        wy = s.value(_SETTINGS_WATER_Y_COL, "", type=str)
        s.endGroup()
        if isinstance(use_prot, str):
            use_prot = use_prot.lower() in ("1", "true", "yes")
        elif not isinstance(use_prot, bool):
            use_prot = bool(use_prot)

        self._model_combo.blockSignals(True)
        if not use_prot:
            for i in range(self._model_combo.count()):
                if self._model_combo.itemData(i) == MODEL_COMBO_NO_PROTEIN:
                    self._model_combo.setCurrentIndex(i)
                    break
            self._model_path.clear()
        elif model and Path(model).is_file():
            idx = 0
            for i in range(1, self._model_combo.count()):
                if self._model_combo.itemData(i) == model:
                    idx = i
                    break
            self._model_combo.setCurrentIndex(idx)
            self._model_path.setText(model)
        self._model_combo.blockSignals(False)

        if water and Path(water).is_file():
            self._water_path.setText(water)
        if wx:
            self._water_x_col.setText(wx)
        if wy:
            self._water_y_col.setText(wy)

    def _save_convert_abs_au_settings(self) -> None:
        if self._settings is None:
            return
        s = self._settings
        s.beginGroup(_SETTINGS_CONVERT_ABS_AU_GROUP)
        s.setValue(_SETTINGS_USE_PROTEIN_MODEL, self.use_protein_model)
        s.setValue(
            _SETTINGS_MODEL_PATH,
            self._model_path.text().strip() if self.use_protein_model else "",
        )
        s.setValue(_SETTINGS_WATER_CSV_PATH, self._water_path.text().strip())
        s.setValue(_SETTINGS_WATER_X_COL, self._water_x_col.text().strip())
        s.setValue(_SETTINGS_WATER_Y_COL, self._water_y_col.text().strip())
        s.endGroup()

    def _on_model_combo(self) -> None:
        path = self._model_combo.currentData()
        if path == MODEL_COMBO_NO_PROTEIN:
            self._model_path.clear()
        elif path:
            self._model_path.setText(str(path))

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Model spectrum",
            "",
            "Model (*.rp.json *.json);;All files (*.*)",
        )
        if path:
            self._model_path.setText(path)
            self._model_combo.setCurrentIndex(0)

    def _browse_water(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Water coefficients CSV",
            "",
            "CSV (*.csv);;All files (*.*)",
        )
        if path:
            self._water_path.setText(path)

    def _on_ok(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        ww_i = int(self._ww_combo.currentData())
        bw_raw = self._bw_combo.currentData()
        if bw_raw is None or int(bw_raw) < 0:
            bw_i = None
        else:
            bw_i = int(bw_raw)
        if bw_i is not None and bw_i == ww_i:
            QMessageBox.warning(self, "Convert to Abs AU", "Buffer–water must differ from water–water.")
            return
        if self.use_protein_model:
            mp = self._model_path.text().strip()
            if not mp or not Path(mp).is_file():
                QMessageBox.warning(self, "Convert to Abs AU", "Choose a valid model spectrum file.")
                return
        wp = self._water_path.text().strip()
        if not wp or not Path(wp).is_file():
            QMessageBox.warning(self, "Convert to Abs AU", "Choose a valid water coefficient CSV.")
            return
        if not self._folder_rows:
            QMessageBox.warning(
                self,
                "Convert to Abs AU",
                "No dataset folders with samples to convert.",
            )
            return
        self._ww_index = ww_i
        self._bw_index = bw_i
        self._dataset_params = {}
        for folder, w in self._folder_rows.items():
            c0 = w["conc"]
            d0 = w["displ"]
            cr = w["conc_range"]
            dr = w["displ_range"]
            ncf = w["n_cf"]
            ndf = w["n_df"]
            self._dataset_params[folder] = {
                "concentration": float(c0.value()),  # type: ignore[union-attr]
                "displacement": float(d0.value()),  # type: ignore[union-attr]
                "conc_range_percent": float(cr.value()),  # type: ignore[union-attr]
                "displ_range_percent": float(dr.value()),  # type: ignore[union-attr]
                "cf_iterations": int(ncf.value()),  # type: ignore[union-attr]
                "df_iterations": int(ndf.value()),  # type: ignore[union-attr]
            }
        self._save_convert_abs_au_settings()
        self.accept()

    def spectrum_ref_at(self, index: int) -> SpectrumRef:
        return self._refs[index]

    @property
    def ww_choice_index(self) -> int:
        return self._ww_index

    @property
    def bw_choice_index(self) -> int | None:
        return self._bw_index

    @property
    def pathlength_um(self) -> float:
        return float(self._pathlen.value())

    @property
    def use_protein_model(self) -> bool:
        return self._model_combo.currentData() != MODEL_COMBO_NO_PROTEIN

    @property
    def model_path(self) -> str:
        return self._model_path.text().strip()

    @property
    def water_csv_path(self) -> str:
        return self._water_path.text().strip()

    @property
    def water_x_column(self) -> str:
        return self._water_x_col.text().strip() or "lambda [um]"

    @property
    def water_y_column(self) -> str:
        return self._water_y_col.text().strip() or "abs coeff [1/m]"

    @property
    def dataset_fit_params(self) -> dict[str, dict]:
        return self._dataset_params
