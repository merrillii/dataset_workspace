"""Main window: menu bar, archive tree, and matplotlib plot."""

from __future__ import annotations

import logging
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

# PySide6 must initialize before matplotlib's Qt backend (FigureCanvasQTAgg) or Windows can
# raise ImportError: DLL load failed while importing QtCore (wrong DLL init order).
from PySide6.QtCore import QPoint, Qt, QSettings, QTimer
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QBrush,
    QColor,
    QGuiApplication,
    QPalette,
    QScreen,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedLayout,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

import matplotlib as mpl
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from .h5_large_reader import H5LargeReadError, read_plot_xy_from_zip_member
from .metric_dialogs import AucRangeDialog, MetricResultsDialog
from .model_spectrum_dialogs import ManageModelSpectraDialog
from .spectral_dialogs import (
    BaselineDialog,
    ConvertToAbsAuDialog,
    CropRangeDialog,
    DerivativeDialog,
    InterpolateSpacingDialog,
    NormalizeDialog,
    SmoothDialog,
    DivideOrderDialog,
    SubtractFromAllDialog,
    SubtractOrderDialog,
    SubtractScaledDialog,
)
from .spectral_metrics import MetricError, auc_in_range
from .spectral_pipeline import (
    OPERATION_ABS,
    OPERATION_AVERAGE,
    OPERATION_AVERAGE_REPLICATES,
    OPERATION_STDDEV,
    OPERATION_BASELINE,
    OPERATION_DERIVATIVE,
    OPERATION_DIVIDE_TWO,
    OPERATION_NORMALIZE,
    OPERATION_ORIGINAL,
    OPERATION_SMOOTH,
    OPERATION_CROP,
    OPERATION_CONVERT_ABS_AU,
    OPERATION_INTERPOLATE,
    OPERATION_SUBTRACT_FROM_ALL,
    OPERATION_SUBTRACT_SCALED,
    OPERATION_SUBTRACT_TWO,
    PipelineState,
    PipelineStep,
    SpectrumRef,
    SpectralPipelineError,
    load_xy_for_ref,
    spectrum_refs_same_operand,
    run_average_replicates_by_dataset_step,
    run_convert_abs_au_step,
    run_abs_step,
    run_average_step,
    run_stddev_step,
    run_baseline_step,
    run_crop_step,
    run_interpolate_step,
    run_derivative_step,
    run_divide_step,
    run_normalize_step,
    run_smooth_step,
    run_subtract_from_all_step,
    run_subtract_scaled_step,
    run_subtract_step,
)
from .workspace_io import WorkspaceIOError, load_workspace_bundle, save_workspace_bundle
from .zip_catalog import AggregateArchive, build_aggregate_catalog

ROLE_SLIM_H5_PATH = Qt.ItemDataRole.UserRole
ROLE_LEGEND_LABEL = Qt.ItemDataRole.UserRole + 1
ROLE_PRIOR_STEP_INDEX = Qt.ItemDataRole.UserRole + 2
ROLE_PRIOR_SERIES_INDEX = Qt.ItemDataRole.UserRole + 3
ROLE_DATASET_FOLDER = Qt.ItemDataRole.UserRole + 4
ROLE_OPERAND_SERIES_INDEX = Qt.ItemDataRole.UserRole + 5

logger = logging.getLogger(__name__)

PLOT_X_AXIS_LABEL = "Wavenumbers (cm-1)"
PLOT_Y_AXIS_LABEL_DIFF = "diff-AU"
PLOT_Y_AXIS_LABEL_ABS = "Abs AU"

_RECENT_FILES_MAX = 4
_SETTINGS_RECENT_GROUP = "MainWindow"
_SETTINGS_RECENT_KEY = "recentZip{}"
# Cap in-memory plot curves so opening huge archives cannot grow RAM without bound.
_PLOT_XY_CACHE_MAX_MEMBERS = 512


def _check_state_to_int(state: Qt.CheckState) -> int:
    """PySide6 CheckState is an enum; persist .value for snapshots."""
    v = getattr(state, "value", state)
    return int(v)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Dataset Workspace")
        self.resize(1200, 700)

        self._archive_path: Path | None = None
        self._catalog: AggregateArchive | None = None
        # Stable dataset (color-key) → matplotlib color; survives across breadcrumb steps.
        self._dataset_plot_colors: dict[str, object] = {}
        self._pipeline = PipelineState()
        # Check states for the full archive tree (Original step); restored when returning to Original.
        self._original_tree_check_state: dict[str, int] = {}
        self._placement_checked = False
        # Replicate x/y keyed by zip inner path; avoids re-extracting HDF5 on every tree toggle.
        self._plot_xy_cache_by_member: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = (
            OrderedDict()
        )
        self._plot_xy_cache_archive_key: tuple[str, int] | None = None

        self._plot_timer = QTimer(self)
        self._plot_timer.setSingleShot(True)
        self._plot_timer.timeout.connect(self._refresh_plot)

        self._setup_menu()
        self._setup_central()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if not self._placement_checked:
            self._placement_checked = True
            # After the first show, frame geometry is reliable on Windows (size/position to work area).
            QTimer.singleShot(0, self._ensure_initial_screen_fit)

    def _screen_for_window(self) -> QScreen | None:
        """Screen that should own this window: under center, else any intersection, else primary."""
        frame = self.frameGeometry()
        screen = QGuiApplication.screenAt(frame.center())
        if screen is not None:
            return screen
        for s in QGuiApplication.screens():
            if s.availableGeometry().intersects(frame):
                return s
        return QGuiApplication.primaryScreen()

    def _ensure_initial_screen_fit(self) -> None:
        """Size the window to the monitor work area (excludes taskbar) and keep the frame inside it."""
        screen = self._screen_for_window()
        if screen is None:
            return
        ag = screen.availableGeometry()
        for _ in range(2):
            frame = self.frameGeometry()
            cw, ch = self.width(), self.height()
            frame_mw = frame.width() - cw
            frame_mh = frame.height() - ch
            new_w = max(1, ag.width() - frame_mw)
            new_h = max(1, ag.height() - frame_mh)
            self.resize(new_w, new_h)
        frame = self.frameGeometry()
        self.move(self.pos() + QPoint(ag.left() - frame.left(), ag.top() - frame.top()))
        frame = self.frameGeometry()
        x = max(ag.left(), min(frame.x(), ag.right() - frame.width()))
        y = max(ag.top(), min(frame.y(), ag.bottom() - frame.height()))
        self.move(x, y)

    def _setup_menu(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        open_action = QAction("&Open…", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._on_open_archive)
        file_menu.addAction(open_action)
        save_ws_action = QAction("Save &Workspace…", self)
        save_ws_action.setShortcut("Ctrl+Shift+S")
        save_ws_action.triggered.connect(self._on_save_workspace)
        file_menu.addAction(save_ws_action)
        open_ws_action = QAction("Open Wor&kspace…", self)
        open_ws_action.setShortcut("Ctrl+Shift+O")
        open_ws_action.triggered.connect(self._on_open_workspace)
        file_menu.addAction(open_ws_action)
        self._act_manage_model_spectra = QAction("Manage &model spectra…", self)
        self._act_manage_model_spectra.triggered.connect(self._on_tool_manage_model_spectra)
        file_menu.addAction(self._act_manage_model_spectra)
        file_menu.addSeparator()

        self._recent_menu = QMenu("Open &Recent", self)
        self._recent_actions: list[QAction] = []
        for _ in range(_RECENT_FILES_MAX):
            act = QAction(self)
            act.setVisible(False)
            act.triggered.connect(self._on_recent_file_action)
            self._recent_menu.addAction(act)
            self._recent_actions.append(act)
        file_menu.addMenu(self._recent_menu)
        self._refresh_recent_menu_actions()

        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        processing_menu = menubar.addMenu("&Processing")
        self._remove_last_action = QAction("Remove &last operation", self)
        self._remove_last_action.triggered.connect(self._on_remove_last_operation)
        processing_menu.addAction(self._remove_last_action)
        reset_pipe_action = QAction("&Reset processing pipeline", self)
        reset_pipe_action.triggered.connect(self._on_reset_pipeline)
        processing_menu.addAction(reset_pipe_action)

        view_menu = menubar.addMenu("&View")
        self._view_scale_group = QActionGroup(self)
        self._view_scale_group.setExclusive(True)
        self._act_view_common_scale = QAction("Common &Scale", self)
        self._act_view_common_scale.setCheckable(True)
        self._act_view_common_scale.setChecked(True)
        self._act_view_full_scale = QAction("&Full Scale", self)
        self._act_view_full_scale.setCheckable(True)
        self._act_view_full_scale.setToolTip(
            "Normalize each trace to its peak (maximum absolute y); common x-axis."
        )
        self._view_scale_group.addAction(self._act_view_common_scale)
        self._view_scale_group.addAction(self._act_view_full_scale)
        view_menu.addAction(self._act_view_common_scale)
        view_menu.addAction(self._act_view_full_scale)
        self._view_scale_group.triggered.connect(lambda _a: self._schedule_refresh_plot())
        view_menu.addSeparator()
        self._act_view_show_markers = QAction("Show &Markers", self)
        self._act_view_show_markers.setCheckable(True)
        self._act_view_show_markers.setChecked(True)
        self._act_view_show_markers.setToolTip(
            "Draw a marker at each datapoint (in addition to the connecting line)."
        )
        self._act_view_show_markers.triggered.connect(lambda _c: self._schedule_refresh_plot())
        view_menu.addAction(self._act_view_show_markers)

        tools_menu = menubar.addMenu("&Tools")
        self._act_subtract_two = QAction("Subtract &Two…", self)
        self._act_subtract_two.triggered.connect(self._on_tool_subtract_two)
        tools_menu.addAction(self._act_subtract_two)
        self._act_subtract_scaled = QAction("Subtract scaled &reference…", self)
        self._act_subtract_scaled.triggered.connect(self._on_tool_subtract_scaled)
        tools_menu.addAction(self._act_subtract_scaled)
        self._act_divide_two = QAction("Divide &Two…", self)
        self._act_divide_two.triggered.connect(self._on_tool_divide_two)
        tools_menu.addAction(self._act_divide_two)
        self._act_subtract_from_all = QAction("Subtract from &All…", self)
        self._act_subtract_from_all.triggered.connect(self._on_tool_subtract_from_all)
        tools_menu.addAction(self._act_subtract_from_all)
        self._act_smooth = QAction("&Smooth…", self)
        self._act_smooth.triggered.connect(self._on_tool_smooth)
        tools_menu.addAction(self._act_smooth)
        self._act_derivative = QAction("&Derivative…", self)
        self._act_derivative.triggered.connect(self._on_tool_derivative)
        tools_menu.addAction(self._act_derivative)
        self._act_abs = QAction("A&bsolute value", self)
        self._act_abs.triggered.connect(self._on_tool_abs)
        tools_menu.addAction(self._act_abs)
        self._act_normalize = QAction("&Normalize…", self)
        self._act_normalize.triggered.connect(self._on_tool_normalize)
        tools_menu.addAction(self._act_normalize)
        self._act_baseline = QAction("&Baseline…", self)
        self._act_baseline.triggered.connect(self._on_tool_baseline)
        tools_menu.addAction(self._act_baseline)
        self._act_crop = QAction("&Crop x range…", self)
        self._act_crop.triggered.connect(self._on_tool_crop)
        tools_menu.addAction(self._act_crop)
        self._act_interpolate = QAction("&Interpolate…", self)
        self._act_interpolate.triggered.connect(self._on_tool_interpolate)
        tools_menu.addAction(self._act_interpolate)
        self._act_average = QAction("&Average…", self)
        self._act_average.triggered.connect(self._on_tool_average)
        tools_menu.addAction(self._act_average)
        self._act_stddev = QAction("Std&Dev…", self)
        self._act_stddev.triggered.connect(self._on_tool_stddev)
        tools_menu.addAction(self._act_stddev)
        self._act_average_replicates = QAction("Average &Replicates…", self)
        self._act_average_replicates.triggered.connect(self._on_tool_average_replicates)
        tools_menu.addAction(self._act_average_replicates)
        tools_menu.addSeparator()
        self._act_convert_abs_au = QAction("Convert to &Abs AU…", self)
        self._act_convert_abs_au.triggered.connect(self._on_tool_convert_abs_au)
        tools_menu.addAction(self._act_convert_abs_au)

        metrics_menu = menubar.addMenu("&Metrics")
        self._act_metric_auc = QAction("&Measure AUC…", self)
        self._act_metric_auc.triggered.connect(self._on_metric_measure_auc)
        metrics_menu.addAction(self._act_metric_auc)

        help_menu = menubar.addMenu("&Help")
        about_action = QAction("&About", self)
        about_action.triggered.connect(self._on_about)
        help_menu.addAction(about_action)

    def _setup_central(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Archive"])
        self._tree.setMinimumWidth(220)
        self._tree.itemChanged.connect(self._on_tree_item_changed)
        splitter.addWidget(self._tree)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 4, 4, 4)

        self._breadcrumb_bar = QWidget()
        self._breadcrumb_layout = QHBoxLayout(self._breadcrumb_bar)
        self._breadcrumb_layout.setContentsMargins(0, 0, 0, 4)
        self._breadcrumb_layout.setSpacing(4)
        right_layout.addWidget(self._breadcrumb_bar)

        self._figure = Figure(layout="constrained")
        self._ax = self._figure.add_subplot(111)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._canvas.customContextMenuRequested.connect(self._on_plot_context_menu)
        self._toolbar = NavigationToolbar2QT(self._canvas, right)
        right_layout.addWidget(self._toolbar)
        right_layout.addWidget(self._canvas, stretch=1)

        self._plot_status = QLabel("Open a zip archive from File → Open…")
        self._plot_status.setWordWrap(True)
        self._plot_status.setMinimumHeight(48)
        self._apply_plot_status_style(muted=True)
        right_layout.addWidget(self._plot_status)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 920])

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        self.setCentralWidget(central)

        self._tree.clear()
        self._rebuild_breadcrumbs()
        self._rebuild_tree()

    def _apply_plot_status_style(self, *, muted: bool = False, error: bool = False) -> None:
        if error:
            self._plot_status.setStyleSheet(
                "color: #b71c1c; background-color: #ffebee; padding: 8px; "
                "font-weight: bold; border-radius: 4px;"
            )
        elif muted:
            self._plot_status.setStyleSheet("color: palette(mid); padding: 6px;")
        else:
            self._plot_status.setStyleSheet("color: palette(windowText); padding: 6px;")

    def _checkable_flags(self) -> Qt.ItemFlag:
        return (
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsUserCheckable
            | Qt.ItemFlag.ItemIsAutoTristate
        )

    def _recent_paths_from_settings(self) -> list[str]:
        settings = QSettings()
        settings.beginGroup(_SETTINGS_RECENT_GROUP)
        out: list[str] = []
        for i in range(_RECENT_FILES_MAX):
            v = settings.value(_SETTINGS_RECENT_KEY.format(i), "")
            if isinstance(v, str) and v.strip():
                out.append(v.strip())
        settings.endGroup()
        return out

    def _save_recent_paths(self, paths: list[str]) -> None:
        settings = QSettings()
        settings.beginGroup(_SETTINGS_RECENT_GROUP)
        for i in range(_RECENT_FILES_MAX):
            settings.setValue(_SETTINGS_RECENT_KEY.format(i), paths[i] if i < len(paths) else "")
        settings.endGroup()

    def _push_recent_file(self, path: Path) -> None:
        resolved = str(path.resolve())
        cur = self._recent_paths_from_settings()
        cur = [p for p in cur if Path(p).resolve() != Path(resolved)]
        cur.insert(0, resolved)
        self._save_recent_paths(cur[:_RECENT_FILES_MAX])

    def _refresh_recent_menu_actions(self) -> None:
        paths = self._recent_paths_from_settings()
        self._recent_menu.setEnabled(bool(paths))
        for i, act in enumerate(self._recent_actions):
            if i < len(paths):
                p = Path(paths[i])
                act.setText(p.name)
                act.setToolTip(str(p))
                act.setData(paths[i])
                act.setVisible(True)
            else:
                act.setVisible(False)
                act.setData(None)
                act.setText("")
                act.setToolTip("")

    def _try_open_archive_path(self, path: Path, *, remember_recent: bool) -> bool:
        path = path.expanduser()
        if not path.is_file():
            QMessageBox.warning(self, "Open archive", f"File not found:\n{path}")
            return False
        path = path.resolve()
        try:
            catalog = build_aggregate_catalog(path)
        except zipfile.BadZipFile as e:
            QMessageBox.warning(self, "Open archive", f"Not a valid zip file:\n{e}")
            return False
        except OSError as e:
            QMessageBox.warning(self, "Open archive", f"Could not read file:\n{e}")
            return False

        self._archive_path = path
        self._catalog = catalog
        self._dataset_plot_colors.clear()
        self._original_tree_check_state.clear()
        self._pipeline.reset_to_original()
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        if remember_recent:
            self._push_recent_file(path)
            self._refresh_recent_menu_actions()
        self._save_last_workspace_directory(path)
        return True

    def _on_open_archive(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open aggregate zip",
            self._last_workspace_directory(),
            "Zip archives (*.zip);;All files (*.*)",
        )
        if not path_str:
            return
        self._try_open_archive_path(Path(path_str), remember_recent=True)

    def _on_save_workspace(self) -> None:
        if self._archive_path is None or not self._archive_path.is_file():
            QMessageBox.information(
                self,
                "Save Workspace",
                "Open an aggregate zip archive before saving a workspace.",
            )
            return
        if self._pipeline.active_step_index == 0:
            self._capture_original_tree_check_state()

        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Save workspace",
            "",
            "Dataset workspace (*.dsw);;Zip archives (*.zip);;All files (*.*)",
        )
        if not path_str:
            return
        dest = Path(path_str)
        try:
            save_workspace_bundle(
                dest,
                archive_path=self._archive_path,
                pipeline=self._pipeline,
                original_tree_check_state=dict(self._original_tree_check_state),
            )
        except WorkspaceIOError as e:
            QMessageBox.warning(self, "Save Workspace", str(e))
        except OSError as e:
            QMessageBox.warning(self, "Save Workspace", f"Could not write file:\n{e}")

    def _on_open_workspace(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open workspace",
            "",
            "Dataset workspace (*.dsw);;Zip archives (*.zip);;All files (*.*)",
        )
        if not path_str:
            return
        try:
            loaded = load_workspace_bundle(Path(path_str))
        except WorkspaceIOError as e:
            QMessageBox.warning(self, "Open Workspace", str(e))
            return

        try:
            catalog = build_aggregate_catalog(loaded.extracted_archive_path)
        except zipfile.BadZipFile as e:
            QMessageBox.warning(
                self,
                "Open Workspace",
                f"Embedded source archive is not a valid zip:\n{e}",
            )
            return
        except OSError as e:
            QMessageBox.warning(
                self,
                "Open Workspace",
                f"Could not read embedded archive:\n{e}",
            )
            return

        self._archive_path = loaded.extracted_archive_path
        self._catalog = catalog
        self._dataset_plot_colors.clear()
        self._pipeline = loaded.pipeline
        self._original_tree_check_state = dict(loaded.original_tree_check_state)
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        self._plot_status.setText("")
        self._apply_plot_status_style()

    def _on_recent_file_action(self) -> None:
        act = self.sender()
        if not isinstance(act, QAction):
            return
        data = act.data()
        if not isinstance(data, str) or not data:
            return
        self._try_open_archive_path(Path(data), remember_recent=True)

    def _is_original_context(self) -> bool:
        return self._pipeline.active_step.operation_id == OPERATION_ORIGINAL

    def _capture_original_tree_check_state(self) -> None:
        """Save archive tree checkmarks while Original is still active (call before switching away)."""
        if self._catalog is None:
            return
        root = self._tree.topLevelItem(0)
        if root is None:
            return
        snap: dict[str, int] = {}
        snap["__root__"] = _check_state_to_int(root.checkState(0))
        for i in range(root.childCount()):
            d_item = root.child(i)
            if d_item.childCount() == 0:
                continue
            folder = d_item.data(0, ROLE_DATASET_FOLDER)
            if isinstance(folder, str) and folder:
                snap[f"dataset:{folder}"] = _check_state_to_int(d_item.checkState(0))
            for j in range(d_item.childCount()):
                leaf = d_item.child(j)
                path = leaf.data(0, ROLE_SLIM_H5_PATH)
                if isinstance(path, str) and path:
                    snap[f"rep:{path}"] = _check_state_to_int(leaf.checkState(0))
        self._original_tree_check_state = snap

    def _apply_original_tree_check_state(self) -> None:
        """Restore checkmarks after rebuilding the full archive tree."""
        snap = self._original_tree_check_state
        if not snap:
            return
        root = self._tree.topLevelItem(0)
        if root is None:
            return
        if "__root__" in snap:
            root.setCheckState(0, Qt.CheckState(snap["__root__"]))
        for i in range(root.childCount()):
            d_item = root.child(i)
            if d_item.childCount() == 0:
                continue
            folder = d_item.data(0, ROLE_DATASET_FOLDER)
            if isinstance(folder, str):
                key = f"dataset:{folder}"
                if key in snap:
                    d_item.setCheckState(0, Qt.CheckState(snap[key]))
            for j in range(d_item.childCount()):
                leaf = d_item.child(j)
                path = leaf.data(0, ROLE_SLIM_H5_PATH)
                if isinstance(path, str):
                    rkey = f"rep:{path}"
                    if rkey in snap:
                        leaf.setCheckState(0, Qt.CheckState(snap[rkey]))

    def _snapshot_archive_checks_if_on_original(self) -> None:
        """Call before leaving the Original pipeline step (tools that append a new step)."""
        if self._pipeline.active_step_index == 0:
            self._capture_original_tree_check_state()

    def _make_breadcrumb_widget(self, i: int, step: PipelineStep) -> QWidget:
        """One breadcrumb control; last step (when removable) gets a corner × overlay."""
        steps = self._pipeline.steps
        show_remove = len(steps) > 1 and i == len(steps) - 1

        btn = QPushButton(step.breadcrumb_label)
        btn.setFlat(True)
        btn.setAutoDefault(False)
        btn.setDefault(False)
        btn.setProperty("step_index", i)
        btn.clicked.connect(self._on_breadcrumb_clicked)
        if i == self._pipeline.active_step_index:
            f = btn.font()
            f.setBold(True)
            btn.setFont(f)

        if not show_remove:
            return btn

        outer = QWidget()
        stack = QStackedLayout(outer)
        stack.setStackingMode(QStackedLayout.StackingMode.StackAll)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.addWidget(btn)

        overlay = QWidget()
        ol = QHBoxLayout(overlay)
        ol.setContentsMargins(2, 0, 4, 0)
        ol.setSpacing(0)
        pass_through = QWidget()
        pass_through.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        pass_through.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        ol.addWidget(pass_through, stretch=1)
        xbtn = QToolButton()
        xbtn.setText("×")
        xbtn.setToolTip("Remove this step")
        xbtn.setAutoRaise(True)
        xbtn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        xbtn.setFixedSize(18, 18)
        xbtn.setStyleSheet(
            "QToolButton { color: palette(mid); border: none; font-size: 14px; font-weight: bold; }"
            "QToolButton:hover { color: palette(windowText); }"
        )
        xbtn.clicked.connect(self._on_breadcrumb_remove_last_clicked)
        ol.addWidget(xbtn, alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        stack.addWidget(overlay)
        return outer

    def _rebuild_breadcrumbs(self) -> None:
        while self._breadcrumb_layout.count():
            item = self._breadcrumb_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        steps = self._pipeline.steps
        for i, step in enumerate(steps):
            if i > 0:
                sep = QLabel("›")
                sep.setStyleSheet("color: palette(mid);")
                self._breadcrumb_layout.addWidget(sep)
            self._breadcrumb_layout.addWidget(self._make_breadcrumb_widget(i, step))
        self._breadcrumb_layout.addStretch(1)
        self._remove_last_action.setEnabled(len(self._pipeline.steps) > 1)

    def _on_breadcrumb_clicked(self) -> None:
        btn = self.sender()
        if not isinstance(btn, QPushButton):
            return
        idx = btn.property("step_index")
        if not isinstance(idx, int):
            return
        if not (0 <= idx < len(self._pipeline.steps)):
            return
        if self._pipeline.active_step_index == 0 and idx != 0:
            self._capture_original_tree_check_state()
        self._pipeline.active_step_index = idx
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()

    def _on_breadcrumb_remove_last_clicked(self) -> None:
        self._on_remove_last_operation()

    def _rebuild_tree(self) -> None:
        if self._is_original_context():
            self._rebuild_tree_full_archive()
        else:
            self._rebuild_tree_operand_sources(self._pipeline.active_step)

    def _rebuild_tree_full_archive(self) -> None:
        self._tree.blockSignals(True)
        self._tree.clear()
        if self._catalog is None:
            self._tree.blockSignals(False)
            return

        root = QTreeWidgetItem(self._tree, [self._catalog.root_display_name])
        root.setFlags(self._checkable_flags())
        root.setCheckState(0, Qt.CheckState.Checked)

        if not self._catalog.datasets:
            hint = QTreeWidgetItem(root, ["(no matching datasets)"])
            hint.setFlags(Qt.ItemFlag.NoItemFlags)
        else:
            for ds in self._catalog.datasets:
                d_item = QTreeWidgetItem(root, [ds.display_label])
                d_item.setFlags(self._checkable_flags())
                d_item.setData(0, ROLE_DATASET_FOLDER, ds.folder_name)
                d_item.setCheckState(0, Qt.CheckState.Checked)
                for rep in ds.replicates:
                    r_item = QTreeWidgetItem(d_item, [rep.name])
                    r_item.setFlags(self._checkable_flags())
                    r_item.setCheckState(0, Qt.CheckState.Checked)
                    r_item.setData(0, ROLE_SLIM_H5_PATH, rep.slim_h5_inner_path)
                    r_item.setData(
                        0,
                        ROLE_LEGEND_LABEL,
                        f"{ds.folder_name} / {rep.name}",
                    )

        self._tree.expandAll()
        self._apply_original_tree_check_state()
        self._tree.blockSignals(False)

    def _ensure_operand_checks(self, step: PipelineStep) -> None:
        n = len(step.cached_series)
        if len(step.operand_series_checked) != n:
            step.operand_series_checked = [True] * n

    def _rebuild_tree_operand_sources(self, step: PipelineStep) -> None:
        self._tree.blockSignals(True)
        self._tree.clear()
        title = f"Inputs — {step.breadcrumb_label}"
        root = QTreeWidgetItem(self._tree, [title])
        root.setFlags(self._checkable_flags())
        if (
            step.operation_id in (OPERATION_AVERAGE_REPLICATES, OPERATION_CONVERT_ABS_AU)
            and step.cached_series
        ):
            # One tree row per output trace; input_refs may list more operands than traces.
            self._ensure_operand_checks(step)
            n = len(step.cached_series)
            labels = step.cached_series_labels
            if len(labels) != n:
                labels = [f"{step.breadcrumb_label} ({i + 1})" for i in range(n)]
            for i in range(n):
                label = labels[i]
                leaf = QTreeWidgetItem(root, [label])
                leaf.setFlags(self._checkable_flags())
                leaf.setData(0, ROLE_OPERAND_SERIES_INDEX, i)
                chk = (
                    Qt.CheckState.Checked
                    if (i < len(step.operand_series_checked) and step.operand_series_checked[i])
                    else Qt.CheckState.Unchecked
                )
                leaf.setCheckState(0, chk)
                leaf.setData(0, ROLE_SLIM_H5_PATH, None)
                leaf.setData(0, ROLE_LEGEND_LABEL, label)
                leaf.setData(0, ROLE_PRIOR_STEP_INDEX, None)
                leaf.setData(0, ROLE_PRIOR_SERIES_INDEX, None)
            self._update_operand_root_check_state(tree_signals_already_blocked=True)
        elif not step.input_refs:
            root.setCheckState(0, Qt.CheckState.Unchecked)
            hint = QTreeWidgetItem(root, ["(no operand references)"])
            hint.setFlags(Qt.ItemFlag.NoItemFlags)
        else:
            self._ensure_operand_checks(step)
            for i, ref in enumerate(step.input_refs):
                label = ref.legend_label or "(spectrum)"
                leaf = QTreeWidgetItem(root, [label])
                leaf.setFlags(self._checkable_flags())
                leaf.setData(0, ROLE_OPERAND_SERIES_INDEX, i)
                chk = (
                    Qt.CheckState.Checked
                    if (i < len(step.operand_series_checked) and step.operand_series_checked[i])
                    else Qt.CheckState.Unchecked
                )
                leaf.setCheckState(0, chk)
                if ref.zip_inner_path is not None:
                    leaf.setData(0, ROLE_SLIM_H5_PATH, ref.zip_inner_path)
                    leaf.setData(0, ROLE_LEGEND_LABEL, ref.legend_label)
                    leaf.setData(0, ROLE_PRIOR_STEP_INDEX, None)
                    leaf.setData(0, ROLE_PRIOR_SERIES_INDEX, None)
                else:
                    leaf.setData(0, ROLE_SLIM_H5_PATH, None)
                    leaf.setData(0, ROLE_LEGEND_LABEL, ref.legend_label)
                    leaf.setData(0, ROLE_PRIOR_STEP_INDEX, ref.prior_step_index)
                    leaf.setData(0, ROLE_PRIOR_SERIES_INDEX, ref.prior_series_index)
            self._update_operand_root_check_state(tree_signals_already_blocked=True)
        self._tree.expandAll()
        self._tree.blockSignals(False)

    def _sync_operand_checks_from_tree(self) -> None:
        if self._is_original_context():
            return
        step = self._pipeline.active_step
        n = len(step.cached_series)
        if n == 0:
            return
        self._ensure_operand_checks(step)
        root = self._tree.topLevelItem(0)
        if root is None:
            return
        for i in range(root.childCount()):
            child = root.child(i)
            idx = child.data(0, ROLE_OPERAND_SERIES_INDEX)
            if not isinstance(idx, int) or not (0 <= idx < n):
                continue
            step.operand_series_checked[idx] = child.checkState(0) == Qt.CheckState.Checked

    def _update_operand_root_check_state(self, *, tree_signals_already_blocked: bool = False) -> None:
        if self._is_original_context():
            return
        step = self._pipeline.active_step
        root = self._tree.topLevelItem(0)
        if root is None or not step.input_refs:
            return
        n_leaves = 0
        n_checked = 0
        for i in range(root.childCount()):
            child = root.child(i)
            if not isinstance(child.data(0, ROLE_OPERAND_SERIES_INDEX), int):
                continue
            n_leaves += 1
            if child.checkState(0) == Qt.CheckState.Checked:
                n_checked += 1
        if n_leaves == 0:
            return
        if not tree_signals_already_blocked:
            self._tree.blockSignals(True)
        try:
            if n_checked == n_leaves:
                root.setCheckState(0, Qt.CheckState.Checked)
            elif n_checked == 0:
                root.setCheckState(0, Qt.CheckState.Unchecked)
            else:
                root.setCheckState(0, Qt.CheckState.PartiallyChecked)
        finally:
            if not tree_signals_already_blocked:
                self._tree.blockSignals(False)

    def _on_remove_last_operation(self) -> None:
        if len(self._pipeline.steps) <= 1:
            return
        self._pipeline.steps.pop()
        if self._pipeline.active_step_index >= len(self._pipeline.steps):
            self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()

    def _on_reset_pipeline(self) -> None:
        self._original_tree_check_state.clear()
        if self._archive_path is None and self._catalog is None:
            self._pipeline.reset_to_original()
            self._rebuild_breadcrumbs()
            self._rebuild_tree()
            self._schedule_refresh_plot()
            return
        self._pipeline.reset_to_original()
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()

    def _prepare_tool_branch(self) -> bool:
        """If active step is not last, confirm truncating later steps."""
        if self._pipeline.is_at_last_step():
            return True
        tail = len(self._pipeline.steps) - 1 - self._pipeline.active_step_index
        r = QMessageBox.question(
            self,
            "Replace later steps?",
            f"The selected step is not the last. Applying a tool will discard {tail} "
            "operation(s) after it and append from the current step. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if r != QMessageBox.StandardButton.Yes:
            return False
        self._pipeline.truncate_after(self._pipeline.active_step_index)
        self._rebuild_breadcrumbs()
        return True

    def _refs_from_active_output(self) -> list[SpectrumRef] | None:
        """SpectrumRefs for checked traces in the active step (follow-on tools)."""
        idx = self._pipeline.active_step_index
        step = self._pipeline.steps[idx]
        if not step.cached_series:
            return None
        self._ensure_operand_checks(step)
        n = len(step.cached_series)
        labels = step.cached_series_labels
        if len(labels) != n:
            labels = [f"{step.breadcrumb_label} ({i + 1})" for i in range(n)]
        return [
            SpectrumRef(
                legend_label=labels[i],
                prior_step_index=idx,
                prior_series_index=i,
            )
            for i in range(n)
            if step.operand_series_checked[i]
        ]

    def _checked_zip_refs_from_tree(self) -> list[SpectrumRef]:
        items = self._visible_replicate_items()
        return [
            SpectrumRef(
                legend_label=str(item.data(0, ROLE_LEGEND_LABEL) or ""),
                zip_inner_path=str(item.data(0, ROLE_SLIM_H5_PATH)),
            )
            for item in items
        ]

    def _checked_refs_by_dataset(self) -> list[tuple[str, list[SpectrumRef]]]:
        """Archive tree order: (dataset folder name e.g. _SB.00002, checked replicates)."""
        root = self._tree.topLevelItem(0)
        if root is None:
            return []
        groups: list[tuple[str, list[SpectrumRef]]] = []
        for i in range(root.childCount()):
            d_item = root.child(i)
            if d_item.childCount() == 0:
                continue
            folder = d_item.data(0, ROLE_DATASET_FOLDER)
            if not isinstance(folder, str) or not folder:
                continue
            refs: list[SpectrumRef] = []
            for j in range(d_item.childCount()):
                leaf = d_item.child(j)
                path = leaf.data(0, ROLE_SLIM_H5_PATH)
                if not path:
                    continue
                if not self._should_plot_leaf(leaf):
                    continue
                lab = leaf.data(0, ROLE_LEGEND_LABEL) or str(path)
                refs.append(
                    SpectrumRef(legend_label=str(lab), zip_inner_path=str(path))
                )
            if refs:
                groups.append((folder, refs))
        return groups

    def _all_zip_spectrum_refs_from_archive_tree(self) -> list[SpectrumRef]:
        """Every slim HDF5 leaf under the archive tree (checked or not), in tree order."""
        root = self._tree.topLevelItem(0)
        if root is None:
            return []
        out: list[SpectrumRef] = []
        for i in range(root.childCount()):
            d_item = root.child(i)
            if d_item.childCount() == 0:
                continue
            for j in range(d_item.childCount()):
                leaf = d_item.child(j)
                path = leaf.data(0, ROLE_SLIM_H5_PATH)
                if not path:
                    continue
                lab = leaf.data(0, ROLE_LEGEND_LABEL) or str(path)
                out.append(SpectrumRef(legend_label=str(lab), zip_inner_path=str(path)))
        return out

    def _all_output_traces_as_refs_for_active_step(self) -> list[SpectrumRef]:
        """One SpectrumRef per cached output trace of the active (breadcrumb) step."""
        idx = self._pipeline.active_step_index
        step = self._pipeline.steps[idx]
        if not step.cached_series:
            return []
        n = len(step.cached_series)
        labels = step.cached_series_labels
        if len(labels) != n:
            labels = [f"{step.breadcrumb_label} ({i + 1})" for i in range(n)]
        return [
            SpectrumRef(
                legend_label=labels[i],
                prior_step_index=idx,
                prior_series_index=i,
            )
            for i in range(n)
        ]

    def _spectrum_refs_for_convert_ww_bw_picker(self) -> list[SpectrumRef]:
        """WW/BW combo contents = spectra visible as rows under the current tree context."""
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            return self._all_zip_spectrum_refs_from_archive_tree()
        return self._all_output_traces_as_refs_for_active_step()

    def _checked_sample_groups_for_convert(self) -> list[tuple[str, list[SpectrumRef]]]:
        """
        Checked samples to convert, grouped by dataset folder (Original) or by prior-step
        label / series index (processed).
        """
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            return list(self._checked_refs_by_dataset())
        refs = self._refs_from_active_output()
        if not refs:
            return []
        step = self._pipeline.active_step
        return self._group_checked_refs_for_convert_processed(refs, step)

    @staticmethod
    def _group_checked_refs_for_convert_processed(
        refs: list[SpectrumRef],
        step: PipelineStep,
    ) -> list[tuple[str, list[SpectrumRef]]]:
        from collections import defaultdict

        n = len(step.cached_series)
        labels = step.cached_series_labels
        if len(labels) != n:
            labels = [f"{step.breadcrumb_label} ({i + 1})" for i in range(n)]
        by_key: dict[str, list[SpectrumRef]] = defaultdict(list)
        for r in refs:
            si = r.prior_series_index
            if si is not None and 0 <= si < n:
                key = labels[si]
            else:
                key = r.legend_label or "sample"
            by_key[key].append(r)
        return sorted(by_key.items(), key=lambda x: x[0])

    def _collect_series_for_metrics(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """(legend, x, y) for each spectrum to measure: tree selection on Original, else active step cache."""
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            if self._archive_path is None:
                QMessageBox.information(self, "Metrics", "Open an archive first.")
                return []
            refs = self._checked_zip_refs_from_tree()
            if not refs:
                QMessageBox.warning(
                    self,
                    "Metrics",
                    "Select at least one checked replicate in the tree.",
                )
                return []
            out: list[tuple[str, np.ndarray, np.ndarray]] = []
            try:
                with zipfile.ZipFile(self._archive_path, "r") as zf:
                    for ref in refs:
                        x, y = load_xy_for_ref(ref, zf, self._pipeline.steps)
                        out.append((ref.legend_label, x, y))
            except (SpectralPipelineError, H5LargeReadError) as e:
                QMessageBox.warning(self, "Metrics", str(e))
                return []
            return out

        step = self._pipeline.active_step
        if not step.cached_series:
            QMessageBox.warning(
                self,
                "Metrics",
                "The active step has no cached spectra to measure.",
            )
            return []
        self._ensure_operand_checks(step)
        n = len(step.cached_series)
        labels = step.cached_series_labels
        if len(labels) != n:
            labels = [f"{step.breadcrumb_label} ({i + 1})" for i in range(n)]
        rows = [
            (labels[i], np.asarray(step.cached_series[i][0]), np.asarray(step.cached_series[i][1]))
            for i in range(n)
            if step.operand_series_checked[i]
        ]
        if not rows:
            QMessageBox.warning(
                self,
                "Metrics",
                "Check at least one trace in the tree for the active step.",
            )
            return []
        return rows

    def _on_metric_measure_auc(self) -> None:
        series = self._collect_series_for_metrics()
        if not series:
            return
        x_first = np.asarray(series[0][1], dtype=np.float64).ravel()
        if x_first.size >= 2:
            range_dlg = AucRangeDialog(
                self,
                spectrum_x_start=float(x_first[0]),
                spectrum_x_end=float(x_first[-1]),
            )
        else:
            range_dlg = AucRangeDialog(self)
        if range_dlg.exec() != QDialog.DialogCode.Accepted:
            return
        x_lo, x_hi = range_dlg.x_lo, range_dlg.x_hi
        rows: list[list[str]] = []
        for label, x, y in series:
            try:
                val = auc_in_range(x, y, x_lo, x_hi)
                rows.append([label, f"{val:.10g}"])
            except MetricError as e:
                rows.append([label, f"—  {e}"])
        title_range = f"x ∈ [{x_lo:g}, {x_hi:g}]"
        logger.info(
            "Measure AUC: %d series, %s",
            len(series),
            title_range,
        )
        MetricResultsDialog(
            f"Measure AUC — {title_range}",
            ["Spectrum", "AUC"],
            rows,
            self,
        ).exec()

    def _on_tool_subtract_two(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Subtract Two", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            refs = self._checked_zip_refs_from_tree()
            if len(refs) != 2:
                QMessageBox.warning(
                    self,
                    "Subtract Two",
                    "Select exactly two checked replicates in the tree.",
                )
                return
        else:
            refs = self._refs_from_active_output()
            if refs is None:
                QMessageBox.warning(
                    self,
                    "Subtract Two",
                    "The active step has no cached traces to process.",
                )
                return
            if len(refs) != 2:
                QMessageBox.warning(
                    self,
                    "Subtract Two",
                    "Check exactly two traces in the tree.",
                )
                return
        dlg = SubtractOrderDialog(refs[0].legend_label, refs[1].legend_label, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        mi, si = dlg.minuend_index, dlg.subtrahend_index
        ordered = [refs[mi], refs[si]]
        params = {"minuend_index": 0, "subtrahend_index": 1}
        step = PipelineStep(
            breadcrumb_label="Subtract Two",
            operation_id=OPERATION_SUBTRACT_TWO,
            params=params,
            input_refs=list(ordered),
        )
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                x, y = run_subtract_step(
                    ordered,
                    zf,
                    self._pipeline.steps,
                    minuend_index=0,
                    subtrahend_index=1,
                )
            step.cached_series = [(x, y)]
            step.cached_series_labels = [
                f"{ordered[0].legend_label} − {ordered[1].legend_label}"
            ]
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Subtract Two failed: %s", e)
            QMessageBox.warning(self, "Subtract Two", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        logger.info(
            "Subtract Two: %s − %s, N=%d, x=[%.6g, %.6g]",
            ordered[0].legend_label,
            ordered[1].legend_label,
            int(step.cached_series[0][0].size),
            float(step.cached_series[0][0].min()),
            float(step.cached_series[0][0].max()),
        )
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        self._plot_status.setText(
            f"Subtract Two: {ordered[0].legend_label} − {ordered[1].legend_label} on "
            f"{step.cached_series[0][0].size} points."
        )
        self._apply_plot_status_style()

    def _on_tool_subtract_scaled(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(
                self, "Subtract scaled reference", "Open an archive first."
            )
            return
        if not self._prepare_tool_branch():
            return
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            refs = self._checked_zip_refs_from_tree()
            if len(refs) != 2:
                QMessageBox.warning(
                    self,
                    "Subtract scaled reference",
                    "Select exactly two checked replicates in the tree (primary and reference).",
                )
                return
        else:
            refs = self._refs_from_active_output()
            if refs is None:
                QMessageBox.warning(
                    self,
                    "Subtract scaled reference",
                    "The active step has no cached traces to process.",
                )
                return
            if len(refs) != 2:
                QMessageBox.warning(
                    self,
                    "Subtract scaled reference",
                    "Check exactly two traces in the tree (primary and reference).",
                )
                return
        dlg = SubtractScaledDialog(refs[0].legend_label, refs[1].legend_label, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        mi, si = dlg.minuend_index, dlg.subtrahend_index
        scale = dlg.scale
        ordered = [refs[mi], refs[si]]
        params = {"minuend_index": 0, "subtrahend_index": 1, "scale": scale}
        step = PipelineStep(
            breadcrumb_label="Subtract scaled",
            operation_id=OPERATION_SUBTRACT_SCALED,
            params=params,
            input_refs=list(ordered),
        )
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                x, y = run_subtract_scaled_step(
                    ordered,
                    zf,
                    self._pipeline.steps,
                    minuend_index=0,
                    subtrahend_index=1,
                    scale=scale,
                )
            step.cached_series = [(x, y)]
            step.cached_series_labels = [
                f"{ordered[0].legend_label} − {scale:g}×{ordered[1].legend_label}"
            ]
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Subtract scaled reference failed: %s", e)
            QMessageBox.warning(self, "Subtract scaled reference", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        xa = step.cached_series[0][0]
        logger.info(
            "Subtract scaled: %s − %g×%s, N=%d, x=[%.6g, %.6g]",
            ordered[0].legend_label,
            scale,
            ordered[1].legend_label,
            int(xa.size),
            float(xa.min()),
            float(xa.max()),
        )
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        self._plot_status.setText(
            f"Subtract scaled: {ordered[0].legend_label} − {scale:g}×{ordered[1].legend_label} on "
            f"{xa.size} points."
        )
        self._apply_plot_status_style()

    def _on_tool_divide_two(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Divide Two", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        if self._pipeline.active_step.operation_id != OPERATION_ORIGINAL:
            QMessageBox.information(
                self,
                "Divide Two",
                "Divide Two from a processed step is not supported in this version; "
                "select the Original step and check two replicates.",
            )
            return
        refs = self._checked_zip_refs_from_tree()
        if len(refs) != 2:
            QMessageBox.warning(
                self,
                "Divide Two",
                "Select exactly two checked replicates in the tree.",
            )
            return
        dlg = DivideOrderDialog(refs[0].legend_label, refs[1].legend_label, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        ni, di = dlg.numerator_index, dlg.denominator_index
        ordered = [refs[ni], refs[di]]
        params = {"numerator_index": 0, "denominator_index": 1}
        step = PipelineStep(
            breadcrumb_label="Divide Two",
            operation_id=OPERATION_DIVIDE_TWO,
            params=params,
            input_refs=list(ordered),
        )
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                x, y = run_divide_step(
                    ordered,
                    zf,
                    self._pipeline.steps,
                    numerator_index=0,
                    denominator_index=1,
                )
            step.cached_series = [(x, y)]
            step.cached_series_labels = [
                f"{ordered[0].legend_label} ÷ {ordered[1].legend_label}"
            ]
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Divide Two failed: %s", e)
            QMessageBox.warning(self, "Divide Two", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        logger.info(
            "Divide Two: %s ÷ %s, N=%d, x=[%.6g, %.6g]",
            ordered[0].legend_label,
            ordered[1].legend_label,
            int(step.cached_series[0][0].size),
            float(step.cached_series[0][0].min()),
            float(step.cached_series[0][0].max()),
        )
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        self._plot_status.setText(
            f"Divide Two: {ordered[0].legend_label} ÷ {ordered[1].legend_label} on "
            f"{step.cached_series[0][0].size} points."
        )
        self._apply_plot_status_style()

    def _on_tool_subtract_from_all(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Subtract from All", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            refs = self._checked_zip_refs_from_tree()
            if len(refs) < 2:
                QMessageBox.warning(
                    self,
                    "Subtract from All",
                    "Select at least two checked replicates in the tree.",
                )
                return
        else:
            refs = self._refs_from_active_output()
            if refs is None:
                QMessageBox.warning(
                    self,
                    "Subtract from All",
                    "The active step has no cached traces to process.",
                )
                return
            if len(refs) < 2:
                QMessageBox.warning(
                    self,
                    "Subtract from All",
                    "Check at least two traces in the tree for the active step.",
                )
                return
        labels = [r.legend_label for r in refs]
        dlg = SubtractFromAllDialog(labels, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        ref_idx = dlg.reference_index
        ref_label = refs[ref_idx].legend_label
        params = {"reference_index": ref_idx}
        step = PipelineStep(
            breadcrumb_label="Subtract from All",
            operation_id=OPERATION_SUBTRACT_FROM_ALL,
            params=params,
            input_refs=list(refs),
        )
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                x, diff_ys = run_subtract_from_all_step(
                    refs,
                    zf,
                    self._pipeline.steps,
                    reference_index=ref_idx,
                )
            step.cached_series = [(x, dy) for dy in diff_ys]
            step.cached_series_labels = [f"{lab} − {ref_label}" for lab in labels]
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Subtract from All failed: %s", e)
            QMessageBox.warning(self, "Subtract from All", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        xa = step.cached_series[0][0]
        logger.info(
            "Subtract from All: ref=%r, n_out=%d, N=%d, x=[%.6g, %.6g]",
            ref_label,
            len(step.cached_series),
            int(xa.size),
            float(xa.min()),
            float(xa.max()),
        )
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        self._plot_status.setText(
            f"Subtract from All: reference {ref_label!r}, {len(step.cached_series)} traces, "
            f"{xa.size} points each."
        )
        self._apply_plot_status_style()

    def _on_tool_average(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Average", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        if self._pipeline.active_step.operation_id != OPERATION_ORIGINAL:
            QMessageBox.information(
                self,
                "Average",
                "Average from a processed step is not supported in this version; "
                "select the Original step and check at least two replicates.",
            )
            return
        refs = self._checked_zip_refs_from_tree()
        if len(refs) < 2:
            QMessageBox.warning(
                self, "Average", "Select at least two checked replicates in the tree."
            )
            return
        step = PipelineStep(
            breadcrumb_label="Average",
            operation_id=OPERATION_AVERAGE,
            params={},
            input_refs=list(refs),
        )
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                x, y = run_average_step(refs, zf, self._pipeline.steps)
            step.cached_series = [(x, y)]
            step.cached_series_labels = [f"Mean of {len(refs)} spectra"]
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Average failed: %s", e)
            QMessageBox.warning(self, "Average", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        xa = step.cached_series[0][0]
        logger.info(
            "Average: %d spectra, N=%d, x=[%.6g, %.6g]",
            len(refs),
            int(xa.size),
            float(xa.min()),
            float(xa.max()),
        )
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        self._plot_status.setText(f"Average: {len(refs)} spectra → {xa.size} points.")
        self._apply_plot_status_style()

    def _on_tool_stddev(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "StdDev", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        if self._pipeline.active_step.operation_id != OPERATION_ORIGINAL:
            QMessageBox.information(
                self,
                "StdDev",
                "StdDev from a processed step is not supported in this version; "
                "select the Original step and check at least two replicates.",
            )
            return
        refs = self._checked_zip_refs_from_tree()
        if len(refs) < 2:
            QMessageBox.warning(
                self, "StdDev", "Select at least two checked replicates in the tree."
            )
            return
        step = PipelineStep(
            breadcrumb_label="StdDev",
            operation_id=OPERATION_STDDEV,
            params={},
            input_refs=list(refs),
        )
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                x, y = run_stddev_step(refs, zf, self._pipeline.steps)
            step.cached_series = [(x, y)]
            step.cached_series_labels = [f"Std dev of {len(refs)} spectra"]
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("StdDev failed: %s", e)
            QMessageBox.warning(self, "StdDev", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        xa = step.cached_series[0][0]
        logger.info(
            "StdDev: %d spectra, N=%d, x=[%.6g, %.6g]",
            len(refs),
            int(xa.size),
            float(xa.min()),
            float(xa.max()),
        )
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        self._plot_status.setText(f"StdDev: {len(refs)} spectra → {xa.size} points.")
        self._apply_plot_status_style()

    def _on_tool_average_replicates(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(
                self, "Average Replicates", "Open an archive first."
            )
            return
        if not self._prepare_tool_branch():
            return
        if self._pipeline.active_step.operation_id != OPERATION_ORIGINAL:
            QMessageBox.information(
                self,
                "Average Replicates",
                "Use the Original step with checked replicates per dataset in the tree.",
            )
            return
        groups = self._checked_refs_by_dataset()
        if not groups:
            QMessageBox.warning(
                self,
                "Average Replicates",
                "No datasets have checked replicates. Check at least one replicate "
                "under each dataset you want to average.",
            )
            return
        flat_refs: list[SpectrumRef] = [r for _, rs in groups for r in rs]
        params = {
            "group_sizes": [len(rs) for _, rs in groups],
            "dataset_folder_names": [folder for folder, _ in groups],
        }
        step = PipelineStep(
            breadcrumb_label="Average Replicates",
            operation_id=OPERATION_AVERAGE_REPLICATES,
            params=params,
            input_refs=list(flat_refs),
        )
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                labels, series = run_average_replicates_by_dataset_step(
                    groups, zf, self._pipeline.steps
                )
            step.cached_series = series
            step.cached_series_labels = labels
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Average Replicates failed: %s", e)
            QMessageBox.warning(self, "Average Replicates", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        n_pts = step.cached_series[0][0].size if step.cached_series else 0
        logger.info(
            "Average Replicates: %d dataset(s), N=%d, x=[%.6g, %.6g]",
            len(step.cached_series),
            int(n_pts),
            float(step.cached_series[0][0].min()) if step.cached_series else 0.0,
            float(step.cached_series[0][0].max()) if step.cached_series else 0.0,
        )
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        self._plot_status.setText(
            f"Average Replicates: {len(step.cached_series)} dataset mean(s), "
            f"{n_pts} points each."
        )
        self._apply_plot_status_style()

    def _on_tool_manage_model_spectra(self) -> None:
        ManageModelSpectraDialog(QSettings(), self).exec()

    def _on_tool_convert_abs_au(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Convert to Abs AU", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        from_processed = self._pipeline.active_step.operation_id != OPERATION_ORIGINAL
        if from_processed and not self._pipeline.active_step.cached_series:
            QMessageBox.warning(
                self,
                "Convert to Abs AU",
                "The active step has no cached output traces. Run a step that produces spectra first.",
            )
            return
        groups = self._checked_sample_groups_for_convert()
        if not groups:
            QMessageBox.warning(
                self,
                "Convert to Abs AU",
                "No checked samples in the tree. Check at least one trace (or slim replicate) to convert.",
            )
            return
        picker_refs = self._spectrum_refs_for_convert_ww_bw_picker()
        if not picker_refs:
            QMessageBox.warning(
                self,
                "Convert to Abs AU",
                "No spectra are listed in the tree for WW/BW selection.",
            )
            return
        dataset_folders = sorted({folder for folder, refs in groups if refs})
        dlg = ConvertToAbsAuDialog(
            picker_refs,
            dataset_folders,
            from_processed_step=from_processed,
            settings=QSettings(),
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        ww_ref = dlg.spectrum_ref_at(dlg.ww_choice_index)
        bw_ref: SpectrumRef | None = None
        if dlg.bw_choice_index is not None:
            bw_ref = dlg.spectrum_ref_at(dlg.bw_choice_index)
        sample_groups: list[tuple[str, list[SpectrumRef]]] = []
        for folder, refs in groups:
            samples = [
                r
                for r in refs
                if not spectrum_refs_same_operand(r, ww_ref)
                and not (bw_ref is not None and spectrum_refs_same_operand(r, bw_ref))
            ]
            if samples:
                sample_groups.append((folder, samples))
        if not sample_groups:
            QMessageBox.warning(
                self,
                "Convert to Abs AU",
                "After excluding the selected WW/BW traces, no checked samples remain. "
                "Check other traces or change references.",
            )
            return
        dparams = {k: dict(v) for k, v in dlg.dataset_fit_params.items()}
        input_refs: list[SpectrumRef] = [ww_ref]
        if bw_ref is not None:
            input_refs.append(bw_ref)
        for _folder, refs in sample_groups:
            input_refs.extend(refs)
        params: dict = {
            "pathlength_um": dlg.pathlength_um,
            "model_path": dlg.model_path if dlg.use_protein_model else "",
            "use_protein_library": dlg.use_protein_model,
            "water_csv_path": dlg.water_csv_path,
            "water_x_col": dlg.water_x_column,
            "water_y_col": dlg.water_y_column,
            "ww_inner_path": ww_ref.zip_inner_path,
            "bw_inner_path": bw_ref.zip_inner_path if bw_ref else None,
            "dataset_fit_params": dparams,
        }
        step = PipelineStep(
            breadcrumb_label="Abs AU",
            operation_id=OPERATION_CONVERT_ABS_AU,
            params=params,
            input_refs=input_refs,
        )
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                labels, series, fit_details = run_convert_abs_au_step(
                    ww_ref,
                    bw_ref,
                    sample_groups,
                    zf,
                    self._pipeline.steps,
                    model_path=dlg.model_path,
                    use_protein_library=dlg.use_protein_model,
                    water_csv_path=dlg.water_csv_path,
                    water_x_col=dlg.water_x_column,
                    water_y_col=dlg.water_y_column,
                    pathlength_um=dlg.pathlength_um,
                    dataset_fit_params=dparams,
                )
            step.cached_series = series
            step.cached_series_labels = labels
            params["fit_details"] = fit_details
            step.params = params
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Convert to Abs AU failed: %s", e)
            QMessageBox.warning(self, "Convert to Abs AU", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        xa = step.cached_series[0][0]
        logger.info(
            "Convert to Abs AU: %d trace(s), N=%d, x=[%.6g, %.6g], pathlength_um=%.4g, protein_model=%s",
            len(step.cached_series),
            int(xa.size),
            float(xa.min()),
            float(xa.max()),
            float(dlg.pathlength_um),
            dlg.use_protein_model,
        )
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        mode = "protein+water" if dlg.use_protein_model else "water-only (no protein library)"
        self._plot_status.setText(
            f"Abs AU ({mode}): {len(step.cached_series)} traces, {xa.size} points "
            f"(norm: /(1e-3*cf), /pathlength um)."
        )
        self._apply_plot_status_style()

    def _on_tool_smooth(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Smooth", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        dlg = SmoothDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        params = dlg.params()
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            refs = self._checked_zip_refs_from_tree()
            if len(refs) < 1:
                QMessageBox.warning(
                    self,
                    "Smooth",
                    "Select at least one checked replicate in the tree.",
                )
                return
        else:
            refs = self._refs_from_active_output()
            if refs is None:
                QMessageBox.warning(
                    self,
                    "Smooth",
                    "The active step has no cached traces to process.",
                )
                return
            if not refs:
                QMessageBox.warning(
                    self,
                    "Smooth",
                    "Check at least one trace in the tree for the active step.",
                )
                return
        step = PipelineStep(
            breadcrumb_label="Smooth",
            operation_id=OPERATION_SMOOTH,
            params=params,
            input_refs=list(refs),
        )
        series: list[tuple] = []
        labels: list[str] = []
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                for ref in refs:
                    x, y = run_smooth_step(ref, zf, self._pipeline.steps, params)
                    series.append((x, y))
                    labels.append(ref.legend_label)
            step.cached_series = series
            step.cached_series_labels = labels
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Smooth failed: %s", e)
            QMessageBox.warning(self, "Smooth", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        n_pts = step.cached_series[0][0].size if step.cached_series else 0
        self._plot_status.setText(
            f"Smooth ({params.get('method')}): {len(step.cached_series)} trace(s), {n_pts} points each."
        )
        self._apply_plot_status_style()

    def _on_tool_derivative(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Derivative", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        dlg = DerivativeDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        params = dlg.params()
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            refs = self._checked_zip_refs_from_tree()
            if len(refs) < 1:
                QMessageBox.warning(
                    self,
                    "Derivative",
                    "Select at least one checked replicate in the tree.",
                )
                return
        else:
            refs = self._refs_from_active_output()
            if refs is None:
                QMessageBox.warning(
                    self,
                    "Derivative",
                    "The active step has no cached traces to process.",
                )
                return
            if not refs:
                QMessageBox.warning(
                    self,
                    "Derivative",
                    "Check at least one trace in the tree for the active step.",
                )
                return
        ord_label = "1st" if params.get("derivative_order") == 1 else "2nd"
        step = PipelineStep(
            breadcrumb_label=f"Derivative ({ord_label})",
            operation_id=OPERATION_DERIVATIVE,
            params=params,
            input_refs=list(refs),
        )
        series: list[tuple] = []
        labels: list[str] = []
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                for ref in refs:
                    x, y = run_derivative_step(ref, zf, self._pipeline.steps, params)
                    series.append((x, y))
                    labels.append(ref.legend_label)
            step.cached_series = series
            step.cached_series_labels = labels
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Derivative failed: %s", e)
            QMessageBox.warning(self, "Derivative", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        n_pts = step.cached_series[0][0].size if step.cached_series else 0
        self._plot_status.setText(
            f"Derivative ({ord_label}, SG w={params.get('window_length')}, p={params.get('polyorder')}): "
            f"{len(step.cached_series)} trace(s), {n_pts} points each."
        )
        self._apply_plot_status_style()

    def _on_tool_abs(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Absolute value", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            refs = self._checked_zip_refs_from_tree()
            if len(refs) < 1:
                QMessageBox.warning(
                    self,
                    "Absolute value",
                    "Select at least one checked replicate in the tree.",
                )
                return
        else:
            refs = self._refs_from_active_output()
            if refs is None:
                QMessageBox.warning(
                    self,
                    "Absolute value",
                    "The active step has no cached traces to process.",
                )
                return
            if not refs:
                QMessageBox.warning(
                    self,
                    "Absolute value",
                    "Check at least one trace in the tree for the active step.",
                )
                return
        step = PipelineStep(
            breadcrumb_label="Abs",
            operation_id=OPERATION_ABS,
            params={},
            input_refs=list(refs),
        )
        series: list[tuple] = []
        labels: list[str] = []
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                for ref in refs:
                    x, y = run_abs_step(ref, zf, self._pipeline.steps)
                    series.append((x, y))
                    labels.append(ref.legend_label)
            step.cached_series = series
            step.cached_series_labels = labels
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Absolute value failed: %s", e)
            QMessageBox.warning(self, "Absolute value", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        n_pts = step.cached_series[0][0].size if step.cached_series else 0
        logger.info(
            "Abs: %d trace(s), N=%d",
            len(step.cached_series),
            int(n_pts),
        )
        self._plot_status.setText(
            f"Abs: {len(step.cached_series)} trace(s), {n_pts} points each."
        )
        self._apply_plot_status_style()

    def _on_tool_normalize(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Normalize", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        dlg = NormalizeDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        params = dlg.params()
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            refs = self._checked_zip_refs_from_tree()
            if len(refs) < 1:
                QMessageBox.warning(
                    self,
                    "Normalize",
                    "Select at least one checked replicate in the tree.",
                )
                return
        else:
            refs = self._refs_from_active_output()
            if refs is None:
                QMessageBox.warning(
                    self,
                    "Normalize",
                    "The active step has no cached traces to process.",
                )
                return
            if not refs:
                QMessageBox.warning(
                    self,
                    "Normalize",
                    "Check at least one trace in the tree for the active step.",
                )
                return
        step = PipelineStep(
            breadcrumb_label="Normalize",
            operation_id=OPERATION_NORMALIZE,
            params=params,
            input_refs=list(refs),
        )
        series: list[tuple] = []
        labels: list[str] = []
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                for ref in refs:
                    x, y = run_normalize_step(ref, zf, self._pipeline.steps, params)
                    series.append((x, y))
                    labels.append(ref.legend_label)
            step.cached_series = series
            step.cached_series_labels = labels
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Normalize failed: %s", e)
            QMessageBox.warning(self, "Normalize", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        n_pts = step.cached_series[0][0].size if step.cached_series else 0
        self._plot_status.setText(
            f"Normalize ({params.get('mode')}): {len(step.cached_series)} trace(s), {n_pts} points each."
        )
        self._apply_plot_status_style()

    def _on_tool_baseline(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Baseline", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        dlg = BaselineDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        params = dlg.params()
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            refs = self._checked_zip_refs_from_tree()
            if len(refs) < 1:
                QMessageBox.warning(
                    self,
                    "Baseline",
                    "Select at least one checked replicate in the tree.",
                )
                return
        else:
            refs = self._refs_from_active_output()
            if refs is None:
                QMessageBox.warning(
                    self,
                    "Baseline",
                    "The active step has no cached traces to process.",
                )
                return
            if not refs:
                QMessageBox.warning(
                    self,
                    "Baseline",
                    "Check at least one trace in the tree for the active step.",
                )
                return
        step = PipelineStep(
            breadcrumb_label="Baseline",
            operation_id=OPERATION_BASELINE,
            params=params,
            input_refs=list(refs),
        )
        series: list[tuple] = []
        labels: list[str] = []
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                for ref in refs:
                    x, y = run_baseline_step(ref, zf, self._pipeline.steps, params)
                    series.append((x, y))
                    labels.append(ref.legend_label)
            step.cached_series = series
            step.cached_series_labels = labels
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Baseline failed: %s", e)
            QMessageBox.warning(self, "Baseline", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        n_pts = step.cached_series[0][0].size if step.cached_series else 0
        self._plot_status.setText(
            f"Baseline ({params.get('method')}): {len(step.cached_series)} trace(s), {n_pts} points each."
        )
        self._apply_plot_status_style()

    def _on_tool_crop(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Crop x range", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            refs = self._checked_zip_refs_from_tree()
            if len(refs) < 1:
                QMessageBox.warning(
                    self,
                    "Crop x range",
                    "Select at least one checked replicate in the tree.",
                )
                return
        else:
            refs = self._refs_from_active_output()
            if refs is None:
                QMessageBox.warning(
                    self,
                    "Crop x range",
                    "The active step has no cached traces to process.",
                )
                return
            if not refs:
                QMessageBox.warning(
                    self,
                    "Crop x range",
                    "Check at least one trace in the tree for the active step.",
                )
                return
        x_start: float | None = None
        x_end: float | None = None
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                x0, _y0 = load_xy_for_ref(refs[0], zf, self._pipeline.steps)
                xa = np.asarray(x0, dtype=np.float64).ravel()
                if xa.size >= 2:
                    x_start, x_end = float(xa.min()), float(xa.max())
        except (SpectralPipelineError, H5LargeReadError) as e:
            QMessageBox.warning(self, "Crop x range", str(e))
            return
        range_dlg = CropRangeDialog(
            self,
            spectrum_x_start=x_start,
            spectrum_x_end=x_end,
        )
        if range_dlg.exec() != QDialog.DialogCode.Accepted:
            return
        params = {"x_min": range_dlg.x_min, "x_max": range_dlg.x_max}
        step = PipelineStep(
            breadcrumb_label="Crop",
            operation_id=OPERATION_CROP,
            params=params,
            input_refs=list(refs),
        )
        series: list[tuple] = []
        labels: list[str] = []
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                for ref in refs:
                    x, y = run_crop_step(ref, zf, self._pipeline.steps, params)
                    series.append((x, y))
                    labels.append(ref.legend_label)
            step.cached_series = series
            step.cached_series_labels = labels
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Crop x range failed: %s", e)
            QMessageBox.warning(self, "Crop x range", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        n_pts = step.cached_series[0][0].size if step.cached_series else 0
        lo, hi = min(params["x_min"], params["x_max"]), max(params["x_min"], params["x_max"])
        self._plot_status.setText(
            f"Crop x ∈ [{lo:g}, {hi:g}]: {len(step.cached_series)} trace(s), {n_pts} points each."
        )
        self._apply_plot_status_style()

    def _on_tool_interpolate(self) -> None:
        if self._archive_path is None:
            QMessageBox.information(self, "Interpolate", "Open an archive first.")
            return
        if not self._prepare_tool_branch():
            return
        dlg = InterpolateSpacingDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        params = dlg.params()
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            refs = self._checked_zip_refs_from_tree()
            if len(refs) < 1:
                QMessageBox.warning(
                    self,
                    "Interpolate",
                    "Select at least one checked replicate in the tree.",
                )
                return
        else:
            refs = self._refs_from_active_output()
            if refs is None:
                QMessageBox.warning(
                    self,
                    "Interpolate",
                    "The active step has no cached traces to process.",
                )
                return
            if not refs:
                QMessageBox.warning(
                    self,
                    "Interpolate",
                    "Check at least one trace in the tree for the active step.",
                )
                return
        dx = float(params["dx"])
        step = PipelineStep(
            breadcrumb_label=f"Interpolate (Δx={dx:g})",
            operation_id=OPERATION_INTERPOLATE,
            params=params,
            input_refs=list(refs),
        )
        series: list[tuple] = []
        labels: list[str] = []
        try:
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                for ref in refs:
                    x, y = run_interpolate_step(ref, zf, self._pipeline.steps, params)
                    series.append((x, y))
                    labels.append(ref.legend_label)
            step.cached_series = series
            step.cached_series_labels = labels
        except (SpectralPipelineError, H5LargeReadError) as e:
            logger.warning("Interpolate failed: %s", e)
            QMessageBox.warning(self, "Interpolate", str(e))
            return
        self._snapshot_archive_checks_if_on_original()
        self._pipeline.append_step(step)
        self._pipeline.active_step_index = len(self._pipeline.steps) - 1
        self._rebuild_breadcrumbs()
        self._rebuild_tree()
        self._schedule_refresh_plot()
        n_pts = step.cached_series[0][0].size if step.cached_series else 0
        self._plot_status.setText(
            f"Interpolate (Δx={dx:g}): {len(step.cached_series)} trace(s), {n_pts} points each."
        )
        self._apply_plot_status_style()

    def _on_tree_item_changed(self, _item: QTreeWidgetItem, _column: int) -> None:
        if not self._is_original_context():
            self._sync_operand_checks_from_tree()
            self._update_operand_root_check_state()
        self._schedule_refresh_plot()

    def _schedule_refresh_plot(self) -> None:
        self._plot_timer.stop()
        self._plot_timer.start(80)

    def _plot_xy_cache_identity(self) -> tuple[str, int] | None:
        """(resolved path, mtime_ns) for the open archive; None if no file."""
        if self._archive_path is None:
            return None
        try:
            st = self._archive_path.stat()
            return (str(self._archive_path.resolve()), int(st.st_mtime_ns))
        except OSError:
            return None

    def _sync_plot_xy_cache_archive(self) -> None:
        """Drop cached curves when the zip path or on-disk content changes."""
        key = self._plot_xy_cache_identity()
        if key != self._plot_xy_cache_archive_key:
            self._plot_xy_cache_by_member.clear()
            self._plot_xy_cache_archive_key = key

    def _plot_xy_cache_get(self, inner_path: str) -> tuple[np.ndarray, np.ndarray] | None:
        cached = self._plot_xy_cache_by_member.get(inner_path)
        if cached is None:
            return None
        self._plot_xy_cache_by_member.move_to_end(inner_path)
        return cached

    def _plot_xy_cache_put(
        self, inner_path: str, xy: tuple[np.ndarray, np.ndarray]
    ) -> None:
        self._plot_xy_cache_by_member[inner_path] = xy
        self._plot_xy_cache_by_member.move_to_end(inner_path)
        while len(self._plot_xy_cache_by_member) > _PLOT_XY_CACHE_MAX_MEMBERS:
            self._plot_xy_cache_by_member.popitem(last=False)

    def _view_uses_full_scale(self) -> bool:
        return self._act_view_full_scale.isChecked()

    def _plot_line_kwargs(self) -> dict:
        """Keyword args for ax.plot: markers on each point when Show Markers is enabled."""
        if self._act_view_show_markers.isChecked():
            return {"marker": ".", "linestyle": "-", "markersize": 4}
        return {}

    def _dataset_folder_for_tree_leaf(self, item: QTreeWidgetItem) -> str | None:
        """Immediate dataset folder (e.g. _SB.00002) for an archive replicate leaf."""
        p = item.parent()
        while p is not None:
            folder = p.data(0, ROLE_DATASET_FOLDER)
            if isinstance(folder, str) and folder.strip():
                return folder.strip()
            p = p.parent()
        return None

    def _plot_color_key_for_archive_leaf(self, item: QTreeWidgetItem) -> str:
        folder = self._dataset_folder_for_tree_leaf(item)
        if folder:
            return folder
        lab = item.data(0, ROLE_LEGEND_LABEL)
        if isinstance(lab, str) and lab.strip():
            return lab.strip()
        path = item.data(0, ROLE_SLIM_H5_PATH)
        return str(path or "")

    @staticmethod
    def _plot_color_stem_from_label(raw: str) -> str:
        """
        Map a UI trace label to the stable dataset key used for colors.

        Strips a leading ``minuend − …`` segment (Unicode minus U+2212, as in Subtract tools),
        then takes the part before `` / `` when present (``folder / replicate``).
        """
        s = (raw or "").strip()
        if not s:
            return ""
        if " − " in s:
            s = s.split(" − ", 1)[0].strip()
        if " / " in s:
            s = s.split(" / ", 1)[0].strip()
        return s

    def _plot_color_key_for_pipeline_series(
        self, step: PipelineStep, series_index: int, display_label: str
    ) -> str:
        """
        Group traces by dataset folder. Uses ``input_refs[i]`` only when outputs match inputs
        1:1 (e.g. Subtract from All); otherwise the display label (e.g. folder-only means).
        """
        n_series = len(step.cached_series)
        aligned = len(step.input_refs) == n_series
        if aligned and 0 <= series_index < len(step.input_refs):
            lab = step.input_refs[series_index].legend_label or ""
            stem = self._plot_color_stem_from_label(lab)
            if stem:
                return stem
        stem = self._plot_color_stem_from_label(display_label)
        if stem:
            return stem
        return f"__series_{series_index}"

    def _plot_palette_colors(self) -> list[object]:
        cyc = mpl.rcParams["axes.prop_cycle"]
        palette: list[object] = list(cyc.by_key()["color"])
        return palette if palette else ["C0"]

    def _ensure_dataset_plot_colors(self, keys: list[str]) -> None:
        """Assign cycle colors to new keys; keep existing assignments for this archive session."""
        palette = self._plot_palette_colors()
        n = len(palette)
        for k in keys:
            if k not in self._dataset_plot_colors:
                i = len(self._dataset_plot_colors)
                self._dataset_plot_colors[k] = palette[i % n]

    def _color_map_for_ordered_keys(self, keys: list[str]) -> dict[str, object]:
        """Map each key to its persistent color (registering unseen keys in traversal order)."""
        self._ensure_dataset_plot_colors(keys)
        return {k: self._dataset_plot_colors[k] for k in keys}

    def _default_tree_foreground_brush(self) -> QBrush:
        return QBrush(self._tree.palette().color(QPalette.ColorRole.Text))

    def _tree_brush_for_plot_color_key(self, key: str) -> QBrush:
        """Brush matching the matplotlib color for *key*, or default text if unknown."""
        raw = self._dataset_plot_colors.get(key)
        if raw is None:
            return self._default_tree_foreground_brush()
        r, g, b, _a = to_rgba(raw, alpha=1.0)
        return QBrush(
            QColor(
                int(round(r * 255)),
                int(round(g * 255)),
                int(round(b * 255)),
            )
        )

    def _reset_tree_item_text_colors(self) -> None:
        """Restore default text color for every item (e.g. no archive open)."""
        root = self._tree.topLevelItem(0)
        if root is None:
            return
        default_brush = self._default_tree_foreground_brush()

        def walk(item: QTreeWidgetItem) -> None:
            item.setForeground(0, default_brush)
            for i in range(item.childCount()):
                walk(item.child(i))

        walk(root)

    def _apply_tree_legend_text_colors_archive(
        self, root: QTreeWidgetItem, default_brush: QBrush
    ) -> None:
        for i in range(root.childCount()):
            child = root.child(i)
            folder = child.data(0, ROLE_DATASET_FOLDER)
            if isinstance(folder, str) and folder.strip():
                key = folder.strip()
                br = self._tree_brush_for_plot_color_key(key)
                child.setForeground(0, br)
                for j in range(child.childCount()):
                    child.child(j).setForeground(0, br)
            else:
                child.setForeground(0, default_brush)
                for j in range(child.childCount()):
                    child.child(j).setForeground(0, default_brush)

    def _apply_tree_legend_text_colors_operand(
        self, root: QTreeWidgetItem, step: PipelineStep, default_brush: QBrush
    ) -> None:
        if not step.cached_series:
            for i in range(root.childCount()):
                root.child(i).setForeground(0, default_brush)
            return
        n = len(step.cached_series)
        labs = step.cached_series_labels
        if len(labs) != n:
            labs = [f"{step.breadcrumb_label} ({i + 1})" for i in range(n)]
        self._ensure_operand_checks(step)
        for i in range(root.childCount()):
            child = root.child(i)
            idx = child.data(0, ROLE_OPERAND_SERIES_INDEX)
            if not isinstance(idx, int) or not (0 <= idx < n):
                child.setForeground(0, default_brush)
                continue
            if not step.operand_series_checked[idx]:
                child.setForeground(0, default_brush)
                continue
            key = self._plot_color_key_for_pipeline_series(step, idx, labs[idx])
            child.setForeground(0, self._tree_brush_for_plot_color_key(key))

    def _apply_tree_legend_text_colors(self) -> None:
        """Color tree labels to match plot traces (checked operands / visible archive keys)."""
        root = self._tree.topLevelItem(0)
        if root is None:
            return
        default_brush = self._default_tree_foreground_brush()
        root.setForeground(0, default_brush)
        if self._is_original_context():
            self._apply_tree_legend_text_colors_archive(root, default_brush)
        else:
            self._apply_tree_legend_text_colors_operand(
                root, self._pipeline.active_step, default_brush
            )

    def _finish_plot_refresh(self, *, update_tree_colors: bool) -> None:
        if update_tree_colors and self._archive_path is not None and self._catalog is not None:
            self._apply_tree_legend_text_colors()
        elif update_tree_colors:
            self._reset_tree_item_text_colors()
        self._canvas.draw_idle()

    @staticmethod
    def _normalize_y_to_peak(y: np.ndarray) -> np.ndarray:
        """Scale y so max(|y|) is 1 (unchanged if empty or non-positive peak)."""
        ya = np.asarray(y, dtype=np.float64).ravel()
        if ya.size == 0:
            return ya
        peak = float(np.nanmax(np.abs(ya)))
        if not np.isfinite(peak) or peak <= 0:
            return ya
        return ya / peak

    def _base_y_axis_label(self) -> str:
        """Human-readable y quantity: archive / pre-convert steps use diff-AU; after Convert to Abs AU, Abs AU."""
        if self._pipeline.active_step.operation_id == OPERATION_ORIGINAL:
            return PLOT_Y_AXIS_LABEL_DIFF
        idx = self._pipeline.active_step_index
        if any(
            s.operation_id == OPERATION_CONVERT_ABS_AU
            for s in self._pipeline.steps[1 : idx + 1]
        ):
            return PLOT_Y_AXIS_LABEL_ABS
        return PLOT_Y_AXIS_LABEL_DIFF

    def _ylabel_for_view(self) -> str:
        base = self._base_y_axis_label()
        if self._view_uses_full_scale():
            return f"{base} (÷ peak)"
        return base

    def _should_plot_leaf(self, item: QTreeWidgetItem) -> bool:
        if item.checkState(0) != Qt.CheckState.Checked:
            return False
        parent = item.parent()
        while parent is not None:
            if parent.checkState(0) == Qt.CheckState.Unchecked:
                return False
            parent = parent.parent()
        return True

    def _visible_replicate_items(self) -> list[QTreeWidgetItem]:
        root = self._tree.topLevelItem(0)
        if root is None:
            return []
        out: list[QTreeWidgetItem] = []

        def walk(parent: QTreeWidgetItem) -> None:
            for i in range(parent.childCount()):
                child = parent.child(i)
                if child.childCount() == 0:
                    if child.data(0, ROLE_SLIM_H5_PATH) and self._should_plot_leaf(child):
                        out.append(child)
                else:
                    walk(child)

        walk(root)
        return out

    def _refresh_plot(self) -> None:
        self._ax.clear()
        if self._archive_path is None or self._catalog is None:
            self._sync_plot_xy_cache_archive()
            self._finish_plot_refresh(update_tree_colors=True)
            return

        self._sync_plot_xy_cache_archive()

        step = self._pipeline.active_step
        if step.operation_id != OPERATION_ORIGINAL:
            if step.cached_series:
                self._ensure_operand_checks(step)
                labs = step.cached_series_labels
                n = len(step.cached_series)
                if len(labs) != n:
                    labs = [f"{step.breadcrumb_label} ({i + 1})" for i in range(n)]
                plot_keys = [
                    self._plot_color_key_for_pipeline_series(step, i, labs[i])
                    for i in range(n)
                    if step.operand_series_checked[i]
                ]
                cmap = self._color_map_for_ordered_keys(plot_keys)
                plotted = 0
                pk = 0
                for i, (x, y) in enumerate(step.cached_series):
                    if not step.operand_series_checked[i]:
                        continue
                    y_plot = (
                        self._normalize_y_to_peak(y)
                        if self._view_uses_full_scale()
                        else y
                    )
                    color = cmap[plot_keys[pk]]
                    pk += 1
                    self._ax.plot(
                        x, y_plot, label=labs[i], color=color, **self._plot_line_kwargs()
                    )
                    plotted += 1
                if plotted == 0:
                    self._plot_status.setText("No traces selected (check items in the tree).")
                    self._apply_plot_status_style(muted=True)
                    self._finish_plot_refresh(update_tree_colors=True)
                    return
                self._ax.legend(loc="best", fontsize="small")
                self._ax.set_xlabel(PLOT_X_AXIS_LABEL)
                self._ax.set_ylabel(self._ylabel_for_view(), fontsize="small")
                self._ax.relim()
                self._ax.autoscale_view()
                self._finish_plot_refresh(update_tree_colors=True)
                return
            self._plot_status.setText("This step has no cached output to plot.")
            self._apply_plot_status_style(error=True)
            self._finish_plot_refresh(update_tree_colors=True)
            return

        items = self._visible_replicate_items()
        errors: list[str] = []
        plotted = 0

        try:
            archive_keys = [self._plot_color_key_for_archive_leaf(it) for it in items]
            archive_cmap = self._color_map_for_ordered_keys(archive_keys)
            with zipfile.ZipFile(self._archive_path, "r") as zf:
                logger.debug(
                    "_refresh_plot: archive=%s replicates=%d",
                    self._archive_path.name if self._archive_path else None,
                    len(items),
                )
                for idx_item, item in enumerate(items):
                    inner_path = item.data(0, ROLE_SLIM_H5_PATH)
                    legend = item.data(0, ROLE_LEGEND_LABEL) or str(inner_path)
                    try:
                        cached_xy = self._plot_xy_cache_get(inner_path)
                        if cached_xy is not None:
                            x, y = cached_xy
                        else:
                            x, y = read_plot_xy_from_zip_member(zf, inner_path)
                            self._plot_xy_cache_put(inner_path, (x, y))
                        y_plot = (
                            self._normalize_y_to_peak(y)
                            if self._view_uses_full_scale()
                            else y
                        )
                        ck = archive_keys[idx_item]
                        self._ax.plot(
                            x,
                            y_plot,
                            label=str(legend),
                            color=archive_cmap[ck],
                            **self._plot_line_kwargs(),
                        )
                        plotted += 1
                    except H5LargeReadError as e:
                        logger.warning(
                            "Plot read failed legend=%r inner_path=%r: %s",
                            legend,
                            inner_path,
                            e,
                        )
                        errors.append(f"{legend}: {e}")
                    except Exception as e:
                        logger.exception(
                            "Unexpected plot error legend=%r inner_path=%r",
                            legend,
                            inner_path,
                        )
                        errors.append(f"{legend}: {e}")
        except zipfile.BadZipFile as e:
            self._plot_status.setText(f"Invalid zip: {e}")
            self._apply_plot_status_style(error=True)
            self._finish_plot_refresh(update_tree_colors=True)
            return
        except OSError as e:
            self._plot_status.setText(f"Could not open zip: {e}")
            self._apply_plot_status_style(error=True)
            self._finish_plot_refresh(update_tree_colors=True)
            return

        if self._ax.lines:
            self._ax.legend(loc="best", fontsize="small")

        if items:
            self._ax.set_xlabel(PLOT_X_AXIS_LABEL)
            self._ax.set_ylabel(self._ylabel_for_view(), fontsize="small")
        if plotted:
            self._ax.relim()
            self._ax.autoscale_view()

        self._finish_plot_refresh(update_tree_colors=True)

        if errors:
            msg = " · ".join(errors[:4])
            if len(errors) > 4:
                msg += " …"
            if plotted == 0 and items:
                msg = (
                    f"Nothing plotted ({len(errors)} replicate(s) failed). "
                    f"First error: {errors[0]}"
                )
            self._plot_status.setText(msg)
            self._apply_plot_status_style(error=True)
        elif self._catalog is not None and not self._catalog.datasets and self._archive_path:
            self._plot_status.setText(
                "Archive opened; no folders matching _SB/_WW/_BW.* with R##/R##.slim.h5 were found."
            )
            self._apply_plot_status_style(muted=True)
        elif not items and self._catalog is not None and self._catalog.datasets:
            self._plot_status.setText("No replicates selected (check nodes in the tree).")
            self._apply_plot_status_style(muted=True)
        elif self._archive_path is not None and not errors:
            self._plot_status.setText("")
            self._apply_plot_status_style()

    def _on_plot_context_menu(self, pos: QPoint) -> None:
        menu = QMenu(self)
        copy_act = QAction("Copy to &Clipboard", self)
        copy_act.setToolTip(
            "All plotted series as tab-separated text (TSV). Paste into Excel with Ctrl+V."
        )
        copy_act.setStatusTip("Copy plot data as TSV for Excel.")
        copy_act.triggered.connect(self._copy_plot_data_to_clipboard)
        copy_act.setEnabled(bool(self._ax.get_lines()))
        menu.addAction(copy_act)
        menu.exec(self._canvas.mapToGlobal(pos))

    @staticmethod
    def _sanitize_tsv_label(s: str) -> str:
        return " ".join(s.replace("\t", " ").replace("\r", " ").replace("\n", " ").split())

    @staticmethod
    def _fmt_excel_number(v: float) -> str:
        if not np.isfinite(v):
            return ""
        return f"{float(v):.15g}"

    def _line_series_from_axes(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        out: list[tuple[str, np.ndarray, np.ndarray]] = []
        for i, ln in enumerate(self._ax.get_lines()):
            lab = ln.get_label()
            if lab is None or lab == "_nolegend_":
                label = f"Series {i + 1}"
            else:
                label = str(lab)
            x = np.asarray(ln.get_xdata(), dtype=np.float64).ravel()
            y = np.asarray(ln.get_ydata(), dtype=np.float64).ravel()
            m = min(x.size, y.size)
            if m == 0:
                continue
            out.append((label, x[:m], y[:m]))
        return out

    def _build_plot_data_tsv_for_excel(self) -> str | None:
        series = self._line_series_from_axes()
        if not series:
            return None
        xk = self._sanitize_tsv_label(PLOT_X_AXIS_LABEL)
        yk = self._sanitize_tsv_label(self._ylabel_for_view())
        lines_out: list[str] = []

        if len(series) == 1:
            _label, x, y = series[0]
            lines_out.append(f"{xk}\t{yk}")
            for i in range(x.size):
                lines_out.append(f"{self._fmt_excel_number(float(x[i]))}\t{self._fmt_excel_number(float(y[i]))}")
        else:
            xs = [s[1] for s in series]
            if all(x.size == xs[0].size for x in xs) and all(
                np.allclose(xs[0], x, rtol=1e-9, atol=0.0) for x in xs[1:]
            ):
                header = xk + "\t" + "\t".join(self._sanitize_tsv_label(s[0]) for s in series)
                lines_out.append(header)
                x0 = xs[0]
                for i in range(x0.size):
                    row = [self._fmt_excel_number(float(x0[i]))]
                    for _lab, _x, yy in series:
                        row.append(self._fmt_excel_number(float(yy[i])))
                    lines_out.append("\t".join(row))
            else:
                lines_out.append(f"Series\t{xk}\t{yk}")
                for label, x, y in series:
                    sl = self._sanitize_tsv_label(label)
                    for i in range(x.size):
                        lines_out.append(
                            f"{sl}\t{self._fmt_excel_number(float(x[i]))}\t"
                            f"{self._fmt_excel_number(float(y[i]))}"
                        )

        return "\r\n".join(lines_out)

    def _copy_plot_data_to_clipboard(self) -> None:
        tsv = self._build_plot_data_tsv_for_excel()
        if tsv is None:
            QMessageBox.information(
                self,
                "Copy plot data",
                "Nothing to copy — the plot has no line data.",
            )
            return
        QGuiApplication.clipboard().setText(tsv)

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            "About Dataset Workspace",
            "<p><b>Dataset Workspace</b></p>"
            "<p>Open aggregate zip archives, select replicates in the tree, and plot "
            "<code>raw-data-rows-slim</code> from <code>*.slim.h5</code> files.</p>"
            "<p>Built with Python, Qt (PySide6), Matplotlib, h5py, and PyTables (HDF5 fallback).</p>"
            "<p>Diagnostics: set environment variable <code>DATASET_WORKSPACE_LOG</code> to "
            "<code>DEBUG</code> or <code>INFO</code> before starting the app to print HDF5 read "
            "details to the console (stderr).</p>",
        )
