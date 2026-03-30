"""Qt models for tabular data display."""

from __future__ import annotations

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt


class DatasetTableModel(QAbstractTableModel):
    """Holds headers and rows for the right-hand table; replace with real data sources."""

    def __init__(self) -> None:
        super().__init__()
        self._headers: list[str] = []
        self._rows: list[list[str]] = []

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return len(self._rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return len(self._headers)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        return self._rows[index.row()][index.column()]

    def headerData(  # noqa: N802
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal and 0 <= section < len(self._headers):
            return self._headers[section]
        return None

    def clear(self) -> None:
        self.beginResetModel()
        self._headers = []
        self._rows = []
        self.endResetModel()

    def load_placeholder(self, dataset_name: str) -> None:
        """Load trivial sample rows so the table is visibly wired."""
        self.beginResetModel()
        self._headers = ["Column A", "Column B", "Column C"]
        self._rows = [
            [dataset_name, "sample", "1"],
            ["—", "sample", "2"],
            ["—", "sample", "3"],
        ]
        self.endResetModel()
