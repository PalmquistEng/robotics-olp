"""Reusable property section: collapsible with arrow header. Loads from .ui."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, Qt
from PySide6.QtUiTools import QUiLoader
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

_UI_PATH = Path(__file__).parent / "property_section.ui"

_ARROW_EXPANDED = "▼"
_ARROW_COLLAPSED = "►"


class PropertySection(QWidget):
    """Collapsible section with arrow header. Labels left, values right. Text is selectable for copy."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        loader = QUiLoader()
        ui_file = QFile(str(_UI_PATH))
        if not ui_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f"Cannot open UI file: {_UI_PATH}")
        root: QFrame = loader.load(ui_file)  # type: ignore[assignment]
        ui_file.close()

        root.setParent(self)
        self._root = root
        self._title = title
        self._expanded = True

        self._header_btn: QPushButton = root.findChild(QPushButton, "headerButton")  # type: ignore[assignment]
        self._content = root.findChild(QWidget, "content")
        self._form: QFormLayout = self._content.layout()  # type: ignore[assignment]
        self._form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self._header_btn.setText(f"{_ARROW_EXPANDED} {title}")
        font = self._header_btn.font()
        font.setBold(True)
        self._header_btn.setFont(font)
        self._header_btn.clicked.connect(self._on_header_clicked)

        root.setStyleSheet("""
            QLabel { text-align: left; }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(root)

    def _on_header_clicked(self) -> None:
        """Toggle expanded/collapsed state."""
        self._expanded = not self._expanded
        arrow = _ARROW_EXPANDED if self._expanded else _ARROW_COLLAPSED
        self._header_btn.setText(f"{arrow} {self._title}")
        self._content.setVisible(self._expanded)

    def add_row(self, label: str, value: str) -> None:
        """Add a property row. Label on left, value on right. Both selectable for copy. No wrap."""
        display_label = f"{label}:" if label and not label.endswith(":") else label
        label_widget = QLabel(display_label)
        label_widget.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        label_widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label_widget.setWordWrap(False)
        label_widget.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
        value_label = QLabel(value)
        value_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        value_label.setWordWrap(False)
        value_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        value_label.setMinimumWidth(80)
        self._form.addRow(label_widget, value_label)

    def clear(self) -> None:
        """Remove all rows."""
        while self._form.rowCount():
            self._form.removeRow(0)
