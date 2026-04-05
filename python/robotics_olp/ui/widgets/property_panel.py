"""Structured property panel with collapsible sections. Loads from .ui."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QFile, QIODevice
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

from robotics_olp.ui.widgets.property_section import PropertySection

_UI_PATH = Path(__file__).parent / "property_panel.ui"


class PropertyPanel(QWidget):
    """Scrollable panel with section-based property display."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        loader = QUiLoader()
        ui_file = QFile(str(_UI_PATH))
        if not ui_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f"Cannot open UI file: {_UI_PATH}")
        root: QWidget = loader.load(ui_file)  # type: ignore[assignment]
        ui_file.close()

        root.setParent(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(root)

        self._scroll: QScrollArea = root.findChild(QScrollArea, "scrollArea")  # type: ignore[assignment]
        self._container = self._scroll.widget()
        self._layout: QVBoxLayout = self._container.layout()  # type: ignore[assignment]

        self._container.setStyleSheet("""
            #section {
                font-weight: 600;
                border: 1px solid #d0d0d0;
                border-radius: 6px;
                margin-top: 6px;
            }
            #section QPushButton {
                text-align: left;
                padding: 6px 8px;
            }
            #section QLabel {
                text-align: left;
            }
        """)

    def clear(self) -> None:
        """Remove all sections (keep the stretch at the end)."""
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def add_section(self, section: PropertySection) -> None:
        """Insert a section at the end, before the stretch."""
        self._layout.insertWidget(self._layout.count() - 1, section)
