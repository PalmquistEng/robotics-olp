"""Main window — loads layout from main_window.ui, replaces the viewport
placeholder with the live PandaViewport widget at runtime."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QFile, QIODevice
from PySide6.QtGui import QAction
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QMainWindow, QSplitter, QTreeView, QWidget

from robotics_olp.ui.widgets.panda_viewport import PandaViewport

_UI_PATH = Path(__file__).parent / "main_window.ui"


class MainWindow:
    """Loads the .ui file, then swaps the native viewportContainer placeholder
    with a real :class:`PandaViewport` inside the splitter."""

    def __init__(self) -> None:
        loader = QUiLoader()
        ui_file = QFile(str(_UI_PATH))
        if not ui_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f"Cannot open UI file: {_UI_PATH}")
        self._window: QMainWindow = loader.load(ui_file)  # type: ignore[assignment]
        ui_file.close()

        self.assembly_tree: QTreeView = self._window.findChild(QTreeView, "assemblyTree")  # type: ignore[assignment]
        self.action_open: QAction = self._window.findChild(QAction, "actionOpen")  # type: ignore[assignment]
        self.action_exit: QAction = self._window.findChild(QAction, "actionExit")  # type: ignore[assignment]

        self.viewport = self._replace_viewport_placeholder()

    def _replace_viewport_placeholder(self) -> PandaViewport:
        """Swap the plain QWidget placeholder from the .ui file with a
        PandaViewport, keeping its position in the splitter."""
        placeholder: QWidget = self._window.findChild(QWidget, "viewportContainer")  # type: ignore[assignment]
        splitter: QSplitter = self._window.findChild(QSplitter, "mainSplitter")  # type: ignore[assignment]

        idx = splitter.indexOf(placeholder)

        viewport = PandaViewport()
        viewport.setObjectName("viewportContainer")
        viewport.setMinimumSize(placeholder.minimumSize())

        splitter.insertWidget(idx, viewport)
        placeholder.setParent(None)  # type: ignore[call-overload]
        placeholder.deleteLater()

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([250, 1030])
        return viewport

    @property
    def widget(self) -> QMainWindow:
        return self._window

    def show(self) -> None:
        self._window.show()

    def close(self) -> None:
        self._window.close()
