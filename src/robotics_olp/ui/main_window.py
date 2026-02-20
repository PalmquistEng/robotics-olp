"""Main window — loads layout from main_window.ui, replaces the viewport
placeholder with the live PandaViewport widget at runtime."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, Qt
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QMainWindow,
    QMenu,
    QSplitter,
    QTableWidget,
    QTabWidget,
    QToolBar,
    QToolButton,
    QTreeView,
    QWidget,
)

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
        self.properties_panel: QTabWidget = self._window.findChild(QTabWidget, "propertiesPanel")  # type: ignore[assignment]
        self.properties_table: QTableWidget = self._window.findChild(QTableWidget, "propertiesTable")  # type: ignore[assignment]
        self.action_open: QAction = self._window.findChild(QAction, "actionOpen")  # type: ignore[assignment]
        self.action_exit: QAction = self._window.findChild(QAction, "actionExit")  # type: ignore[assignment]

        self.select_mode_group, self.select_mode_button = self._build_select_mode_tool()
        self.action_fit_all, self.projection_group, self.view_presets_button = (
            self._build_view_tools()
        )

        self.viewport = self._replace_viewport_placeholder()

    _SELECT_MODES = [
        ("Instance", "1"),
        ("Face", "2"),
        ("Edge", "3"),
        ("Vertex", "4"),
    ]

    def _build_select_mode_tool(self) -> tuple[QActionGroup, QToolButton]:
        """Build a single toolbar dropdown for selection-mode switching."""
        group = QActionGroup(self._window)
        group.setExclusive(True)

        menu = QMenu(self._window)
        for i, (label, shortcut) in enumerate(self._SELECT_MODES):
            action = QAction(label, self._window)
            action.setCheckable(True)
            action.setShortcut(shortcut)
            if i == 0:
                action.setChecked(True)
            group.addAction(action)
            menu.addAction(action)

        button = QToolButton()
        button.setText(group.checkedAction().text())
        button.setMenu(menu)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        button.setMinimumWidth(90)

        group.triggered.connect(lambda a: button.setText(a.text()))

        toolbar: QToolBar = self._window.findChild(QToolBar, "mainToolBar")  # type: ignore[assignment]
        toolbar.addWidget(button)

        return group, button

    _VIEW_PRESETS = [
        ("Front", ""),
        ("Back", ""),
        ("Right", ""),
        ("Left", ""),
        ("Top", ""),
        ("Bottom", ""),
        ("Isometric", ""),
    ]

    def _build_view_tools(
        self,
    ) -> tuple[QAction, QActionGroup, QToolButton]:
        """Build Fit All button, Perspective/Ortho toggle, and view-presets dropdown."""
        toolbar: QToolBar = self._window.findChild(QToolBar, "mainToolBar")  # type: ignore[assignment]
        toolbar.addSeparator()

        # --- Fit All ---
        fit_action = QAction("Fit All", self._window)
        fit_action.setShortcut("F")
        fit_action.setToolTip("Fit entire model in view (F)")
        toolbar.addAction(fit_action)

        toolbar.addSeparator()

        # --- Perspective / Orthographic toggle ---
        proj_group = QActionGroup(self._window)
        proj_group.setExclusive(True)

        proj_menu = QMenu(self._window)
        persp_action = QAction("Perspective", self._window)
        persp_action.setCheckable(True)
        persp_action.setChecked(True)
        proj_group.addAction(persp_action)
        proj_menu.addAction(persp_action)

        ortho_action = QAction("Orthographic", self._window)
        ortho_action.setCheckable(True)
        proj_group.addAction(ortho_action)
        proj_menu.addAction(ortho_action)

        proj_button = QToolButton()
        proj_button.setText("Perspective")
        proj_button.setMenu(proj_menu)
        proj_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        proj_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        proj_button.setMinimumWidth(100)
        proj_group.triggered.connect(lambda a: proj_button.setText(a.text()))
        toolbar.addWidget(proj_button)

        toolbar.addSeparator()

        # --- View presets dropdown ---
        view_menu = QMenu(self._window)
        for label, shortcut in self._VIEW_PRESETS:
            action = QAction(label, self._window)
            action.setData(label.lower())
            if shortcut:
                action.setShortcut(shortcut)
            view_menu.addAction(action)

        view_button = QToolButton()
        view_button.setText("Views")
        view_button.setMenu(view_menu)
        view_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        view_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        view_button.setMinimumWidth(70)
        toolbar.addWidget(view_button)

        self.view_presets_menu = view_menu

        return fit_action, proj_group, view_button

    def _replace_viewport_placeholder(self) -> PandaViewport:
        """Swap the plain QWidget placeholder from the .ui file with a
        PandaViewport, keeping its position in the splitter."""
        placeholder: QWidget = self._window.findChild(QWidget, "viewportContainer")  # type: ignore[assignment]
        main_splitter: QSplitter = self._window.findChild(QSplitter, "mainSplitter")  # type: ignore[assignment]
        left_splitter: QSplitter = self._window.findChild(QSplitter, "leftSplitter")  # type: ignore[assignment]

        idx = main_splitter.indexOf(placeholder)

        viewport = PandaViewport()
        viewport.setObjectName("viewportContainer")
        viewport.setMinimumSize(placeholder.minimumSize())

        main_splitter.insertWidget(idx, viewport)
        placeholder.setParent(None)  # type: ignore[call-overload]
        placeholder.deleteLater()

        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)
        main_splitter.setSizes([250, 1030])

        left_splitter.setStretchFactor(0, 1)
        left_splitter.setStretchFactor(1, 0)
        left_splitter.setSizes([500, 300])

        self.properties_table.horizontalHeader().setStretchLastSection(True)

        return viewport

    @property
    def widget(self) -> QMainWindow:
        return self._window

    def show(self) -> None:
        self._window.show()

    def close(self) -> None:
        self._window.close()
