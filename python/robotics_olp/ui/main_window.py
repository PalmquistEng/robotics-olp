"""Main window — loads layout from main_window.ui, replaces the viewport
placeholder with the AIS viewport widget at runtime."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, Qt
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QMainWindow,
    QMenu,
    QSplitter,
    QTabWidget,
    QToolBar,
    QToolButton,
    QTreeView,
    QWidget,
)

from robotics_olp.infrastructure.occ_viewer.viewport_widget import OccViewport
from robotics_olp.ui.widgets.measurement_panel import MeasurementPanel
from robotics_olp.ui.widgets.property_panel import PropertyPanel
from robotics_olp.ui.widgets.section_panel import SectionPanel

_PROPERTIES_TAB_TITLE = "Properties"
_MEASUREMENT_TAB_TITLE = "Measurement"
_SECTION_TAB_TITLE = "Section"

_UI_PATH = Path(__file__).parent / "main_window.ui"


class MainWindow:
    """Loads the .ui file, then swaps the native viewportContainer placeholder
    with an :class:`OccViewport` inside the splitter."""

    def __init__(self) -> None:
        loader = QUiLoader()
        ui_file = QFile(str(_UI_PATH))
        if not ui_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f"Cannot open UI file: {_UI_PATH}")
        self._window: QMainWindow = loader.load(ui_file)  # type: ignore[assignment]
        ui_file.close()

        self.assembly_tree: QTreeView = self._window.findChild(QTreeView, "assemblyTree")  # type: ignore[assignment]
        self.properties_panel: QTabWidget = self._window.findChild(QTabWidget, "propertiesPanel")  # type: ignore[assignment]
        self._replace_properties_table_with_panel()
        self.action_open: QAction = self._window.findChild(QAction, "actionOpen")  # type: ignore[assignment]
        self.action_exit: QAction = self._window.findChild(QAction, "actionExit")  # type: ignore[assignment]

        self.action_fit_all, self.projection_group, self.view_presets_button = (
            self._build_view_tools()
        )
        self.view_mode_group, self.view_mode_button = self._add_view_mode_dropdown()
        self.action_inspection_mode = self._add_inspection_toggle()
        self.action_measurement_mode = self._add_measurement_toggle()
        self.action_section_mode = self._add_section_toggle()

        self.viewport = self._replace_viewport_placeholder()

    _VIEW_PRESETS: list[tuple[str, str]] = [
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
        from robotics_olp.domain.model.selection import ProjectionMode

        proj_group = QActionGroup(self._window)
        proj_group.setExclusive(True)

        proj_menu = QMenu(self._window)
        persp_action = QAction(ProjectionMode.PERSPECTIVE.value, self._window)
        persp_action.setCheckable(True)
        persp_action.setData(ProjectionMode.PERSPECTIVE)
        proj_group.addAction(persp_action)
        proj_menu.addAction(persp_action)

        ortho_action = QAction(ProjectionMode.ORTHOGRAPHIC.value, self._window)
        ortho_action.setCheckable(True)
        ortho_action.setChecked(True)
        ortho_action.setData(ProjectionMode.ORTHOGRAPHIC)
        proj_group.addAction(ortho_action)
        proj_menu.addAction(ortho_action)

        proj_button = QToolButton()
        proj_button.setText(ProjectionMode.ORTHOGRAPHIC.value)
        proj_button.setMenu(proj_menu)
        proj_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        proj_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        proj_button.setMinimumWidth(100)
        proj_group.triggered.connect(lambda a: proj_button.setText(a.text()))
        toolbar.addWidget(proj_button)

        toolbar.addSeparator()

        # --- View presets dropdown ---
        from robotics_olp.domain.model.selection import ViewPreset

        _PRESET_ORDER = [
            ViewPreset.FRONT,
            ViewPreset.BACK,
            ViewPreset.RIGHT,
            ViewPreset.LEFT,
            ViewPreset.TOP,
            ViewPreset.BOTTOM,
            ViewPreset.ISOMETRIC,
        ]
        view_menu = QMenu(self._window)
        for preset, (label, shortcut) in zip(_PRESET_ORDER, self._VIEW_PRESETS):
            action = QAction(label, self._window)
            action.setData(preset)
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

    def _add_view_mode_dropdown(
        self,
    ) -> tuple[QActionGroup, QToolButton]:
        """Add View Mode dropdown: Shaded, Shaded with Edges, Wireframe."""
        from robotics_olp.domain.model.selection import ViewMode

        toolbar: QToolBar = self._window.findChild(QToolBar, "mainToolBar")  # type: ignore[assignment]
        toolbar.addSeparator()

        view_mode_group = QActionGroup(self._window)
        view_mode_group.setExclusive(True)

        view_mode_menu = QMenu(self._window)
        mode_actions: dict[ViewMode, QAction] = {}
        for mode, label in [
            (ViewMode.SHADED, "Shaded"),
            (ViewMode.SHADED_WITH_EDGES, "Shaded with Edges"),
            (ViewMode.WIREFRAME, "Wireframe"),
        ]:
            action = QAction(label, self._window)
            action.setCheckable(True)
            action.setChecked(mode == ViewMode.SHADED_WITH_EDGES)
            action.setData(mode)
            view_mode_group.addAction(action)
            view_mode_menu.addAction(action)
            mode_actions[mode] = action

        view_mode_button = QToolButton()
        view_mode_button.setText("Shaded with Edges")
        view_mode_button.setMenu(view_mode_menu)
        view_mode_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        view_mode_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        view_mode_button.setMinimumWidth(160)
        view_mode_button.setToolTip("Display mode: mesh and edge visibility")
        view_mode_group.triggered.connect(
            lambda a: view_mode_button.setText(a.text())
        )
        toolbar.addWidget(view_mode_button)

        self.view_mode_actions = mode_actions
        return view_mode_group, view_mode_button

    def _add_inspection_toggle(self) -> QAction:
        """Add checkable Inspection Mode toolbar button."""
        toolbar: QToolBar = self._window.findChild(QToolBar, "mainToolBar")  # type: ignore[assignment]
        toolbar.addSeparator()
        action = QAction("Inspection Mode", self._window)
        action.setCheckable(True)
        action.setChecked(False)
        action.setToolTip("Make selected instance transparent to inspect it in context")
        toolbar.addAction(action)
        return action

    def _add_measurement_toggle(self) -> QAction:
        """Add checkable Measurement Mode toolbar button."""
        toolbar: QToolBar = self._window.findChild(QToolBar, "mainToolBar")  # type: ignore[assignment]
        toolbar.addSeparator()
        action = QAction("Measure", self._window)
        action.setCheckable(True)
        action.setChecked(False)
        action.setToolTip("Snap to vertices, edges, faces; click to accumulate measurement points")
        toolbar.addAction(action)
        return action

    def _add_section_toggle(self) -> QAction:
        """Add checkable Section Mode toolbar button right after Measure."""
        toolbar: QToolBar = self._window.findChild(QToolBar, "mainToolBar")  # type: ignore[assignment]
        action = QAction("Section", self._window)
        action.setCheckable(True)
        action.setChecked(False)
        action.setToolTip(
            "Section view: pick a planar face or a world axis to add a "
            "cutting plane; drag the offset to slide the cut",
        )
        toolbar.addAction(action)
        return action

    def _replace_viewport_placeholder(self) -> OccViewport:
        """Swap the plain QWidget placeholder from the .ui file with the
        AIS viewport, keeping its position in the splitter."""
        placeholder: QWidget = self._window.findChild(QWidget, "viewportContainer")  # type: ignore[assignment]
        main_splitter: QSplitter = self._window.findChild(QSplitter, "mainSplitter")  # type: ignore[assignment]
        left_splitter: QSplitter = self._window.findChild(QSplitter, "leftSplitter")  # type: ignore[assignment]

        idx = main_splitter.indexOf(placeholder)

        viewport = OccViewport()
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

        return viewport

    def _replace_properties_table_with_panel(self) -> None:
        """Replace the legacy QTableWidget with the structured PropertyPanel.

        Both the PropertyPanel and MeasurementPanel are parented into the same
        ``propertiesLayout``; exactly one is visible at a time (see
        :meth:`set_measurement_panel_active`). Measurement mode re-titles the tab to
        "Measurement" — swapping *widgets* rather than *tabs* keeps the user's tab
        position in the splitter stable across mode changes.
        """
        from PySide6.QtWidgets import QTableWidget

        table = self._window.findChild(QTableWidget, "propertiesTable")
        if table is None:
            return
        layout = table.parent().layout()
        layout.removeWidget(table)
        table.setParent(None)
        table.deleteLater()
        self.property_panel = PropertyPanel()
        self.measurement_panel = MeasurementPanel()
        self.measurement_panel.setVisible(False)
        self.section_panel = SectionPanel()
        self.section_panel.setVisible(False)
        layout.addWidget(self.property_panel)
        layout.addWidget(self.measurement_panel)
        layout.addWidget(self.section_panel)
        self._properties_tab_index = self.properties_panel.indexOf(
            self.properties_panel.findChild(QWidget, "tabProperties"),
        )

    def _set_active_side_panel(self, title: str) -> None:
        """Retitle the shared tab to match whichever panel is visible."""
        idx = getattr(self, "_properties_tab_index", -1)
        if idx >= 0:
            self.properties_panel.setTabText(idx, title)

    def set_measurement_panel_active(self, active: bool) -> None:
        """Swap the left-bottom panel to the Measurement view while Measure mode is on.

        Flips widget visibility and retitles the "Properties" tab so the user sees
        ``Measurement`` while picking. The tab stays in the same splitter position
        so the layout doesn't jump on mode changes. Section panel is always hidden
        by this call — the two modes are mutually exclusive.
        """
        self.property_panel.setVisible(not active)
        self.measurement_panel.setVisible(active)
        if active:
            self.section_panel.setVisible(False)
        self._set_active_side_panel(
            _MEASUREMENT_TAB_TITLE if active else _PROPERTIES_TAB_TITLE,
        )

    def set_section_panel_active(self, active: bool) -> None:
        """Swap the left-bottom panel to the Section view while Section mode is on.

        Mirrors :meth:`set_measurement_panel_active`. When activated, hides both
        the Properties and Measurement panels; when deactivated, returns to the
        default Properties panel.
        """
        self.section_panel.setVisible(active)
        if active:
            self.measurement_panel.setVisible(False)
            self.property_panel.setVisible(False)
        else:
            # Only restore Properties if Measurement isn't currently active.
            if not self.measurement_panel.isVisible():
                self.property_panel.setVisible(True)
        self._set_active_side_panel(
            _SECTION_TAB_TITLE if active else _PROPERTIES_TAB_TITLE,
        )

    @property
    def widget(self) -> QMainWindow:
        return self._window

    def show(self) -> None:
        self._window.show()

    def close(self) -> None:
        self._window.close()
