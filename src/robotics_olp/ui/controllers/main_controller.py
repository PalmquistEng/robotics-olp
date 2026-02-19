"""Main controller: wires UI signals to app services and the Panda3D viewer."""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QAction, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QFileDialog

from robotics_olp.app.config.models import AppConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance

if TYPE_CHECKING:
    from robotics_olp.infrastructure.panda3d.offscreen_viewer import OffscreenPandaViewer
    from robotics_olp.ui.main_window import MainWindow


class SelectionMode(Enum):
    INSTANCE = auto()
    FACE = auto()
    EDGE = auto()
    VERTEX = auto()


class MainController(QObject):
    """Connects MainWindow signals to the app layer and OffscreenPandaViewer."""

    def __init__(
        self,
        window: MainWindow,
        viewer: OffscreenPandaViewer,
        config: AppConfig,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self._viewer = viewer
        self._config = config
        self._assembly: Assembly | None = None
        self._tree_model: QStandardItemModel | None = None
        self._updating_tree = False
        self._selection_mode = SelectionMode.INSTANCE

        actions = window.select_mode_group.actions()
        self._select_action_map: dict[QAction, SelectionMode] = dict(
            zip(actions, SelectionMode, strict=False),
        )

        window.action_open.triggered.connect(self._on_open)
        window.action_exit.triggered.connect(self._on_exit)
        window.select_mode_group.triggered.connect(self._on_select_mode_changed)

    # -- Menu actions ------------------------------------------------------

    def _on_open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self._window.widget,
            "Open STEP File",
            "",
            "STEP Files (*.step *.stp);;All Files (*)",
        )
        if not path:
            return

        from robotics_olp.app.services.model_loader import load_model

        self._assembly = load_model(path, config=self._config.cad)
        self._build_tree()
        self._viewer.load_assembly(self._assembly)
        self._window.widget.statusBar().showMessage(f"Loaded {path}", 5000)

    def _on_exit(self) -> None:
        self._window.close()

    # -- Selection mode ----------------------------------------------------

    @property
    def selection_mode(self) -> SelectionMode:
        return self._selection_mode

    def _on_select_mode_changed(self, action: QAction) -> None:
        mode = self._select_action_map.get(action)
        if mode is None:
            return
        self._selection_mode = mode
        label = action.text()
        self._window.widget.statusBar().showMessage(f"Selection: {label}", 3000)

    # -- Assembly tree -----------------------------------------------------

    def _build_tree(self) -> None:
        if self._assembly is None:
            return

        model = QStandardItemModel()
        model.setHorizontalHeaderLabels(["Assembly"])
        self._populate_node(self._assembly, model.invisibleRootItem())
        model.itemChanged.connect(self._on_item_changed)

        self._tree_model = model
        self._window.assembly_tree.setModel(model)
        self._window.assembly_tree.expandAll()

    def _populate_node(
        self,
        node: Assembly | ComponentInstance,
        parent_item: QStandardItem,
    ) -> None:
        if isinstance(node, Assembly):
            asm_name = node.name or "Assembly"
            assembly_item = QStandardItem(asm_name)
            assembly_item.setCheckable(True)
            assembly_item.setCheckState(Qt.CheckState.Checked)
            assembly_item.setData(node, Qt.ItemDataRole.UserRole)
            parent_item.appendRow(assembly_item)
            for child in node.nodes:
                self._populate_node(child, assembly_item)
        else:
            name = node.name or node.part.metadata.get("name", "Component")
            item = QStandardItem(name)
            item.setCheckable(True)
            item.setCheckState(
                Qt.CheckState.Checked if node.visible else Qt.CheckState.Unchecked,
            )
            item.setData(node, Qt.ItemDataRole.UserRole)
            parent_item.appendRow(item)

    def _on_item_changed(self, item: QStandardItem) -> None:
        if self._updating_tree:
            return

        domain_obj = item.data(Qt.ItemDataRole.UserRole)
        visible = item.checkState() == Qt.CheckState.Checked

        if isinstance(domain_obj, ComponentInstance):
            domain_obj.visible = visible
            self._viewer.update_visibility(domain_obj.id, visible)
        elif isinstance(domain_obj, Assembly):
            self._set_assembly_visible(item, domain_obj, visible)

    def _set_assembly_visible(
        self,
        item: QStandardItem,
        assembly: Assembly,
        visible: bool,
    ) -> None:
        """Recursively toggle all children of an assembly node."""
        self._updating_tree = True
        try:
            self._toggle_children_recursive(item, visible)
        finally:
            self._updating_tree = False

    def _toggle_children_recursive(self, parent_item: QStandardItem, visible: bool) -> None:
        check = Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked
        for row in range(parent_item.rowCount()):
            child = parent_item.child(row)
            if child is None:
                continue
            child.setCheckState(check)
            child_obj = child.data(Qt.ItemDataRole.UserRole)
            if isinstance(child_obj, ComponentInstance):
                child_obj.visible = visible
                self._viewer.update_visibility(child_obj.id, visible)
            self._toggle_children_recursive(child, visible)
