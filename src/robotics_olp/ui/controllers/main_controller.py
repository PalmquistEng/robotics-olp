"""Main controller: wires UI signals to app services and the Panda3D viewer."""

from __future__ import annotations

import time
from enum import Enum, auto
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QAction, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QMenu,
    QTableWidgetItem,
)

from robotics_olp.app.config.models import AppConfig
from robotics_olp.app.services.model_loader import load_model
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.material import Material
from robotics_olp.domain.services.material_library import MaterialLibrary
from robotics_olp.domain.services.material_service import (
    compute_instance_mass,
    resolve_material,
)
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.ui.material_dialog import MaterialDialog

if TYPE_CHECKING:
    from robotics_olp.infrastructure.panda3d.offscreen_viewer import OffscreenPandaViewer
    from robotics_olp.ui.main_window import MainWindow


class SelectionMode(Enum):
    INSTANCE = auto()
    FACE = auto()
    EDGE = auto()
    VERTEX = auto()


_SELECTION_TO_PICK: dict[SelectionMode, PickMode] = {
    SelectionMode.INSTANCE: PickMode.INSTANCE,
    SelectionMode.FACE: PickMode.FACE,
    SelectionMode.EDGE: PickMode.EDGE,
    SelectionMode.VERTEX: PickMode.VERTEX,
}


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
        self._instance_items: dict[object, QStandardItem] = {}
        self._instance_lookup: dict[object, ComponentInstance] = {}
        self._parent_chain_cache: dict[object, list[Assembly]] = {}
        self._updating_tree = False
        self._selection_mode = SelectionMode.INSTANCE
        self._last_hover_key: tuple[object, ...] | None = None
        self._last_hover_pos: tuple[int, int] | None = None
        self._last_hover_time: float = 0.0
        self._material_library = MaterialLibrary()

        actions = window.select_mode_group.actions()
        self._select_action_map: dict[QAction, SelectionMode] = dict(
            zip(actions, SelectionMode, strict=False),
        )

        self._selecting_from_viewport = False

        window.action_open.triggered.connect(self._on_open)
        window.action_exit.triggered.connect(self._on_exit)
        window.select_mode_group.triggered.connect(self._on_select_mode_changed)
        window.viewport.pick_requested.connect(self._on_pick)
        window.viewport.hover_requested.connect(self._on_hover)
        window.viewport.hover_cleared.connect(self._on_hover_clear)

        window.action_fit_all.triggered.connect(self._on_fit_all)
        window.projection_group.triggered.connect(self._on_projection_changed)
        window.view_presets_menu.triggered.connect(self._on_view_preset)

        window.assembly_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        window.assembly_tree.customContextMenuRequested.connect(self._on_tree_context_menu)

    # -- Menu actions ------------------------------------------------------

    def _on_open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self._window.widget,
            "Open CAD File",
            "",
            "CAD Files (*.step *.stp *.iges *.igs);;STEP Files (*.step *.stp);;IGES Files (*.iges *.igs);;All Files (*)",
        )
        if not path:
            return

        self._assembly = load_model(path, config=self._config.cad)
        self._build_tree()
        self._viewer.load_assembly(self._assembly)
        self._viewer.fit_all()
        self._window.widget.statusBar().showMessage(f"Loaded {path}", 5000)

    def _on_exit(self) -> None:
        self._window.close()

    # -- View commands -----------------------------------------------------

    def _on_fit_all(self) -> None:
        self._viewer.fit_all()

    def _on_projection_changed(self, action: QAction) -> None:
        ortho = action.text() == "Orthographic"
        self._viewer.set_orthographic(ortho)
        label = "Orthographic" if ortho else "Perspective"
        self._window.widget.statusBar().showMessage(f"Projection: {label}", 3000)

    def _on_view_preset(self, action: QAction) -> None:
        name = action.data()
        if name:
            self._viewer.set_view_preset(name)
            self._window.widget.statusBar().showMessage(f"View: {action.text()}", 3000)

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

    # -- Hover & Picking ---------------------------------------------------

    _HOVER_INTERVAL_S = 0.033  # ~30 Hz

    @staticmethod
    def _pick_key(result: PickResult | None) -> tuple[object, ...] | None:
        if result is None:
            return None
        return (result.mode, result.instance_id, result.face_index,
                result.edge_index, result.vertex_index)

    def _on_hover(self, px: int, py: int) -> None:
        pos = (px, py)
        if pos == self._last_hover_pos:
            return
        self._last_hover_pos = pos

        now = time.monotonic()
        if now - self._last_hover_time < self._HOVER_INTERVAL_S:
            return
        self._last_hover_time = now

        pick_mode = _SELECTION_TO_PICK[self._selection_mode]
        result = self._viewer.pick(px, py, pick_mode)
        key = self._pick_key(result)
        if key == self._last_hover_key:
            return
        self._last_hover_key = key
        self._viewer.set_hover_highlight(result)

    def _on_hover_clear(self) -> None:
        self._last_hover_key = None
        self._last_hover_pos = None
        self._viewer.set_hover_highlight(None)

    def _on_pick(self, px: int, py: int) -> None:
        pick_mode = _SELECTION_TO_PICK[self._selection_mode]
        result = self._viewer.pick(px, py, pick_mode)
        self._viewer.set_selection_highlight(result)
        self._show_pick_result(result)

    def _select_tree_instance(self, instance_id: object) -> None:
        """Highlight the matching instance in the assembly tree."""
        item = self._instance_items.get(instance_id)
        if item is None or self._tree_model is None:
            return
        index = self._tree_model.indexFromItem(item)
        self._selecting_from_viewport = True
        try:
            self._window.assembly_tree.setCurrentIndex(index)
            self._window.assembly_tree.scrollTo(
                index, QAbstractItemView.ScrollHint.EnsureVisible,
            )
        finally:
            self._selecting_from_viewport = False

    def _on_tree_selection_changed(self, current, _previous) -> None:  # noqa: ANN001
        """When the user clicks an item in the tree, highlight it and show properties."""
        if self._selecting_from_viewport or self._tree_model is None:
            return
        item = self._tree_model.itemFromIndex(current)
        if item is None:
            self._show_root_or_empty()
            return
        domain_obj = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(domain_obj, ComponentInstance):
            result = PickResult(
                mode=PickMode.INSTANCE,
                instance_id=domain_obj.id,
            )
            self._viewer.set_selection_highlight(result)
            self._show_pick_result(result)
        elif isinstance(domain_obj, Assembly):
            self._viewer.set_selection_highlight(None)
            if domain_obj.file_metadata is not None:
                self._show_file_metadata(domain_obj)
            else:
                self._window.properties_table.setRowCount(0)
        else:
            self._viewer.set_selection_highlight(None)
            self._window.properties_table.setRowCount(0)

    def _show_root_or_empty(self) -> None:
        """Show file metadata when nothing selected, if root has it."""
        if self._assembly is not None and self._assembly.file_metadata is not None:
            self._show_file_metadata(self._assembly)
        else:
            self._window.properties_table.setRowCount(0)

    def _show_file_metadata(self, assembly: Assembly) -> None:
        """Populate property table with File Information and Model Summary."""
        props: list[tuple[str, str]] = []
        meta = assembly.file_metadata
        summary = assembly.model_summary

        if meta is not None:
            props.append(("File name", meta.file_name))
            props.append(("Schema", meta.step_schema or "—"))
            props.append(("Authoring system", meta.authoring_system or "—"))
            if meta.export_date is not None:
                props.append(("Export date", meta.export_date.strftime("%Y-%m-%d %H:%M")))
            else:
                props.append(("Export date", "—"))
            props.append(("Author", meta.author or "—"))
            props.append(("Organization", meta.organization or "—"))
            props.append(("File size", meta.format_file_size()))
            props.append(("", ""))  # separator

        if summary is not None:
            props.append(("Assemblies", f"{summary.assemblies:,}"))
            props.append(("Parts", f"{summary.parts:,}"))
            props.append(("Instances", f"{summary.instances:,}"))
            props.append(("Faces", f"{summary.faces:,}"))
            props.append(("Edges", f"{summary.edges:,}"))
            props.append(("Vertices", f"{summary.vertices:,}"))

        self._fill_table(props)

    def _show_pick_result(self, result: PickResult | None) -> None:
        table = self._window.properties_table
        table.setRowCount(0)

        if result is None:
            self._window.assembly_tree.clearSelection()
            self._window.widget.statusBar().showMessage("No selection", 3000)
            return

        self._select_tree_instance(result.instance_id)
        instance = self._find_instance(result.instance_id)

        props: list[tuple[str, str]] = []

        if result.mode == PickMode.INSTANCE:
            self._props_for_instance(props, instance)
        elif result.mode == PickMode.FACE and result.face_index is not None:
            self._props_for_face(props, instance, result.face_index)
        elif result.mode == PickMode.EDGE and result.edge_index is not None:
            self._props_for_edge(props, instance, result.edge_index)
        elif result.mode == PickMode.VERTEX and result.vertex_index is not None:
            self._props_for_vertex(props, instance, result.vertex_index)

        self._fill_table(props)

        status = f"Picked: {result.mode.name}"
        if result.face_index is not None:
            status += f" face {result.face_index}"
        self._window.widget.statusBar().showMessage(status, 5000)

    # -- Property builders per entity type -----------------------------------

    @staticmethod
    def _fmt(value: float | None, decimals: int = 3, unit: str = "") -> str:
        if value is None:
            return "—"
        s = f"{value:.{decimals}f}"
        return f"{s} {unit}".strip()

    def _props_for_instance(
        self,
        props: list[tuple[str, str]],
        instance: ComponentInstance | None,
    ) -> None:
        if instance is None:
            props.append(("Instance", "(not found)"))
            return
        name = instance.name or instance.part.metadata.get("name", "—")
        props.append(("Name", name))

        mesh = instance.part.mesh
        bbox = mesh.bounding_box()
        if bbox is not None:
            lo, hi = bbox
            dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
            props.append(("Dimensions", f"{self._fmt(dx)} x {self._fmt(dy)} x {self._fmt(dz)} mm"))

        if instance.part.volume_m3 is not None:
            vol_cm3 = instance.part.volume_m3 * 1e6
            props.append(("Volume", self._fmt(vol_cm3, 2, "cm³")))
        else:
            props.append(("Volume", self._fmt(mesh.volume(), 2, "mm³")))

        props.append(("Surface Area", self._fmt(mesh.surface_area(), 2, "mm²")))

        parent_chain = self._get_parent_chain(instance)
        material = resolve_material(instance, parent_chain)
        if material is not None:
            props.append(("Material", material.name))
            props.append(("Density", self._fmt(material.density, 1, "kg/m³")))
            mass = compute_instance_mass(instance, parent_chain)
            if mass is not None:
                if mass < 1.0:
                    props.append(("Mass", self._fmt(mass * 1000, 2, "g")))
                else:
                    props.append(("Mass", self._fmt(mass, 3, "kg")))
        else:
            props.append(("Material", "—"))

    def _props_for_face(
        self,
        props: list[tuple[str, str]],
        instance: ComponentInstance | None,
        face_index: int,
    ) -> None:
        if instance is None:
            props.append(("Face", f"#{face_index}"))
            return
        brep = instance.part.brep
        if face_index < len(brep.faces):
            face = brep.faces[face_index]
            props.append(("Type", face.surface_type))
            props.append(("Area", self._fmt(face.area, 3, "mm²")))
            if face.radius is not None:
                props.append(("Radius", self._fmt(face.radius, 3, "mm")))
        else:
            props.append(("Face", f"#{face_index}"))

    def _props_for_edge(
        self,
        props: list[tuple[str, str]],
        instance: ComponentInstance | None,
        edge_index: int,
    ) -> None:
        if instance is None:
            props.append(("Edge", f"#{edge_index}"))
            return
        brep_idx = self._viewer.resolve_brep_edge_index(instance.part, edge_index)
        if brep_idx is not None and brep_idx < len(instance.part.brep.edges):
            edge = instance.part.brep.edges[brep_idx]
            props.append(("Type", edge.curve_type))
            props.append(("Length", self._fmt(edge.length, 3, "mm")))
            if edge.radius is not None:
                props.append(("Radius", self._fmt(edge.radius, 3, "mm")))
        else:
            props.append(("Edge", f"#{edge_index} (no B-Rep match)"))

    def _props_for_vertex(
        self,
        props: list[tuple[str, str]],
        instance: ComponentInstance | None,
        vertex_index: int,
    ) -> None:
        if instance is None:
            props.append(("Vertex", f"#{vertex_index}"))
            return
        brep = instance.part.brep
        if vertex_index < len(brep.vertices):
            v = brep.vertices[vertex_index]
            x, y, z = v.position
            props.append(("Position", f"({x:.3f}, {y:.3f}, {z:.3f})"))
        else:
            props.append(("Vertex", f"#{vertex_index}"))

    def _fill_table(self, props: list[tuple[str, str]]) -> None:
        table = self._window.properties_table
        table.setRowCount(len(props))
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["Property", "Value"])
        for row, (key, value) in enumerate(props):
            table.setItem(row, 0, QTableWidgetItem(key))
            table.setItem(row, 1, QTableWidgetItem(value))

    # -- Instance lookup (O(1) from caches built in _build_tree) -------------

    def _build_instance_caches(self) -> None:
        """Pre-compute instance-by-ID and parent-chain lookups for the current assembly."""
        self._instance_lookup.clear()
        self._parent_chain_cache.clear()
        if self._assembly is None:
            return

        def _walk(node: Assembly | ComponentInstance, chain: list[Assembly]) -> None:
            if isinstance(node, ComponentInstance):
                self._instance_lookup[node.id] = node
                self._parent_chain_cache[node.id] = list(chain)
            else:
                new_chain = [*chain, node]
                for child in node.nodes:
                    _walk(child, new_chain)

        _walk(self._assembly, [])

    def _get_parent_chain(self, instance: ComponentInstance) -> list[Assembly] | None:
        return self._parent_chain_cache.get(instance.id)

    def _find_instance(self, instance_id: object) -> ComponentInstance | None:
        return self._instance_lookup.get(instance_id)

    # -- Assembly tree -----------------------------------------------------

    def _build_tree(self) -> None:
        if self._assembly is None:
            return

        self._instance_items.clear()
        self._build_instance_caches()
        model = QStandardItemModel()
        model.setHorizontalHeaderLabels(["Assembly"])

        self._populate_node(self._assembly, model.invisibleRootItem())

        model.itemChanged.connect(self._on_item_changed)

        self._tree_model = model
        self._window.assembly_tree.setModel(model)
        self._window.assembly_tree.expandAll()
        self._window.assembly_tree.selectionModel().currentChanged.connect(
            self._on_tree_selection_changed,
        )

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
            self._instance_items[node.id] = item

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

    # -- Material assignment (right-click) -----------------------------------

    def _on_tree_context_menu(self, pos) -> None:  # noqa: ANN001
        index = self._window.assembly_tree.indexAt(pos)
        if not index.isValid() or self._tree_model is None:
            return
        item = self._tree_model.itemFromIndex(index)
        if item is None:
            return
        domain_obj = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(domain_obj, (ComponentInstance, Assembly)):
            return

        menu = QMenu(self._window.widget)

        assign_action = menu.addAction("Assign Material…")
        clear_action = menu.addAction("Clear Material Override")

        chosen = menu.exec(self._window.assembly_tree.viewport().mapToGlobal(pos))
        if chosen is assign_action:
            self._assign_material_dialog(domain_obj)
        elif chosen is clear_action:
            self._clear_material_override(domain_obj)

    def _assign_material_dialog(self, target: ComponentInstance | Assembly) -> None:
        current_mat = target.material_override if isinstance(target, (ComponentInstance, Assembly)) else None

        dlg = MaterialDialog(
            self._material_library,
            show_apply_children=isinstance(target, Assembly),
            current_material=current_mat,
            parent=self._window.widget,
        )
        if not dlg.exec():
            return

        material = dlg.selected_material

        if isinstance(target, Assembly):
            target.material_override = material
            if dlg.apply_to_children:
                self._apply_material_recursive(target, material)
        elif isinstance(target, ComponentInstance):
            target.material_override = material

        self._window.widget.statusBar().showMessage(
            f"Material: {material.name if material else 'cleared'}", 3000,
        )

    def _apply_material_recursive(
        self, node: Assembly | ComponentInstance, material: Material | None,
    ) -> None:
        """Set material override on all descendants."""
        if isinstance(node, ComponentInstance):
            node.material_override = material
        elif isinstance(node, Assembly):
            node.material_override = material
            for child in node.nodes:
                self._apply_material_recursive(child, material)

    def _clear_material_override(self, target: ComponentInstance | Assembly) -> None:
        if isinstance(target, ComponentInstance):
            target.material_override = None
        elif isinstance(target, Assembly):
            target.material_override = None
        self._window.widget.statusBar().showMessage("Material override cleared", 3000)
