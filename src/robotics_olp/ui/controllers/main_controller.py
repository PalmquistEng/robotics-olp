"""Main controller: wires UI signals to app services and the Panda3D viewer."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QPoint, Qt
from PySide6.QtGui import QAction, QBrush, QColor, QMouseEvent, QPalette, QPainter, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QMenu,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidgetItem,
    QTreeView,
)

from robotics_olp.app.config.models import AppConfig
from robotics_olp.app.services.model_loader import load_model
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.material import Material
from robotics_olp.domain.services.material_library import MaterialLibrary
from robotics_olp.domain.services.model_summary import compute_model_summary
from robotics_olp.domain.services.material_service import (
    compute_instance_mass,
    resolve_material,
)
from robotics_olp.domain.model.selection import PickMode, PickResult, SelectionScope
from robotics_olp.ui.material_dialog import MaterialDialog
from robotics_olp.ui.selection_state_machine import (
    Action,
    EventType,
    SelectionEvent,
    transition,
)

if TYPE_CHECKING:
    from robotics_olp.infrastructure.panda3d.offscreen_viewer import OffscreenPandaViewer
    from robotics_olp.ui.main_window import MainWindow


class _TreeDelegate(QStyledItemDelegate):
    """Paints tree rows without default selection highlight; branch area white, cell green/yellow by role."""

    def __init__(self, tree: QTreeView) -> None:
        super().__init__(tree)
        self._tree = tree

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index,
    ) -> None:
        from PySide6.QtCore import QRect

        opt = QStyleOptionViewItem(option)
        opt.state &= ~(QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_HasFocus)
        domain_obj = index.data(Qt.ItemDataRole.UserRole)
        selected_inst_id = self._tree.property("selectedInstanceId")
        selected_asm_id = self._tree.property("selectedAssemblyId")
        hover_inst_id = self._tree.property("hoverInstanceId")
        hover_asm_id = self._tree.property("hoverAssemblyId")
        is_selected_row = (
            domain_obj is not None
            and (
                (isinstance(domain_obj, ComponentInstance) and domain_obj.id == selected_inst_id)
                or (isinstance(domain_obj, Assembly) and domain_obj.id == selected_asm_id)
            )
        )
        is_hover_row = (
            domain_obj is not None
            and (
                (isinstance(domain_obj, ComponentInstance) and domain_obj.id == hover_inst_id)
                or (isinstance(domain_obj, Assembly) and domain_obj.id == hover_asm_id)
            )
        )
        white = QColor(255, 255, 255)
        green = QColor(0, 128, 0)
        yellow = QColor(255, 255, 0)
        if index.column() == 0 and (is_selected_row or is_hover_row):
            branch_rect = QRect(0, option.rect.y(), option.rect.left(), option.rect.height())
            if branch_rect.width() > 0:
                painter.fillRect(branch_rect, white)
        if is_hover_row:
            if index.column() == 0:
                painter.fillRect(option.rect, yellow)
            opt.palette.setColor(QPalette.ColorGroup.Normal, QPalette.ColorRole.Text, QColor(0, 0, 0))
        elif is_selected_row:
            if index.column() == 0:
                painter.fillRect(option.rect, green)
            opt.palette.setColor(QPalette.ColorGroup.Normal, QPalette.ColorRole.Text, white)
        super().paint(painter, opt, index)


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
        self._assembly_items: dict[object, QStandardItem] = {}
        self._instance_lookup: dict[object, ComponentInstance] = {}
        self._parent_chain_cache: dict[object, list[Assembly]] = {}
        self._updating_tree = False
        self._last_hover_key: tuple[object, ...] | None = None
        self._last_hover_pos: tuple[int, int] | None = None
        self._last_hover_time: float = 0.0
        self._selection_key: tuple[object, ...] | None = None
        self._selection_scope = SelectionScope.GLOBAL
        self._active_node_id: object | None = None  # Could extend to set[object] for multi-select later
        self._tree_hover_item: QStandardItem | None = None
        self._tree_selection_item: QStandardItem | None = None
        self._material_library = MaterialLibrary()

        self._selecting_from_viewport = False

        window.action_open.triggered.connect(self._on_open)
        window.action_exit.triggered.connect(self._on_exit)
        window.viewport.pick_requested.connect(self._on_pick)
        window.viewport.hover_requested.connect(self._on_hover)
        window.viewport.hover_cleared.connect(self._on_hover_clear)

        window.action_fit_all.triggered.connect(self._on_fit_all)
        window.projection_group.triggered.connect(self._on_projection_changed)
        window.view_presets_menu.triggered.connect(self._on_view_preset)

        window.assembly_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        window.assembly_tree.customContextMenuRequested.connect(self._on_tree_context_menu)
        tree = window.assembly_tree
        tree.setMouseTracking(True)
        tree.viewport().setMouseTracking(True)
        tree.installEventFilter(self)
        tree.viewport().installEventFilter(self)
        window.assembly_tree.setItemDelegate(_TreeDelegate(window.assembly_tree))
        window.assembly_tree.setStyleSheet(
            "QTreeView { show-decoration-selected: 0; }\n"
            "QTreeView::branch:selected { background-color: transparent; }\n"
            "QTreeView::branch:has-children:selected { background-color: transparent; }"
        )

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        tree = self._window.assembly_tree
        viewport = tree.viewport()
        if obj is not tree and obj is not viewport:
            return super().eventFilter(obj, event)
        if event.type() == QEvent.Type.Leave:
            self._clear_tree_hover()
            return super().eventFilter(obj, event)
        if event.type() != QEvent.Type.MouseMove or not isinstance(event, QMouseEvent):
            return super().eventFilter(obj, event)
        # indexAt() expects viewport coordinates
        if hasattr(event, "position"):
            pos = event.position().toPoint()
        else:
            pos = event.pos()
        if obj is viewport:
            viewport_pos = pos
        else:
            viewport_pos = viewport.mapFrom(tree, pos)
        self._on_tree_hover(viewport_pos)
        return super().eventFilter(obj, event)

    _TREE_GREEN = QColor(0, 128, 0)
    _TREE_WHITE = QColor(255, 255, 255)

    def _clear_tree_hover(self) -> None:
        if self._tree_hover_item is not None:
            if self._tree_hover_item is self._tree_selection_item:
                self._tree_hover_item.setBackground(QBrush(self._TREE_GREEN))
                self._tree_hover_item.setForeground(QBrush(self._TREE_WHITE))
            else:
                self._tree_hover_item.setBackground(QBrush())
                self._tree_hover_item.setForeground(QBrush())
            self._tree_hover_item = None
        self._window.assembly_tree.setProperty("hoverInstanceId", None)
        self._window.assembly_tree.setProperty("hoverAssemblyId", None)
        self._window.assembly_tree.viewport().update()
        self._viewer.set_assembly_hover_instances(None)
        self._viewer.set_hover_highlight(None)
        self._last_hover_key = None

    def _set_selected_tree_item(self, item: QStandardItem | None) -> None:
        """Set the tree row that shows selection (green background, white text). Clears previous unless it is the hover row."""
        if self._tree_selection_item is not None and self._tree_selection_item is not self._tree_hover_item:
            self._tree_selection_item.setBackground(QBrush())
            self._tree_selection_item.setForeground(QBrush())
        self._tree_selection_item = item
        tree = self._window.assembly_tree
        if item is not None:
            item.setBackground(QBrush(self._TREE_GREEN))
            item.setForeground(QBrush(self._TREE_WHITE))
            domain = item.data(Qt.ItemDataRole.UserRole)
            if isinstance(domain, ComponentInstance):
                tree.setProperty("selectedInstanceId", domain.id)
                tree.setProperty("selectedAssemblyId", None)
            elif isinstance(domain, Assembly):
                tree.setProperty("selectedInstanceId", None)
                tree.setProperty("selectedAssemblyId", domain.id)
            else:
                tree.setProperty("selectedInstanceId", None)
                tree.setProperty("selectedAssemblyId", None)
        else:
            tree.setProperty("selectedInstanceId", None)
            tree.setProperty("selectedAssemblyId", None)
        tree.viewport().update()

    def _on_tree_hover(self, viewport_pos: QPoint) -> None:
        tree = self._window.assembly_tree
        index = tree.indexAt(viewport_pos)
        if not index.isValid() or self._tree_model is None:
            self._clear_tree_hover()
            return
        item = self._tree_model.itemFromIndex(index)
        if item is None:
            self._clear_tree_hover()
            return
        domain_obj = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(domain_obj, (ComponentInstance, Assembly)):
            self._clear_tree_hover()
            return
        is_selected = (
            (isinstance(domain_obj, ComponentInstance) and domain_obj.id == tree.property("selectedInstanceId"))
            or (isinstance(domain_obj, Assembly) and domain_obj.id == tree.property("selectedAssemblyId"))
        )
        if is_selected:
            self._clear_tree_hover()
            return
        if self._tree_hover_item is item:
            return
        if self._tree_hover_item is not None:
            if self._tree_hover_item is self._tree_selection_item:
                self._tree_hover_item.setBackground(QBrush(self._TREE_GREEN))
                self._tree_hover_item.setForeground(QBrush(self._TREE_WHITE))
            else:
                self._tree_hover_item.setBackground(QBrush())
                self._tree_hover_item.setForeground(QBrush())
        self._tree_hover_item = item
        item.setBackground(QBrush(QColor("yellow")))
        item.setForeground(QBrush(QColor(0, 0, 0)))
        if isinstance(domain_obj, Assembly):
            tree.setProperty("hoverInstanceId", None)
            tree.setProperty("hoverAssemblyId", domain_obj.id)
            tree.viewport().update()
            instance_ids = self._instances_in_subtree(domain_obj.id)
            self._viewer.set_assembly_hover_instances(instance_ids)
            self._last_hover_key = ("assembly", domain_obj.id)
        else:
            tree.setProperty("hoverInstanceId", domain_obj.id)
            tree.setProperty("hoverAssemblyId", None)
            tree.viewport().update()
            result = PickResult(mode=PickMode.INSTANCE, instance_id=domain_obj.id)
            self._viewer.set_hover_highlight(result)
            self._last_hover_key = self._pick_key(result)
        self._window.viewport.update()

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

    # -- Hover & Picking ---------------------------------------------------

    _HOVER_INTERVAL_S = 0.033  # ~30 Hz

    @staticmethod
    def _pick_key(result: PickResult | None) -> tuple[object, ...] | None:
        if result is None:
            return None
        return (result.mode, result.instance_id, result.face_index,
                result.edge_index, result.vertex_index)

    def _instances_in_subtree(self, assembly_id: object) -> set[object]:
        """Instance IDs whose parent chain contains the given assembly (they are in its subtree)."""
        out: set[object] = set()
        for iid, chain in self._parent_chain_cache.items():
            if any(a.id == assembly_id for a in chain):
                out.add(iid)
        return out

    def _apply_ghost_for_scope(self) -> None:
        """Apply ghost state from current scope and active_node_id."""
        if self._selection_scope == SelectionScope.GLOBAL:
            self._viewer.set_ghosted_instances(set())
            return
        if self._selection_scope == SelectionScope.SUBASSEMBLY and self._active_node_id is not None:
            active = self._instances_in_subtree(self._active_node_id)
            all_iids = set(self._instance_lookup.keys())
            ghosted = all_iids - active
            self._viewer.set_ghosted_instances(ghosted)
            return
        if self._selection_scope == SelectionScope.INSTANCE and self._active_node_id is not None:
            all_iids = set(self._instance_lookup.keys())
            ghosted = all_iids - {self._active_node_id}
            self._viewer.set_ghosted_instances(ghosted)
            return
        self._viewer.set_ghosted_instances(set())

    def _dispatch_selection_event(self, event: SelectionEvent) -> None:
        """Run state machine transition and execute returned actions."""
        t = transition(
            self._selection_scope,
            self._active_node_id,
            event,
            root_assembly_id=self._assembly.id if self._assembly else None,
            instances_in_subtree=self._instances_in_subtree,
        )
        self._selection_scope = t.scope
        self._active_node_id = t.active_node_id
        for act, payload in t.actions:
            self._execute_action(act, payload)

    def _execute_action(self, action: Action, payload: object) -> None:
        """Execute one action returned by the state machine."""
        if action == Action.APPLY_GHOST:
            self._apply_ghost_for_scope()
        elif action == Action.SET_SELECTION_HIGHLIGHT:
            self._selection_key = self._pick_key(payload) if payload is not None else None
            # Instance selection: no green highlight; geometry stays as-is. Only topology gets highlight.
            if payload is not None and isinstance(payload, PickResult) and payload.mode == PickMode.INSTANCE:
                self._viewer.set_selection_highlight(None)
            else:
                self._viewer.set_selection_highlight(payload)
            self._viewer.set_hover_highlight(None)
            self._last_hover_key = None
        elif action == Action.CLEAR_TREE_SELECTION:
            self._set_selected_tree_item(None)
            self._window.assembly_tree.clearSelection()
        elif action == Action.SYNC_TREE_TO_INSTANCE:
            self._select_tree_instance(payload)
            self._set_selected_tree_item(self._instance_items.get(payload))
        elif action == Action.SYNC_TREE_TO_ASSEMBLY:
            self._select_tree_assembly(payload)
            self._set_selected_tree_item(self._assembly_items.get(payload))
        elif action == Action.SHOW_PICK_RESULT:
            self._show_pick_result(payload)
        elif action == Action.SHOW_ROOT_OR_EMPTY:
            self._show_root_or_empty()
        elif action == Action.SHOW_FILE_METADATA:
            self._show_file_metadata(payload)
        elif action == Action.CLEAR_PROPERTIES:
            self._window.properties_table.setRowCount(0)

    def _on_hover(self, px: int, py: int) -> None:
        pos = (px, py)
        if pos == self._last_hover_pos:
            return
        self._last_hover_pos = pos

        now = time.monotonic()
        if now - self._last_hover_time < self._HOVER_INTERVAL_S:
            return
        self._last_hover_time = now

        if self._selection_scope == SelectionScope.INSTANCE:
            result = self._viewer.pick_topology_priority(px, py)
            if result is not None and result.instance_id != self._active_node_id:
                result = None
        else:
            result = self._viewer.pick(px, py, PickMode.INSTANCE)
        key = self._pick_key(result)
        if key == self._last_hover_key:
            return
        self._last_hover_key = key
        if key is not None and key == self._selection_key:
            self._viewer.set_hover_highlight(None)
            return
        self._viewer.set_hover_highlight(result)

    def _on_hover_clear(self) -> None:
        self._last_hover_key = None
        self._last_hover_pos = None
        self._viewer.set_hover_highlight(None)

    def _on_pick(self, px: int, py: int) -> None:
        if self._selection_scope == SelectionScope.INSTANCE:
            result = self._viewer.pick_topology_priority(px, py)
        else:
            result = self._viewer.pick(px, py, PickMode.INSTANCE)
        if result is None:
            event = SelectionEvent(type=EventType.CLICK_EMPTY)
        else:
            event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        self._dispatch_selection_event(event)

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

    def _select_tree_assembly(self, assembly_id: object) -> None:
        """Highlight the matching assembly row in the tree."""
        item = self._assembly_items.get(assembly_id)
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
        """When the user clicks an item in the tree, dispatch to state machine."""
        if self._selecting_from_viewport or self._tree_model is None:
            return
        item = self._tree_model.itemFromIndex(current)
        if item is None:
            self._dispatch_selection_event(SelectionEvent(type=EventType.CLICK_EMPTY))
            return
        domain_obj = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(domain_obj, ComponentInstance):
            self._dispatch_selection_event(
                SelectionEvent(type=EventType.TREE_SELECT_INSTANCE, instance=domain_obj),
            )
        elif isinstance(domain_obj, Assembly):
            self._dispatch_selection_event(
                SelectionEvent(type=EventType.TREE_SELECT_ASSEMBLY, assembly=domain_obj),
            )
        else:
            self._dispatch_selection_event(SelectionEvent(type=EventType.CLICK_EMPTY))

    def _show_root_or_empty(self) -> None:
        """Show file metadata when nothing selected, if root has it."""
        if self._assembly is not None and self._assembly.file_metadata is not None:
            self._show_file_metadata(self._assembly)
        else:
            self._window.properties_table.setRowCount(0)

    def _show_file_metadata(self, assembly: Assembly) -> None:
        """Populate property table with File Information (root only) and/or Model Summary (subtree counts)."""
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

        # For root use attached model_summary; for sub-assemblies compute from subtree
        if summary is None:
            summary = compute_model_summary(assembly)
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
            self._set_selected_tree_item(None)
            self._window.assembly_tree.clearSelection()
            self._window.widget.statusBar().showMessage("No selection", 3000)
            return

        self._select_tree_instance(result.instance_id)
        self._set_selected_tree_item(self._instance_items.get(result.instance_id))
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

        self._selection_scope = SelectionScope.GLOBAL
        self._active_node_id = None
        self._tree_selection_item = None
        self._tree_hover_item = None
        self._last_hover_key = None
        tree = self._window.assembly_tree
        tree.setProperty("selectedInstanceId", None)
        tree.setProperty("selectedAssemblyId", None)
        tree.setProperty("hoverInstanceId", None)
        tree.setProperty("hoverAssemblyId", None)
        tree.viewport().update()

        self._instance_items.clear()
        self._assembly_items.clear()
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
            self._assembly_items[node.id] = assembly_item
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
