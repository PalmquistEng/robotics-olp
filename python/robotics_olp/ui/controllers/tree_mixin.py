"""Assembly tree: build, populate, hover, selection, visibility toggles."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QIcon, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QHeaderView

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.brep_model import BodyTopology
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.ui.controllers.measurement_tree_mixin import (
    MeasurementsRootMarker,
    MeasurementTreeRef,
)

_ICONS_DIR = Path(__file__).resolve().parent.parent / "icons"


def _load_icon(name: str) -> QIcon:
    path = _ICONS_DIR / f"{name}.svg"
    return QIcon(str(path)) if path.exists() else QIcon()


ICON_ROOT = _load_icon("root")
ICON_ASSEMBLY = _load_icon("assembly")
ICON_PART = _load_icon("part")
ICON_FACE = _load_icon("face")
ICON_SHELL = _load_icon("shell")


class TreeMixin:
    """Mixin providing assembly tree building, hover, selection, and visibility."""

    def _item_for_index(self, index) -> QStandardItem | None:
        """Return the item for the row at index (single column)."""
        if not index.isValid() or self._tree_model is None:
            return None
        return self._tree_model.itemFromIndex(index)

    def _clear_tree_hover(self) -> None:
        self._clear_tree_hover_visual_only()
        self._viewer.set_assembly_hover_instances(None)
        self._viewer.set_hover_highlight(None)
        self._last_hover_key = None
        self._last_hover_result = None

    def _clear_tree_hover_visual_only(self) -> None:
        """Clear tree hover row without touching 3D hover or _last_hover_key."""
        self._tree_hover_item = None
        self._window.assembly_tree.setProperty("hoverInstanceId", None)
        self._window.assembly_tree.setProperty("hoverAssemblyId", None)
        self._window.assembly_tree.setProperty("hoverMeasurementId", None)
        self._window.assembly_tree.viewport().update()

    def _set_selected_tree_item(self, item: QStandardItem | None) -> None:
        """Set the tree row that shows selection (delegate handles all visuals via properties)."""
        self._tree_selection_item = item
        tree = self._window.assembly_tree
        if item is not None:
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
        item = self._item_for_index(index)
        if item is None:
            self._clear_tree_hover()
            return
        domain_obj = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(domain_obj, (ComponentInstance, Assembly, MeasurementTreeRef)):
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
        self._tree_hover_item = item
        if isinstance(domain_obj, Assembly):
            tree.setProperty("hoverInstanceId", None)
            tree.setProperty("hoverAssemblyId", domain_obj.id)
            tree.setProperty("hoverMeasurementId", None)
            tree.viewport().update()
            is_root = self._assembly is not None and domain_obj.id == self._assembly.id
            if not is_root:
                instance_ids = self._instances_in_subtree(domain_obj.id)
                self._viewer.set_assembly_hover_instances(instance_ids)
            self._last_hover_key = ("assembly", domain_obj.id)
        elif isinstance(domain_obj, MeasurementTreeRef):
            # Visual-only hover for measurement rows — no viewport
            # highlight counterpart (the measurement itself lives in
            # the viewer already).
            tree.setProperty("hoverInstanceId", None)
            tree.setProperty("hoverAssemblyId", None)
            tree.setProperty("hoverMeasurementId", domain_obj.measurement_id)
            tree.viewport().update()
            self._viewer.set_assembly_hover_instances(None)
            self._viewer.set_hover_highlight(None)
            self._last_hover_key = ("measurement", domain_obj.measurement_id)
        else:
            tree.setProperty("hoverInstanceId", domain_obj.id)
            tree.setProperty("hoverAssemblyId", None)
            tree.setProperty("hoverMeasurementId", None)
            tree.viewport().update()
            result = PickResult(mode=PickMode.INSTANCE, instance_id=domain_obj.id)
            self._viewer.set_hover_highlight(result)
            self._last_hover_key = self._pick_key(result)
        self._window.viewport.update()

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

    def _build_instance_caches(self) -> None:
        """Pre-compute instance-by-ID and parent-chain lookups for the current assembly."""
        self._instance_lookup.clear()
        self._parent_chain_cache.clear()
        self._assembly_parent_chain_cache.clear()
        if self._assembly is None:
            return

        def _walk(node: Assembly | ComponentInstance, chain: list[Assembly]) -> None:
            if isinstance(node, ComponentInstance):
                self._instance_lookup[node.id] = node
                self._parent_chain_cache[node.id] = list(chain)
            else:
                self._assembly_parent_chain_cache[node.id] = list(chain)[1:]
                new_chain = [*chain, node]
                for child in node.nodes:
                    _walk(child, new_chain)

        _walk(self._assembly, [])

    def _get_parent_chain(self, instance: ComponentInstance) -> list[Assembly] | None:
        return self._parent_chain_cache.get(instance.id)

    def _get_assembly_parent_chain(self, assembly: Assembly) -> list[Assembly]:
        """Parent chain for an assembly (ancestors excluding root), for material/COG resolution."""
        return self._assembly_parent_chain_cache.get(assembly.id, [])

    def _find_instance(self, instance_id: object) -> ComponentInstance | None:
        ci = self._instance_lookup.get(instance_id)
        if ci is not None:
            return ci
        # Section caps live in a parallel registry on the viewer
        # (synthetic ``ComponentInstance`` per cap). They never appear
        # in the assembly tree, so the lookup above misses them — fall
        # back to the viewer registry so Measure-mode picks resolve to
        # measurable cap instances.
        viewer = getattr(self, "_viewer", None)
        if viewer is None:
            return None
        cap_inst_map = getattr(viewer, "_section_cap_uuid_to_instance", None)
        if cap_inst_map is None:
            return None
        return cap_inst_map.get(instance_id)

    def _instances_in_subtree(self, assembly_id: object) -> set[object]:
        """Instance IDs whose parent chain contains the given assembly."""
        out: set[object] = set()
        for iid, chain in self._parent_chain_cache.items():
            if any(a.id == assembly_id for a in chain):
                out.add(iid)
        return out

    def _build_tree(self) -> None:
        from robotics_olp.domain.model.selection import InspectionMode, SelectionScope, VisibilityMode

        if self._assembly is None:
            return

        self._selection_scope = SelectionScope.GLOBAL
        self._active_node_id = None
        self._visibility_mode = VisibilityMode.NORMAL
        self._inspection_mode = InspectionMode.OFF
        self._viewer.set_isolated_instances(None)
        self._viewer.set_inspection_mode(InspectionMode.OFF, None)
        self._tree_selection_item = None
        self._tree_hover_item = None
        self._last_hover_key = None
        self._last_property_pick_result = None
        tree = self._window.assembly_tree
        tree.setProperty("selectedInstanceId", None)
        tree.setProperty("selectedAssemblyId", None)
        tree.setProperty("hoverInstanceId", None)
        tree.setProperty("hoverAssemblyId", None)
        tree.setProperty("visibilityModeIsolated", False)
        tree.viewport().update()

        self._instance_items.clear()
        self._assembly_items.clear()
        # The previous tree model is about to be dropped — the old
        # "Measurements" branch items go with it, so clear the cached
        # references here rather than leaving dangling QStandardItems.
        if hasattr(self, "_measurement_tree_items"):
            self._measurement_tree_items.clear()
        if hasattr(self, "_measurement_tree_root"):
            self._measurement_tree_root = None
        self._build_instance_caches()
        model = QStandardItemModel()
        model.setHorizontalHeaderLabels(["Assembly"])

        self._populate_node(self._assembly, model.invisibleRootItem())

        model.itemChanged.connect(self._on_item_changed)

        self._tree_model = model
        self._window.assembly_tree.setModel(model)
        self._window.assembly_tree.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch,
        )
        self._window.assembly_tree.collapseAll()
        root_index = model.index(0, 0)
        if root_index.isValid():
            self._window.assembly_tree.expand(root_index)
        self._window.assembly_tree.selectionModel().currentChanged.connect(
            self._on_tree_selection_changed,
        )
        self._show_file_metadata(self._assembly)
        # Re-attach the "Measurements" branch — a model reload builds a
        # fresh ``QStandardItemModel`` so previous root / child items
        # are orphaned; the sync will recreate them from the committed
        # dict (empty after :meth:`_on_model_loaded`, so the branch is
        # simply absent on a fresh load).
        sync_measurements = getattr(self, "_sync_measurement_tree", None)
        if sync_measurements is not None:
            sync_measurements()

    def _populate_node(
        self,
        node: Assembly | ComponentInstance,
        parent_item: QStandardItem,
    ) -> None:
        if isinstance(node, Assembly):
            asm_name = node.name or "Assembly"
            item = QStandardItem(asm_name)
            item.setCheckable(True)
            item.setCheckState(Qt.CheckState.Checked)
            item.setEditable(False)
            item.setData(node, Qt.ItemDataRole.UserRole)
            if self._assembly is not None and node.id == self._assembly.id:
                item.setIcon(ICON_ROOT)
            else:
                item.setIcon(ICON_ASSEMBLY)
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            parent_item.appendRow(item)
            self._assembly_items[node.id] = item
            for child in node.nodes:
                self._populate_node(child, item)
        else:
            topology = node.part.metadata.topology
            if topology == BodyTopology.FACE:
                icon = ICON_FACE
            elif topology == BodyTopology.OPEN_SHELL:
                icon = ICON_SHELL
            else:
                icon = ICON_PART
            name = node.name or node.part.metadata.name or "Component"
            item = QStandardItem(name)
            item.setCheckable(True)
            item.setCheckState(
                Qt.CheckState.Checked if node.visible else Qt.CheckState.Unchecked,
            )
            item.setEditable(False)
            item.setData(node, Qt.ItemDataRole.UserRole)
            item.setIcon(icon)
            parent_item.appendRow(item)
            self._instance_items[node.id] = item

    def _on_item_changed(self, item: QStandardItem) -> None:
        if self._updating_tree or self._tree_model is None:
            return
        visible = item.checkState() == Qt.CheckState.Checked
        domain_obj = item.data(Qt.ItemDataRole.UserRole)
        if domain_obj is None:
            return
        if isinstance(domain_obj, ComponentInstance):
            domain_obj.visible = visible
            self._viewer.update_visibility(domain_obj.id, visible)
        elif isinstance(domain_obj, Assembly):
            self._set_assembly_visible(item, domain_obj, visible)
        elif isinstance(domain_obj, MeasurementTreeRef):
            # Eye-icon toggle on a measurement row: delegate to
            # :class:`MeasurementTreeMixin` so the viewer hides / shows
            # the dim without removing it from the committed dict.
            handler = getattr(self, "_on_measurement_tree_item_changed", None)
            if handler is not None:
                handler(domain_obj.measurement_id, visible)
        elif isinstance(domain_obj, MeasurementsRootMarker):
            # Group-level eye toggle: fan the state out to every child
            # measurement row.
            handler = getattr(self, "_on_measurement_tree_root_toggled", None)
            if handler is not None:
                handler(visible)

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
