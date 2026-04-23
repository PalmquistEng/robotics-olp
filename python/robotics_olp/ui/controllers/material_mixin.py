"""Context menu and material assignment for assembly tree."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.material import Material
from robotics_olp.domain.model.selection import VisibilityMode
from robotics_olp.domain.services.material_library import MaterialLibrary
from robotics_olp.ui.controllers.measurement_tree_mixin import MeasurementTreeRef
from robotics_olp.ui.material_dialog import MaterialDialog
from robotics_olp.domain.selection.state_machine import EventType, SelectionEvent


class MaterialMixin:
    """Mixin providing tree context menu (Isolate, Show All, Assign Material)."""

    def _on_tree_context_menu(self, pos) -> None:  # noqa: ANN001
        index = self._window.assembly_tree.indexAt(pos)
        item = self._item_for_index(index)
        if item is None:
            return
        domain_obj = item.data(Qt.ItemDataRole.UserRole)
        # Measurement rows have their own menu (Delete) — dispatch to the
        # measurement-tree mixin and return so we don't also render the
        # geometry context menu below.
        if isinstance(domain_obj, MeasurementTreeRef):
            handler = getattr(self, "_measurement_tree_context_menu", None)
            if handler is not None:
                handler(pos, item)
            return
        if not isinstance(domain_obj, (ComponentInstance, Assembly)):
            return

        # Ensure the right-clicked item stays selected (Qt may not select on right-click)
        self._selecting_from_viewport = True
        try:
            self._window.assembly_tree.setCurrentIndex(index)
            self._set_selected_tree_item(item)
        finally:
            self._selecting_from_viewport = False

        is_root = (
            self._assembly is not None
            and isinstance(domain_obj, Assembly)
            and domain_obj.id is not None
            and self._assembly.id == domain_obj.id
        )
        show_all_visible = getattr(
            self, "_visibility_mode", None
        ) == VisibilityMode.ISOLATED

        menu = QMenu(self._window.widget)

        if is_root:
            # Root assembly: Show All (if isolated), Assign Material, Clear Material, Zoom All
            if show_all_visible:
                show_all_action = menu.addAction("Show All")
            menu.addSeparator()
            assign_action = menu.addAction("Assign Material…")
            clear_action = menu.addAction("Clear Material Override")
            menu.addSeparator()
            zoom_all_action = menu.addAction("Zoom All")
        else:
            # Instance or subassembly: Isolate, Show All (if isolated), material, zoom
            can_isolate = (
                (isinstance(domain_obj, ComponentInstance) and domain_obj.id is not None)
                or (isinstance(domain_obj, Assembly) and domain_obj.id is not None)
            )
            isolate_action = None
            show_all_action = None
            if can_isolate:
                isolate_action = menu.addAction("Isolate")
            if show_all_visible:
                show_all_action = menu.addAction("Show All")
            menu.addSeparator()
            assign_action = menu.addAction("Assign Material…")
            clear_action = menu.addAction("Clear Material Override")
            menu.addSeparator()
            zoom_action = menu.addAction("Zoom to Selection")

        chosen = menu.exec(self._window.assembly_tree.viewport().mapToGlobal(pos))

        if is_root:
            if show_all_visible and chosen is show_all_action:
                self._dispatch_selection_event(SelectionEvent(type=EventType.TREE_SHOW_ALL))
            elif chosen is assign_action:
                self._assign_material_dialog(domain_obj)
            elif chosen is clear_action:
                self._clear_material_override(domain_obj)
            elif chosen is zoom_all_action:
                self._viewer.fit_all()
            return

        match chosen:
            case _ if can_isolate and chosen is isolate_action:
                if isinstance(domain_obj, ComponentInstance):
                    self._dispatch_selection_event(
                        SelectionEvent(type=EventType.TREE_SELECT_INSTANCE, instance=domain_obj),
                    )
                else:
                    self._dispatch_selection_event(
                        SelectionEvent(type=EventType.TREE_SELECT_ASSEMBLY, assembly=domain_obj),
                    )
                self._dispatch_selection_event(SelectionEvent(type=EventType.TREE_ISOLATE))
            case _ if show_all_visible and chosen is show_all_action:
                self._dispatch_selection_event(SelectionEvent(type=EventType.TREE_SHOW_ALL))
            case _ if chosen is assign_action:
                self._assign_material_dialog(domain_obj)
            case _ if chosen is clear_action:
                self._clear_material_override(domain_obj)
            case _ if chosen is zoom_action:
                self._zoom_to_selection(domain_obj)

    def _zoom_to_selection(self, domain_obj: ComponentInstance | Assembly) -> None:
        """Zoom camera to the given instance or subassembly (all instances in subtree)."""
        if isinstance(domain_obj, ComponentInstance) and domain_obj.id is not None:
            instance_ids = {domain_obj.id}
        elif isinstance(domain_obj, Assembly) and domain_obj.id is not None:
            instance_ids = set(self._instances_in_subtree(domain_obj.id))
        else:
            return
        if not instance_ids:
            return
        self._viewer.fit_to_selection(instance_ids)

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
            self._apply_pbr_for_node(target, material)
            if dlg.apply_to_children:
                self._apply_material_recursive(target, material)
        elif isinstance(target, ComponentInstance):
            target.material_override = material
            self._viewer.apply_material_pbr(target.id, material)

        self._window.widget.statusBar().showMessage(
            f"Material: {material.name if material else 'cleared'}", 3000,
        )
        self._refresh_property_panel_after_material_change(target)

    def _apply_material_recursive(
        self, node: Assembly | ComponentInstance, material: Material | None,
    ) -> None:
        """Set material override on all descendants and update PBR uniforms."""
        if isinstance(node, ComponentInstance):
            node.material_override = material
            self._viewer.apply_material_pbr(node.id, material)
        elif isinstance(node, Assembly):
            node.material_override = material
            for child in node.nodes:
                self._apply_material_recursive(child, material)

    def _apply_pbr_for_node(self, node: Assembly | ComponentInstance, material: Material | None) -> None:
        """Update PBR uniforms for all instances under *node* (non-recursive for domain data)."""
        if isinstance(node, ComponentInstance):
            self._viewer.apply_material_pbr(node.id, material)
        elif isinstance(node, Assembly):
            for child in node.nodes:
                self._apply_pbr_for_node(child, material)

    def _clear_material_override(self, target: ComponentInstance | Assembly) -> None:
        if isinstance(target, ComponentInstance):
            target.material_override = None
            self._viewer.apply_material_pbr(target.id, None)
        elif isinstance(target, Assembly):
            target.material_override = None
            self._apply_pbr_for_node(target, None)
        self._window.widget.statusBar().showMessage("Material override cleared", 3000)
        self._refresh_property_panel_after_material_change(target)
